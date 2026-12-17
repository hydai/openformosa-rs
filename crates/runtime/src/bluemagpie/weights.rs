//! The runtime accepts only the pinned, deterministic FP32 export. Speaker
//! data lives outside the weights and is loaded only on explicit request.
use crate::{
    TOKENS,
    artifact::{Dtype, Index, parse},
    sha256,
};
use anyhow::{Context, Result, ensure};
use memmap2::Mmap;
use serde_json::Value;
use std::{collections::HashMap, fs::File, io::Read, path::Path};
use tokenizers::Tokenizer;

pub const EXPORT: &str = include_str!("../../../../references/bluemagpie-export.json");
pub(super) type Table = HashMap<String, Vec<f32>>;

pub struct Snapshot {
    data: Mmap,
    start: usize,
    index: Index,
    pub(super) tokenizer: Tokenizer,
    pub(super) factors: [f32; 64],
}

fn open(dir: &Path, name: &str, entry: &Value) -> Result<File> {
    let file =
        File::open(dir.join(name)).with_context(|| format!("missing BlueMagpie V1 {name}"))?;
    let meta = file.metadata()?;
    ensure!(
        meta.is_file() && entry["bytes"] == meta.len(),
        "unexpected size of BlueMagpie {name}"
    );
    Ok(file)
}
fn read(dir: &Path, name: &str, files: &Value) -> Result<Vec<u8>> {
    let mut buf = vec![];
    open(dir, name, &files[name])?
        .take(10 << 20)
        .read_to_end(&mut buf)?;
    ensure!(
        sha256(&buf) == files[name]["sha256"],
        "BlueMagpie {name} SHA-256 mismatch"
    );
    Ok(buf)
}
fn floats(data: &[u8]) -> Vec<f32> {
    data.as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect()
}
/// Both the bundled speaker vector and its speech are for research only.
pub fn research_speaker_b(dir: &Path) -> Result<[f32; 192]> {
    let p: Value = serde_json::from_str(EXPORT)?;
    floats(&read(dir, "research-speaker-b.f32", &p["files"])?)
        .try_into()
        .map_err(|_| anyhow::anyhow!("invalid speaker dimension"))
}

impl Snapshot {
    /// Keep this directory immutable until model construction finishes.
    pub fn open(dir: &Path) -> Result<Self> {
        let pin: Value = serde_json::from_str(EXPORT)?;
        let files = &pin["files"];
        let cfg: Value = serde_json::from_slice(&read(dir, "config.json", files)?)?;
        let b = &cfg["barbet_config"];
        ensure!(
            b["num_hidden_layers"] == 28
                && b["sliding_window_size"] == 8192
                && cfg["patch_size"] == 4
                && cfg["max_length"] == 8192
                && cfg["audio_vae_config"]["out_sample_rate"] == 48000,
            "unsupported BlueMagpie configuration"
        );
        let factors: Vec<f32> =
            serde_json::from_value(cfg["vox_lm_config"]["rope_scaling"]["short_factor"].clone())?;
        let tokenizer = Tokenizer::from_bytes(read(dir, "tokenizer.json", files)?)
            .map_err(|e| anyhow::anyhow!("BlueMagpie tokenizer: {e}"))?;
        ensure!(
            tokenizer.get_vocab_size(true) == TOKENS,
            "unexpected V1 vocabulary"
        );
        let name = "model.safetensors";
        let file = open(dir, name, &files[name])?;
        // SAFETY: read-only mapping of the immutable release described above.
        let data = unsafe { Mmap::map(&file)? };
        ensure!(
            sha256(&data) == files[name]["sha256"],
            "BlueMagpie FP32 export SHA-256 mismatch"
        );
        let (start, index) = parse(&data)?;
        ensure!(
            files[name]["tensors"] == index.len() && index.values().all(|t| t.dtype == Dtype::F32),
            "wrong tensor count or dtype"
        );
        Ok(Self {
            data,
            start,
            index,
            tokenizer,
            factors: factors
                .try_into()
                .map_err(|_| anyhow::anyhow!("wrong RoPE factors"))?,
        })
    }
    pub(super) fn weights(&self) -> impl Iterator<Item = (&str, Vec<f32>)> {
        self.index.iter().map(|(name, t)| {
            let [lo, hi] = t.data_offsets;
            (
                name.as_str(),
                floats(&self.data[self.start + lo..self.start + hi]),
            )
        })
    }
}
