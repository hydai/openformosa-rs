//! Only the pinned FP32 release is accepted in non-test builds.
use crate::{
    Artifact,
    artifact::{Dtype, Index, parse},
    sha256,
};
use anyhow::{Context, Result, ensure};
use memmap2::Mmap;
use serde_json::Value;
#[cfg(test)]
use sha2::Digest;
use std::{
    collections::BTreeMap,
    fs::{self, File},
    path::Path,
};

pub const REFERENCE: &str = include_str!("../../../../references/blackbear-asr.json");
const LAYOUT: &str = include_str!("../../../../references/blackbear-layout.json");

fn checksums(bytes: &[u8], pin: &Value) -> Result<BTreeMap<String, String>> {
    // Only read the named inference files. Never follow paths in the upstream list.
    let meta = &pin["files"]["SHA256SUMS"];
    ensure!(
        meta["bytes"] == bytes.len(),
        "wrong BlackBear checksum file size"
    );
    ensure!(
        sha256(bytes) == meta["sha256"],
        "wrong BlackBear SHA256SUMS revision"
    );
    let mut sums = BTreeMap::new();
    for line in std::str::from_utf8(bytes)?.lines() {
        let (sha, name) = line.split_once("  ").context("invalid SHA256SUMS")?;
        ensure!(
            sha.len() == 64
                && sha.bytes().all(|v| v.is_ascii_hexdigit())
                && sums.insert(name.into(), sha.into()).is_none(),
            "invalid or duplicate BlackBear checksum"
        );
    }
    for name in [
        "acoustic.safetensors",
        "barbet/model.safetensors",
        "config.json",
        "encoder_config.yaml",
        "barbet/config.json",
        "barbet/tokenizer.json",
    ] {
        let hash = sums
            .get(name)
            .with_context(|| format!("missing checksum for {name}"))?;
        ensure!(
            pin["files"][name]["sha256"] == *hash,
            "unexpected BlackBear {name}"
        );
    }
    Ok(sums)
}

fn read(folder: &Path, name: &str, pin: &Value) -> Result<Vec<u8>> {
    let path = folder.join(name);
    let meta = fs::metadata(&path).with_context(|| format!("missing BlackBear {name}"))?;
    ensure!(
        meta.is_file() && pin["files"][name]["bytes"] == meta.len(),
        "{name}: wrong file size"
    );
    Ok(fs::read(path)?)
}

fn layout(index: &Index) -> Result<()> {
    let mut doc: Value = serde_json::from_str(LAYOUT)?;
    let block: BTreeMap<String, Vec<usize>> =
        serde_json::from_value(doc.as_object_mut().unwrap().remove("block").unwrap())?;
    let mut expected: BTreeMap<String, Vec<usize>> = serde_json::from_value(doc)?;
    for (s, count) in [4, 6, 8].into_iter().enumerate() {
        for i in 0..count {
            for (key, shape) in &block {
                expected.insert(format!("encoder.stages.{s}.{i}.{key}"), shape.clone());
            }
        }
    }
    ensure!(
        index.len() == expected.len(),
        "unexpected BlackBear tensor count"
    );
    for (name, shape) in expected {
        let actual = index
            .get(&name)
            .with_context(|| format!("missing {name}"))?;
        ensure!(
            actual.dtype == Dtype::F32 && actual.shape == shape,
            "{name}: expected FP32 {shape:?}"
        );
    }
    Ok(())
}

pub(super) struct Acoustic {
    data: Mmap,
    index: Index,
    start: usize,
}
impl Acoustic {
    fn open(path: &Path, bytes: &Value) -> Result<Self> {
        let file = File::open(path)?;
        let meta = file.metadata()?;
        ensure!(
            meta.is_file() && *bytes == meta.len(),
            "wrong acoustic.safetensors length"
        );
        // SAFETY: the local snapshot must remain immutable for this read-only mapping.
        let data = unsafe { Mmap::map(&file) }?;
        let (start, index) = parse(&data)?;
        layout(&index)?;
        Ok(Self { data, index, start })
    }
    fn bytes(&self, name: &str) -> &[u8] {
        let [a, b] = self.index[name].data_offsets;
        &self.data[self.start + a..self.start + b]
    }
    fn values(&self, name: &str) -> Vec<f32> {
        self.bytes(name)
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect()
    }
    pub(super) fn frontend(&self) -> Result<crate::flash::Frontend> {
        crate::flash::Frontend::from_checkpoint(
            &self.values("encoder.frontend.window"),
            &self.values("encoder.frontend.mel_filters"),
        )
    }
    pub(super) fn tensors(&self) -> impl Iterator<Item = (&str, Vec<f32>)> {
        self.index
            .keys()
            .filter(|name| !name.starts_with("encoder.frontend."))
            .map(|name| (name.as_str(), self.values(name)))
    }
}

pub struct Snapshot {
    pub(super) acoustic: Acoustic,
    pub(super) decoder: Artifact,
}
impl Snapshot {
    /// Load a local, immutable release. Auxiliary training heads are not needed for ASR.
    pub fn open(folder: &Path) -> Result<Self> {
        let pin: Value = serde_json::from_str(REFERENCE)?;
        let sums = checksums(&read(folder, "SHA256SUMS", &pin)?, &pin)?;
        for name in ["config.json", "encoder_config.yaml"] {
            let bytes = read(folder, name, &pin)?;
            ensure!(sha256(&bytes) == sums[name], "{name}: checksum mismatch");
            if name == "config.json" {
                let v: Value = serde_json::from_slice(&bytes)?;
                ensure!(
                    v["name"] == "BlackBear-ASR"
                        && v["sample_rate"] == 16000
                        && v["chunk_ms"] == 640
                        && v["format_version"] == 1
                        && v["lm_dtype"] == "float32",
                    "unsupported BlackBear profile"
                );
            }
        }
        let acoustic = Acoustic::open(
            &folder.join("acoustic.safetensors"),
            &pin["files"]["acoustic.safetensors"]["bytes"],
        )?;
        ensure!(
            sha256(&acoustic.data) == sums["acoustic.safetensors"],
            "BlackBear acoustic SHA-256 mismatch"
        );
        let decoder = Artifact::task_decoder(
            &folder.join("barbet"),
            &pin,
            &sums["barbet/model.safetensors"],
        )?;
        Ok(Self { acoustic, decoder })
    }

    #[cfg(test)]
    pub(super) fn synthetic(folder: &Path, sft: &Path, fixture: &Value) -> Result<Self> {
        let pin: Value = serde_json::from_str(REFERENCE)?;
        let acoustic = Acoustic::open(
            &folder.join("synthetic.safetensors"),
            &pin["files"]["acoustic.safetensors"]["bytes"],
        )?;
        let mut digest = sha2::Sha256::new();
        for key in acoustic.index.keys() {
            digest.update(key.as_bytes());
            digest.update([0u8]);
            digest.update(acoustic.bytes(key));
        }
        ensure!(
            fixture["kind"] == "synthetic-ice-sft"
                && fixture["state_sha256"] == crate::artifact::hex_digest(&digest.finalize()),
            "wrong synthetic snapshot"
        );
        Ok(Self {
            acoustic,
            decoder: Artifact::open(sft)?,
        })
    }
}

#[test]
fn reject_lookalike_release() {
    let pin: Value = serde_json::from_str(REFERENCE).unwrap();
    let bad = vec![b' '; pin["files"]["SHA256SUMS"]["bytes"].as_u64().unwrap() as usize];
    assert!(checksums(&bad, &pin).is_err());
    assert!(layout(&Index::new()).is_err());
}
