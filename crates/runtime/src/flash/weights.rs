use super::{CLASSES, REFERENCE};
use crate::artifact::{Dtype, Index, parse, sha256};
use anyhow::{Context, Result, ensure};
use memmap2::{Mmap, MmapOptions};
use serde_json::Value;
#[cfg(test)]
use sha2::Digest;
use std::{
    collections::BTreeMap,
    fs::{self, File},
    path::Path,
};
use tokenizers::Tokenizer;

pub(super) const LANGS: [&str; 6] = ["auto", "en", "hak", "ja", "nan", "zh"];

pub(super) struct Weights {
    file: Mmap,
    start: usize,
    index: Index,
}

fn check_layout(index: &Index) -> Result<()> {
    let mut layout = BTreeMap::new();
    layout.insert("input_conv.conv.weight".to_owned(), vec![640, 128, 5]);
    layout.insert("input_conv.conv.bias".into(), vec![640]);
    layout.insert("ctc.weight".into(), vec![CLASSES, 640]);
    layout.insert("ctc.bias".into(), vec![CLASSES]);
    for i in 0..4 {
        let prefix = format!("stages.0.{i}");
        let mut add = |name: &str, shape: Vec<usize>| {
            layout.insert(format!("{prefix}.{name}"), shape);
        };
        for k in 0..5 {
            for field in ["weight", "bias"] {
                add(&format!("norms.{k}.{field}"), vec![640]);
            }
        }
        for (name, output, input) in [
            ("ff1.0", 2560, 640),
            ("ff1.3", 640, 2560),
            ("ff2.0", 2560, 640),
            ("ff2.3", 640, 2560),
            ("qkv", 1920, 640),
            ("out", 640, 640),
            ("read_query", 384, 640),
            ("read_key", 384, 384),
            ("read_value", 384, 384),
            ("gamma", 640, 384),
            ("beta", 640, 384),
            ("gate", 1, 384),
            ("point_in", 1280, 640),
            ("point_out", 640, 640),
        ] {
            add(&format!("{name}.weight"), vec![output, input]);
            add(&format!("{name}.bias"), vec![output]);
        }
        add("relative_slope", vec![10]);
        add("depthwise.conv.weight", vec![640, 1, 31]);
        add("depthwise.conv.bias", vec![640]);
    }
    for lang in LANGS {
        let name = format!("prompt.{lang}");
        let t = index
            .get(&name)
            .with_context(|| format!("missing {name}"))?;
        ensure!(
            matches!(t.shape.as_slice(), [1..=290, 384]),
            "{name}: invalid shape {:?}",
            t.shape
        );
        layout.insert(name, t.shape.clone());
    }
    for (name, shape) in &layout {
        let t = index.get(name).with_context(|| format!("missing {name}"))?;
        ensure!(
            t.dtype == Dtype::F32 && &t.shape == shape,
            "{name}: expected F32 {shape:?}"
        );
    }
    ensure!(index.len() == layout.len(), "unexpected Flash tensors");
    Ok(())
}

fn file(dir: &Path, name: &str, pins: &Value) -> Result<File> {
    let f = File::open(dir.join(name)).with_context(|| {
        format!("missing Flash {name}, use the root FP32 snapshot with manifest.json")
    })?;
    let meta = f.metadata()?;
    ensure!(
        meta.is_file() && meta.len() == pins["files"][name]["bytes"],
        "{name}: unexpected file size for pinned Flash FP32"
    );
    Ok(f)
}

fn read(dir: &Path, name: &str, pins: &Value) -> Result<Vec<u8>> {
    use std::io::Read;
    let mut bytes = Vec::new();
    file(dir, name, pins)?
        .take(1 << 20)
        .read_to_end(&mut bytes)?;
    Ok(bytes)
}

fn manifest(data: &[u8], pin: &Value) -> Result<Value> {
    ensure!(
        sha256(data) == pin["files"]["manifest.json"]["sha256"],
        "manifest.json: wrong Flash revision"
    );
    let release: Value = serde_json::from_slice(data)?;
    for name in ["config.json", "tokenizer.json", "model.safetensors"] {
        ensure!(
            release["files"][name].is_string()
                && release["files"][name] == pin["files"][name]["sha256"],
            "{name}: manifest differs from pinned SHA-256"
        );
    }
    Ok(release)
}
fn verify(data: &[u8], name: &str, manifest: &Value) -> Result<()> {
    ensure!(
        sha256(data) == manifest["files"][name],
        "{name}: Flash SHA-256 mismatch"
    );
    Ok(())
}

impl Weights {
    pub(super) fn open(dir: &Path) -> Result<(Self, Tokenizer)> {
        let pin: Value = serde_json::from_str(REFERENCE)?;
        let release = manifest(&read(dir, "manifest.json", &pin)?, &pin)?;
        for item in fs::read_dir(dir)? {
            let item = item?;
            ensure!(
                item.path()
                    .extension()
                    .is_none_or(|ext| ext != "safetensors")
                    || item.file_name() == "model.safetensors",
                "unexpected Flash weights {:?}",
                item.file_name()
            );
        }
        let config = read(dir, "config.json", &pin)?;
        verify(&config, "config.json", &release)?;
        let cfg: Value = serde_json::from_slice(&config)?;
        ensure!(
            cfg["model_type"] == "blackbear-flash-asr"
                && cfg["model"] == pin["model"]
                && cfg["weights_dtype"] == "float32"
                && cfg["languages"] == serde_json::json!(LANGS),
            "config.json: unsupported Flash profile or languages"
        );
        let bytes = read(dir, "tokenizer.json", &pin)?;
        verify(&bytes, "tokenizer.json", &release)?;
        let tok = Tokenizer::from_bytes(bytes)
            .map_err(|e| anyhow::anyhow!("Flash tokenizer.json: {e}"))?;
        ensure!(
            tok.get_vocab_size(true) == CLASSES,
            "Flash CTC tokenizer must have {CLASSES} entries"
        );
        let name = "model.safetensors";
        let data = Self::map(file(dir, name, &pin)?)?;
        verify(&data.file, name, &release)?;
        for lang in LANGS {
            ensure!(
                pin["prompt_rows"][lang] == data.prompt_rows(lang),
                "prompt.{lang}: wrong row count"
            );
        }
        Ok((data, tok))
    }
    fn map(file: File) -> Result<Self> {
        // SAFETY: immutable local snapshot, only read during synchronous weight upload.
        let file = unsafe { MmapOptions::new().map(&file) }?;
        let (start, index) = parse(&file).context("Flash safetensors")?;
        check_layout(&index)?;
        Ok(Self { file, start, index })
    }
    pub(super) fn prompt_rows(&self, lang: &str) -> usize {
        self.index[&format!("prompt.{lang}")].shape[0]
    }
    pub(super) fn tensors(&self) -> impl Iterator<Item = (&str, Vec<f32>)> {
        self.index.iter().map(|(name, t)| {
            let [lo, hi] = t.data_offsets;
            let bytes = &self.file[self.start + lo..self.start + hi];
            (
                name.as_str(),
                bytes
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|b| f32::from_le_bytes(*b))
                    .collect(),
            )
        })
    }

    // The synthetic fixture has no path through the production loader.
    #[cfg(test)]
    pub(super) fn synthetic(dir: &Path, digest: &Value) -> Result<Self> {
        let data = Self::map(File::open(dir.join("synthetic.safetensors"))?)?;
        let mut hash = sha2::Sha256::new();
        for (n, t) in &data.index {
            let [lo, hi] = t.data_offsets;
            hash.update(n.as_bytes());
            hash.update([0]);
            hash.update(&data.file[data.start + lo..data.start + hi]);
        }
        let actual = hash
            .finalize()
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect::<String>();
        ensure!(
            actual == *digest,
            "unexpected synthetic state, check the pinned Python environment"
        );
        Ok(data)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn reject_substituted_metadata_and_hash() {
        let pin: Value = serde_json::from_str(REFERENCE).unwrap();
        assert!(manifest(&[0; 290], &pin).is_err());
        assert!(
            verify(
                b"wrong",
                "model.safetensors",
                &serde_json::json!({"files":{}})
            )
            .is_err()
        );
        assert!(check_layout(&Index::new()).is_err());
    }
}
