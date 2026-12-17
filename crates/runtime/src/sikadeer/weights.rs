use crate::{
    Artifact,
    artifact::{Dtype, Index, parse},
    sha256,
};
use anyhow::{Context, Result, ensure};
use memmap2::Mmap;
use serde_json::{Value, json};
use std::{
    collections::{BTreeMap, HashMap},
    fs::File,
    io::Read,
    path::Path,
};

pub const REFERENCE: &str = include_str!("../../../../references/sikadeer-ocr.json");
const LAYOUT: &str = include_str!("../../../../references/sikadeer-layout.json");
pub(super) type Tables = HashMap<String, Vec<f32>>;

pub struct Snapshot {
    pub(super) decoder: Artifact,
    pub(super) vision: Tables,
    pub(super) charset: Vec<char>,
}

fn split(index: Index) -> Result<(Index, Index)> {
    let mut doc: Value = serde_json::from_str(LAYOUT)?;
    let block: BTreeMap<String, Vec<usize>> =
        serde_json::from_value(doc.as_object_mut().unwrap().remove("block").unwrap())?;
    let mut shapes: BTreeMap<String, Vec<usize>> = serde_json::from_value(doc)?;
    for i in 0..12 {
        for (key, shape) in &block {
            shapes.insert(format!("encoder.blocks.{i}.{key}"), shape.clone());
        }
    }
    let mut decoder = Index::new();
    let mut vision = Index::new();
    for (key, t) in index {
        ensure!(t.dtype == Dtype::BF16, "{key} should be BF16");
        if let Some(k) = key.strip_prefix("llm.") {
            let k = if k == "lm_head.weight" {
                "model.embed_tokens.weight"
            } else {
                k
            };
            ensure!(
                decoder.insert(k.into(), t).is_none(),
                "duplicated decoder alias {k}"
            );
        } else {
            ensure!(
                shapes.remove(&key).as_ref() == Some(&t.shape),
                "unexpected vision tensor {key}"
            );
            vision.insert(key, t);
        }
    }
    ensure!(
        shapes.is_empty(),
        "missing vision tensor {:?}",
        shapes.keys().next()
    );
    Ok((decoder, vision))
}

impl Snapshot {
    /// The local snapshot must remain immutable for the lifetime of this mapping.
    pub fn open(folder: &Path) -> Result<Self> {
        let pin: Value = serde_json::from_str(REFERENCE)?;
        let files = &pin["files"];
        let open = |key: &str| -> Result<File> {
            let f =
                File::open(folder.join(key)).with_context(|| format!("missing SikaDeer {key}"))?;
            let meta = f.metadata()?;
            ensure!(
                meta.is_file() && files[key]["bytes"] == meta.len(),
                "{key}: unexpected size"
            );
            Ok(f)
        };
        let check = |key: &str, data: &[u8]| -> Result<()> {
            ensure!(
                sha256(data) == files[key]["sha256"],
                "{key}: SikaDeer SHA-256 mismatch"
            );
            Ok(())
        };
        let read = |key: &str| -> Result<Vec<u8>> {
            let mut data = vec![];
            open(key)?.take(10 << 20).read_to_end(&mut data)?;
            check(key, &data)?;
            Ok(data)
        };
        let sums = read("SHA256SUMS")?;
        let sums = std::str::from_utf8(&sums)?;
        for (k, v) in files.as_object().unwrap() {
            if k != "SHA256SUMS" {
                let want = format!("{}  {k}", v["sha256"].as_str().unwrap());
                ensure!(sums.lines().any(|line| line == want), "unlisted {k}");
            }
        }
        let config: Value = serde_json::from_slice(&read("config.json")?)?;
        ensure!(
            config
                == json!({"name":"SikaDeer-OCR","format_version":1,"dtype":"bfloat16","encoder":{}}),
            "unsupported OCR configuration"
        );
        let decoder_config = serde_json::from_slice(&read("barbet/config.json")?)?;
        let tokenizer = read("barbet/tokenizer.json")?;
        let charset: Vec<char> = serde_json::from_slice(&read("charset.json")?)?;
        ensure!(charset.len() == 13244, "unexpected CTC alphabet");
        let name = "model.safetensors";
        // SAFETY: this is the read-only, immutable release described above.
        let data = unsafe { Mmap::map(&open(name)?)? };
        check(name, &data)?;
        let (start, index) = parse(&data)?;
        let (llm, other) = split(index)?;
        let mut vision = Tables::new();
        for (key, t) in other {
            let [a, b] = t.data_offsets;
            let values: Vec<_> = data[start + a..start + b]
                .as_chunks::<2>()
                .0
                .iter()
                .map(|x| f32::from_le_bytes([0, 0, x[0], x[1]]))
                .collect();
            ensure!(values.iter().all(|x| x.is_finite()), "nonfinite {key}");
            vision.insert(key, values);
        }
        let decoder = Artifact::ocr_decoder(&pin, &tokenizer, &decoder_config, data, start, llm)?;
        Ok(Self {
            decoder,
            vision,
            charset,
        })
    }
}
