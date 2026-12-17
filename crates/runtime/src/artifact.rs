use anyhow::{Context, Result, bail, ensure};
use memmap2::{Mmap, MmapOptions};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeMap,
    fs::{self, File},
    path::Path,
    time::Instant,
};
use tokenizers::Tokenizer;

pub const HIDDEN: usize = 1536;
pub const VOCAB: usize = 114944;
pub const TOKENS: usize = 114822;
pub const EOS: u32 = 114690;
pub const LAYERS: usize = 29;
pub const MAX_POSITION: usize = 1048576;
pub const MANIFEST: &str = include_str!("../../../references/barbet-sft.json");
pub const KV_BYTES: usize = 22 * 2 * 256 * 4;
pub const STATE_BYTES: usize = 7 * (3072 * 64 + 3328 * 4) * 4;

#[derive(Deserialize)]
struct FilePin {
    bytes: u64,
    sha256: String,
}
#[derive(Deserialize)]
struct Manifest {
    repo: String,
    revision: String,
    files: BTreeMap<String, FilePin>,
    profile: Value,
}

#[derive(Debug, Deserialize, Clone, Copy, Eq, PartialEq)]
pub(crate) enum Dtype {
    BF16,
    F32,
}
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Tensor {
    pub(crate) dtype: Dtype,
    pub(crate) shape: Vec<usize>,
    pub(crate) data_offsets: [usize; 2],
}
pub(crate) type Index = BTreeMap<String, Tensor>;

#[derive(Debug, Serialize)]
pub struct Inventory {
    pub repo: String,
    pub revision: String,
    pub tensor_count: usize,
    pub parameters: usize,
    pub fp32_names: Vec<String>,
    pub tokenizer_size: usize,
    pub padded_vocab: usize,
    pub mapped_bytes: usize,
    pub fp32_weight_bytes: usize,
    pub kv_fp32_bytes_per_token: usize,
    pub recurrent_fp32_bytes: usize,
    pub profile: Value,
}

pub struct Artifact {
    pub inventory: Inventory,
    tokenizer: Tokenizer,
    mmap: Mmap,
    start: usize,
    index: Index,
    pub(crate) index_ns: u128,
    pub(crate) weight_hash_ns: u128,
}

/// A borrowed range of an already checked, immutable safetensors payload.
pub(crate) struct TensorView<'a> {
    dtype: Dtype,
    bytes: &'a [u8],
}

impl<'a> TensorView<'a> {
    pub(crate) fn bf16_matrix(&self) -> Result<&'a [u8]> {
        ensure!(
            self.dtype == Dtype::BF16
                && !self.bytes.is_empty()
                && self.bytes.len().is_multiple_of(4),
            "expected an even number of BF16 matrix elements"
        );
        Ok(self.bytes)
    }

    pub(crate) fn expand(&self) -> Vec<f32> {
        match self.dtype {
            Dtype::BF16 => self
                .bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|b| f32::from_le_bytes([0, 0, b[0], b[1]]))
                .collect(),
            Dtype::F32 => self
                .bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| f32::from_le_bytes(*b))
                .collect(),
        }
    }
}

fn validate_config(config: &Value, profile: &Value) -> Result<()> {
    ensure!(
        config.get("quantization_config").is_none(),
        "unsupported quantization_config"
    );
    for (k, want) in profile.as_object().context("missing profile")? {
        let actual = config.get(k).with_context(|| format!("missing {k}"))?;
        ensure!(
            actual == want || (want.is_number() && actual.as_f64() == want.as_f64()),
            "{k}: expected {want}, got {actual}"
        );
    }
    Ok(())
}

fn expected() -> BTreeMap<String, (Dtype, Vec<usize>)> {
    let mut names = BTreeMap::new();
    let mut add = |key: String, shape: &[usize]| {
        let dtype = if key.ends_with(".A_log") || key.ends_with(".D") {
            Dtype::F32
        } else {
            Dtype::BF16
        };
        names.insert(key, (dtype, shape.to_vec()));
    };
    add("model.embed_tokens.weight".into(), &[VOCAB, HIDDEN]);
    add("model.norm.weight".into(), &[HIDDEN]);
    for i in 0..LAYERS {
        let p = format!("model.layers.{i}");
        for n in ["input_layernorm", "post_attention_layernorm"] {
            add(format!("{p}.{n}.weight"), &[HIDDEN]);
        }
        for n in ["gate", "up"] {
            add(format!("{p}.mlp.{n}_proj.weight"), &[5120, HIDDEN]);
        }
        add(format!("{p}.mlp.down_proj.weight"), &[HIDDEN, 5120]);
        let p = format!("{p}.mixer");
        if i % 4 == 3 {
            for n in ["A_log", "D", "dt_bias"] {
                add(format!("{p}.{n}"), &[24]);
            }
            for (n, d) in [("x", 3072), ("z", 3072), ("b", 128), ("c", 128), ("dt", 24)] {
                add(format!("{p}.in_proj_{n}.weight"), &[d, HIDDEN]);
                if matches!(n, "x" | "b" | "c") {
                    add(format!("{p}.conv_{n}.weight"), &[d, 1, 4]);
                    add(format!("{p}.conv_{n}.bias"), &[d]);
                }
            }
            add(format!("{p}.norm.weight"), &[3072]);
            add(format!("{p}.out_proj.weight"), &[HIDDEN, 3072]);
        } else {
            for (n, d) in [("q", 2048), ("k", 256), ("v", 256)] {
                add(format!("{p}.{n}_proj.weight"), &[d, HIDDEN]);
            }
            for n in ["q", "k"] {
                add(format!("{p}.{n}_norm.weight"), &[128]);
            }
            add(format!("{p}.o_proj.weight"), &[HIDDEN, 2048]);
        }
    }
    names
}

// Deserialize entries individually. Decoding directly to a map would hide duplicate names.
struct Header(Index);
impl<'de> Deserialize<'de> for Header {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct Visitor;
        impl<'de> serde::de::Visitor<'de> for Visitor {
            type Value = Header;
            fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
                f.write_str("safetensors header")
            }
            fn visit_map<A: serde::de::MapAccess<'de>>(
                self,
                mut entries: A,
            ) -> Result<Header, A::Error> {
                use serde::de::Error;
                let mut index = Index::new();
                let mut metadata = false;
                while let Some(name) = entries.next_key::<String>()? {
                    if name == "__metadata__" && !metadata {
                        entries.next_value::<BTreeMap<String, String>>()?;
                        metadata = true;
                    } else {
                        if name == "__metadata__" || index.contains_key(&name) {
                            return Err(A::Error::custom(format!("duplicate {name}")));
                        }
                        let tensor = entries
                            .next_value::<Tensor>()
                            .map_err(|e| A::Error::custom(format!("{name}: {e}")))?;
                        index.insert(name, tensor);
                    }
                }
                Ok(Header(index))
            }
        }
        d.deserialize_map(Visitor)
    }
}

pub(crate) fn parse(data: &[u8]) -> Result<(usize, Index)> {
    let len = usize::try_from(u64::from_le_bytes(
        data.get(..8).context("truncated header size")?.try_into()?,
    ))?;
    ensure!(len <= 1 << 20, "header too large");
    let start = 8 + len;
    let Header(index) = serde_json::from_slice(data.get(8..start).context("truncated header")?)?;
    let mut ranges = Vec::new();
    for (name, t) in &index {
        let bytes = if t.dtype == Dtype::F32 { 4 } else { 2 };
        let size = t
            .shape
            .iter()
            .try_fold(bytes, |n: usize, d| n.checked_mul(*d))
            .with_context(|| format!("{name} shape overflow"))?;
        let [lo, hi] = t.data_offsets;
        ensure!(
            size > 0
                && lo.checked_add(size) == Some(hi)
                && hi <= data.len() - start
                && (start + lo) % bytes == 0,
            "{name} invalid data_offsets or alignment"
        );
        ranges.push((lo, hi, name));
    }
    ranges.sort_unstable();
    let mut end = 0;
    for (lo, hi, name) in ranges {
        ensure!(lo == end, "{name} overlap or gap at offset {lo}");
        end = hi;
    }
    ensure!(end == data.len() - start, "unreferenced tensor bytes");
    Ok((start, index))
}

fn validate_index(index: &Index) -> Result<()> {
    validate_layout(index, false)
}

fn validate_layout(index: &Index, full_fp32: bool) -> Result<()> {
    let mut layout = expected();
    if full_fp32 {
        for (dtype, _) in layout.values_mut() {
            *dtype = Dtype::F32;
        }
    }
    for (name, (dtype, shape)) in &layout {
        let t = index.get(name).with_context(|| format!("missing {name}"))?;
        ensure!(
            t.dtype == *dtype && t.shape == *shape,
            "{name} expected {dtype:?} {shape:?}, got {:?} {:?}",
            t.dtype,
            t.shape
        );
    }
    if let Some(name) = index.keys().find(|k| !layout.contains_key(*k)) {
        bail!("unexpected {name}");
    }
    Ok(())
}

fn verify(bytes: &[u8], pin: &FilePin) -> Result<()> {
    ensure!(
        sha256(bytes) == pin.sha256,
        "SHA-256 mismatch, restore pinned file"
    );
    Ok(())
}

pub fn sha256(bytes: &[u8]) -> String {
    hex_digest(&Sha256::digest(bytes))
}

pub(crate) fn hex_digest(bytes: &[u8]) -> String {
    use std::fmt::Write;
    let mut out = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        write!(&mut out, "{byte:02x}").unwrap();
    }
    out
}

impl Artifact {
    /// The mapped model file must remain immutable for the lifetime of the artifact.
    pub fn open(dir: &Path) -> Result<Self> {
        Self::open_pinned(dir, serde_json::from_str(MANIFEST)?, false)
    }

    pub(crate) fn v2_encoder(dir: &Path) -> Result<Self> {
        let pin: Value =
            serde_json::from_str(include_str!("../../../references/bluemagpie-v2.json"))?;
        let mut m: Manifest = serde_json::from_str(MANIFEST)?;
        m.repo = pin["encoder"].as_str().context("encoder repo")?.into();
        m.revision = pin["encoder_revision"]
            .as_str()
            .context("encoder revision")?
            .into();
        let marker = fs::read_to_string(dir.join("resolved_commit.txt"))
            .context("run bluemagpie_v2.py --prepare")?;
        ensure!(marker.trim() == m.revision, "wrong V2 encoder revision");
        // Reuse the SFT topology only. Bind each runtime file, including the
        // V2 release manifest, to the revision requested by the renderer.
        for (name, entry) in &mut m.files {
            *entry = serde_json::from_value(pin["encoder_files"][name].clone())?;
        }
        let release = "release_manifest.json";
        m.files.insert(
            release.into(),
            serde_json::from_value(pin["encoder_files"][release].clone())?,
        );
        Self::open_pinned(dir, m, false)
    }

    // The task decoder shares the validated topology, never the SFT weight pin.
    pub(crate) fn task_decoder(dir: &Path, pin: &Value, checksum: &str) -> Result<Self> {
        let mut manifest: Manifest = serde_json::from_str(MANIFEST)?;
        manifest.repo = pin["repo"].as_str().context("task repo")?.into();
        manifest.revision = pin["revision"].as_str().context("task revision")?.into();
        manifest.files.clear();
        for name in ["config.json", "tokenizer.json", "model.safetensors"] {
            let meta = &pin["files"][format!("barbet/{name}")];
            let digest = if name == "model.safetensors" {
                checksum
            } else {
                meta["sha256"].as_str().context("task SHA-256")?
            };
            manifest.files.insert(
                name.into(),
                FilePin {
                    bytes: meta["bytes"].as_u64().context("task length")?,
                    sha256: digest.into(),
                },
            );
        }
        Self::open_pinned(dir, manifest, true)
    }

    fn open_pinned(dir: &Path, manifest: Manifest, full_fp32: bool) -> Result<Self> {
        let weights = "model.safetensors";
        for file in fs::read_dir(dir).context("cannot open model directory")? {
            let file = file?;
            if file.path().extension().is_some_and(|s| s == "safetensors")
                && file.file_name() != weights
            {
                bail!("unexpected weight file {:?}", file.file_name());
            }
        }
        let mut tokenizer = None;
        for (name, pin) in &manifest.files {
            let path = dir.join(name);
            let meta = fs::metadata(&path).with_context(|| format!("missing {name}"))?;
            ensure!(
                meta.is_file() && meta.len() == pin.bytes,
                "{name} expected {} bytes, got {}",
                pin.bytes,
                meta.len()
            );
            if name == weights {
                continue;
            }
            let data = fs::read(&path).with_context(|| name.clone())?;
            if name == "config.json" {
                validate_config(
                    &serde_json::from_slice(&data).context("config.json")?,
                    &manifest.profile,
                )
                .context("config.json")?;
            }
            verify(&data, pin).with_context(|| name.clone())?;
            if name == "tokenizer.json" {
                let tok = Tokenizer::from_bytes(&data)
                    .map_err(|e| anyhow::anyhow!("tokenizer.json: {e}"))?;
                ensure!(
                    tok.get_vocab_size(true) == TOKENS,
                    "tokenizer.json: wrong vocabulary size"
                );
                for (token, id) in [
                    ("<unk>", 114688),
                    ("<s>", 114689),
                    ("</s>", EOS),
                    ("<pad>", 114691),
                ] {
                    ensure!(
                        tok.token_to_id(token) == Some(id),
                        "tokenizer.json expected {token} at {id}"
                    );
                }
                tokenizer = Some(tok);
            }
        }
        let file = File::open(dir.join(weights))?;
        // SAFETY: read-only mapping of a local, immutable snapshot. No writer in this runtime.
        let mmap = unsafe { MmapOptions::new().map(&file) }?;
        let parse_start = Instant::now();
        let (start, index) = parse(&mmap).context(weights)?;
        if full_fp32 {
            validate_layout(&index, true)
        } else {
            validate_index(&index)
        }
        .context(weights)?;
        let index_ns = parse_start.elapsed().as_nanos();
        let hash_start = Instant::now();
        verify(&mmap, &manifest.files[weights]).context(weights)?;
        let weight_hash_ns = hash_start.elapsed().as_nanos();
        let mut artifact = Self::from_index(
            manifest,
            tokenizer.context("missing tokenizer.json")?,
            mmap,
            start,
            index,
        )?;
        artifact.index_ns = index_ns;
        artifact.weight_hash_ns = weight_hash_ns;
        Ok(artifact)
    }

    // SikaDeer stores just one copy of tied weights. Its entire decoder,
    // including A_log and D, was exported as BF16, unlike the SFT and ASR.
    #[cfg(feature = "ocr")]
    pub(crate) fn ocr_decoder(
        pin: &Value,
        tokenizer_bytes: &[u8],
        config: &Value,
        mmap: Mmap,
        start: usize,
        index: Index,
    ) -> Result<Self> {
        let mut manifest: Manifest = serde_json::from_str(MANIFEST)?;
        validate_config(config, &manifest.profile)?;
        let expected = expected();
        ensure!(
            index.len() == expected.len(),
            "unexpected SikaDeer decoder tensor count"
        );
        for (name, (_, shape)) in expected {
            let t = index
                .get(&name)
                .with_context(|| format!("missing decoder tensor {name}"))?;
            ensure!(
                t.dtype == Dtype::BF16 && t.shape == shape,
                "unexpected decoder tensor {name}"
            );
        }
        manifest.repo = pin["repo"].as_str().context("OCR repo")?.into();
        manifest.revision = pin["revision"].as_str().context("OCR revision")?.into();
        let tokenizer = Tokenizer::from_bytes(tokenizer_bytes)
            .map_err(|e| anyhow::anyhow!("OCR tokenizer: {e}"))?;
        ensure!(
            tokenizer.get_vocab_size(true) == TOKENS,
            "unexpected OCR vocabulary"
        );
        for (marker, id) in [
            ("<s>", 114689),
            ("</s>", EOS),
            ("<|image_start|>", 114684),
            ("<|image_end|>", 114685),
            ("<|user_channel|>", 114658),
            ("<|assistant_channel|>", 114659),
            ("<|ocr|>", 114810),
            ("<|bbox|>", 114811),
        ] {
            ensure!(
                tokenizer.token_to_id(marker) == Some(id),
                "unexpected id for {marker}"
            );
        }
        Self::from_index(manifest, tokenizer, mmap, start, index)
    }

    fn from_index(
        manifest: Manifest,
        tokenizer: Tokenizer,
        mmap: Mmap,
        start: usize,
        index: Index,
    ) -> Result<Self> {
        let fp32_names = index
            .iter()
            .filter(|(_, t)| t.dtype == Dtype::F32)
            .map(|(n, _)| n.clone())
            .collect();
        let parameters = index
            .values()
            .map(|t| t.shape.iter().product::<usize>())
            .sum();
        let inventory = Inventory {
            repo: manifest.repo,
            revision: manifest.revision,
            tensor_count: index.len(),
            parameters,
            fp32_names,
            tokenizer_size: TOKENS,
            padded_vocab: VOCAB,
            mapped_bytes: mmap.len(),
            fp32_weight_bytes: parameters * 4,
            kv_fp32_bytes_per_token: KV_BYTES,
            recurrent_fp32_bytes: STATE_BYTES,
            profile: manifest.profile,
        };
        Ok(Self {
            inventory,
            tokenizer,
            mmap,
            start,
            index,
            index_ns: 0,
            weight_hash_ns: 0,
        })
    }
    /// Single-user turn from the pinned chat_template.jinja, without evaluating templates.
    pub fn prompt(&self, text: &str, chat: bool) -> Result<Vec<u32>> {
        ensure!(!text.is_empty(), "empty prompt");
        if chat {
            self.encode(&format!("<s><|user_channel|>{text}\n<|assistant_channel|>"))
        } else {
            self.encode(text)
        }
    }

    pub fn encode(&self, text: &str) -> Result<Vec<u32>> {
        Ok(self
            .tokenizer
            .encode(text, false)
            .map_err(|e| anyhow::anyhow!("tokenize: {e}"))?
            .get_ids()
            .to_vec())
    }

    pub(crate) fn char_encoding(&self, text: &str) -> Result<tokenizers::Encoding> {
        self.tokenizer
            .encode_char_offsets(text, false)
            .map_err(|e| anyhow::anyhow!("tokenize with offsets: {e}"))
    }
    pub fn decode(&self, ids: &[u32], skip_special: bool) -> Result<String> {
        ensure!(
            ids.iter().all(|id| (*id as usize) < TOKENS),
            "cannot decode padded vocabulary ID"
        );
        self.tokenizer
            .decode(ids, skip_special)
            .map_err(|e| anyhow::anyhow!("decode: {e}"))
    }
    /// Gather only the embedding rows in a multimodal prompt.
    pub(crate) fn embeddings(&self, ids: &[u32]) -> Result<Vec<f32>> {
        let t = &self.index["model.embed_tokens.weight"];
        let stride = if t.dtype == Dtype::BF16 { 2 } else { 4 };
        let mut output = Vec::with_capacity(ids.len() * HIDDEN);
        for &id in ids {
            ensure!((id as usize) < TOKENS, "invalid embedding ID");
            let begin = self.start + t.data_offsets[0] + id as usize * HIDDEN * stride;
            for b in self.mmap[begin..begin + HIDDEN * stride].chunks_exact(stride) {
                output.push(if stride == 2 {
                    f32::from_le_bytes([0, 0, b[0], b[1]])
                } else {
                    f32::from_le_bytes(b.try_into()?)
                });
            }
        }
        Ok(output)
    }

    pub(crate) fn tensor_views(&self) -> impl Iterator<Item = (&str, TensorView<'_>)> {
        self.index.iter().map(|(name, t)| {
            let [lo, hi] = t.data_offsets;
            let bytes = &self.mmap[self.start + lo..self.start + hi];
            (
                name.as_str(),
                TensorView {
                    dtype: t.dtype,
                    bytes,
                },
            )
        })
    }

    pub fn tensors(&self) -> impl Iterator<Item = (&str, Vec<f32>)> {
        self.tensor_views()
            .map(|(name, tensor)| (name, tensor.expand()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn bf16_view_preserves_little_endian_bits() -> Result<()> {
        // The input does not have to be aligned as a u16 slice.
        let raw = [0xff, 0x00, 0x80, 0x80, 0x3f, 0x01, 0x00, 0xc1, 0x7f];
        let view = TensorView {
            dtype: Dtype::BF16,
            bytes: &raw[1..],
        };
        assert_eq!(view.bf16_matrix()?.as_ptr(), raw[1..].as_ptr());
        assert_eq!(
            view.expand()
                .iter()
                .map(|x| x.to_bits())
                .collect::<Vec<_>>(),
            [0x80000000, 0x3f800000, 0x00010000, 0x7fc10000]
        );
        Ok(())
    }

    #[test]
    fn raw_matrix_rejects_wrong_dtype_or_partial_pairs() {
        let fp32 = TensorView {
            dtype: Dtype::F32,
            bytes: &[0, 0, 128, 63],
        };
        assert_eq!(fp32.expand(), [1.0]);
        assert!(fp32.bf16_matrix().is_err());
        for n in [0, 1, 2, 3, 6] {
            let view = TensorView {
                dtype: Dtype::BF16,
                bytes: &[0; 8][..n],
            };
            assert!(view.bf16_matrix().is_err());
        }
    }

    fn sample(entries: &str) -> Vec<u8> {
        let mut header = format!("{{{entries}}}");
        while !header.len().is_multiple_of(8) {
            header.push(' ');
        }
        let mut data = header.len().to_le_bytes().to_vec();
        data.extend(header.as_bytes());
        data.extend([0; 8]);
        data
    }
    #[test]
    fn header_faults() {
        let header = r#""x":{"dtype":"F32","shape":[1],"data_offsets":[0,4]},"y":{"dtype":"BF16","shape":[2],"data_offsets":[4,8]}"#;
        let mut file = sample(header);
        assert_eq!(parse(&file).unwrap().1.len(), 2);
        file.pop();
        assert!(parse(&file).is_err());
        for changed in [
            header.replace("[4,8]", "[2,6]"),
            header.replace("[4,8]", "[5,9]"),
            header.replace("[2]", "[18446744073709551615,2]"),
            header.replace("BF16", "I4"),
            header.replace("\"y\"", "\"x\""),
            header.replace("[4,8]", "[18446744073709551614,2]"),
        ] {
            assert!(parse(&sample(&changed)).is_err(), "{changed}");
        }
        assert!(parse(&[255; 8]).is_err());
        assert!(parse(&[0; 5]).is_err());
    }
    #[test]
    fn topology_and_hash_faults() {
        let mut index: Index = expected()
            .into_iter()
            .map(|(n, (dtype, shape))| {
                (
                    n,
                    Tensor {
                        dtype,
                        shape,
                        data_offsets: [0, 0],
                    },
                )
            })
            .collect();
        validate_index(&index).unwrap();
        assert!(validate_layout(&index, true).is_err());
        let mut fp32 = expected()
            .into_iter()
            .map(|(name, (_, shape))| {
                (
                    name,
                    Tensor {
                        dtype: Dtype::F32,
                        shape,
                        data_offsets: [0, 0],
                    },
                )
            })
            .collect::<Index>();
        validate_layout(&fp32, true).unwrap();
        assert!(validate_index(&fp32).is_err());
        fp32.get_mut("model.embed_tokens.weight").unwrap().dtype = Dtype::BF16;
        assert!(validate_layout(&fp32, true).is_err());
        let name = "model.layers.3.mixer.D";
        index.get_mut(name).unwrap().dtype = Dtype::BF16;
        assert!(validate_index(&index).is_err());
        index.remove(name);
        assert!(validate_index(&index).is_err());
        let m: Manifest = serde_json::from_str(MANIFEST).unwrap();
        for (key, value) in [
            ("mamba_layers", json!([3, 3])),
            ("num_hidden_layers", json!(28)),
            ("quantization_config", json!({})),
            ("hidden_size", json!(-1)),
        ] {
            let mut c = m.profile.clone();
            c[key] = value;
            assert!(validate_config(&c, &m.profile).is_err());
        }
        assert!(verify(b"wrong", &m.files["tokenizer.json"]).is_err());
    }

    #[test]
    #[ignore = "requires the pinned 2.24 GB snapshot"]
    fn pinned_snapshot() -> Result<()> {
        let a = Artifact::open(&crate::tests::snapshot())?;
        let fixture: Value =
            serde_json::from_str(include_str!("../../../tests/fixtures/barbet-1024-128.json"))?;
        let inv = &fixture["inventory"];
        assert_eq!(a.inventory.tensor_count, inv["tensor_count"]);
        assert_eq!(a.inventory.parameters, inv["parameters"]);
        assert_eq!(json!(a.inventory.fp32_names), inv["fp32_names"]);
        for case in fixture["tokenizer_cases"].as_array().unwrap() {
            let text = case["text"].as_str().unwrap();
            let ids = a.encode(text)?;
            assert_eq!(json!(ids), case["ids"]);
            assert_eq!(a.decode(&ids, false)?, text);
        }
        let ids: Vec<u32> = serde_json::from_value(fixture["input_ids"].clone())?;
        let sentence = a.decode(&ids[..69], false)?;
        let mut repeated = a.encode(&sentence)?.repeat(15);
        repeated.truncate(1024);
        assert_eq!(ids, repeated);
        assert!(a.decode(&[TOKENS as u32], false).is_err());
        Ok(())
    }
}
