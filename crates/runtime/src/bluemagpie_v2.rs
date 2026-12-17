//! V2 frozen Barbet, acoustic building blocks and marked offline assembly.
//! The opt-in mixed encoder rounds activations to BF16. The original path uses FP32.

pub use crate::graph::TextUpload;
pub mod acoustic;
pub mod assembly;
pub mod binding;
mod istft;
pub mod layout;
pub mod markup;
pub(crate) mod ops;
pub mod plain;
pub mod plan;
pub mod rules;
mod scratch;
pub mod split;
pub mod synthesis;
pub use openformosa_pku as viterbi;
pub use scratch::WorkspaceSample;
pub(crate) mod voice_ops;
use crate::{
    Artifact, HIDDEN, TOKENS, Timing,
    graph::{Checkpoint, Graph, Input, Network},
    ops::cpu::{Cpu, MixedCpu},
};
use anyhow::{Result, ensure};
use std::{
    path::Path,
    rc::Rc,
    time::{Duration, Instant},
};

/// Host time spent setting up the backend and verifying/opening the artifact.
/// Packing and uploading weights happen after these stages.
#[derive(Default)]
pub struct EncoderLoad {
    pub metal: Duration,
    pub artifact: Duration,
    pub upload: TextUpload,
}

/// Verified Barbet snapshot. No graph, device or Metal buffers are created
/// until the caller consumes it on the inference thread.
pub struct EncoderWeights {
    artifact: Artifact,
    elapsed: Duration,
}

impl EncoderWeights {
    pub fn open(dir: &Path) -> Result<Self> {
        let start = Instant::now();
        let artifact = Artifact::v2_encoder(dir)?;
        Ok(Self {
            artifact,
            elapsed: start.elapsed(),
        })
    }

    pub fn cpu_mixed(self) -> Result<Encoder> {
        self.build(MixedCpu, "cpu".into(), Duration::ZERO, false)
    }

    #[cfg(target_os = "macos")]
    pub fn metal_mixed(self, tensor_ops: bool) -> Result<Encoder> {
        Encoder::mixed_metal_with(tensor_ops, false, || Ok(self))
    }

    /// Copy validated BF16 matrices directly to shared Metal buffers.
    #[cfg(target_os = "macos")]
    pub fn metal_mixed_direct(self, tensor_ops: bool) -> Result<Encoder> {
        Encoder::mixed_metal_with(tensor_ops, true, || Ok(self))
    }

    fn build<E: crate::ops::Engine + 'static>(
        self,
        engine: E,
        backend: String,
        metal: Duration,
        direct: bool,
    ) -> Result<Encoder> {
        let (graph, upload) = Graph::frozen_text(engine, &self.artifact, direct)?;
        let network = Rc::new(graph);
        Ok(Encoder {
            backend,
            load: EncoderLoad {
                metal,
                artifact: self.elapsed,
                upload,
            },
            artifact: self.artifact,
            scratch: Default::default(),
            network,
        })
    }
}

pub struct Encoder {
    pub backend: String,
    pub load: EncoderLoad,
    artifact: Artifact,
    network: Rc<dyn Network>,
    scratch: scratch::Slot,
}

impl Encoder {
    /// Experimental V2 BF16 execution with expanded weights and CPU reductions.
    pub fn cpu_mixed(dir: &Path) -> Result<Self> {
        EncoderWeights::open(dir)?.cpu_mixed()
    }
    pub fn cpu(dir: &Path) -> Result<Self> {
        EncoderWeights::open(dir)?.build(Cpu, "cpu".into(), Duration::ZERO, false)
    }
    #[cfg(target_os = "macos")]
    pub fn metal(dir: &Path, tensor_ops: bool) -> Result<Self> {
        let start = Instant::now();
        let engine = crate::ops::metal::Metal::new(tensor_ops)?;
        let metal = start.elapsed();
        let backend = format!("metal:{}", engine.name());
        EncoderWeights::open(dir)?.build(engine, backend, metal, false)
    }
    #[cfg(target_os = "macos")]
    /// Experimental V2 BF16 execution with packed embedding and projection matrices.
    pub fn metal_mixed(dir: &Path, tensor_ops: bool) -> Result<Self> {
        Self::mixed_metal_with(tensor_ops, false, || EncoderWeights::open(dir))
    }
    #[cfg(target_os = "macos")]
    fn mixed_metal_with(
        tensor_ops: bool,
        direct: bool,
        weights: impl FnOnce() -> Result<EncoderWeights>,
    ) -> Result<Self> {
        let start = Instant::now();
        let engine = crate::ops::metal::Metal::mixed_text(tensor_ops)?;
        let metal = start.elapsed();
        let backend = format!("metal:{}", engine.name());
        weights()?.build(engine, backend, metal, direct)
    }
    /// Render the V2 single-user message including its assistant prefix.
    pub fn user_ids(&self, text: &str) -> Result<Vec<u32>> {
        self.artifact.prompt(text, true)
    }
    /// Row-major last_hidden_state. No tied vocabulary projection.
    pub fn states(&self, ids: &[u32]) -> Result<(Vec<f32>, Timing)> {
        self.states_with_window(ids, None)
    }
    fn states_with_window(
        &self,
        ids: &[u32],
        window: crate::ops::WindowSink<'_>,
    ) -> Result<(Vec<f32>, Timing)> {
        validate(ids)?;
        #[cfg(target_os = "macos")]
        return objc2::rc::autoreleasepool(|_| self.encode(ids, window));
        #[cfg(not(target_os = "macos"))]
        self.encode(ids, window)
    }
    /// Bounded, opt-in layer snapshots for numerical comparisons on short prompts.
    pub fn trace(&self, ids: &[u32]) -> Result<(Checkpoint, Timing)> {
        validate(ids)?;
        ensure!(ids.len() <= 64, "text trace limited to 64 tokens");
        let run = || {
            let mut session = self.network.allocate(64, 64)?;
            let (x, t) = session.step(Input::Ids(ids), 0, true)?;
            let mut layers = session.checkpoint(ids.len());
            layers.insert("output".into(), x);
            ensure!(
                layers.values().flatten().all(|v| v.is_finite()),
                "nonfinite V2 trace"
            );
            Ok((layers, t))
        };
        #[cfg(target_os = "macos")]
        return objc2::rc::autoreleasepool(|_| run());
        #[cfg(not(target_os = "macos"))]
        run()
    }
    fn encode(
        &self,
        ids: &[u32],
        window: crate::ops::WindowSink<'_>,
    ) -> Result<(Vec<f32>, Timing)> {
        self.scratch.with(&self.network, ids.len(), |session| {
            let (x, t) = session.step_with_window(Input::Ids(ids), 0, false, window)?;
            ensure!(
                x.len() == ids.len() * HIDDEN && x.iter().all(|v| v.is_finite()),
                "invalid V2 hidden states"
            );
            Ok((x, t))
        })
    }
}
fn validate(ids: &[u32]) -> Result<()> {
    ensure!(
        (1..=1024).contains(&ids.len()) && ids.iter().all(|i| (*i as usize) < TOKENS),
        "V2 encoder requires 1..1024 valid token IDs"
    );
    Ok(())
}

#[test]
fn reject_outside_vocabulary_and_capacity() {
    for bad in [&[][..], &[TOKENS as u32], &[0; 1025]] {
        assert!(validate(bad).is_err());
    }
    assert!(validate(&[114689, 114658, 10, 114659]).is_ok());
}

#[cfg(all(test, target_os = "macos"))]
mod tests {
    use super::*;
    use serde_json::{Value, json};
    use std::{fs, io::Write};

    fn activated_digest(values: &[f32]) -> String {
        crate::sha256(
            &values
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<_>>(),
        )
    }

    #[test]
    #[ignore = "requires pinned V2 SFT and Metal 4"]
    fn mixed_layers() -> Result<()> {
        compare_layers(false, false)
    }

    #[test]
    #[ignore = "requires pinned V2 SFT and Metal 4"]
    fn direct_layers() -> Result<()> {
        compare_layers(true, false)
    }

    #[test]
    #[ignore = "requires pinned V2 SFT and Metal 4"]
    fn reused_layers() -> Result<()> {
        compare_layers(true, true)
    }

    fn compare_layers(direct: bool, reuse: bool) -> Result<()> {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let input = std::env::var_os("MAGPIE_PARITY_DIR").map_or_else(
            || root.join("tests/fixtures/bluemagpie/parity"),
            std::path::PathBuf::from,
        );
        let mut report = std::env::var_os("MAGPIE_PARITY_REPORT")
            .map(fs::File::create_new)
            .transpose()?;
        let folder = root.join(".local/barbet-sft-25f6d3f");
        let doc: Value = serde_json::from_slice(&fs::read(
            root.join("tests/fixtures/bluemagpie/mixed/reference.json"),
        )?)?;
        let records = |file| -> Result<Vec<Value>> {
            Ok(fs::read_to_string(input.join(file))?
                .lines()
                .map(serde_json::from_str)
                .collect::<serde_json::Result<_>>()?)
        };
        let official = records("official.jsonl")?;
        let lengths = records("lengths.jsonl")?;
        assert_eq!(official.len(), 8);
        assert_eq!(lengths.len(), 18);
        for d in ["tensor", "metal", "cpu"] {
            let mut model = if d == "cpu" {
                if direct {
                    continue;
                }
                Encoder::cpu_mixed(&folder)?
            } else if direct {
                let encoder = EncoderWeights::open(&folder)?.metal_mixed_direct(d == "tensor")?;
                assert_eq!(encoder.load.upload.direct_matrices, 218);
                assert_eq!(encoder.load.upload.matrix_bytes, 2_237_128_704);
                assert_eq!(encoder.load.upload.matrix_fp32_bytes, 0);
                assert_eq!(encoder.load.upload.other_tensors, 173);
                encoder
            } else {
                Encoder::metal_mixed(&folder, d == "tensor")?
            };
            if reuse {
                model.scratch.start(true, true);
            }
            let prompt = model.user_ids("今天的 meeting 改到下午三點。")?;
            let ids: Vec<_> = prompt.iter().copied().cycle().take(68).collect();
            let extra = json!({"name":"long","ids": &ids[..64]});
            let cases = doc["cases"].as_array().unwrap().iter().chain([&extra]);
            for (c, gold) in cases.zip(&official) {
                let name = c["name"].as_str().unwrap();
                assert_eq!(name, gold["name"]);
                let ids: Vec<u32> = serde_json::from_value(c["ids"].clone())?;
                validate(&ids)?;
                ensure!(ids.len() <= 64);
                let (x, t, mut layers) =
                    model.scratch.with(&model.network, ids.len(), |session| {
                        if reuse {
                            session.assert_clean();
                        }
                        session.inspect_blocks();
                        let (x, t) = session.step(Input::Ids(&ids), 0, true)?;
                        Ok((x, t, session.checkpoint(ids.len())))
                    })?;
                layers.insert("output".into(), x);
                assert_eq!(t.tensor_dispatches, if d == "tensor" { 210 } else { 0 });
                assert_eq!(layers.len(), 430);
                let mut digests = std::collections::BTreeMap::new();
                for (key, data) in layers {
                    let hash = activated_digest(&data);
                    assert_eq!(hash, gold["layers"][&key], "{d} {name} {key}");
                    digests.insert(key, hash);
                }
                if let Some(file) = &mut report {
                    writeln!(
                        file,
                        "{}",
                        json!({"name":name,"device":d,"timing":t,
                        "count":digests.len(),"sha256":crate::sha256(&serde_json::to_vec(&digests)?)})
                    )?;
                }
            }
            for row in &lengths {
                let n = row["tokens"].as_u64().unwrap() as usize;
                ensure!((1..=ids.len()).contains(&n));
                let (x, t) = model.states(&ids[..n])?;
                let mut changed = ids[..n].to_vec();
                changed[n - 1] = 1;
                let (y, _) = model.states(&changed)?;
                let split = (n - 1) * HIDDEN;
                assert!(
                    x[..split] == y[..split],
                    "future input changed {d} prefix at {n}"
                );
                assert_ne!(x[split..], y[split..]);
                assert_eq!(activated_digest(&x), row["sha256"], "{d} at {n}");
                assert_eq!(activated_digest(&y), row["changed"], "{d} changed at {n}");
                assert_eq!(activated_digest(&x[..split]), row["prefix"]);
                if let Some(file) = &mut report {
                    writeln!(
                        file,
                        "{}",
                        json!({"device":d,"tokens":n,"timing":t,
                        "sha256":activated_digest(&x),"changed":activated_digest(&y),"prefix":activated_digest(&x[..split])})
                    )?;
                }
            }
            if reuse {
                let rows = model.scratch.finish(true);
                assert_eq!(rows.len(), 44);
                eprintln!(
                    "{d}: 8 x 430 layer hashes, 18 changed endings and prefixes, {} steps",
                    rows.len()
                );
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires pinned V2 SFT, BF16 reference capture and Metal 4"]
    fn mixed_encoder() -> Result<()> {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../.local");
        let folder = root.join("barbet-sft-25f6d3f");
        let run = std::env::var_os("MAGPIE_MIXED_DIR")
            .map_or_else(|| root.join("magpie-mixed"), std::path::PathBuf::from);
        let doc: Value = serde_json::from_slice(&fs::read(run.join("reference.json"))?)?;
        let dump = std::env::var_os("MAGPIE_MIXED_DUMP").map(std::path::PathBuf::from);
        if let Some(p) = &dump {
            fs::create_dir(p)?;
        }
        for tensor in [false, true] {
            let model = Encoder::metal_mixed(&folder, tensor)?;
            assert_eq!(doc["cases"].as_array().unwrap().len(), 7);
            for c in doc["cases"].as_array().unwrap() {
                let name = c["name"].as_str().unwrap();
                let ids: Vec<u32> = serde_json::from_value(c["ids"].clone())?;
                let (values, t) = model.states(&ids)?;
                let (layers, _) = model.trace(&ids)?;
                assert_eq!(layers.len(), 48);
                assert_eq!(values, layers["output"]);
                assert!(t.gpu_ms > 0.);
                assert_eq!(t.tensor_dispatches, if tensor { 210 } else { 0 });
                assert!(values.iter().all(|v| v.to_bits() & 0xffff == 0));
                if let Some(dir) = &dump {
                    let d = if tensor { "tensor" } else { "metal" };
                    for key in layers.keys() {
                        let mut out = fs::File::create_new(dir.join(format!("{d}-{name}.{key}")))?;
                        for v in &layers[key] {
                            out.write_all(&v.to_le_bytes())?;
                        }
                    }
                }
                for (key, src) in c["layers"].as_object().unwrap() {
                    let raw = fs::read(run.join(name).join(key))?;
                    assert_eq!(crate::sha256(&raw), src["sha256"]);
                    assert_eq!(
                        activated_digest(&layers[key]),
                        src["sha256"],
                        "{name} {key}"
                    );
                }
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires pinned V2 SFT and Metal 4"]
    fn mixed_prefixes() -> Result<()> {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../.local/barbet-sft-25f6d3f");
        for tensor in [false, true] {
            let model = Encoder::metal_mixed(&dir, tensor)?;
            let prompt = model.user_ids("今天的 meeting 改到下午三點。")?;
            let ids: Vec<_> = prompt.iter().copied().cycle().take(1024).collect();
            let (full, _) = model.states(&ids)?;
            for len in [1, 15, 16, 17, 63, 64, 65] {
                let (prefix, t) = model.states(&ids[..len])?;
                assert_eq!(t.tensor_dispatches, if tensor { 210 } else { 0 });
                // An incomplete four-key vector is reduced as a scalar tail in
                // the released CPU implementation. Only full groups have the
                // same tree after extension. Check every row at fixed shape.
                let aligned = len / 4 * 4 * HIDDEN;
                assert!(
                    prefix[..aligned] == full[..aligned],
                    "aligned prefix drift at {len}"
                );
                let mut altered = ids[..len].to_vec();
                altered[len - 1] = 1;
                let (next, _) = model.states(&altered)?;
                let before = (len - 1) * HIDDEN;
                assert!(
                    prefix[..before] == next[..before],
                    "noncausal prefix at {len}"
                );
            }
            assert!(model.trace(&ids[..65]).is_err());
            assert!(model.states(&[TOKENS as u32]).is_err());
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires the pinned V2 text encoder, both CPU references and Metal 4"]
    fn parity() -> Result<()> {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../.local");
        let folder = root.join("barbet-sft-25f6d3f");
        let run = std::env::var_os("MAGPIE_V2_RUN_DIR")
            .map_or_else(|| root.join("magpie-v2-run"), Into::into);
        let reference: Value =
            serde_json::from_str(include_str!("../../../tests/fixtures/bluemagpie/v2/encoder.json"))?;
        let mut file = fs::File::create(run.join("native.jsonl"))?;
        for device in ["cpu", "metal", "tensor"] {
            let model = if device == "cpu" {
                Encoder::cpu(&folder)?
            } else {
                Encoder::metal(&folder, device == "tensor")?
            };
            assert_eq!(reference["revision"], model.artifact.inventory.revision);
            for c in reference["cases"].as_array().unwrap() {
                let name = c["name"].as_str().unwrap();
                let ids = model.user_ids(c["text"].as_str().unwrap())?;
                assert_eq!(json!(ids), c["ids"]);
                let (x, t) = model.states(&ids)?;
                assert_eq!(t.tensor_dispatches > 0, device == "tensor");
                assert_eq!(t.gpu_ms > 0., device != "cpu");
                let mut diff = json!({});
                for precision in ["mixed", "fp32"] {
                    let bytes = fs::read(run.join(format!("{name}.{precision}")))?;
                    assert_eq!(crate::sha256(&bytes), c[precision]);
                    assert_eq!(bytes.len(), 4 * x.len());
                    let (mut e, mut d, mut peak) = (0., 0., 0f64);
                    for (&actual, chunk) in x.iter().zip(bytes.as_chunks::<4>().0) {
                        let y = f64::from(f32::from_le_bytes(*chunk));
                        let delta = f64::from(actual) - y;
                        e += delta * delta;
                        d += y * y;
                        peak = peak.max(delta.abs());
                    }
                    let l2 = (e / d).sqrt();
                    eprintln!("{device} {name} {precision}: max={peak:.2e}, rel={l2:.2e}");
                    assert!(l2.is_finite() && (precision != "fp32" || l2 < 1e-4));
                    diff[precision] =
                        json!({"max_abs":peak,"relative_l2":l2,"rmse":(e/x.len() as f64).sqrt()});
                }
                let sha = crate::sha256(
                    &x.iter()
                        .copied()
                        .flat_map(f32::to_le_bytes)
                        .collect::<Vec<_>>(),
                );
                writeln!(
                    file,
                    "{}",
                    json!({"device":device,"backend":model.backend,"name":name,"ids":ids,
                    "count":x.len(),"sha256":sha,"timing":t,"difference":diff})
                )?;
            }
        }
        Ok(())
    }
}
