//! One description-free speaker and one recording condition per V2 utterance.
use super::{Request, TAG};
use crate::TtsRng;
use crate::bluemagpie_v2::{
    acoustic::{VOICE_SIZE, VoiceOutput, VoicePrior},
    assembly::digest,
};
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use std::{
    fs,
    path::Path,
    thread::{Scope, ScopedJoinHandle},
};

// model_v6.REC_COLS in release order. A present zero and a missing value
// have the same value but different validity flags.
const COLUMNS: [&str; 17] = [
    "utmos", "sig", "bak", "ovrl", "floor", "b4_8", "b6_8", "f0_med", "f0_sd", "f0_final",
    "f0_slope", "peak_sd", "e_sd", "hnr", "bgm", "happy", "angry",
];
const SPEAKER: usize = 192;
type Recording = [f32; COLUMNS.len() * 2];

fn recording(preset: &Value) -> Result<Recording> {
    let values = preset.as_object().context("invalid V2 recording preset")?;
    let mut out = [0.; COLUMNS.len() * 2];
    for (name, value) in values {
        let i = COLUMNS
            .iter()
            .position(|&c| c == name)
            .context("unknown V2 recording column")?;
        out[i] = value.as_f64().context("invalid V2 recording value")? as f32;
        ensure!(out[i].is_finite(), "nonfinite V2 recording value");
        out[COLUMNS.len() + i] = 1.;
    }
    Ok(out)
}

fn load_recording(bundle: &Path) -> Result<Recording> {
    let pin: Value =
        serde_json::from_str(include_str!("../../../../../references/bluemagpie-v2.json"))?;
    let file = "tables/rec_presets.json";
    let expected = &pin["files"][file];
    let path = bundle.join(file);
    ensure!(
        fs::metadata(&path)?.len() == expected["bytes"],
        "wrong V2 recording table size"
    );
    let bytes = fs::read(path)?;
    ensure!(
        crate::sha256(&bytes) == expected["sha256"],
        "wrong V2 recording table digest"
    );
    let table: Value = serde_json::from_slice(&bytes)?;
    recording(&table["pristine"])
}

struct Active {
    seed: u32,
    taiwanese: bool,
    values: Vec<f32>,
}

/// Retain the low 32 bits for the CPU schedule and the speaker check.
/// The MPS Flow schedule takes the full seed directly from the request.
pub struct ResidentVoice {
    pristine: Recording,
    active: Option<Active>,
}

type Task<'s> = ScopedJoinHandle<'s, Result<VoiceOutput>>;

/// One job per utterance. Never send an encoder, Metal device, input
/// string or previously generated speaker across the thread boundary.
pub(crate) enum VoiceSchedule<'s> {
    Serial(&'s VoicePrior, Option<u32>, TtsRng),
    Concurrent(Option<(u32, Task<'s>)>),
}

impl<'s> VoiceSchedule<'s> {
    pub(crate) fn start<'env>(
        prior: &'s mut VoicePrior,
        scope: &'s Scope<'s, 'env>,
        seed: u32,
        rng: TtsRng,
        overlap: bool,
    ) -> Result<Self> {
        Ok(if overlap {
            Self::Concurrent(Some((seed, prior.spawn_cpu(scope, seed, rng)?)))
        } else {
            Self::Serial(prior, Some(seed), rng)
        })
    }

    pub(crate) fn bind<'a>(
        &mut self,
        resident: &'a mut ResidentVoice,
        req: &Request,
    ) -> Result<Speaker<'a, 's>> {
        match self {
            Self::Serial(prior, seed, rng) => {
                let (values, _) = resident.bind_with(&prior.backend, seed.take(), req, |seed| {
                    prior.sample_with_rng(seed, false, *rng)
                })?;
                Ok(Speaker::Ready(values))
            }
            Self::Concurrent(task) => match task.take() {
                Some((seed, job)) => Ok(Speaker::Pending {
                    resident,
                    seed,
                    job,
                }),
                None => Ok(Speaker::Ready(resident.current(req)?)),
            },
        }
    }
}

pub(crate) enum Speaker<'a, 's> {
    Ready(&'a [f32]),
    Pending {
        resident: &'a mut ResidentVoice,
        seed: u32,
        job: Task<'s>,
    },
}

impl<'a> Speaker<'a, '_> {
    pub(super) fn resolve(self, req: &Request) -> Result<(&'a [f32], f64)> {
        match self {
            Self::Ready(values) => Ok((values, 0.)),
            Self::Pending {
                resident,
                seed,
                job,
            } => {
                let voice = job
                    .join()
                    .map_err(|_| anyhow::anyhow!("V2 voice thread panicked"))??;
                let work = voice.wall_ms;
                let (values, _) = resident.bind_with("cpu", Some(seed), req, |_| Ok(voice))?;
                Ok((values, work))
            }
        }
    }
}

impl ResidentVoice {
    pub fn load(bundle: &Path) -> Result<Self> {
        Ok(Self {
            pristine: load_recording(bundle)?,
            active: None,
        })
    }

    pub fn clear(&mut self) {
        self.active = None;
    }

    pub fn seed(&self) -> Result<u32> {
        Ok(self.active.as_ref().context("missing resident voice")?.seed)
    }

    /// The initial chunk supplies a seed. Following chunks must belong to
    /// that same utterance and carry no voice data.
    pub fn bind(
        &mut self,
        prior: &VoicePrior,
        seed: Option<u32>,
        req: &Request,
    ) -> Result<(&[f32], Option<Value>)> {
        self.bind_with(&prior.backend, seed, req, |speaker_seed| {
            prior.sample_voice(speaker_seed, false)
        })
    }

    fn bind_with(
        &mut self,
        backend: &str,
        seed: Option<u32>,
        req: &Request,
        sample: impl FnOnce(u32) -> Result<VoiceOutput>,
    ) -> Result<(&[f32], Option<Value>)> {
        let nan = language(req)?;
        let mut receipt = None;
        if let Some(seed) = seed {
            ensure!(self.active.is_none(), "duplicate resident voice start");
            let speaker_seed = seed & 0x7fff_ffff;
            let voice = sample(speaker_seed)?;
            let mut values = voice.embedding;
            let norm = values.iter().map(|x| x * x).sum::<f32>().sqrt();
            ensure!(
                values.len() == SPEAKER && voice.path.is_empty() && (norm - 1.).abs() < 1e-6,
                "invalid resident voice embedding"
            );
            let rec = if nan {
                [0.; COLUMNS.len() * 2]
            } else {
                self.pristine
            };
            let embedding = digest(&values);
            values.extend_from_slice(&rec);
            ensure!(values.len() == VOICE_SIZE, "invalid resident voice width");
            receipt = Some(json!({
                "seed":speaker_seed,"flow_seed":seed,"backend":backend,"steps":32,
                "count":SPEAKER,"trace_count":0,"embedding":embedding,
                "preset":if nan {"none"} else {"pristine"},
                "recording_sha256":digest(&rec),"conditions_sha256":digest(&values),
                "timing":voice.timing,"wall_ms":voice.wall_ms,
            }));
            self.active = Some(Active {
                seed,
                taiwanese: nan,
                values,
            });
        }
        Ok((self.current(req)?, receipt))
    }

    fn current(&self, req: &Request) -> Result<&[f32]> {
        let nan = language(req)?;
        let active = self
            .active
            .as_ref()
            .context("missing resident voice start")?;
        ensure!(active.taiwanese == nan, "resident voice language changed");
        Ok(&active.values)
    }
}

fn language(req: &Request) -> Result<bool> {
    match req.tag.as_str() {
        "" => Ok(false),
        TAG => Ok(true),
        _ => anyhow::bail!("unsupported resident voice language"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn failed_background_sample_does_not_bind() -> Result<()> {
        let mut resident = ResidentVoice {
            pristine: [0.; COLUMNS.len() * 2],
            active: None,
        };
        let req: Request = serde_json::from_value(json!({
            "text":"test", "tag":"", "frontend":{"words":[],"prefix_token":0,"n_tokens":1,"lm_text":"test"},
            "spans":[],"pauses":[]
        }))?;
        std::thread::scope(|scope| {
            let job = scope.spawn(|| Err(anyhow::anyhow!("sample failed")));
            let mut schedule = VoiceSchedule::Concurrent(Some((17, job)));
            assert_eq!(
                schedule
                    .bind(&mut resident, &req)?
                    .resolve(&req)
                    .unwrap_err()
                    .to_string(),
                "sample failed"
            );
            assert!(resident.seed().is_err());
            assert!(schedule.bind(&mut resident, &req).is_err());
            Ok(())
        })
    }

    #[test]
    fn recording_preserves_missing_columns_and_explicit_zero() -> Result<()> {
        let data = recording(&json!({"utmos":3.9,"angry":0.,"floor":-60.0}))?;
        assert_eq!(data.len(), VOICE_SIZE - SPEAKER);
        assert_eq!((data[0], data[4], data[16]), (3.9, -60., 0.));
        assert_eq!((data[17], data[21], data[33]), (1., 1., 1.));
        assert_eq!(data[15], 0.);
        assert_eq!(data[32], 0.);
        assert_eq!(data[17..].iter().sum::<f32>(), 3.);
        Ok(())
    }

    #[test]
    fn rejects_unknown_or_malformed_conditions() {
        for value in [
            json!(null),
            json!([]),
            json!({"gain":1}),
            json!({"sig":"0"}),
            json!({"bak":null}),
            json!({"f0_sd":1e60}),
        ] {
            assert!(recording(&value).is_err());
        }
    }

    #[test]
    #[ignore = "requires the authorized V2 snapshot and the voice export"]
    fn release_pristine_and_utterance_lifetime() -> Result<()> {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../.local");
        let mut s = ResidentVoice::load(&root.join("magpie-v2-7b54570"))?;
        let mut prior = VoicePrior::cpu(&root.join("magpie-v2-voice"))?;
        let mut req: Request = serde_json::from_value(json!({
            "text":"test", "tag":"", "frontend":{"words":[],"prefix_token":0,"n_tokens":1,"lm_text":"test"},
            "spans":[],"pauses":[]
        }))?;
        assert_eq!(
            digest(&s.pristine),
            "3a8ec2901b12bdfe24587a891aa5d609b54ac701ddb3e075553cced921003865"
        );
        assert!(s.seed().is_err() && s.bind(&prior, None, &req).is_err());
        let (values, receipt) = s.bind(&prior, Some(17), &req)?;
        let expected = values.to_vec();
        let receipt = receipt.unwrap();
        assert_eq!(expected.len(), VOICE_SIZE);
        assert_eq!(
            receipt["conditions_sha256"],
            "af64d781f98d8f51924809243178f68fd18db2bf8eda937c3b07759fe278320f"
        );
        assert_eq!(s.seed()?, 17);
        assert!(s.bind(&prior, Some(17), &req).is_err());
        let (values, receipt) = s.bind(&prior, None, &req)?;
        assert_eq!(values, expected);
        assert!(receipt.is_none());
        req.tag = TAG.into();
        assert!(s.bind(&prior, None, &req).is_err());
        s.clear();
        assert!(s.seed().is_err());
        let (values, receipt) = s.bind(&prior, Some(0x80000011), &req)?;
        assert_eq!(&values[..SPEAKER], &expected[..SPEAKER]);
        assert!(values[SPEAKER..].iter().all(|&x| x.to_bits() == 0));
        assert_eq!(receipt.unwrap()["preset"], "none");
        assert_eq!(s.seed()?, 0x80000011);
        let taiwanese = s.current(&req)?.to_vec();
        s.clear();
        for (tag, seed, values) in [(TAG, 0x80000011, &taiwanese), ("", 17, &expected)] {
            req.tag = tag.into();
            std::thread::scope(|scope| -> Result<()> {
                let mut run = VoiceSchedule::start(&mut prior, scope, seed, TtsRng::Cpu, true)?;
                let (first, work) = run.bind(&mut s, &req)?.resolve(&req)?;
                assert!(work > 0.);
                assert_eq!(first, values);
                assert_eq!(s.seed()?, seed);
                let (again, work) = run.bind(&mut s, &req)?.resolve(&req)?;
                assert_eq!(again, values);
                assert_eq!(work, 0.);
                Ok(())
            })?;
            s.clear();
        }
        Ok(())
    }
}
