//! V2 contextual number reading. Keep Barbet states local until the phone
//! frontend asks for exactly the same token IDs, at most once per utterance.
use super::{Table, elapsed, project, read_weights};
use crate::{
    HIDDEN, Timing,
    bluemagpie_v2::{Encoder, markup::Markup, plain::digit, rules::Plan, split::MAX_BYTES},
    sha256,
};
use anyhow::{Context, Result, ensure};
use serde::Serialize;
use serde_json::Value;
use std::{collections::VecDeque, path::Path, time::Instant};

const FEATURES: usize = 4 * HIDDEN;
const EMBED: usize = 32;
const MAX_CANDIDATES: usize = 1024;
const MAX_CALLS: usize = 64;
const CACHE_RUNS: usize = 256;
const CACHE_BYTES: usize = 2 * MAX_BYTES;
const STATE_SLOTS: usize = 16;
const HAN: [char; 10] = ['零', '一', '二', '三', '四', '五', '六', '七', '八', '九'];

#[derive(Serialize)]
struct Decision {
    span: (usize, usize),
    rows: [usize; 4],
    length: usize,
    logits: [f32; 2],
    probability: f32,
    digits: bool,
}

#[derive(Serialize)]
struct Call {
    tokens: usize,
    ids_sha256: String,
    states_sha256: String,
    features_sha256: String,
    tokenize_ms: f64,
    encode_ms: f64,
    timing: Timing,
    reused: bool,
    classifier_ms: f64,
    decisions: Vec<Decision>,
}

#[derive(Default, Serialize)]
pub struct NumberReadings {
    pub parts: Vec<String>,
    hits: usize,
    calls: Vec<Call>,
}

impl NumberReadings {
    pub(crate) fn encoded(&self) -> bool {
        self.calls.iter().any(|c| !c.reused)
    }
    pub(crate) fn profile(&self, plan: &mut super::super::synthesis::PlanProfile) {
        plan.number_cache_hits = self.hits;
        for call in self.calls.iter().filter(|c| !c.reused) {
            plan.number_encodes += 1;
            plan.number_text_ms += call.encode_ms;
            plan.number_gpu_ms += call.timing.gpu_ms;
        }
    }
}

#[derive(Default)]
struct Readings {
    runs: VecDeque<(String, String)>,
    bytes: usize,
}

impl Readings {
    fn get(&self, raw: &str) -> Option<String> {
        self.runs
            .iter()
            .find(|(key, _)| key == raw)
            .map(|(_, value)| value.clone())
    }

    fn insert(&mut self, raw: String, reading: String) {
        let bytes = raw.len() + reading.len();
        if bytes > CACHE_BYTES {
            return;
        }
        while self.runs.len() == CACHE_RUNS || self.bytes + bytes > CACHE_BYTES {
            let (key, value) = self
                .runs
                .pop_front()
                .expect("nonempty bounded reading cache");
            self.bytes -= key.len() + value.len();
        }
        self.bytes += bytes;
        self.runs.push_back((raw, reading));
    }
}

pub struct NumberHead {
    weights: Table<Vec<f32>>,
    cache: Readings,
    states: VecDeque<(Vec<u32>, Vec<f32>)>,
}

fn indices(offsets: &[(usize, usize)], last: usize) -> Result<[usize; 4]> {
    // The tokenizer may emit more than one token for the same scalar.
    let t = offsets
        .iter()
        .rposition(|&(a, b)| a <= last && last < b)
        .context("missing final digit token")?;
    let end = offsets.len() - 1;
    Ok([t, (t + 1).min(end), (t + 2).min(end), end])
}

fn probability([a, b]: [f32; 2]) -> Result<f32> {
    ensure!(a.is_finite() && b.is_finite(), "nonfinite number logits");
    let m = a.max(b);
    let y = (b - m).exp();
    Ok(y / ((a - m).exp() + y))
}

fn classify(
    weights: &Table<Vec<f32>>,
    h: &[f32],
    offsets: &[(usize, usize)],
    shift: usize,
    spans: &[(usize, usize)],
) -> Result<(Vec<Decision>, String)> {
    ensure!(
        (1..=MAX_CANDIDATES).contains(&spans.len()) && h.len() == offsets.len() * HIDDEN,
        "invalid number head dimensions"
    );
    let mean = &weights["mean"];
    let sd = &weights["sd"];
    let mut inputs = Vec::with_capacity(spans.len() * (FEATURES + EMBED));
    let mut trace = Vec::with_capacity(spans.len() * FEATURES * 4);
    let mut rows = Vec::with_capacity(spans.len());
    for &(a, b) in spans {
        ensure!(a < b, "empty number candidate");
        let at = indices(offsets, shift + b - 1)?;
        let length = (b - a).min(8);
        for (i, &row) in at.iter().enumerate() {
            for (j, value) in h[row * HIDDEN..(row + 1) * HIDDEN].iter().enumerate() {
                let k = i * HIDDEN + j;
                let x = (value - mean[k]) / sd[k];
                inputs.push(x);
                trace.extend(x.to_le_bytes());
            }
        }
        inputs.extend_from_slice(&weights["e.weight"][length * EMBED..(length + 1) * EMBED]);
        rows.push((at, length));
    }
    ensure!(
        inputs.iter().all(|v| v.is_finite()),
        "nonfinite number features"
    );
    let mut hidden = project(weights, "net.1", &inputs, FEATURES + EMBED);
    for v in &mut hidden {
        *v /= 1. + (-*v).exp();
    }
    let scores = project(weights, "net.4", &hidden, 512);
    let mut decisions = Vec::with_capacity(spans.len());
    let (pairs, tail) = scores.as_chunks::<2>();
    ensure!(
        tail.is_empty() && pairs.len() == spans.len(),
        "invalid number logits"
    );
    for ((&span, (rows, length)), &logits) in spans.iter().zip(rows).zip(pairs) {
        let probability = probability(logits)?;
        decisions.push(Decision {
            span,
            rows,
            length,
            logits,
            probability,
            digits: probability > 0.5,
        });
    }
    Ok((decisions, sha256(&trace)))
}

impl NumberHead {
    pub fn load(dir: &Path) -> Result<Self> {
        let pin: Value =
            serde_json::from_str(include_str!("../../../../references/bluemagpie-v2.json"))?;
        let export: Value = serde_json::from_str(include_str!(
            "../../../../references/bluemagpie-v2-head.json"
        ))?;
        ensure!(
            pin["revision"] == export["revision"]
                && pin["files"]["number_reading_head.pt"]["sha256"] == export["source"]
                && export["head"]["tensors"] == 7,
            "incompatible number export"
        );
        let mut weights = Table::new();
        read_weights(dir, "head.safetensors", &export["head"], |name, data| {
            ensure!(data.iter().all(|v| v.is_finite()), "invalid number weights");
            weights.insert(name.to_owned(), data);
            Ok(())
        })?;
        let sizes = [
            ("mean", FEATURES),
            ("sd", FEATURES),
            ("e.weight", 9 * EMBED),
            ("net.1.weight", 512 * (FEATURES + EMBED)),
            ("net.1.bias", 512),
            ("net.4.weight", 2 * 512),
            ("net.4.bias", 2),
        ];
        ensure!(
            weights.len() == sizes.len()
                && sizes
                    .iter()
                    .all(|&(k, n)| weights.get(k).is_some_and(|w| w.len() == n))
                && weights["sd"].iter().all(|v| *v > 0.),
            "invalid number checkpoint"
        );
        Ok(Self {
            weights,
            cache: Readings::default(),
            states: VecDeque::new(),
        })
    }

    /// The host keeps its own per-utterance LRU after receiving the first E response.
    pub fn take_states(&mut self, ids: &[u32]) -> Option<Vec<f32>> {
        let i = self.states.iter().position(|(k, _)| k == ids)?;
        self.states.remove(i).map(|(_, h)| h)
    }

    pub fn clear_states(&mut self) {
        self.states.clear();
    }

    fn decide(
        &mut self,
        encoder: &Encoder,
        sentence: &str,
        spans: &[(usize, usize)],
    ) -> Result<Call> {
        let start = Instant::now();
        const PREFIX: &str = "<s><|user_channel|>";
        let prompt = format!("{PREFIX}{sentence}\n<|assistant_channel|>");
        let encoded = encoder.artifact.char_encoding(&prompt)?;
        let ids = encoded.get_ids();
        let tokens = ids.len();
        super::super::validate(ids)?;
        let tokenize_ms = elapsed(start);
        let start = Instant::now();
        let (h, timing, reused) = if let Some(h) = self.take_states(ids) {
            (h, Timing::default(), true)
        } else {
            let (h, timing) = encoder.states(ids)?;
            (h, timing, false)
        };
        let encode_ms = elapsed(start);
        let start = Instant::now();
        let (decisions, features_sha256) = classify(
            &self.weights,
            &h,
            encoded.get_offsets(),
            PREFIX.len(),
            spans,
        )?;
        let classifier_ms = elapsed(start);
        let ids_sha256 = sha256(&ids.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>());
        let states_sha256 = sha256(&h.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>());
        if self.states.len() == STATE_SLOTS {
            self.states.pop_front();
        }
        self.states.push_back((ids.to_vec(), h));
        Ok(Call {
            tokens,
            ids_sha256,
            states_sha256,
            features_sha256,
            tokenize_ms,
            encode_ms,
            timing,
            reused,
            classifier_ms,
            decisions,
        })
    }

    /// Apply the pinned rules one markup run at a time, using the original run
    /// as the cache key. No Barbet state is shared between requests.
    pub fn read(
        &mut self,
        encoder: &Encoder,
        raw: &str,
        markup: &Markup,
        plans: &[Option<Plan>],
        cold: bool,
    ) -> Result<NumberReadings> {
        self.clear_states();
        if cold {
            self.cache = Readings::default();
        }
        ensure!(
            raw.len() <= MAX_BYTES && markup.runs().len() == plans.len(),
            "invalid number runs"
        );
        let chars: Vec<_> = raw.chars().collect();
        let mut out = NumberReadings::default();
        let mut candidates = 0;
        let mut remaining = MAX_BYTES;
        for (&(a, b), plan) in markup.runs().iter().zip(plans) {
            let text: String = chars
                .get(a..b)
                .context("missing number run")?
                .iter()
                .collect();
            let reading = if let Some(plan) = plan {
                if let Some(cached) = self.cache.get(&text) {
                    out.hits += 1;
                    cached
                } else {
                    let formatted: Vec<_> = plan.formatted.chars().collect();
                    let mut reading = String::new();
                    for (start, end, spans) in &plan.sentences {
                        let mut sentence = formatted[*start..*end].to_vec();
                        if !spans.is_empty() {
                            candidates += spans.len();
                            ensure!(
                                candidates <= MAX_CANDIDATES && out.calls.len() < MAX_CALLS,
                                "too many number candidates or sentences"
                            );
                            let call =
                                self.decide(encoder, &sentence.iter().collect::<String>(), spans)?;
                            for d in &call.decisions {
                                if d.digits {
                                    for c in &mut sentence[d.span.0..d.span.1] {
                                        let ascii = digit(*c).context("non-decimal candidate")?;
                                        *c = HAN[ascii as usize - '0' as usize];
                                    }
                                }
                            }
                            out.calls.push(call);
                        }
                        reading.extend(sentence);
                    }
                    self.cache.insert(text, reading.clone());
                    reading
                }
            } else {
                text
            };
            ensure!(reading.len() <= remaining, "number reading too large");
            remaining -= reading.len();
            out.parts.push(reading);
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn last_matching_token_and_clipping() {
        let offsets = [(0, 1), (1, 2), (1, 2), (2, 3)];
        assert_eq!(indices(&offsets, 1).unwrap(), [2, 3, 3, 3]);
        assert_eq!(indices(&offsets, 2).unwrap(), [3; 4]);
        assert!(indices(&offsets, 4).is_err());
        assert!(indices(&[], 0).is_err());
    }

    #[test]
    fn strict_threshold_and_stability() {
        assert_eq!(probability([0., 0.]).unwrap(), 0.5);
        assert_eq!(probability([-1000., 1000.]).unwrap(), 1.);
        assert_eq!(probability([1000., -1000.]).unwrap(), 0.);
        assert!(probability([0., f32::NAN]).is_err());
    }

    #[test]
    fn cache_bound_and_raw_keys() {
        let mut cache = Readings::default();
        cache.insert("2,118".into(), "二一一八".into());
        assert!(cache.get("2118").is_none());
        for n in 0..CACHE_RUNS {
            cache.insert(n.to_string(), "0".into());
        }
        assert!(cache.get("2,118").is_none());
        cache.insert("1".repeat(MAX_BYTES), "一".repeat(MAX_BYTES / 3));
        assert!(cache.bytes <= CACHE_BYTES);
        assert!(cache.runs.len() <= 2);
    }
}
