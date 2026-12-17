//! V2 prior voice. Bind the language frontend's word spans to the pinned
//! Barbet prompt and to the two independent phone vocabularies.
mod resident;
mod session;
pub mod switch;
pub use resident::ResidentVoice;
pub(crate) use resident::VoiceSchedule;
pub use session::Bindings;

use super::{
    Encoder,
    acoustic::{English, MAX_FRAMES},
    plan,
};
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use std::{
    collections::{HashMap, HashSet},
    fs,
    path::Path,
};

const SIL: &str = "<silence>";
const PREFIX: &str = "<s><|user_channel|>";
const TAG: &str = "[台語]";
type Span = (usize, usize);

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Tables {
    score: HashMap<String, usize>,
    timing: HashMap<String, u32>,
    base: HashMap<String, String>,
    elasticity: HashMap<String, f64>,
}

fn unstress(p: &str) -> &str {
    if p.starts_with("en_") {
        p.strip_suffix('1').unwrap_or(p)
    } else {
        p
    }
}

impl Tables {
    fn load(dir: &Path) -> Result<Self> {
        let expected: serde_json::Value = serde_json::from_str(include_str!(
            "../../../../references/bluemagpie-v2-binding.json"
        ))?;
        let path = dir.join("tables.json");
        ensure!(
            fs::metadata(&path)?.len() == expected["bytes"],
            "wrong binding table size"
        );
        let raw = fs::read(path)?;
        ensure!(
            crate::sha256(&raw) == expected["sha256"],
            "wrong binding table digest"
        );
        Ok(serde_json::from_slice(&raw)?)
    }

    fn vowels(&self) -> HashSet<String> {
        let base = |p: &str| {
            p.chars()
                .filter(|c| !"˥˦˧˨˩".contains(*c))
                .collect::<String>()
        };
        let toned: HashSet<_> = self
            .score
            .keys()
            .filter(|p| p.chars().any(|c| "˥˦˧˨˩".contains(c)))
            .map(|p| base(p))
            .collect();
        self.score
            .keys()
            .filter(|p| {
                if let Some(en) = unstress(p).strip_prefix("en_") {
                    matches!(
                        en,
                        "AA" | "AE"
                            | "AH"
                            | "AO"
                            | "AW"
                            | "AY"
                            | "EH"
                            | "ER"
                            | "EY"
                            | "IH"
                            | "IY"
                            | "OW"
                            | "OY"
                            | "UH"
                            | "UW"
                    )
                } else {
                    toned.contains(&base(p))
                }
            })
            .cloned()
            .collect()
    }

    fn fallback<'a>(&'a self, p: &'a str) -> &'a str {
        self.base
            .get(p)
            .map(String::as_str)
            .unwrap_or_else(|| unstress(p))
    }

    fn append(&self, out: &mut Alignment, p: String) -> Result<()> {
        let timing = self
            .timing
            .get(&p)
            .or_else(|| self.timing.get(self.fallback(&p)))
            .context("unknown timing phone")?;
        let phone = if self.score.contains_key(&p) {
            p
        } else {
            self.fallback(&p).to_owned()
        };
        ensure!(
            *timing > 1 && self.score.get(&phone).is_some_and(|&i| i > 1),
            "invalid spoken phone"
        );
        out.phones.push(phone);
        out.timing_ids.push(*timing);
        Ok(())
    }
}

// Input is one spoken word. Silence is introduced only by the planner.
// A single n or ɻ goes with the next vowel, but ŋ is always a coda.
fn syllables(phones: &[String], vowels: &HashSet<String>) -> Vec<usize> {
    let mut indices = vec![0; phones.len()];
    let mut nuclei = phones
        .iter()
        .enumerate()
        .filter(|(_, p)| vowels.contains(*p))
        .map(|(k, _)| k);
    if let Some(mut prev) = nuclei.next() {
        let mut start = 0;
        let mut syllable = 0;
        for next in nuclei {
            let cons = &phones[prev + 1..next];
            let coda = cons
                .first()
                .is_some_and(|p| p == "ŋ" || (cons.len() >= 2 && matches!(p.as_str(), "n" | "ɻ")));
            let end = prev + 1 + usize::from(coda);
            indices[start..end].fill(syllable);
            start = end;
            prev = next;
            syllable += 1;
        }
        indices[start..].fill(syllable);
    }
    indices
}

#[derive(Serialize, Deserialize, Default)]
struct Word {
    span: Span,
    phones: Vec<String>,
    word: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    lang: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    how: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    forced: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    n_candidates: Option<usize>,
    token: usize,
}

#[derive(Serialize, Deserialize)]
struct Frontend {
    words: Vec<Word>,
    prefix_token: usize,
    n_tokens: usize,
    lm_text: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Mark {
    a: usize,
    b: usize,
    ticks: Option<usize>,
    rate: f64,
    emph: u8,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Request {
    text: String,
    tag: String,
    frontend: Frontend,
    #[serde(skip)]
    encoding: Option<tokenizers::Encoding>,
    spans: Vec<Mark>,
    pauses: Vec<(usize, usize)>,
    tail: Option<usize>,
}

#[derive(Serialize)]
struct Alignment {
    ids: Vec<u32>,
    prefix: usize,
    phones: Vec<String>,
    token: Vec<usize>,
    char_of: Vec<Span>,
    syl_of: Vec<Span>,
    timing_ids: Vec<u32>,
    ends: Vec<u32>,
}

fn covered(offsets: &[Span], pos: usize, first: bool) -> Result<usize> {
    let contains = |&(a, b): &Span| a <= pos && pos < b;
    if first {
        offsets.iter().position(contains)
    } else {
        offsets.iter().rposition(contains)
    }
    .context("no token covers frontend position")
}

impl Request {
    fn align(
        &mut self,
        encoder: &Encoder,
        reader: &mut English,
        tables: &Tables,
        vowels: &HashSet<String>,
    ) -> Result<(Alignment, Vec<&'static str>)> {
        let f = &mut self.frontend;
        let text: Vec<_> = self.text.chars().collect();
        let tagged = self.tag == TAG;
        ensure!(
            (self.tag.is_empty() || tagged)
                && !text.is_empty()
                && f.lm_text.chars().count() == text.len()
                && (1..MAX_FRAMES).contains(&f.words.len()),
            "invalid V2 frontend"
        );
        let encode = |tag: &str| {
            encoder.artifact.char_encoding(&format!(
                "{PREFIX}{tag}{}\n<|assistant_channel|>",
                f.lm_text
            ))
        };
        let base = match self.encoding.take() {
            Some(enc) => enc,
            None => encode("")?,
        };
        ensure!(
            base.len() == f.n_tokens && f.n_tokens <= MAX_FRAMES,
            "frontend prompt length drift"
        );
        let offsets = base.get_offsets();
        let first = f
            .words
            .iter()
            .map(|w| w.token)
            .min()
            .context("empty words")?;
        let prefix = if tagged {
            first.checked_sub(1)
        } else {
            offsets
                .iter()
                .rposition(|&(a, b)| a < b && b <= PREFIX.len())
        }
        .context("missing silence prefix")?;
        ensure!(
            f.prefix_token == prefix && prefix < first && first < base.len(),
            "frontend prefix drift"
        );
        let (ids, shift) = if tagged {
            let tagged_ids = encode(TAG)?.get_ids().to_vec();
            let shift = tagged_ids
                .len()
                .checked_sub(base.len())
                .context("short tagged prompt")?;
            ensure!(
                tagged_ids.len() <= MAX_FRAMES
                    && tagged_ids[first + shift..] == base.get_ids()[first..],
                "tag changes text tokens"
            );
            (tagged_ids, shift)
        } else {
            (base.get_ids().to_vec(), 0)
        };
        let mut out = Alignment {
            ids,
            prefix,
            phones: vec![],
            token: vec![],
            char_of: vec![],
            syl_of: vec![],
            timing_ids: vec![tables.timing.len() as u32],
            ends: vec![1],
        };
        let mut readings = vec![];
        for w in &mut f.words {
            let (a, b) = w.span;
            ensure!(
                a < b && b <= text.len() && w.token >= first && w.token < base.len(),
                "invalid word span or token"
            );
            let lang = w.lang.as_deref();
            // A spliced Tâi-lô syllable inherits its original word's token,
            // even if that word crosses the new syllable boundary.
            let token = if tagged {
                ensure!(lang == Some("nan"), "non-Taiwanese word in tagged prompt");
                covered(offsets, PREFIX.len() + a, true)?
            } else if lang == Some("nan") {
                w.token
            } else {
                covered(offsets, PREFIX.len() + b - 1, false)?
            };
            ensure!(token == w.token, "frontend word token drift");
            ensure!(
                !w.phones.is_empty()
                    && w.phones.len() < MAX_FRAMES
                    && w.phones.iter().all(|p| p != SIL),
                "empty or silent word"
            );
            match lang {
                Some("en") => {
                    let word = w.word.as_deref().context("missing English word")?;
                    ensure!(
                        word.chars().eq(text[a..b].iter().copied())
                            && w.phones.iter().all(|p| p.starts_with("en_")),
                        "invalid English span"
                    );
                    readings.push(reader.pronounce(word, &mut w.phones)?);
                }
                Some("nan") => ensure!(
                    w.phones.iter().all(|p| p.starts_with("nan_")),
                    "invalid Taiwanese phones"
                ),
                None => (),
                _ => anyhow::bail!("unknown frontend language"),
            }
            ensure!(
                !w.phones.is_empty() && out.phones.len() + w.phones.len() < MAX_FRAMES,
                "too many spoken phones"
            );
            let syllable = syllables(&w.phones, vowels);
            let chars: Vec<_> = (a..b)
                .filter(|&i| ('一'..='鿿').contains(&text[i]))
                .collect();
            let exact = chars.len() == syllable[syllable.len() - 1] + 1;
            for (p, s) in w.phones.drain(..).zip(syllable) {
                tables.append(&mut out, p)?;
                out.token.push(token + shift);
                out.char_of.push(if exact {
                    (chars[s], chars[s] + 1)
                } else {
                    (a, b)
                });
                out.syl_of.push((a, s));
            }
        }
        out.ends
            .extend(out.token.windows(2).map(|p| u32::from(p[0] != p[1])));
        out.ends.push(1);
        Ok((out, readings))
    }

    fn timeline(
        &self,
        out: &Alignment,
        tables: &Tables,
        duration: &[u32],
        pause: &[u32],
    ) -> Result<plan::Request> {
        let text: Vec<_> = self.text.chars().collect();
        let n = out.phones.len();
        let mut punct = vec![false; n];
        for (i, pair) in out.char_of.windows(2).enumerate() {
            let (a, b) = (pair[0].1, pair[1].0);
            punct[i] = a < b
                && text[a..b]
                    .iter()
                    .any(|&c| "，、,：:；;。！？!?".contains(c));
        }
        let mut spans = vec![];
        let mut count = 0;
        for s in &self.spans {
            ensure!(s.a < s.b && s.b <= text.len(), "invalid control span");
            let idx: Vec<_> = out
                .char_of
                .iter()
                .enumerate()
                .filter_map(|(i, &(a, b))| (a < s.b && b > s.a).then_some(i))
                .collect();
            count += idx.len();
            ensure!(
                count <= super::split::MAX_MARKS,
                "excessive control expansion"
            );
            if !idx.is_empty() {
                spans.push(plan::Span {
                    idx,
                    ticks: s.ticks,
                    rate: s.rate,
                    emph: s.emph,
                });
            }
        }
        let mut pauses = vec![];
        for &(pos, ticks) in &self.pauses {
            ensure!(pos <= text.len(), "invalid pause position");
            let index = out
                .char_of
                .iter()
                .rposition(|&(_, b)| b <= pos)
                .map_or(0, |i| i + 1);
            pauses.push((index, ticks));
        }
        Ok(plan::Request {
            natural: duration[1..].iter().map(|&x| x as usize).collect(),
            pause: pause.iter().map(|&x| x as usize).collect(),
            elasticity: out.phones.iter().map(|p| tables.elasticity[p]).collect(),
            punct,
            spans,
            pauses,
            total: None,
            fit: plan::Fit::Fill,
            edge: 3,
            tail: self.tail,
        })
    }
}

#[cfg(test)]
mod tests;
