//! The acoustic task uses structured language controls. Only the language model
//! sees natural-language instructions, hotwords and the caption prefix.
use super::profile::{EventProfile, measure_call};
use crate::{Artifact, EOS, HIDDEN, TOKENS, Timing};
use anyhow::{Result, ensure};
use std::time::Instant;
use unicode_general_category::{GeneralCategory as Category, get_general_category};
use unicode_normalization::UnicodeNormalization;

pub const NO_SPEECH: &str = "（沒有語音）";
pub(super) const STREAM: &str = "（即時字幕）請寫出到目前為止聽到的內容。";

#[derive(Debug, Clone)]
pub struct Options {
    pub language: String,
    pub hotwords: Vec<String>,
    pub instruction: Option<String>,
    pub limit: usize,
}
impl Default for Options {
    fn default() -> Self {
        Self {
            language: "zh".into(),
            hotwords: vec![],
            instruction: None,
            limit: 448,
        }
    }
}
impl Options {
    fn task(&self) -> Result<(&'static str, &'static str)> {
        Ok(match self.language.as_str() {
            "zh" => ("zh-TW", "請將這段語音逐字轉寫成文字。"),
            "nan" => ("nan-TW", "請將這段臺語語音寫成文字。"),
            "auto" => ("", "請將這段音訊中的語音或歌詞寫成文字。"),
            "en" => ("en", "請將這段英語語音逐字轉寫成文字。"),
            "ja" => ("ja", "請將這段日語語音逐字轉寫成文字。"),
            "hak" => ("hak-TW", "請將這段客語語音寫成文字。"),
            _ => anyhow::bail!("unsupported BlackBear language"),
        })
    }
    pub(super) fn acoustic(&self) -> Result<String> {
        let (code, _) = self.task()?;
        let language = if code.is_empty() {
            String::new()
        } else {
            format!("\"source_languages\": [\"{code}\"], ")
        };
        // Match json.dumps(sort_keys=True, ensure_ascii=False), including spaces.
        Ok(format!(
            "{{\"lexical\": [], \"perception\": {{\"disfluencies\": \"preserve\", \"self_repair\": \"preserve\", {language}\"tasks\": [\"asr\"]}}}}"
        ))
    }
    pub(super) fn prompt(&self) -> Result<String> {
        let (_, default) = self.task()?;
        ensure!(
            (1..=448).contains(&self.limit),
            "expected 1..=448 new tokens"
        );
        if let Some(text) = &self.instruction {
            ensure!(
                !text.trim().is_empty() && self.hotwords.is_empty(),
                "choose a nonempty instruction or hotwords"
            );
            return Ok(text.clone());
        }
        let words = self
            .hotwords
            .iter()
            .map(|w| w.trim())
            .filter(|w| !w.is_empty())
            .collect::<Vec<_>>();
        Ok(if words.is_empty() {
            default.into()
        } else {
            format!("{default}可能出現的詞：{}。", words.join("、"))
        })
    }
}

pub(super) fn token_parts(
    artifact: &Artifact,
    instruction: &str,
    answer: &str,
) -> Result<(Vec<u32>, Vec<u32>)> {
    let first = artifact.encode(&format!("<|user_channel|>{instruction}\n\n[audio]\n"))?;
    let mut last = artifact.encode("\n[/audio]\n<|assistant_channel|>")?;
    last.extend(artifact.encode(answer)?);
    Ok((first, last))
}

fn punctuation(ch: char) -> bool {
    matches!(
        get_general_category(ch),
        Category::ClosePunctuation
            | Category::ConnectorPunctuation
            | Category::DashPunctuation
            | Category::FinalPunctuation
            | Category::InitialPunctuation
            | Category::OpenPunctuation
            | Category::OtherPunctuation
    )
}
fn content(s: &str) -> Vec<(char, usize)> {
    s.char_indices()
        .filter(|(_, c)| !c.is_whitespace() && !punctuation(*c))
        .flat_map(|(i, c)| {
            std::iter::once(c)
                .nfkc()
                .flat_map(char::to_lowercase)
                .filter(|v| !v.is_whitespace() && !punctuation(*v))
                .map(move |v| (v, i + c.len_utf8()))
        })
        .collect()
}

pub(super) fn agree(committed: &str, prev: &str, part: &str) -> String {
    let a = content(prev);
    let b = content(part);
    let c = content(committed);
    let n = a.iter().zip(&b).take_while(|(x, y)| x.0 == y.0).count();
    if n <= c.len() || c.iter().zip(&b).any(|(x, y)| x.0 != y.0) {
        return committed.into();
    }
    let mut start = if c.is_empty() { 0 } else { b[c.len() - 1].1 };
    if let Some((i, _)) = committed.char_indices().next_back()
        && content(&committed[i..]).is_empty()
    {
        for ch in part[start..].chars() {
            if !content(&ch.to_string()).is_empty() {
                break;
            }
            start += ch.len_utf8();
        }
    }
    let end = b[n - 1].1;
    format!("{committed}{}", part.get(start..end).unwrap_or(""))
}
pub(super) fn forced(s: &str) -> &str {
    s.char_indices()
        .rev()
        .find(|(_, c)| punctuation(*c))
        .map_or("", |(i, c)| &s[..i + c.len_utf8()])
}
pub(super) fn drift(language: &str, partial: &str) -> bool {
    matches!(language, "zh" | "nan" | "hak")
        && partial.chars().any(char::is_alphabetic)
        && !partial
            .chars()
            .any(|c| matches!(c,'\u{3400}'..='\u{9fff}'|'\u{f900}'..='\u{faff}'))
}

fn trim_loop(ids: &mut Vec<u32>) -> bool {
    let n = ids.len();
    for period in 1..=64.min(n / 5) {
        let repeats = match period {
            1 => 16,
            2 | 3 => 8,
            _ => 5,
        };
        if n >= period * repeats {
            let start = n - period * repeats;
            if ids[start..n - period] == ids[start + period..] {
                ids.truncate(start + period);
                return true;
            }
        }
    }
    false
}

#[derive(Default)]
pub(super) struct Prefill {
    pub reused: usize,
    #[cfg(any(test, feature = "blackbear-validation"))]
    pub rows: usize,
    #[cfg(any(test, feature = "blackbear-validation"))]
    pub saved: bool,
}

pub(super) struct Prediction {
    pub text: String,
    pub prefill: Prefill,
    pub timing: Timing,
    pub steps: usize,
    #[cfg(test)]
    pub first: Vec<f32>,
    #[cfg(any(test, feature = "blackbear-validation"))]
    pub ids: Vec<u32>,
}

pub(super) struct Prompt<'a> {
    pub instruction: &'a str,
    pub answer: &'a str,
    pub prefix: super::PrefixPolicy,
}

/// Call after checking finite scores. Only real tokens participate and the
/// first ID wins a tie.
pub(crate) fn select(logits: &[f32]) -> u32 {
    let mut best = 0;
    for j in 1..TOKENS {
        if logits[j] > logits[best] {
            best = j
        }
    }
    best as u32
}

pub(super) fn stop(generated: &mut Vec<u32>, id: u32) -> bool {
    if id == EOS {
        return true;
    }
    generated.push(id);
    trim_loop(generated)
}

pub(super) fn decode(
    model: &crate::Model,
    work: &mut crate::Session<'_>,
    audio: &[f32],
    prompt: Prompt<'_>,
    limit: usize,
    mut profile: Option<&mut EventProfile>,
) -> Result<Prediction> {
    let start = profile.as_ref().map(|_| Instant::now());
    let Prompt {
        instruction,
        answer,
        prefix,
    } = prompt;
    let (first, last) = token_parts(&model.artifact, instruction, answer)?;
    let mut input = model.artifact.embeddings(&first)?;
    ensure!(audio.len().is_multiple_of(HIDDEN), "invalid bridge width");
    input.extend_from_slice(audio);
    let boundary = input.len();
    input.extend(model.artifact.embeddings(&last)?);
    let rows = input.len() / HIDDEN;
    ensure!(
        rows + limit - 1 <= work.capacity,
        "BlackBear decoder context exceeded"
    );
    // The projection covers the entire prompt, including the text suffix.
    // Only the prefix ending at the audio boundary can be checkpointed.
    let _saved = if prefix.save(rows) {
        work.begin_caption(&input[..boundary], last.len())?
    } else {
        work.reset();
        false
    };
    let reused_rows = work.position();
    let mut logits = measure_call(work, profile.as_deref_mut(), |w| {
        w.push_embeddings(&input[reused_rows * HIDDEN..])
    })?;
    #[cfg(test)]
    let first = logits[..TOKENS].to_owned();
    #[cfg(any(test, feature = "blackbear-validation"))]
    let mut ids = Vec::with_capacity(limit);
    let mut generated = Vec::new();
    let mut steps = 0;
    for i in 0..limit {
        let id = select(&logits);
        if steps == 0
            && let (Some(p), Some(start)) = (profile.as_deref_mut(), start)
        {
            p.first_id_ms = start.elapsed().as_secs_f64() * 1000.;
        }
        steps += 1;
        #[cfg(any(test, feature = "blackbear-validation"))]
        ids.push(id);
        if stop(&mut generated, id) || i + 1 == limit {
            break;
        }
        logits = measure_call(work, profile.as_deref_mut(), |w| w.push(&[id]))?;
    }
    work.finish()?;
    let text = format!("{answer}{}", model.artifact.decode(&generated, true)?)
        .trim()
        .to_string();
    if let (Some(p), Some(start)) = (profile, start) {
        p.decoder_ms = start.elapsed().as_secs_f64() * 1000.;
        #[cfg(test)]
        {
            p.input = input;
        }
    }
    Ok(Prediction {
        text,
        prefill: Prefill {
            reused: reused_rows,
            #[cfg(any(test, feature = "blackbear-validation"))]
            rows,
            #[cfg(any(test, feature = "blackbear-validation"))]
            saved: _saved,
        },
        steps,
        timing: work.timing(),
        #[cfg(test)]
        first,
        #[cfg(any(test, feature = "blackbear-validation"))]
        ids,
    })
}

#[test]
fn stable_captions() {
    let cases: serde_json::Value = serde_json::from_str(include_str!(
        "../../../../tests/fixtures/blackbear-synthetic.json"
    ))
    .unwrap();
    for row in cases["captions"].as_array().unwrap() {
        let s = |i: usize| row[i].as_str().unwrap();
        let next = agree(s(0), s(1), s(2));
        assert_eq!(next, s(3));
        assert_eq!(forced(&next), s(4));
    }
    assert!(drift("nan", "English only!"));
    assert!(!drift("zh", "台灣 AI"));
    assert!(!drift("en", "English only!"));
}
#[test]
fn greedy_boundaries() {
    let mut logits = vec![-1.; crate::VOCAB];
    logits[TOKENS..].fill(2.);
    assert_eq!(select(&logits), 0);
    logits[TOKENS - 1] = 0.;
    logits[EOS as usize] = -0.;
    assert_eq!(select(&logits), EOS);
    let mut ids = vec![7];
    assert!(stop(&mut ids, EOS));
    assert_eq!(ids, [7]);
}

#[test]
fn repetition_boundaries() {
    for (p, k) in [(1, 16), (2, 8), (3, 8), (4, 5), (64, 5)] {
        let mut input = (0..p).cycle().take(p as usize * k).collect::<Vec<u32>>();
        let last = input.pop().unwrap();
        assert!(!trim_loop(&mut input));
        assert!(stop(&mut input, last));
        assert_eq!(input.len(), p as usize);
    }
}
