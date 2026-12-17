//! Offline long recordings follow the public API's 25 s windows and 200 ms context.
//! Split after a 10 s minimum at the quietest 300 ms moving average.
use super::{CAPACITY, Mode, Model, NO_SPEECH, Options};
use anyhow::Result;

const HOP: usize = 160;
const PAD: usize = 3200;
const WINDOW: usize = 25 * 16000;

pub(super) fn spans(pcm: &[i16]) -> Vec<(usize, usize)> {
    if pcm.len() <= CAPACITY {
        return vec![(0, pcm.len())];
    }
    let frame_energy = pcm
        .as_chunks::<HOP>()
        .0
        .iter()
        .map(|xs| {
            let sum = xs.iter().map(|&x| (x as f64).powi(2)).sum::<f64>();
            (sum / HOP as f64) as f32
        })
        .collect::<Vec<_>>();
    let energy = |i: usize| {
        frame_energy[i.saturating_sub(15)..(i + 15).min(frame_energy.len())]
            .iter()
            .map(|&v| v as f64)
            .sum::<f64>()
    };
    let mut start = 0;
    let mut spans = vec![];
    while pcm.len() - start > WINDOW {
        let lo = (start + 10 * 16000) / HOP;
        let hi = (start + WINDOW) / HOP;
        let cut = (lo..hi)
            .min_by(|&a, &b| energy(a).total_cmp(&energy(b)))
            .unwrap()
            * HOP;
        spans.push((start, cut));
        start = cut;
    }
    spans.push((start, pcm.len()));
    spans
}
impl Model {
    /// One result for a complete mono recording. Only the CLI's offline mode
    /// splits long recordings; interactive sessions are single-window.
    pub fn transcribe(&self, pcm: &[i16], options: Options) -> Result<String> {
        let sep = if options.language == "en" { " " } else { "" };
        let mut session = self.session(options, Mode::Whole)?;
        let mut texts = vec![];
        for (start, end) in spans(pcm) {
            session.reset();
            session
                .push(&pcm[start.saturating_sub(PAD)..end.saturating_add(PAD).min(pcm.len())])?;
            let text = session.finish()?.final_text.unwrap();
            if text != NO_SPEECH {
                texts.push(text)
            }
        }
        Ok(if texts.is_empty() {
            NO_SPEECH.into()
        } else {
            texts.join(sep)
        })
    }
}

#[test]
fn long_recording_boundaries() {
    let oracle: serde_json::Value = serde_json::from_str(include_str!(
        "../../../../tests/fixtures/blackbear-synthetic.json"
    ))
    .unwrap();
    let n = oracle["pauses"]["samples"].as_u64().unwrap() as usize;
    let mut state = 1234u32;
    let signal = (0..n)
        .map(|_| {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            ((state >> 16) as i32 - 32768) as i16
        })
        .collect::<Vec<_>>();
    assert_eq!(serde_json::json!(spans(&signal)), oracle["pauses"]["spans"]);
    assert_eq!(spans(&signal[..CAPACITY]), [(0, CAPACITY)]);
    assert_eq!(
        spans(&vec![0; CAPACITY + 1]),
        [(0, 160000), (160000, CAPACITY + 1)]
    );
    assert!(
        spans(&signal)
            .iter()
            .all(|(start, end)| end - start + 2 * PAD < CAPACITY)
    );
}
