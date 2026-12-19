//! One rolling BlackBear checkpoint per decoding workspace. Attention already
//! writes only from the absolute position onward. Conv and SSM need a separate
//! state at the audio boundary, before the assistant marker and any caption.
use super::*;

pub(super) struct Prefix<B> {
    pub states: Vec<(B, B)>,
    pub cut: usize,
    input: Vec<f32>,
}

fn extends(old: &[f32], new: &[f32]) -> bool {
    old.len() < new.len() && old.iter().zip(new).all(|(a, b)| a.to_bits() == b.to_bits())
}

impl<B: Storage> Prefix<B> {
    pub fn new(engine: &impl Engine<Buffer = B>) -> Result<Self> {
        let mut states = Vec::with_capacity(LAYERS / 4);
        for _ in 0..LAYERS / 4 {
            states.push((engine.zeros(3328 * 4)?, engine.zeros(3072 * 64)?));
        }
        Ok(Self {
            states,
            cut: 0,
            input: Vec::new(),
        })
    }

    pub fn clear(&mut self) {
        self.cut = 0;
        self.input.clear();
        for (conv, ssm) in &mut self.states {
            conv.clear();
            ssm.clear();
        }
    }

    /// Only the newly supplied rows and the entire suffix must fit in one
    /// command buffer. Never resume a shorter, altered or stationary prompt.
    pub fn prepare(&mut self, input: &[f32], suffix: usize, chunk: usize) -> Option<usize> {
        if !extends(&self.input, input) {
            self.clear();
        }
        let past = self.input.len() / HIDDEN;
        let cut = input.len() / HIDDEN - past;
        if cut == 0 || suffix == 0 || cut + suffix > chunk {
            return None;
        }
        self.cut = cut;
        self.input.extend_from_slice(&input[past * HIDDEN..]);
        Some(past)
    }
}

#[test]
fn only_exact_extensions_resume() -> Result<()> {
    let mut cache = Prefix::new(&cpu::Cpu)?;
    let mut x = vec![1.; 3 * HIDDEN];
    x[0] = 0.;
    assert_eq!(cache.prepare(&x[..HIDDEN], 1, 2), Some(0));
    assert_eq!(cache.prepare(&x[..2 * HIDDEN], 1, 2), Some(1));
    assert_eq!(cache.prepare(&x, 2, 2), None);
    x[0] = -0.;
    assert_eq!(cache.prepare(&x, 1, 4), Some(0));
    assert_eq!(cache.prepare(&x, 1, 4), Some(0));
    assert_eq!(cache.prepare(&x[..HIDDEN], 1, 2), Some(0));
    cache.clear();
    assert_eq!(cache.prepare(&x, 1, 4), Some(0));
    Ok(())
}
