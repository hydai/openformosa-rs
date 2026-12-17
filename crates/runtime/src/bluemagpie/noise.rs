//! MT19937 and Box-Muller for the released CPU FP32 noise geometry.
pub(crate) struct Noise {
    state: [u32; 624],
    pos: usize,
}

impl Noise {
    pub fn new(seed: u32) -> Self {
        let mut state = [0; 624];
        state[0] = seed;
        for i in 1..624 {
            let x = state[i - 1];
            state[i] = 1812433253u32
                .wrapping_mul(x ^ (x >> 30))
                .wrapping_add(i as u32);
        }
        Self { state, pos: 624 }
    }
    fn next(&mut self) -> u32 {
        if self.pos == 624 {
            for i in 0..624 {
                let x = (self.state[i] & 0x80000000) | (self.state[(i + 1) % 624] & 0x7fffffff);
                self.state[i] = self.state[(i + 397) % 624]
                    ^ (x >> 1)
                    ^ if x & 1 == 0 { 0 } else { 0x9908b0df };
            }
            self.pos = 0;
        }
        let mut v = self.state[self.pos];
        self.pos += 1;
        v ^= v >> 11;
        v ^= (v << 7) & 0x9d2c5680;
        v ^= (v << 15) & 0xefc60000;
        v ^ (v >> 18)
    }
    pub(crate) fn normal<const N: usize>(&mut self) -> [f32; N] {
        assert!(N.is_multiple_of(16));
        let mut x = [0.; N];
        for pair in x.as_chunks_mut::<16>().0 {
            for u in pair.iter_mut() {
                *u = (self.next() & 0xffffff) as f32 / 16777216.;
            }
            for j in 0..8 {
                let radius = (-2. * (1. - pair[j]).ln()).sqrt();
                let angle = (std::f64::consts::TAU * f64::from(pair[j + 8])) as f32;
                pair[j] = radius * angle.cos();
                pair[j + 8] = radius * angle.sin();
            }
        }
        x
    }
    // V1 draws [64,4], then transposes to four rows of 64.
    pub fn patch(&mut self) -> Vec<f32> {
        let x = self.normal::<256>();
        (0..256).map(|i| x[i % 64 * 4 + i / 64]).collect()
    }
}
#[test]
fn mt19937_known_sequence() {
    let mut rng = Noise::new(5489);
    assert_eq!(
        [rng.next(), rng.next(), rng.next()],
        [3499211612, 581869302, 3890346734]
    );
}
