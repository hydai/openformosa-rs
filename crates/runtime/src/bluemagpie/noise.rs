//! FP32 noise for the pinned BlueMagpie models. Device selection for
//! inference is independent of the requested random stream.
use anyhow::Result;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum TtsRng {
    /// Original MT19937 and Box-Muller stream on every backend.
    #[default]
    Cpu,
    /// V1 matches PyTorch 2.15 MPS, V2 matches 2.11 MPS. Requires Metal.
    Mps,
}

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
}

pub(super) enum Patches {
    Cpu(Box<Noise>),
    Mps(Vec<f32>),
}

impl Patches {
    pub(super) fn new(rng: TtsRng, seed: u32, limit: usize) -> Result<Self> {
        match rng {
            TtsRng::Cpu => Ok(Self::Cpu(Box::new(Noise::new(seed)))),
            // One dispatch per chunk. The stop head still determines how
            // many of the bounded, consecutive patches get consumed.
            TtsRng::Mps => Ok(Self::Mps(mps_patches(seed, limit)?)),
        }
    }

    pub(super) fn patch(&mut self, step: usize) -> Vec<f32> {
        let next;
        let x = match self {
            Self::Cpu(rng) => {
                next = rng.normal::<256>();
                &next[..]
            }
            Self::Mps(draws) => &draws[step * 256..][..256],
        };
        // V1 draws [64,4], then transposes to four rows of 64.
        (0..256).map(|i| x[i % 64 * 4 + i / 64]).collect()
    }
}

#[cfg(target_os = "macos")]
unsafe extern "C" {
    fn magpie_v1_normal(
        source: *const std::ffi::c_char,
        seed: u32,
        out: *mut f32,
        count: usize,
    ) -> bool;
    fn magpie_v2_normal(words: *const u32, out: *mut f32, count: usize) -> bool;
}

const UNAVAILABLE: &str = "MPS noise requires macOS 15+ and a working Metal device";

#[cfg(target_os = "macos")]
fn mps_patches(seed: u32, limit: usize) -> Result<Vec<f32>> {
    let mut out = vec![0.; limit * 256];
    const SOURCE: &str = concat!(include_str!("noise.metal"), "\0");
    // SAFETY: static NUL-terminated shader, synchronous write of count floats.
    anyhow::ensure!(
        unsafe { magpie_v1_normal(SOURCE.as_ptr().cast(), seed, out.as_mut_ptr(), out.len()) },
        "V1 Metal normal draw failed. {UNAVAILABLE}"
    );
    Ok(out)
}

#[cfg(not(target_os = "macos"))]
fn mps_patches(_: u32, _: usize) -> Result<Vec<f32>> {
    anyhow::bail!(UNAVAILABLE)
}

// V2 uses the first Philox4x32-10 block as the counter for MPSGraph.
// A fresh generator is seeded independently for the voice and each chunk.
#[cfg(any(target_os = "macos", test))]
fn graph_state(seed: u64) -> [u32; 7] {
    let (lo, hi) = (seed as u32, (seed >> 32) as u32);
    let (mut k0, mut k1) = (lo, hi);
    let [mut a, mut b, mut c, mut d] = [0u32; 4];
    for _ in 0..10 {
        let x = u64::from(a) * 0xd251_1f53;
        let y = u64::from(c) * 0xcd9e_8d57;
        (a, b) = ((y >> 32) as u32 ^ b ^ k0, y as u32);
        (c, d) = ((x >> 32) as u32 ^ d ^ k1, x as u32);
        k0 = k0.wrapping_add(0x9e37_79b9);
        k1 = k1.wrapping_add(0xbb67_ae85);
    }
    [1, a, b, c, d, lo, hi]
}

#[cfg(target_os = "macos")]
pub(crate) fn mps_v2(seed: u64, out: &mut [f32]) -> Result<()> {
    let state = graph_state(seed);
    // SAFETY: the graph copies seven words and completes the FP32 read
    // into the caller's slice before returning.
    anyhow::ensure!(
        unsafe { magpie_v2_normal(state.as_ptr(), out.as_mut_ptr(), out.len()) },
        "V2 MPSGraph normal draw failed. {UNAVAILABLE}"
    );
    Ok(())
}

#[cfg(not(target_os = "macos"))]
pub(crate) fn mps_v2(_: u64, _: &mut [f32]) -> Result<()> {
    anyhow::bail!(UNAVAILABLE)
}

#[cfg(all(test, target_os = "macos"))]
pub(crate) fn fixtures(model: &str, stage: &str) -> Vec<serde_json::Value> {
    let all: serde_json::Value =
        serde_json::from_str(include_str!("../../../../references/bluemagpie-mps.json")).unwrap();
    let cases = all[model][stage].as_array().unwrap();
    assert!(!cases.is_empty());
    cases.clone()
}

#[cfg(target_os = "macos")]
#[test]
#[ignore = "requires Metal, no model files"]
fn mps_rng_v1_contiguous_patches() -> Result<()> {
    for row in fixtures("v1", "patches") {
        let n = row["count"].as_u64().unwrap() as usize / 256;
        let mut draws = Patches::new(TtsRng::Mps, row["seed"].as_u64().unwrap() as u32, n)?;
        let mut bytes = Vec::new();
        for step in 0..n {
            let patch = draws.patch(step);
            for i in 0..256 {
                bytes.extend(patch[i % 4 * 64 + i / 4].to_le_bytes());
            }
        }
        assert_eq!(crate::sha256(&bytes), row["sha256"], "{row}");
    }
    Ok(())
}

#[cfg(not(target_os = "macos"))]
#[test]
fn mps_rng_never_falls_back_to_cpu() {
    assert!(Patches::new(TtsRng::Mps, 0, 1).is_err());
    assert!(mps_v2(0, &mut [0.; 192]).is_err());
}

#[test]
fn v2_graph_state_uses_both_seed_words() {
    assert_eq!(
        graph_state(17),
        [1, 1755825667, 2949938165, 1015672177, 115196817, 17, 0]
    );
    assert_eq!(
        graph_state((1 << 32) + 17),
        [1, 3362319532, 1130700494, 4042288705, 3686593571, 17, 1]
    );
}

#[test]
fn mt19937_known_sequence() {
    let mut rng = Noise::new(5489);
    assert_eq!(
        [rng.next(), rng.next(), rng.next()],
        [3499211612, 581869302, 3890346734]
    );
}
