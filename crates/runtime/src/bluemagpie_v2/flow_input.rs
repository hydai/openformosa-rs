//! D96. Keep the staged and direct row kernels identical.
use super::D;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::time::Instant;

#[derive(Default, Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum InputPath {
    #[default]
    Copy,
    Rows,
    Direct,
}

#[derive(Default, Clone, Copy)]
pub(in crate::bluemagpie_v2) struct Probe {
    pub path: InputPath,
    pub audit: bool,
}

#[derive(Serialize)]
pub struct Parts {
    pub path: InputPath,
    pub elements: usize,
    pub copied_bytes: usize,
    pub embedding_ns: u64,
    pub projection_ns: u64,
    pub mix_ns: u64,
    pub copy_ns: u64,
}

impl Parts {
    pub(super) fn measure(
        path: InputPath,
        elements: usize,
        start: Instant,
        embedding: Instant,
        projection: Instant,
        mix: Instant,
        end: Instant,
    ) -> Self {
        let ns = |a: Instant, b: Instant| b.duration_since(a).as_nanos() as u64;
        Self {
            path,
            elements,
            copied_bytes: if path == InputPath::Direct {
                0
            } else {
                elements * 4
            },
            embedding_ns: ns(start, embedding),
            projection_ns: ns(embedding, projection),
            mix_ns: ns(projection, mix),
            copy_ns: ns(mix, end),
        }
    }
}

// Explicit fixed-width rows remove cycle() from the inner loop. The two
// CFG branches reuse the same projected latent, with different conditions.
#[inline(never)]
pub(super) fn rows(out: &mut [f32], input: &[f32], base: &[f32], emb: &[f32]) {
    let n = input.len();
    assert!(n > 0 && n.is_multiple_of(D));
    assert_eq!((out.len(), base.len(), emb.len()), (2 * n, 2 * n, D));
    let (pos, neg) = out.split_at_mut(n);
    let (a, b) = base.split_at(n);
    for i in (0..n).step_by(D) {
        let x = &input[i..i + D];
        let p = &mut pos[i..i + D];
        let q = &mut neg[i..i + D];
        let u = &a[i..i + D];
        let v = &b[i..i + D];
        for j in 0..D {
            p[j] = (x[j] + u[j]) + emb[j];
            q[j] = (x[j] + v[j]) + emb[j];
        }
    }
}

pub(super) fn digest(values: &[f32]) -> String {
    let mut hash = Sha256::new();
    for value in values {
        hash.update(value.to_le_bytes());
    }
    hash.finalize().iter().map(|b| format!("{b:02x}")).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops::Storage;

    fn fixture(n: usize) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
        let series = |count: usize, salt: usize| {
            (0..count)
                .map(|i| ((i * 137 + salt) % 10009) as f32 / 113.47 - 40.7)
                .collect::<Vec<_>>()
        };
        let x = series(n * D, 3);
        let base = series(2 * n * D, 985);
        let emb = series(D, 434);
        let reference = base
            .iter()
            .zip(x.iter().cycle())
            .enumerate()
            .map(|(i, (&b, &v))| v + b + emb[i % D])
            .collect();
        (x, base, emb, reference)
    }

    #[test]
    fn split_rows_match_flat_bits() {
        for n in [
            1, 2, 31, 32, 33, 93, 132, 288, 511, 512, 513, 602, 1023, 1024,
        ] {
            let (x, b, e, r) = fixture(n);
            let mut out = vec![f32::NAN; r.len()];
            rows(&mut out, &x, &b, &e);
            assert!(out.iter().zip(r).all(|(a, b)| a.to_bits() == b.to_bits()));
        }
        let mut cpu = std::cell::RefCell::new(vec![0.0_f32; 4]);
        assert!(cpu.fill_shared(4, |_| panic!("no CPU mapping")).is_err());
    }

    #[cfg(target_os = "macos")]
    #[test]
    #[ignore = "requires Metal and Metal 4 TensorOps"]
    fn metal_input_prefix() -> anyhow::Result<()> {
        use super::super::flow::{FlowOptions, FlowOutputTile};
        use crate::ops::{Engine, metal::Metal};
        for tensor in [false, true] {
            let engine = Metal::speech(tensor, FlowOptions::default(), FlowOutputTile::Inherit)?;
            let capacity = (2 * 1024 + 64) * D;
            let mut buf = engine.upload(vec![7.125; capacity])?;
            for bad in [0, capacity + 1, usize::MAX] {
                assert!(buf.fill_shared(bad, |_| panic!("bad range")).is_err());
            }
            for n in [1, 93, 288, 602, 132, 1024, 33] {
                let (x, b, e, r) = fixture(n);
                let count = r.len();
                let before = buf.read(count..capacity);
                buf.fill_shared(count, |p| rows(p, &x, &b, &e))?;
                assert_eq!(before, buf.read(count..capacity));
                assert!(
                    buf.read(0..count)
                        .iter()
                        .zip(r)
                        .all(|(a, b)| a.to_bits() == b.to_bits())
                );
            }
            eprintln!("tensor={tensor} 7 active prefixes, untouched padding, 3 invalid lengths OK");
        }
        Ok(())
    }
}
