use super::{image::Prepared, ops::VisionOp as V, weights::Tables};
use crate::{
    HIDDEN, Timing,
    ops::{Encoder, Engine, Op, Storage},
};
use anyhow::{Result, ensure};
use std::collections::HashMap;

pub(super) struct Features {
    pub grid: Vec<f32>,
    pub visual: Vec<f32>,
    pub timing: Timing,
    #[cfg(test)]
    pub conv: Vec<f32>,
}

pub(super) trait Network {
    fn encode(&self, img: &Prepared) -> Result<Features>;
}

pub(super) struct Vision<E: Engine> {
    e: E,
    w: HashMap<String, E::Buffer>,
    gain: f32,
    sep: Vec<f32>,
    pub(super) vector_exp: bool,
}

// The stored convs use OIHW. The shared matmul consumes the flattened
// kernel as OHWI, with the 27-channel first patch padded to 32.
fn pack(k: &str, src: Vec<f32>) -> Vec<f32> {
    let (channels, area) = match k {
        "stem.0.weight" => (3, 9),
        "stem.3.weight" => (64, 9),
        "down1.1.weight" => (128, 4),
        "down2.1.weight" => (256, 4),
        _ if k.ends_with(".dw.weight") => (src.len() / 49, 49),
        _ => return src,
    };
    let stride = (channels * area).next_multiple_of(8);
    let mut out = vec![0.; src.len() / (channels * area) * stride];
    for (s, t) in src
        .chunks_exact(channels * area)
        .zip(out.chunks_exact_mut(stride))
    {
        for c in 0..channels {
            for j in 0..area {
                t[j * channels + c] = s[c * area + j];
            }
        }
    }
    out
}

fn angles(gh: usize, gw: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(gh * gw * 64);
    let freq: [f32; 16] = std::array::from_fn(|i| 100f32.powf(i as f32 / 16.).recip());
    for k in 0..gh * gw {
        for axis in [k / gw, k % gw] {
            for f in freq {
                let (s, c) = (axis as f32 * f).sin_cos();
                out.extend([c, s]);
            }
        }
    }
    out
}

fn accumulate(t: &mut Timing, other: Timing) {
    t.encode_ms += other.encode_ms;
    t.gpu_ms += other.gpu_ms;
    t.wait_ms += other.wait_ms;
    t.tensor_dispatches += other.tensor_dispatches;
}

fn linear<B>(cmd: &impl Encoder<B>, out: &B, x: &B, w: &B, rows: usize, inner: usize, cols: usize) {
    cmd.op(
        Op::Linear {
            rows,
            inner,
            cols,
            offset: 0,
        },
        &[out, x, w],
    );
}

impl<E: Engine> Vision<E> {
    pub(super) fn new(e: E, mut tables: Tables) -> Result<(Self, Tables)> {
        let mut w = HashMap::new();
        let gain = tables.remove("projector.gain").unwrap()[0];
        let sep = tables.remove("projector.row_sep").unwrap();
        let mut ctc = Tables::new();
        for (key, v) in tables {
            if let Some(name) = key.strip_prefix("ctc.") {
                ctc.insert(name.to_owned(), v);
            } else {
                let k = key.strip_prefix("encoder.").unwrap_or(&key);
                w.insert(k.to_owned(), e.upload(pack(k, v))?);
            }
        }
        Ok((
            Self {
                e,
                w,
                gain,
                sep,
                vector_exp: cfg!(target_os = "macos"),
            },
            ctc,
        ))
    }
    fn norm(
        &self,
        cmd: &impl Encoder<E::Buffer>,
        dst: &E::Buffer,
        x: &E::Buffer,
        key: &str,
        shape: [usize; 2],
        act: bool,
    ) {
        cmd.op(
            Op::Vision(V::Norm(shape[0], shape[1], act)),
            &[
                dst,
                x,
                &self.w[&format!("{key}.weight")],
                &self.w[&format!("{key}.bias")],
            ],
        );
    }
    fn conv(
        &self,
        input: &E::Buffer,
        hw: [usize; 2],
        index: usize,
        t: &mut Timing,
    ) -> Result<E::Buffer> {
        let (op, norm, d, k, cols) = [
            ("stem.0", "stem.1", 3, 3, 64),
            ("stem.3", "stem.4", 64, 3, 128),
            ("down1.1", "down1.0", 128, 2, 256),
            ("down2.1", "down2.0", 256, 2, 768),
        ][index];
        let [h, w] = hw;
        let rows = h * w / 4;
        let inner: usize = d * k * k;
        let inner = inner.next_multiple_of(8);
        let patches = self.e.zeros(rows * inner)?;
        let tmp = self.e.zeros(rows * cols)?;
        let normed = self.e.zeros(if k == 3 { rows * cols } else { h * w * d })?;
        let cmd = self.e.begin()?;
        let x = if k == 2 {
            self.norm(&cmd, &normed, input, norm, [h * w, d], false);
            &normed
        } else {
            input
        };
        cmd.op(Op::Vision(V::Patch(h, w, d, k)), &[&patches, x]);
        linear(
            &cmd,
            &tmp,
            &patches,
            &self.w[&format!("{op}.weight")],
            rows,
            inner,
            cols,
        );
        cmd.op(
            Op::Vision(V::Bias(rows, cols, false)),
            &[&tmp, &self.w[&format!("{op}.bias")]],
        );
        if k == 3 {
            self.norm(&cmd, &normed, &tmp, norm, [rows, cols], index == 0);
        }
        accumulate(t, cmd.finish()?);
        Ok(if k == 3 { normed } else { tmp })
    }

    fn stage(&self, x: &E::Buffer, hw: [usize; 2], stage: usize, t: &mut Timing) -> Result<()> {
        let [h, w] = hw;
        let n = h * w;
        let d = 64 << stage;
        let a = self.e.zeros(n * d)?;
        let b = self.e.zeros(n * d)?;
        let wide = self.e.zeros(n * d * 4)?;
        let cmd = self.e.begin()?;
        for i in 0..2 {
            let key = format!("stage{stage}.{i}");
            let get = |name: &str| &self.w[&format!("{key}.{name}")];
            cmd.op(
                Op::Vision(V::Depth(h, w, d)),
                &[&a, x, get("dw.weight"), get("dw.bias")],
            );
            self.norm(&cmd, &b, &a, &format!("{key}.norm"), [n, d], false);
            linear(&cmd, &wide, &b, get("fc1.weight"), n, d, d * 4);
            cmd.op(
                Op::Vision(V::Bias(n, d * 4, true)),
                &[&wide, get("fc1.bias")],
            );
            linear(&cmd, &a, &wide, get("fc2.weight"), n, d * 4, d);
            cmd.op(
                Op::Vision(V::Add(n, d)),
                &[x, &a, get("fc2.bias"), get("gamma")],
            );
        }
        accumulate(t, cmd.finish()?);
        Ok(())
    }

    fn transformer(&self, conv: &E::Buffer, img: &Prepared, t: &mut Timing) -> Result<E::Buffer> {
        let [gh, gw] = img.size.grid;
        let [vh, vw] = img.size.fitted.map(|s| s.div_ceil(16));
        let n = gh * gw;
        let padded = n.next_multiple_of(self.e.prefill_tile());
        let a = self.e.zeros(padded * 768)?;
        let b = self.e.zeros(padded * 768)?;
        let wide = self.e.zeros(padded * 3072)?;
        let rope = self.e.upload(angles(gh, gw))?;
        let cmd = self.e.begin()?;
        for i in 0..12 {
            let key = format!("blocks.{i}");
            let get = |name: &str| &self.w[&format!("{key}.{name}")];
            self.norm(&cmd, &a, conv, &format!("{key}.norm1"), [n, 768], false);
            linear(&cmd, &wide, &a, get("qkv.weight"), padded, 768, 2304);
            cmd.op(
                Op::Vision(V::Bias(n, 2304, false)),
                &[&wide, get("qkv.bias")],
            );
            cmd.op(Op::Vision(V::Rotate(n)), &[&wide, &rope]);
            cmd.op(
                Op::Vision(V::Attention(n, gw, vh, vw, self.vector_exp)),
                &[&a, &wide],
            );
            linear(&cmd, &b, &a, get("proj.weight"), padded, 768, 768);
            cmd.op(
                Op::Vision(V::Add(n, 768)),
                &[conv, &b, get("proj.bias"), get("g1")],
            );
            self.norm(&cmd, &a, conv, &format!("{key}.norm2"), [n, 768], false);
            linear(&cmd, &wide, &a, get("fc1.weight"), padded, 768, 3072);
            cmd.op(
                Op::Vision(V::Bias(n, 3072, true)),
                &[&wide, get("fc1.bias")],
            );
            linear(&cmd, &b, &wide, get("fc2.weight"), padded, 3072, 768);
            cmd.op(
                Op::Vision(V::Add(n, 768)),
                &[conv, &b, get("fc2.bias"), get("g2")],
            );
        }
        self.norm(&cmd, &a, conv, "norm", [n, 768], false);
        accumulate(t, cmd.finish()?);
        Ok(a)
    }

    fn project(&self, grid: &E::Buffer, [gh, gw]: [usize; 2], t: &mut Timing) -> Result<Vec<f32>> {
        let n = gh * gw / 4;
        let padded = n.next_multiple_of(self.e.prefill_tile());
        let merged = self.e.zeros(padded * 3072)?;
        let a = self.e.zeros(padded * HIDDEN)?;
        let b = self.e.zeros(padded * HIDDEN)?;
        let cmd = self.e.begin()?;
        cmd.op(Op::Vision(V::Patch(gh, gw, 768, 2)), &[&merged, grid]);
        linear(
            &cmd,
            &a,
            &merged,
            &self.w["projector.fc1.weight"],
            padded,
            3072,
            HIDDEN,
        );
        cmd.op(
            Op::Vision(V::Bias(n, HIDDEN, true)),
            &[&a, &self.w["projector.fc1.bias"]],
        );
        linear(
            &cmd,
            &b,
            &a,
            &self.w["projector.fc2.weight"],
            padded,
            HIDDEN,
            HIDDEN,
        );
        cmd.op(
            Op::Vision(V::Bias(n, HIDDEN, false)),
            &[&b, &self.w["projector.fc2.bias"]],
        );
        accumulate(t, cmd.finish()?);
        let mut visual = Vec::with_capacity((n + gh / 2) * HIDDEN);
        for (i, row) in b
            .read(0..n * HIDDEN)
            .as_chunks::<HIDDEN>()
            .0
            .iter()
            .enumerate()
        {
            let inv = (row.iter().map(|v| v * v).sum::<f32>() / HIDDEN as f32 + 1e-6)
                .sqrt()
                .recip();
            visual.extend(row.iter().map(|x| x * inv * self.gain));
            if (i + 1) % (gw / 2) == 0 {
                visual.extend_from_slice(&self.sep)
            }
        }
        Ok(visual)
    }
}

impl<E: Engine> Network for Vision<E> {
    fn encode(&self, img: &Prepared) -> Result<Features> {
        let mut timing = Timing::default();
        let mut x = self.e.upload(img.pixels.clone())?;
        let mut hw = img.size.padded;
        for i in 0..4 {
            x = self.conv(&x, hw, i, &mut timing)?;
            hw = hw.map(|n| n / 2);
            if i == 1 || i == 2 {
                self.stage(&x, hw, i, &mut timing)?;
            }
        }
        let n = hw[0] * hw[1] * 768;
        #[cfg(test)]
        let conv = x.read(0..n);
        let features = self.transformer(&x, img, &mut timing)?;
        let visual = self.project(&features, hw, &mut timing)?;
        let grid = features.read(0..n);
        ensure!(
            grid.iter().chain(&visual).all(|v| v.is_finite()),
            "nonfinite visual token"
        );
        Ok(Features {
            grid,
            visual,
            timing,
            #[cfg(test)]
            conv,
        })
    }
}
