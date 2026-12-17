//! FP32 activation functions for the pinned arm64 CPU model.
//! Two-float exponential and quotient based on SLEEF. See vendor/audioseal/NOTICE.md.

#[derive(Clone, Copy)]
struct Pair(f32, f32);

impl Pair {
    #[inline(always)]
    fn add(self, b: Self) -> Self {
        let sum = self.0 + b.0;
        let z = sum - self.0;
        let err = (self.0 - (sum - z)) + (b.0 - z);
        Self(sum, err + (self.1 + b.1))
    }
    #[inline(always)]
    fn add_smaller(self, b: Self) -> Self {
        let sum = self.0 + b.0;
        Self(sum, ((self.0 - sum) + b.0) + self.1 + b.1)
    }
    #[inline(always)]
    fn mul(self, b: Self) -> Self {
        let hi = self.0 * b.0;
        let lo = self.0.mul_add(b.0, -hi);
        Self(hi, self.0.mul_add(b.1, self.1.mul_add(b.0, lo)))
    }
    #[inline(always)]
    fn reciprocal_error(self, inv: f32) -> f32 {
        (-self.1).mul_add(inv, (-self.0).mul_add(inv, 1.))
    }
    #[inline(always)]
    fn div(self, b: Self) -> f32 {
        let inv = b.0.recip();
        let q = self.0 * inv;
        let r = self.1.mul_add(inv, self.0.mul_add(inv, -q));
        q + q.mul_add(b.reciprocal_error(inv), r)
    }
}

// Inputs are limited by the saturation thresholds of ELU and tanh.
#[inline(always)]
fn exp_pair(x: f32) -> Pair {
    let q = (x * std::f32::consts::LOG2_E).round_ties_even();
    let r = Pair(x, 0.)
        .add(Pair(-0.693_145_75 * q, 0.))
        .add(Pair(-1.428_606_8e-6 * q, 0.));
    let u = 0.000_198_096_02_f32
        .mul_add(r.0, 0.001_394_256_5)
        .mul_add(r.0, 0.008_333_457)
        .mul_add(r.0, 0.041_666_374);
    let p = r
        .mul(Pair(u, 0.))
        .add(Pair(f32::from_bits(0x3e2a_aaaa), 0.));
    let p = r.mul(p).add(Pair(0.5, 0.));
    let hi = r.0 * r.0;
    let square = Pair(hi, (2. * r.0).mul_add(r.1, r.0.mul_add(r.0, -hi)));
    let t = Pair(1., 0.).add_smaller(r.add(square.mul(p)));
    let scale = f32::from_bits(((q as i32 + 127) as u32) << 23);
    Pair(t.0 * scale, t.1 * scale)
}

#[inline(always)]
pub(super) fn elu(x: f32) -> f32 {
    if x >= 0. {
        return x;
    }
    if x < -16.635_532 {
        return -1.;
    }
    let Pair(hi, lo) = exp_pair(x).add(Pair(-1., 0.));
    hi + lo
}
#[inline(always)]
pub(super) fn tanh(x: f32) -> f32 {
    if x.abs() > 8.664_34 {
        return 1f32.copysign(x);
    }
    let e = exp_pair(x.abs());
    let inv = e.0.recip();
    let r = Pair(inv, inv * e.reciprocal_error(inv));
    e.add_smaller(Pair(-r.0, -r.1))
        .div(e.add_smaller(r))
        .copysign(x)
}
