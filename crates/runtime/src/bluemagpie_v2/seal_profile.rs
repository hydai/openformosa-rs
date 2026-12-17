//! Optional serial wall intervals for a single complete AudioSeal application.
//! Inner operation counters overlap their enclosing stages. Never add them
//! to the stage sum or include any samples or activations in the receipt.
use serde::Serialize;
use std::time::Instant;

#[derive(Debug, Serialize)]
pub struct SealStage {
    pub name: String,
    pub ms: f64,
}

#[derive(Default, Debug, Serialize)]
pub struct SealDetail {
    pub blocks: Vec<Residual>,
    pub residual_elu_ms: f64,
    pub residual_conv_ms: f64,
    pub lstm_input_ms: f64,
    pub lstm_hidden_ms: f64,
    pub lstm_gates_ms: f64,
}

#[derive(Default, Debug, Serialize)]
pub struct Conv {
    pub bias_ms: f64,
    pub columns_ms: f64,
    pub fused_ms: f64,
    pub gemm_ms: f64,
}

#[derive(Default, Debug, Serialize)]
pub struct Residual {
    pub channels: usize,
    pub width: usize,
    pub copy_ms: f64,
    pub input_elu_ms: f64,
    pub middle_elu_ms: f64,
    pub three: Conv,
    pub one: Conv,
    pub add_ms: f64,
}

#[derive(Default, Debug, Serialize)]
pub struct SealProfile {
    pub stages: Vec<SealStage>,
    pub detail: SealDetail,
    /// Time in generator.apply outside the instrumented worker stages.
    pub other_ms: f64,
}

impl SealProfile {
    pub(super) fn stage(&mut self, name: &str, last: &mut Instant) {
        let now = Instant::now();
        let ms = (now - *last).as_secs_f64() * 1000.;
        self.stages.push(SealStage {
            name: name.to_owned(),
            ms,
        });
        *last = now;
    }

    pub(crate) fn finish(&mut self, total_ms: f64) {
        self.other_ms = total_ms - self.stages.iter().map(|s| s.ms).sum::<f64>();
    }
}

#[inline]
pub(super) fn measure<T>(counter: Option<&mut f64>, work: impl FnOnce() -> T) -> T {
    let Some(ms) = counter else { return work() };
    let start = Instant::now();
    let result = work();
    *ms += start.elapsed().as_secs_f64() * 1000.;
    result
}
