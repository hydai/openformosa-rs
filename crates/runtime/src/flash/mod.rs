// Adapted from OpenFormosa BlackBear-Flash for Rust streaming and Metal. See adjacent NOTICE.
//! One-stage BlackBear-Flash, 16 kHz mono signed PCM, batch one.
mod frontend;
pub use frontend::{CAPACITY, CHUNK, Features, Frame, Frontend, MELS, SAMPLE_RATE};
pub const CLASSES: usize = 8192;
pub const REFERENCE: &str = include_str!("../../../../references/blackbear-flash.json");

mod network;
pub(crate) mod ops;
pub(crate) mod stack;
#[cfg(test)]
mod tests;
mod weights;

fn argmax(row: &[f32; CLASSES]) -> u32 {
    let mut best = 0;
    for i in 1..CLASSES {
        if row[i] > row[best] {
            best = i;
        }
    }
    best as u32
}
mod session;
pub use session::{Event, MetalOptions, Model, PreparedMetal, Session, Snapshot};
