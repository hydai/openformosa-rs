//! V2 acoustic flow controls. Do not instrument the timing network,
//! score encoder, speech decoder, or any other model.
use crate::ops::CommandProfile;
use serde::Serialize;

#[derive(Default, Debug, Clone, Copy, PartialEq, Eq)]
pub enum Profile {
    #[default]
    Off,
    /// Time the existing one-command-buffer-per-step schedule.
    Steps,
    /// GPU counters require a separate compute pass per dispatch.
    Stages,
}

#[derive(Default, Debug, Clone, Copy)]
pub struct FlowOptions {
    /// Use one SIMD group for short TensorOps FFN matrices only.
    pub small_tiles: bool,
    /// Combine the first 16x32 projection with its bias and SiLU.
    /// Requires small_tiles and TensorOps. Larger matrices still fall back.
    pub fuse_silu: bool,
    pub profile: Profile,
}

impl FlowOptions {
    pub(crate) fn validate_projection(self, tensor: bool) -> anyhow::Result<()> {
        anyhow::ensure!(
            !self.small_tiles || tensor,
            "16x32 flow requires --device tensor"
        );
        anyhow::ensure!(
            !self.fuse_silu || self.small_tiles,
            "--flow-fuse-silu requires --flow-tile 16x32"
        );
        Ok(())
    }

    pub(super) fn small(self, codec: bool, rows: usize) -> bool {
        self.small_tiles && !codec && rows <= 512
    }
}

#[derive(Serialize)]
pub struct Trace {
    pub frames: usize,
    pub setup_ms: f64,
    pub steps: Vec<Step>,
}

#[derive(Serialize)]
pub struct Step {
    pub input_ms: f64,
    pub fused_dispatches: usize,
    #[serde(flatten)]
    pub batch: CommandProfile,
    pub read_ms: f64,
    pub update_ms: f64,
    pub wall_ms: f64,
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn fusion_needs_explicit_small_tensor_path() {
        for small_tiles in [false, true] {
            for fuse_silu in [false, true] {
                let opt = FlowOptions {
                    small_tiles,
                    fuse_silu,
                    ..Default::default()
                };
                assert_eq!(
                    opt.validate_projection(true).is_ok(),
                    small_tiles || !fuse_silu
                );
                assert_eq!(
                    opt.validate_projection(false).is_ok(),
                    !small_tiles && !fuse_silu
                );
            }
        }
    }

    #[test]
    fn tile_selection_excludes_codec_and_long_projections() {
        let opt = FlowOptions {
            small_tiles: true,
            ..Default::default()
        };
        for rows in 1..=2048 {
            assert!(!FlowOptions::default().small(false, rows));
            assert!(!opt.small(true, rows));
            assert_eq!(opt.small(false, rows), rows <= 512);
            assert!(rows.next_multiple_of(16) <= rows.next_multiple_of(64));
        }
    }
}
