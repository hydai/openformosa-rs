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

/// Override FFN projections of the acoustic flow.
#[derive(Default, Debug, Clone, Copy, PartialEq, Eq)]
pub enum FlowOutputTile {
    #[default]
    Inherit,
    Tile16x16,
    Tile16x64,
    /// Use 32 rows only when the unpadded batch is a multiple of 32.
    Tile32x32,
    /// Reuse the short projection kernel above 512 rows as well.
    Long16x32,
    /// D86 per-request experiment. Both long products use the same 16-row extent.
    LongBoth16x32,
}

impl FlowOutputTile {
    // The long kernel shares the 16x32 pipeline. Short overrides instead
    // select a distinct pipeline when the Metal backend is constructed.
    pub(crate) fn validate_request(self, requested: Self) -> anyhow::Result<()> {
        anyhow::ensure!(
            self == requested
                || (self == Self::Long16x32
                    && matches!(requested, Self::Inherit | Self::LongBoth16x32)),
            "requested flow output tile incompatible with loaded model"
        );
        Ok(())
    }

    pub(crate) fn validate(self, flow: FlowOptions, tensor: bool) -> anyhow::Result<()> {
        flow.validate_projection(tensor)?;
        anyhow::ensure!(self != Self::LongBoth16x32, "request-only tile");
        anyhow::ensure!(
            self == Self::Inherit || flow.small_tiles,
            "--flow-out-tile requires --flow-tile 16x32"
        );
        Ok(())
    }

    #[cfg(any(target_os = "macos", test))]
    pub(crate) fn dimensions(self) -> Option<(usize, usize)> {
        match self {
            Self::Inherit | Self::Long16x32 | Self::LongBoth16x32 => None,
            Self::Tile16x16 => Some((16, 16)),
            Self::Tile16x64 => Some((16, 64)),
            Self::Tile32x32 => Some((32, 32)),
        }
    }

    pub(super) fn extend_projection(self, codec: bool, rows: usize, inner: usize) -> bool {
        !codec
            && (513..=2048).contains(&rows)
            && match self {
                Self::Long16x32 => inner == 4096,
                Self::LongBoth16x32 => matches!(inner, 1024 | 4096),
                _ => false,
            }
    }

    // The short first projection only populates rows rounded up to 16. A larger
    // tile may not read past that extent or be selected by padding alone.
    #[cfg(any(target_os = "macos", test))]
    pub(crate) fn for_rows(self, rows: usize) -> Option<(usize, usize)> {
        self.dimensions().filter(|&(height, _)| {
            (1..=512).contains(&rows) && (height == 16 || rows.is_multiple_of(height))
        })
    }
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
    pub output_dispatches: usize,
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
    fn only_the_long_output_can_fall_back_per_utterance() {
        use FlowOutputTile::*;
        let modes = [Inherit, Tile16x16, Tile16x64, Tile32x32, Long16x32];
        for loaded in modes {
            for request in modes {
                assert_eq!(
                    loaded.validate_request(request).is_ok(),
                    loaded == request || (loaded == Long16x32 && request == Inherit)
                );
            }
        }
    }

    #[test]
    fn long_input_needs_matching_output_and_never_enables_fusion() {
        use FlowOutputTile::*;
        let opt = FlowOptions {
            small_tiles: true,
            fuse_silu: true,
            ..Default::default()
        };
        assert!(LongBoth16x32.validate(opt, true).is_err());
        for loaded in [Inherit, Tile16x16, Tile16x64, Tile32x32, Long16x32] {
            assert_eq!(
                loaded.validate_request(LongBoth16x32).is_ok(),
                loaded == Long16x32
            );
        }
        for rows in 0usize..=2049 {
            for inner in [1024, 4096] {
                assert_eq!(
                    LongBoth16x32.extend_projection(false, rows, inner),
                    (513..=2048).contains(&rows)
                );
                assert!(!LongBoth16x32.extend_projection(true, rows, inner));
            }
            assert!(!LongBoth16x32.extend_projection(false, rows, 3072));
            if (513..=2048).contains(&rows) {
                assert!(!opt.small(false, rows));
                for mode in [Inherit, Long16x32, LongBoth16x32] {
                    let end = |k| {
                        rows.next_multiple_of(if mode.extend_projection(false, rows, k) {
                            16
                        } else {
                            64
                        })
                    };
                    assert!(end(1024) >= end(4096));
                }
            }
        }
    }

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
    fn output_override_requires_small_tensor_flow() {
        for tile in [
            FlowOutputTile::Tile16x16,
            FlowOutputTile::Tile16x64,
            FlowOutputTile::Tile32x32,
            FlowOutputTile::Long16x32,
        ] {
            for small_tiles in [true, false] {
                let flow = FlowOptions {
                    small_tiles,
                    ..Default::default()
                };
                assert!(tile.validate(flow, false).is_err());
                assert_eq!(tile.validate(flow, true).is_ok(), small_tiles);
            }
        }
        assert!(
            FlowOutputTile::Inherit
                .validate(FlowOptions::default(), false)
                .is_ok()
        );
    }

    #[test]
    fn output_tile_uses_active_rows_before_padding() {
        for rows in 0..=2048 {
            let short = (1..=512).contains(&rows);
            assert_eq!(FlowOutputTile::Inherit.for_rows(rows), None);
            assert_eq!(
                FlowOutputTile::Tile16x16.for_rows(rows),
                short.then_some((16, 16))
            );
            assert_eq!(
                FlowOutputTile::Tile16x64.for_rows(rows),
                short.then_some((16, 64))
            );
            let tile = FlowOutputTile::Tile32x32.for_rows(rows);
            assert_eq!(tile, (short && rows % 32 == 0).then_some((32, 32)));
            let height = tile.unwrap_or((16, 32)).0;
            assert_eq!(rows.div_ceil(height) * height, rows.next_multiple_of(16));
        }
    }

    #[test]
    fn long_output_excludes_codec_input_and_short_tiles() {
        for rows in 0..=2049 {
            let long = FlowOutputTile::Long16x32;
            assert_eq!(
                long.extend_projection(false, rows, 4096),
                (513..=2048).contains(&rows)
            );
            assert!(!long.extend_projection(true, rows, 4096));
            assert!(!long.extend_projection(false, rows, 1024));
            assert_eq!(long.for_rows(rows), None);
            for other in [
                FlowOutputTile::Inherit,
                FlowOutputTile::Tile16x16,
                FlowOutputTile::Tile16x64,
                FlowOutputTile::Tile32x32,
            ] {
                assert!(!other.extend_projection(false, rows, 4096));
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
