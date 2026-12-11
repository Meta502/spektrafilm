//! Device-only overlap-save FFT diffusion for arbitrary output rectangles.
//!
//! For a tile `T = [x0,x1) × [y0,y1)` and odd PSF radius `r`, define
//! `E = [x0-r,x1+r) × [y0-r,y1+r)`. The shader samples `E` at global image
//! coordinates, applying scipy-style symmetric-edge reflection to the **whole**
//! image. It does not reflect-pad E a second time. For `tw=x1-x0`, `th=y1-y0`:
//!
//! ```text
//! ew = tw + 2r, eh = th + 2r, k = 2r + 1
//! fw = next_power_of_two(ew + k - 1) = next_power_of_two(tw + 4r)
//! fh = next_power_of_two(eh + k - 1) = next_power_of_two(th + 4r)
//! ```
//!
//! All tiles in one plan use the largest selected `fw/fh`, so a single device-
//! built, transformed PSF can be reused even for short edge tiles. Kernel tap
//! `(x,y)` is stored at `(x-r,y-r) mod (fw,fh)`. After pointwise multiplication
//! and an unnormalised inverse FFT, output `(tx,ty)` is read at inverse index
//! `(tx+r,ty+r)` and multiplied by `1/(fw*fh)`. This is the same alignment as
//! `convolve_same_reflect`: input `E[tx+2r-kx]` is exactly source coordinate
//! `reflect(x0+tx+r-kx)` before convolution. Only the final selected RGB
//! output is read back. Unsupported sizes are rejected before allocation;
//! there is no Gaussian or CPU-convolution fallback.

use std::sync::Arc;

use ash::vk;
use spektrafilm::error::{Error, Result};
use spektrafilm::model::diffusion::{diffusion_filter_halo_px, diffusion_filter_scatter};
use spektrafilm::params::DiffusionFilterParams;
use spektrafilm::RgbImage;

use super::diffusion_fused::{
    dispatch_fused_columns, dispatch_fused_rows, fused_dimensions_supported, fused_operation_count,
    fused_source_side_after_axis, global_line_dimensions_supported, hierarchical_axis_enabled,
};
use crate::context::{GpuBuffer, GpuContext, Kernel, UniformArena};
use crate::graph::{ComputeGraph, ExecutionReport};

const DIFFUSION_TILED_SHADER: &str = include_str!("diffusion_tiled.wgsl");
const DIFFUSION_TILED_BINDING_COUNT: usize = 6;
const TILED_DIFFUSION_TOLERANCE: f64 = 1e-5;
const MIB: u64 = 1024 * 1024;

const OP_PSF_ROWS: u32 = 0;
const OP_FFT_ROWS: u32 = 1;
const OP_FFT_COLUMNS: u32 = 2;
const OP_MULTIPLY: u32 = 3;
const OP_CROP: u32 = 4;
const OP_INPUT_SETUP: u32 = 5;
const OP_BYPASS: u32 = 6;
const OP_PSF_TOTALS: u32 = 7;
const OP_PSF_NORMALIZE: u32 = 8;
const OP_PSF_FORWARD_ROWS: u32 = 9;
const OP_PSF_FORWARD_COLUMNS: u32 = 10;
const OP_REAL_INPUT_SETUP: u32 = 11;
const OP_REAL_FORWARD_EXPAND: u32 = 12;
const OP_REAL_INVERSE_PACK: u32 = 13;
const OP_REAL_B_PSF_HALF_SPECTRUM: u32 = 14;

#[repr(C)]
#[derive(Clone, Copy, Default, bytemuck::Pod, bytemuck::Zeroable)]
struct DiffusionParams {
    image: [u32; 4],
    fft: [u32; 4],
    control: [u32; 4],
    scales: [f32; 4],
    knobs0: [f32; 4],
    knobs1: [f32; 4],
    expanded: [i32; 4],
    tile: [u32; 4],
    destination: [u32; 4],
}
const _: () = assert!(std::mem::size_of::<DiffusionParams>() == 144);

/// Half-open global source rectangle `[x0,x1) × [y0,y1)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct DiffusionTile {
    pub x0: usize,
    pub y0: usize,
    pub x1: usize,
    pub y1: usize,
}

impl DiffusionTile {
    pub(super) fn new(x0: usize, y0: usize, x1: usize, y1: usize) -> Self {
        Self { x0, y0, x1, y1 }
    }

    pub(super) fn width(self) -> usize {
        self.x1 - self.x0
    }

    pub(super) fn height(self) -> usize {
        self.y1 - self.y0
    }
}

/// Destination layout for the tile sequence.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum DiffusionOutputLayout {
    /// Caller owns a whole-image RGB buffer. Tiles write at global `(x,y)`.
    WholeImage,
    /// Caller owns a packed RGB buffer. Each tile is row-major and tiles are
    /// concatenated in request order, without per-tile padding.
    PackedTiles,
}

#[derive(Clone, Copy, Debug)]
struct PlannedTile {
    tile: DiffusionTile,
    expanded_x: i32,
    expanded_y: i32,
    expanded_width: usize,
    expanded_height: usize,
    destination_base: usize,
    destination_stride: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct PsfCacheKey {
    family: u32,
    radius: usize,
    fft_width: usize,
    fft_height: usize,
    pixel_size: u32,
    spatial_scale: u32,
    halo_warmth: u32,
    knobs0: [u32; 4],
    knobs1: [u32; 2],
    real_b_half_spectrum: bool,
}

/// Fully checked scalar plan. Creating one performs no Vulkan allocation.
#[derive(Clone, Debug)]
pub(super) struct DiffusionTiledPlan {
    pub width: usize,
    pub height: usize,
    pub radius: usize,
    pub fft_width: usize,
    pub fft_height: usize,
    /// Number of `vec2<f32>` values in each of the three scratch buffers.
    pub complex_values: usize,
    /// Bytes in one single-channel complex scratch plane.
    pub complex_bytes: u64,
    /// The unified real-B fallback selected this plan with an expanded bounded
    /// FFT budget. This changes validation, not allowing arbitrary callers to
    /// bypass their ordinary per-buffer cap.
    pub expanded_per_buffer_budget: bool,
    /// Total bytes in signal A/B and one complete three-channel PSF entry.
    pub workspace_bytes: u64,
    pub full_flat_workspace_bytes: u64,
    pub source_values: usize,
    pub output_values: usize,
    pub output_layout: DiffusionOutputLayout,
    family: u32,
    scatter: f64,
    pixel_size: f32,
    spatial_scale: f32,
    halo_warmth: f32,
    knobs0: [f32; 4],
    knobs1: [f32; 4],
    active: bool,
    pub(super) fft_execution: DiffusionFftExecution,
    log_width: u32,
    log_height: u32,
    tiles: Vec<PlannedTile>,
}

fn invalid(message: impl Into<String>) -> Error {
    Error::InvalidParameter(message.into())
}

fn unsupported(message: impl Into<String>) -> Error {
    Error::Unsupported(message.into())
}

fn family_id(name: &str) -> Option<u32> {
    match name {
        "glimmerglass" => Some(0),
        "black_pro_mist" => Some(1),
        "pro_mist" => Some(2),
        "cinebloom" => Some(3),
        _ => None,
    }
}

fn checked_image_values(width: usize, height: usize) -> Result<usize> {
    width
        .checked_mul(height)
        .and_then(|value| value.checked_mul(3))
        .ok_or_else(|| unsupported("tiled diffusion RGB dimensions overflow"))
}

fn bytes_for_values(values: usize) -> Result<u64> {
    (values as u64)
        .checked_mul(std::mem::size_of::<f32>() as u64)
        .ok_or_else(|| unsupported("tiled diffusion RGB byte count overflow"))
}

impl DiffusionTiledPlan {
    pub(super) fn new(
        width: usize,
        height: usize,
        p: &DiffusionFilterParams,
        pixel_size_um: f64,
        requested_tiles: &[DiffusionTile],
        output_layout: DiffusionOutputLayout,
    ) -> Result<Self> {
        if width == 0 || height == 0 {
            return Err(invalid("tiled diffusion input has zero width or height"));
        }
        if requested_tiles.is_empty() {
            return Err(invalid("tiled diffusion needs at least one output tile"));
        }
        if width > i32::MAX as usize / 2 || height > i32::MAX as usize / 2 {
            return Err(unsupported(
                "whole-image reflection period exceeds signed 32-bit addressing",
            ));
        }
        let source_values = checked_image_values(width, height)?;
        if source_values > u32::MAX as usize {
            return Err(unsupported(
                "whole-image RGB source exceeds shader u32 indexing",
            ));
        }

        for &tile in requested_tiles {
            if tile.x0 >= tile.x1 || tile.y0 >= tile.y1 || tile.x1 > width || tile.y1 > height {
                return Err(invalid(format!(
                    "invalid diffusion tile [{},{}) × [{},{}) for {}x{} image",
                    tile.x0, tile.x1, tile.y0, tile.y1, width, height
                )));
            }
        }

        let active = p.active && p.strength > 0.0 && p.spatial_scale > 0.0;
        let family = if active {
            family_id(&p.filter_family).ok_or_else(|| {
                unsupported(format!(
                    "unknown diffusion family {:?}; refusing Gaussian or CPU fallback",
                    p.filter_family
                ))
            })?
        } else {
            0
        };
        let scatter = if active {
            diffusion_filter_scatter(p.strength, &p.filter_family)
        } else {
            0.0
        };
        if active && (!pixel_size_um.is_finite() || pixel_size_um <= 0.0) {
            return Err(invalid(format!(
                "diffusion pixel size must be finite and positive, got {pixel_size_um}"
            )));
        }
        let radius = if active {
            diffusion_filter_halo_px(p, pixel_size_um, width, height)
        } else {
            0
        };
        if active && (radius == 0 || scatter <= 0.0) {
            return Err(invalid(
                "active diffusion must have a nonzero PSF and scatter fraction",
            ));
        }
        if radius > i32::MAX as usize {
            return Err(unsupported("diffusion radius exceeds signed addressing"));
        }

        let mut output_values = match output_layout {
            DiffusionOutputLayout::WholeImage => source_values,
            DiffusionOutputLayout::PackedTiles => 0,
        };
        let mut tiles = Vec::with_capacity(requested_tiles.len());
        let mut fft_width = 1usize;
        let mut fft_height = 1usize;
        for &tile in requested_tiles {
            let tile_width = tile.width();
            let tile_height = tile.height();
            let (expanded_width, expanded_height, tile_fft_width, tile_fft_height) = if active {
                let padding = radius
                    .checked_mul(2)
                    .ok_or_else(|| unsupported("diffusion halo size overflow"))?;
                let expanded_width = tile_width
                    .checked_add(padding)
                    .ok_or_else(|| unsupported("expanded diffusion tile width overflow"))?;
                let expanded_height = tile_height
                    .checked_add(padding)
                    .ok_or_else(|| unsupported("expanded diffusion tile height overflow"))?;
                let kernel_size = padding
                    .checked_add(1)
                    .ok_or_else(|| unsupported("diffusion kernel size overflow"))?;
                let linear_width = expanded_width
                    .checked_add(kernel_size - 1)
                    .ok_or_else(|| unsupported("linear diffusion width overflow"))?;
                let linear_height = expanded_height
                    .checked_add(kernel_size - 1)
                    .ok_or_else(|| unsupported("linear diffusion height overflow"))?;
                let tile_fft_width = linear_width
                    .checked_next_power_of_two()
                    .ok_or_else(|| unsupported("diffusion FFT width overflow"))?;
                let tile_fft_height = linear_height
                    .checked_next_power_of_two()
                    .ok_or_else(|| unsupported("diffusion FFT height overflow"))?;
                if expanded_width > i32::MAX as usize || expanded_height > i32::MAX as usize {
                    return Err(unsupported(
                        "expanded tile dimensions exceed signed shader addressing",
                    ));
                }
                (
                    expanded_width,
                    expanded_height,
                    tile_fft_width,
                    tile_fft_height,
                )
            } else {
                (tile_width, tile_height, 1, 1)
            };
            fft_width = fft_width.max(tile_fft_width);
            fft_height = fft_height.max(tile_fft_height);

            let expanded_x = tile.x0 as isize - radius as isize;
            let expanded_y = tile.y0 as isize - radius as isize;
            let right = expanded_x + expanded_width as isize;
            let bottom = expanded_y + expanded_height as isize;
            if expanded_x < i32::MIN as isize
                || expanded_y < i32::MIN as isize
                || right > i32::MAX as isize
                || bottom > i32::MAX as isize
            {
                return Err(unsupported(
                    "expanded tile coordinates exceed signed shader addressing",
                ));
            }

            let (destination_base, destination_stride) = match output_layout {
                DiffusionOutputLayout::WholeImage => (
                    tile.y0
                        .checked_mul(width)
                        .and_then(|value| value.checked_add(tile.x0))
                        .ok_or_else(|| unsupported("whole-image destination offset overflow"))?,
                    width,
                ),
                DiffusionOutputLayout::PackedTiles => {
                    let base = output_values / 3;
                    output_values = output_values
                        .checked_add(checked_image_values(tile_width, tile_height)?)
                        .ok_or_else(|| unsupported("packed tile output size overflow"))?;
                    (base, tile_width)
                }
            };
            tiles.push(PlannedTile {
                tile,
                expanded_x: expanded_x as i32,
                expanded_y: expanded_y as i32,
                expanded_width,
                expanded_height,
                destination_base,
                destination_stride,
            });
        }

        if output_values > u32::MAX as usize {
            return Err(unsupported(
                "diffusion destination exceeds shader u32 indexing",
            ));
        }
        if let Some(last) = tiles.last() {
            let destination_end = last.destination_base.checked_add(
                last.destination_stride
                    .checked_mul(last.tile.height().saturating_sub(1))
                    .and_then(|value| value.checked_add(last.tile.width()))
                    .ok_or_else(|| unsupported("destination tile extent overflow"))?,
            );
            if destination_end
                .and_then(|value| value.checked_mul(3))
                .is_none_or(|value| value > u32::MAX as usize)
            {
                return Err(unsupported("destination tile exceeds u32 indexing"));
            }
        }

        // One channel owns the transform at any point in the graph. Workspace
        // is shared across RGB channels and only that channel's data is resident.
        let plane_values = fft_width
            .checked_mul(fft_height)
            .ok_or_else(|| unsupported("diffusion FFT plane size overflow"))?;
        if active
            && (fft_width > i32::MAX as usize
                || fft_height > i32::MAX as usize
                || plane_values > u32::MAX as usize
                || fft_width.checked_mul(3).is_none()
                || fft_height.checked_mul(3).is_none()
                || fft_width * 3 > u32::MAX as usize
                || fft_height * 3 > u32::MAX as usize)
        {
            return Err(unsupported(
                "diffusion FFT dimensions exceed shader dispatch or indexing limits",
            ));
        }
        let complex_bytes = (plane_values as u64)
            .checked_mul(2 * std::mem::size_of::<f32>() as u64)
            .ok_or_else(|| unsupported("diffusion complex byte size overflow"))?;
        let workspace_bytes = if active {
            // Two frame-local signal planes and three immutable channel PSFs.
            // The bounded owner may retain one additional complete key.
            complex_bytes
                .checked_mul(5)
                .ok_or_else(|| unsupported("diffusion workspace byte size overflow"))?
        } else {
            0
        };
        let full_flat_workspace_bytes = if active {
            let flat_width = width
                .checked_add(4 * radius)
                .and_then(|value| value.checked_next_power_of_two())
                .ok_or_else(|| unsupported("flat diffusion FFT width overflow"))?;
            let flat_height = height
                .checked_add(4 * radius)
                .and_then(|value| value.checked_next_power_of_two())
                .ok_or_else(|| unsupported("flat diffusion FFT height overflow"))?;
            (flat_width as u64)
                .checked_mul(flat_height as u64)
                .and_then(|value| value.checked_mul(3 * 2 * 4 * 4))
                .ok_or_else(|| unsupported("flat diffusion workspace overflow"))?
        } else {
            0
        };
        let log_width = fft_width.trailing_zeros();
        let log_height = fft_height.trailing_zeros();
        let knobs0 = [
            p.core_intensity as f32,
            p.halo_intensity as f32,
            p.bloom_intensity as f32,
            p.core_size as f32,
        ];
        let knobs1 = [p.halo_size as f32, p.bloom_size as f32, 0.0, 0.0];
        Ok(Self {
            width,
            height,
            radius,
            fft_width,
            fft_height,
            complex_values: plane_values,
            complex_bytes,
            expanded_per_buffer_budget: false,
            workspace_bytes,
            full_flat_workspace_bytes,
            source_values,
            output_values,
            output_layout,
            family,
            scatter,
            pixel_size: pixel_size_um as f32,
            spatial_scale: p.spatial_scale as f32,
            halo_warmth: p.halo_warmth as f32,
            knobs0,
            knobs1,
            active,
            fft_execution: DiffusionFftExecution::from_debug_override(),
            log_width,
            log_height,
            tiles,
        })
    }

    #[cfg(test)]
    pub(super) fn tile_count(&self) -> usize {
        self.tiles.len()
    }

    pub fn source_bytes(&self) -> u64 {
        bytes_for_values(self.source_values).expect("checked source byte count")
    }

    pub fn output_bytes(&self) -> u64 {
        bytes_for_values(self.output_values).expect("checked output byte count")
    }

    /// Exact fresh-workspace operation count for the validated global-stage path.
    pub fn maximum_operation_count(&self) -> usize {
        if self.active {
            // Per channel: three setup phases and a separate PSF forward FFT.
            // The final forward stage writes the immutable cache directly.
            3 * (3 + (self.log_width + self.log_height) as usize)
                + self.tiles.len() * 3 * (2 * (self.log_width + self.log_height) as usize + 3)
        } else {
            self.tiles.len() * 3
        }
    }

    /// Select fused accounting only when its kernel is available, the plan
    /// permits line-parallel execution, and every axis passes the selected
    /// adapter's explicit resource preflight.
    pub fn maximum_operation_count_with_fused(
        &self,
        context: &GpuContext,
        fused_kernel_available: bool,
    ) -> usize {
        if self.active && fused_kernel_available && self.fft_execution.allows_line_parallel() {
            if let Some(operations) =
                fused_operation_count(context, self.fft_width, self.fft_height, self.tiles.len())
            {
                return operations;
            }
        }
        self.maximum_operation_count()
    }

    /// Check all caller and scratch allocations before any Vulkan object is made.
    pub fn validate_memory(&self, per_buffer_limit: u64, aggregate_limit: u64) -> Result<()> {
        let total = self
            .workspace_bytes
            .checked_add(self.source_bytes())
            .and_then(|value| value.checked_add(self.output_bytes()))
            .ok_or_else(|| unsupported("tiled diffusion aggregate allocation overflow"))?;
        if (self.active && self.complex_bytes > per_buffer_limit) || total > aggregate_limit {
            return Err(unsupported(format!(
                "tiled diffusion needs {} bytes per complex buffer and {} bytes including source/output; limits are {} and {}",
                self.complex_bytes, total, per_buffer_limit, aggregate_limit
            )));
        }
        Ok(())
    }

    /// PSF-only preparation needs transform scratch, not caller image planes.
    pub fn validate_psf_memory(&self, per_buffer_limit: u64, aggregate_limit: u64) -> Result<()> {
        if self.complex_bytes > per_buffer_limit || self.workspace_bytes > aggregate_limit {
            return Err(unsupported(format!(
                "PSF-only diffusion needs {} bytes per complex buffer and {} bytes total; limits are {} and {}",
                self.complex_bytes, self.workspace_bytes, per_buffer_limit, aggregate_limit
            )));
        }
        Ok(())
    }

    fn psf_key(&self, real_b_half_spectrum: bool) -> PsfCacheKey {
        PsfCacheKey {
            family: self.family,
            radius: self.radius,
            fft_width: self.fft_width,
            fft_height: self.fft_height,
            pixel_size: self.pixel_size.to_bits(),
            spatial_scale: self.spatial_scale.to_bits(),
            halo_warmth: self.halo_warmth.to_bits(),
            knobs0: self.knobs0.map(f32::to_bits),
            knobs1: [self.knobs1[0].to_bits(), self.knobs1[1].to_bits()],
            real_b_half_spectrum,
        }
    }

    fn params(&self, tile: &PlannedTile, pass: DiffusionPass) -> DiffusionParams {
        DiffusionParams {
            image: [
                self.width as u32,
                self.height as u32,
                self.radius as u32,
                pass.operation,
            ],
            fft: [
                self.fft_width as u32,
                self.fft_height as u32,
                pass.half_span,
                pass.source_side,
            ],
            control: [
                u32::from(pass.inverse),
                self.family,
                u32::from(pass.cache_psf),
                0,
            ],
            scales: [
                self.pixel_size,
                self.spatial_scale,
                self.scatter as f32,
                self.halo_warmth,
            ],
            knobs0: self.knobs0,
            knobs1: self.knobs1,
            expanded: [
                tile.expanded_x,
                tile.expanded_y,
                tile.expanded_width as i32,
                tile.expanded_height as i32,
            ],
            tile: [
                tile.tile.width() as u32,
                tile.tile.height() as u32,
                tile.tile.x0 as u32,
                tile.tile.y0 as u32,
            ],
            destination: [
                tile.destination_stride as u32,
                tile.destination_base as u32,
                0,
                0,
            ],
        }
    }
}

/// Default bounded-halo tile choice. The 256-pixel nominal extent keeps setup
/// overhead reasonable; shrinking near the 1024 FFT boundary avoids rounding a
/// large-radius tile to a 2048 transform merely because of its output extent.
/// The resulting plan is still checked against actual device limits.
pub(super) fn suggested_diffusion_tile_size(radius: usize) -> (usize, usize) {
    let available = 1024usize.saturating_sub(radius.saturating_mul(4));
    let extent = available.clamp(1, 256);
    (extent, extent)
}

pub(super) fn covering_diffusion_tiles(
    width: usize,
    height: usize,
    tile_width: usize,
    tile_height: usize,
) -> Result<Vec<DiffusionTile>> {
    if tile_width == 0 || tile_height == 0 {
        return Err(invalid("diffusion tile dimensions must be nonzero"));
    }
    let mut tiles = Vec::new();
    let mut y0 = 0usize;
    while y0 < height {
        let y1 = y0.saturating_add(tile_height).min(height);
        let mut x0 = 0usize;
        while x0 < width {
            let x1 = x0.saturating_add(tile_width).min(width);
            tiles.push(DiffusionTile::new(x0, y0, x1, y1));
            x0 = x1;
        }
        y0 = y1;
    }
    Ok(tiles)
}

/// Crate-internal FFT-axis execution choice. Channel packing and every non-FFT
/// diffusion stage remain independent of this selection.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) enum DiffusionFftExecution {
    /// Preserve the current supported-device selection of fused, hierarchical,
    /// whole-line, or original global-stage Stockham recording.
    #[default]
    Automatic,
    /// Record the original global Stockham stage for every large and small axis,
    /// even when a fused, hierarchical, or whole-line kernel is available.
    GlobalStages,
}

impl DiffusionFftExecution {
    fn from_debug_override() -> Self {
        if std::env::var_os("SPEKTRAFILM_DIFFUSION_GLOBAL_STAGES").is_some_and(|value| value == "1")
        {
            Self::GlobalStages
        } else {
            Self::Automatic
        }
    }

    pub(super) fn for_packed_support(self, packed_supported: bool) -> Self {
        if self == Self::Automatic && !packed_supported {
            Self::GlobalStages
        } else {
            self
        }
    }

    fn allows_line_parallel(self) -> bool {
        self == Self::Automatic
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum DiffusionChannelPacking {
    /// One real channel in each complex signal plane (the reference schedule).
    Scalar,
    /// R is real and G imaginary in one complex transform; B remains scalar.
    /// The pointwise operation recovers both real spectra before applying their
    /// independent complete PSFs, then recombines them for the inverse transform.
    RgPair,
    /// Packed R+G plus a half-spectrum real transform for B.
    RgPairRealB,
}

impl DiffusionChannelPacking {
    fn packs_rg(self) -> bool {
        matches!(self, Self::RgPair | Self::RgPairRealB)
    }
}

#[derive(Clone, Copy)]
struct DiffusionPass {
    operation: u32,
    half_span: u32,
    source_side: u32,
    inverse: bool,
    cache_psf: bool,
    real_b: bool,
    fft_width_override: u32,
}

fn pass(
    operation: u32,
    half_span: u32,
    source_side: u32,
    inverse: bool,
    cache_psf: bool,
) -> DiffusionPass {
    DiffusionPass {
        operation,
        half_span,
        source_side,
        inverse,
        cache_psf,
        real_b: false,
        fft_width_override: 0,
    }
}

fn real_b_pass(
    operation: u32,
    half_span: u32,
    source_side: u32,
    inverse: bool,
    fft_width: usize,
) -> DiffusionPass {
    DiffusionPass {
        operation,
        half_span,
        source_side,
        inverse,
        cache_psf: false,
        real_b: true,
        fft_width_override: fft_width as u32,
    }
}

const MAX_CACHED_PSF_KEYS: usize = 2;

struct CachedPsf {
    key: PsfCacheKey,
    channel_planes: [Arc<GpuBuffer>; 3],
    rg_pair: Arc<GpuBuffer>,
    bytes: u64,
}

/// Bounded transformed-PSF storage owned by one prepared device recipe. The
/// outer prepared cache supplies device/recipe identity; each key adds the exact
/// diffusion parameters and FFT geometry. Input images and signal scratch never
/// enter this cache. At most camera and enlarger entries are retained in LRU order.
#[derive(Default)]
pub(super) struct DiffusionPsfCache {
    context_identity: usize,
    entries: Vec<CachedPsf>,
    byte_limit: Option<u64>,
}

impl DiffusionPsfCache {
    fn with_byte_limit(mut self, byte_limit: u64) -> Self {
        self.byte_limit = Some(byte_limit);
        self
    }

    fn select(
        &mut self,
        context: &GpuContext,
        key: PsfCacheKey,
        complex_bytes: u64,
    ) -> Result<(bool, [Arc<GpuBuffer>; 3], Arc<GpuBuffer>)> {
        let identity = context as *const GpuContext as usize;
        if identity != self.context_identity {
            self.entries.clear();
            self.context_identity = identity;
        }
        if let Some(index) = self.entries.iter().position(|entry| entry.key == key) {
            let entry = self.entries.remove(index);
            let channel_planes = entry.channel_planes.clone();
            let rg_pair = entry.rg_pair.clone();
            self.entries.push(entry);
            return Ok((false, channel_planes, rg_pair));
        }

        let b_bytes = if key.real_b_half_spectrum {
            (key.fft_width as u64 / 2 + 1)
                .checked_mul(key.fft_height as u64)
                .and_then(|values| values.checked_mul(2 * std::mem::size_of::<f32>() as u64))
                .ok_or_else(|| unsupported("real-B PSF half-spectrum size overflow"))?
        } else {
            complex_bytes
        };
        let (cache_bytes, pair_bytes, plane_bytes) = if key.real_b_half_spectrum {
            let pair_bytes = b_bytes
                .checked_mul(2)
                .ok_or_else(|| unsupported("paired compact PSF allocation overflow"))?;
            let cache_bytes = pair_bytes
                .checked_add(b_bytes)
                .ok_or_else(|| unsupported("compact PSF cache allocation overflow"))?;
            (cache_bytes, pair_bytes, b_bytes)
        } else {
            let pair_bytes = complex_bytes
                .checked_mul(2)
                .ok_or_else(|| unsupported("packed PSF allocation overflow"))?;
            let cache_bytes = pair_bytes
                .checked_add(b_bytes)
                .ok_or_else(|| unsupported("diffusion PSF cache allocation overflow"))?;
            (cache_bytes, pair_bytes, complex_bytes)
        };
        let byte_limit = self
            .byte_limit
            .unwrap_or_else(|| context.max_live_bytes() / 4);
        // Drop old owners before allocating the replacement; otherwise a full
        // two-key cache plus the incoming key creates a third-key memory peak.
        while !self.entries.is_empty()
            && (self.entries.len() >= MAX_CACHED_PSF_KEYS
                || self
                    .entries
                    .iter()
                    .map(|entry| entry.bytes)
                    .sum::<u64>()
                    .saturating_add(cache_bytes)
                    > byte_limit)
        {
            self.entries.remove(0);
        }
        let retain = cache_bytes <= byte_limit;
        let storage = allocate_workspace_buffer(context, cache_bytes)?;
        let channel_planes = [
            storage.subview(0, plane_bytes)?,
            storage.subview(plane_bytes, plane_bytes)?,
            storage.subview(pair_bytes, b_bytes)?,
        ];
        let rg_pair = storage.subview(0, pair_bytes)?;
        if retain {
            self.entries.push(CachedPsf {
                key,
                channel_planes: channel_planes.clone(),
                rg_pair: rg_pair.clone(),
                bytes: cache_bytes,
            });
        }
        Ok((true, channel_planes, rg_pair))
    }

    pub(super) fn clear(&mut self) {
        self.entries.clear();
    }
}

/// Reusable frame-local signal workspace. It belongs to one `GpuContext` and
/// must not be mutated again until any previously submitted graph has finished.
#[derive(Default)]
pub(super) struct DiffusionTiledWorkspace {
    context_identity: usize,
    complex_values: usize,
    buffers: Option<[Arc<GpuBuffer>; 2]>,
}

impl DiffusionTiledWorkspace {
    pub(super) fn ensure(&mut self, context: &GpuContext, required_values: usize) -> Result<()> {
        let identity = context as *const GpuContext as usize;
        if self.context_identity == identity
            && self.complex_values >= required_values
            && self.buffers.is_some()
        {
            return Ok(());
        }
        let bytes = (required_values as u64)
            .checked_mul(2 * std::mem::size_of::<f32>() as u64)
            .ok_or_else(|| unsupported("diffusion scratch allocation overflow"))?;
        // A larger replacement must not briefly retain four signal planes.
        self.buffers = None;
        self.complex_values = 0;
        let buffers = [
            allocate_workspace_buffer(context, bytes)?,
            allocate_workspace_buffer(context, bytes)?,
        ];
        self.context_identity = identity;
        self.complex_values = required_values;
        self.buffers = Some(buffers);
        Ok(())
    }
}

fn allocate_buffer(context: &GpuContext, bytes: u64) -> Result<Arc<GpuBuffer>> {
    Ok(Arc::new(context.buffer(
        bytes.max(4),
        vk::BufferUsageFlags::STORAGE_BUFFER,
    )?))
}

fn allocate_workspace_buffer(context: &GpuContext, bytes: u64) -> Result<Arc<GpuBuffer>> {
    let size = bytes.max(4);
    let usage = vk::BufferUsageFlags::STORAGE_BUFFER;
    let buffer =
        if std::env::var_os("SPEKTRAFILM_GPU_DEVICE_LOCAL").is_none_or(|value| value != "0") {
            context.device_buffer(size, usage)?
        } else {
            context.buffer(size, usage)?
        };
    Ok(Arc::new(buffer))
}

fn uniform_stride(context: &GpuContext) -> u64 {
    let size = std::mem::size_of::<DiffusionParams>() as u64;
    let alignment = context.uniform_buffer_offset_alignment();
    size.next_multiple_of(alignment)
}

fn paired_psf_range_supported_with_limit(complex_bytes: u64, limit: u64) -> bool {
    complex_bytes
        .checked_mul(2)
        .is_some_and(|pair_bytes| pair_bytes <= limit)
}

/// The packed signal path needs one descriptor to span the existing R and G
/// transformed PSFs. Devices with a smaller range keep the validated scalar GPU
/// schedule; they never fall back to CPU rendering.
pub(super) fn packed_diffusion_supported(context: &GpuContext, plan: &DiffusionTiledPlan) -> bool {
    paired_psf_range_supported_with_limit(plan.complex_bytes, context.max_buffer_size())
}

pub(super) fn real_b_diffusion_supported(plan: &DiffusionTiledPlan) -> bool {
    plan.fft_width >= 2 && plan.fft_width.is_power_of_two()
}

/// Build the six-binding Vulkan 1.1 kernel used by [`record_diffusion_tiled`].
pub(super) fn diffusion_tiled_kernel(context: &GpuContext) -> Result<Kernel> {
    Kernel::new_conforming(
        context,
        "reference-diffusion-tiled-overlap-save",
        DIFFUSION_TILED_SHADER,
        DIFFUSION_TILED_BINDING_COUNT,
    )
}

/// Record a complete tile sequence into an existing graph. `source` is always
/// the caller-owned interleaved whole-image RGB buffer. `destination` follows
/// `plan.output_layout`; its required size is `plan.output_bytes()`. The six
/// shader bindings are params, source, destination, signal A/B and PSF cache.
/// Every appended dispatch is ordered by `ComputeGraph`'s existing barriers.
#[allow(clippy::too_many_arguments)] // Mirrors the six-binding kernel ABI plus graph/workspace owners.
pub(super) fn record_diffusion_tiled(
    context: &GpuContext,
    graph: &mut ComputeGraph<'_>,
    kernel: &Kernel,
    fused_kernel: Option<&Kernel>,
    workspace: &mut DiffusionTiledWorkspace,
    psf_cache: &mut DiffusionPsfCache,
    plan: &DiffusionTiledPlan,
    source: &Arc<GpuBuffer>,
    destination: &Arc<GpuBuffer>,
) -> Result<usize> {
    record_diffusion_tiled_impl(
        context,
        graph,
        kernel,
        fused_kernel,
        workspace,
        psf_cache,
        plan,
        source,
        destination,
        DiffusionChannelPacking::Scalar,
        false,
    )
}

/// Paired-real-channel schedule. All transforms retain the full complex FFT
/// geometry and f32 arithmetic; only R/G signal packing changes.
#[allow(clippy::too_many_arguments)]
pub(super) fn record_diffusion_tiled_packed(
    context: &GpuContext,
    graph: &mut ComputeGraph<'_>,
    kernel: &Kernel,
    fused_kernel: Option<&Kernel>,
    workspace: &mut DiffusionTiledWorkspace,
    psf_cache: &mut DiffusionPsfCache,
    plan: &DiffusionTiledPlan,
    source: &Arc<GpuBuffer>,
    destination: &Arc<GpuBuffer>,
) -> Result<usize> {
    record_diffusion_tiled_impl(
        context,
        graph,
        kernel,
        fused_kernel,
        workspace,
        psf_cache,
        plan,
        source,
        destination,
        DiffusionChannelPacking::RgPair,
        false,
    )
}

/// Packed R+G plus a full real-input B transform. One half-spectrum complex
/// column plane is retained; no PSF tap or convolution frequency is truncated.
#[allow(clippy::too_many_arguments)]
pub(super) fn record_diffusion_tiled_real_b(
    context: &GpuContext,
    graph: &mut ComputeGraph<'_>,
    kernel: &Kernel,
    fused_kernel: Option<&Kernel>,
    workspace: &mut DiffusionTiledWorkspace,
    psf_cache: &mut DiffusionPsfCache,
    plan: &DiffusionTiledPlan,
    source: &Arc<GpuBuffer>,
    destination: &Arc<GpuBuffer>,
) -> Result<usize> {
    record_diffusion_tiled_impl(
        context,
        graph,
        kernel,
        fused_kernel,
        workspace,
        psf_cache,
        plan,
        source,
        destination,
        DiffusionChannelPacking::RgPairRealB,
        false,
    )
}

/// Record only complete camera/enlarger transformed PSFs, with valid but unread
/// source/destination bindings. A cache hit returns zero without scratch setup.
#[allow(clippy::too_many_arguments)]
pub(super) fn record_transformed_psfs(
    context: &GpuContext,
    graph: &mut ComputeGraph<'_>,
    kernel: &Kernel,
    fused_kernel: Option<&Kernel>,
    workspace: &mut DiffusionTiledWorkspace,
    psf_cache: &mut DiffusionPsfCache,
    plan: &DiffusionTiledPlan,
    source: &Arc<GpuBuffer>,
    destination: &Arc<GpuBuffer>,
) -> Result<usize> {
    record_diffusion_tiled_impl(
        context,
        graph,
        kernel,
        fused_kernel,
        workspace,
        psf_cache,
        plan,
        source,
        destination,
        DiffusionChannelPacking::Scalar,
        true,
    )
}

#[allow(clippy::too_many_arguments)]
fn record_real_b_fft_axis<F>(
    dispatch: &mut F,
    graph: &mut ComputeGraph<'_>,
    channel: u32,
    tile: &PlannedTile,
    operation: u32,
    dimension: usize,
    lines: usize,
    fft_width: usize,
    inverse: bool,
    use_line_parallel: bool,
    source_side: &mut u32,
) -> Result<()>
where
    F: FnMut(u32, &PlannedTile, DiffusionPass, (usize, usize), &mut ComputeGraph<'_>) -> Result<()>,
{
    if dimension <= 1 {
        return Ok(());
    }
    let stages = dimension.trailing_zeros();
    if use_line_parallel {
        dispatch(
            channel,
            tile,
            real_b_pass(operation, 0, *source_side, inverse, fft_width),
            (dimension / 2, lines),
            graph,
        )?;
        *source_side = fused_source_side_after_axis(*source_side, dimension);
        return Ok(());
    }
    for stage in 0..stages {
        dispatch(
            channel,
            tile,
            real_b_pass(
                operation,
                ((dimension / 2) >> stage) as u32,
                *source_side,
                inverse,
                fft_width,
            ),
            (dimension / 2, lines),
            graph,
        )?;
        *source_side ^= 1;
    }
    Ok(())
}

fn diffusion_per_buffer_limit(context: &GpuContext, plan: &DiffusionTiledPlan) -> u64 {
    if plan.expanded_per_buffer_budget {
        (context.max_live_bytes() / 4).min(context.max_buffer_size())
    } else {
        context.max_band_bytes()
    }
}

#[allow(clippy::too_many_arguments)]
fn record_diffusion_tiled_impl(
    context: &GpuContext,
    graph: &mut ComputeGraph<'_>,
    kernel: &Kernel,
    fused_kernel: Option<&Kernel>,
    workspace: &mut DiffusionTiledWorkspace,
    psf_cache: &mut DiffusionPsfCache,
    plan: &DiffusionTiledPlan,
    source: &Arc<GpuBuffer>,
    destination: &Arc<GpuBuffer>,
    packing: DiffusionChannelPacking,
    psf_only: bool,
) -> Result<usize> {
    if psf_only && !plan.active {
        return Err(invalid("PSF-only diffusion requires an active filter"));
    }
    // Apply the same descriptor-derived execution policy to production frames,
    // focused differentials, and PSF-only prewarm recordings. Clone only scalar/
    // tile metadata; all large device buffers remain shared and unmodified.
    let plan = &DiffusionTiledPlan {
        fft_execution: plan
            .fft_execution
            .for_packed_support(packed_diffusion_supported(context, plan)),
        ..plan.clone()
    };
    // Preserve acceptance of every scalar-supported plan before considering the
    // optional paired descriptor. Unsupported sizes still reject before any
    // graph-owned allocation or CPU fallback.
    if psf_only {
        plan.validate_psf_memory(
            diffusion_per_buffer_limit(context, plan),
            context.max_live_bytes(),
        )?;
    } else {
        plan.validate_memory(
            diffusion_per_buffer_limit(context, plan),
            context.max_live_bytes(),
        )?;
    }
    if packing == DiffusionChannelPacking::RgPair
        && plan.active
        && !packed_diffusion_supported(context, plan)
    {
        let pair_bytes = plan.complex_bytes.saturating_mul(2);
        let limit = context.max_buffer_size();
        return Err(unsupported(format!(
            "paired diffusion needs a {pair_bytes}-byte two-PSF descriptor range; device allows {limit}"
        )));
    }
    if packing == DiffusionChannelPacking::RgPairRealB
        && plan.active
        && !real_b_diffusion_supported(plan)
    {
        return Err(unsupported(
            "real-B diffusion needs a power-of-two FFT width of at least two",
        ));
    }
    if Arc::ptr_eq(source, destination) {
        return Err(invalid(
            "diffusion source and destination buffers must differ",
        ));
    }
    if !psf_only && (source.size < plan.source_bytes() || destination.size < plan.output_bytes()) {
        return Err(invalid(format!(
            "diffusion caller buffers are too small: source {}/{} and destination {}/{} bytes",
            source.size,
            plan.source_bytes(),
            destination.size,
            plan.output_bytes()
        )));
    }
    let use_line_parallel = plan.active
        && plan.fft_execution.allows_line_parallel()
        && fused_kernel.is_some()
        && (fused_dimensions_supported(context, plan.fft_width, plan.fft_height)
            || global_line_dimensions_supported(context, plan.fft_width, plan.fft_height));
    let operation_count = if packing.packs_rg() && plan.active {
        let psf_operations = 3 * (3 + (plan.log_width + plan.log_height) as usize);
        psf_operations
            + plan.tiles.len()
                * if use_line_parallel {
                    7 + if packing == DiffusionChannelPacking::RgPairRealB {
                        5 + 2 * usize::from(plan.fft_width > 2)
                            + 2 * usize::from(plan.fft_height > 1)
                    } else {
                        7
                    }
                } else {
                    2 * (3 + 2 * (plan.log_width + plan.log_height) as usize)
                }
    } else {
        plan.maximum_operation_count_with_fused(context, fused_kernel.is_some())
    } + 3 * usize::from(
        plan.active
            && packing == DiffusionChannelPacking::RgPairRealB
            && std::env::var_os("SPEKTRAFILM_DIFFUSION_REAL_B_PSF")
                .is_none_or(|value| value != "0"),
    );
    let initial_operations = graph.operation_count();
    let real_b_half_psf = packing == DiffusionChannelPacking::RgPairRealB
        && std::env::var_os("SPEKTRAFILM_DIFFUSION_REAL_B_PSF").is_none_or(|value| value != "0");
    let key = plan.psf_key(real_b_half_psf);
    let (build_psf, psf_planes, rg_psf_pair) = if plan.active {
        psf_cache.select(context, key, plan.complex_bytes)?
    } else {
        let placeholder = allocate_buffer(context, 3 * 2 * std::mem::size_of::<f32>() as u64)?;
        (
            false,
            [
                placeholder.clone(),
                placeholder.clone(),
                placeholder.clone(),
            ],
            placeholder,
        )
    };
    if psf_only && !build_psf {
        return Ok(0);
    }
    let scratch_values = if plan.active {
        plan.complex_values
    } else {
        // Unused bindings still need valid Vulkan buffers for exact bypass.
        3
    };
    workspace.ensure(context, scratch_values)?;
    let buffers = workspace
        .buffers
        .as_ref()
        .expect("workspace ensure installs buffers")
        .clone();
    let [signal_a, signal_b] = &buffers;
    let arena_bytes = uniform_stride(context)
        .checked_mul(operation_count as u64)
        .ok_or_else(|| unsupported("diffusion uniform arena size overflow"))?;
    let mut parameters = UniformArena::new(context, arena_bytes)?;
    let mut dispatch = |channel: u32,
                        tile: &PlannedTile,
                        diffusion_pass: DiffusionPass,
                        dimensions: (usize, usize),
                        graph: &mut ComputeGraph<'_>|
     -> Result<()> {
        let mut value = plan.params(tile, diffusion_pass);
        value.knobs1[2] = if real_b_half_psf { 1.0 } else { 0.0 };
        value.destination[2] = channel;
        let packed_signal = packing.packs_rg()
            && channel == 0
            && matches!(
                diffusion_pass.operation,
                OP_INPUT_SETUP | OP_FFT_ROWS | OP_FFT_COLUMNS | OP_MULTIPLY | OP_CROP
            );
        value.control[3] = if diffusion_pass.real_b {
            value.fft[0] = diffusion_pass.fft_width_override;
            value.destination[3] = plan.fft_width as u32;
            2
        } else {
            u32::from(packed_signal)
        };
        let long_axis = match diffusion_pass.operation {
            OP_FFT_ROWS | OP_PSF_FORWARD_ROWS => Some(value.fft[0] as usize),
            OP_FFT_COLUMNS | OP_PSF_FORWARD_COLUMNS => Some(value.fft[1] as usize),
            _ => None,
        };
        if use_line_parallel && long_axis.is_some_and(|n| n > 2048 && !hierarchical_axis_enabled(n))
        {
            // Roll back to the previous single-dispatch global-line shader.
            value.fft[2] = 2;
        }
        if use_line_parallel
            && real_b_half_psf
            && diffusion_pass.cache_psf
            && long_axis.is_some_and(hierarchical_axis_enabled)
        {
            // Compact real-B setup binds psf_cache to signal_a for its temporary
            // full spectrum. A hierarchical final phase reads signal_a through
            // transposed cross-workgroup indices, so direct cache writes would
            // alias unread inputs. Finish in signal_b; the compact copy below
            // consumes that side after the graph barrier.
            value.control[2] = 0;
        }
        let first_parameters = parameters.push(&value)?;
        let psf_cache = if real_b_half_psf
            && matches!(
                diffusion_pass.operation,
                OP_PSF_ROWS
                    | OP_PSF_TOTALS
                    | OP_PSF_NORMALIZE
                    | OP_PSF_FORWARD_ROWS
                    | OP_PSF_FORWARD_COLUMNS
            ) {
            // The full per-pixel B transform needs the existing ping-pong
            // scratch, not a third full-size cached plane. Keep its unique
            // half-spectrum separately in the compact cache entry below.
            signal_a
        } else if packed_signal && diffusion_pass.operation == OP_MULTIPLY {
            &rg_psf_pair
        } else {
            &psf_planes[channel as usize]
        };
        let fused_operation = use_line_parallel
            && matches!(
                diffusion_pass.operation,
                OP_FFT_ROWS | OP_FFT_COLUMNS | OP_PSF_FORWARD_ROWS | OP_PSF_FORWARD_COLUMNS
            );
        if fused_operation {
            let fused_kernel = fused_kernel.expect("fused mode requires its kernel");
            let bindings = (
                &first_parameters,
                source,
                destination,
                signal_a,
                signal_b,
                psf_cache,
            );
            match diffusion_pass.operation {
                OP_FFT_ROWS | OP_PSF_FORWARD_ROWS => dispatch_fused_rows(
                    graph,
                    fused_kernel,
                    bindings.0,
                    bindings.1,
                    bindings.2,
                    bindings.3,
                    bindings.4,
                    bindings.5,
                    value.fft[0] as usize,
                    plan.fft_height,
                    value.fft[2],
                ),
                OP_FFT_COLUMNS | OP_PSF_FORWARD_COLUMNS => dispatch_fused_columns(
                    graph,
                    fused_kernel,
                    bindings.0,
                    bindings.1,
                    bindings.2,
                    bindings.3,
                    bindings.4,
                    bindings.5,
                    value.fft[0] as usize,
                    plan.fft_height,
                    value.fft[2],
                ),
                _ => unreachable!("fused dispatch accepts only FFT axes"),
            }?;
        }
        if fused_operation && long_axis.is_some_and(hierarchical_axis_enabled) {
            let fused_kernel = fused_kernel.expect("hierarchical mode requires its kernel");
            let mut second = value;
            second.fft[2] = 1;
            second.fft[3] ^= 1;
            let second_parameters = parameters.push(&second)?;
            match diffusion_pass.operation {
                OP_FFT_ROWS | OP_PSF_FORWARD_ROWS => dispatch_fused_rows(
                    graph,
                    fused_kernel,
                    &second_parameters,
                    source,
                    destination,
                    signal_a,
                    signal_b,
                    psf_cache,
                    second.fft[0] as usize,
                    plan.fft_height,
                    1,
                )?,
                OP_FFT_COLUMNS | OP_PSF_FORWARD_COLUMNS => dispatch_fused_columns(
                    graph,
                    fused_kernel,
                    &second_parameters,
                    source,
                    destination,
                    signal_a,
                    signal_b,
                    psf_cache,
                    second.fft[0] as usize,
                    plan.fft_height,
                    1,
                )?,
                _ => unreachable!("hierarchical dispatch accepts only FFT axes"),
            }
        }
        if !fused_operation {
            graph.dispatch(
                kernel,
                &[
                    &first_parameters,
                    source,
                    destination,
                    signal_a,
                    signal_b,
                    psf_cache,
                ],
                dimensions.0,
                dimensions.1,
            )?;
        }
        Ok(())
    };

    if !plan.active {
        for tile in &plan.tiles {
            for channel in 0..3u32 {
                dispatch(
                    channel,
                    tile,
                    pass(OP_BYPASS, 0, 0, false, false),
                    (tile.tile.width(), tile.tile.height()),
                    graph,
                )?;
            }
        }
        return Ok(graph.operation_count() - initial_operations);
    }

    if std::env::var_os("SPEKTRAFILM_GPU_TRACE").is_some() {
        eprintln!(
            "[diffusion-tiled] image={}x{} radius={} fft={}x{} tiles={} packing={} mode={} psf={} max_ops={} workspace_mib={:.2}",
            plan.width,
            plan.height,
            plan.radius,
            plan.fft_width,
            plan.fft_height,
            plan.tiles.len(),
            match packing {
                DiffusionChannelPacking::RgPairRealB => "rg+b-real",
                DiffusionChannelPacking::RgPair => "rg+b",
                DiffusionChannelPacking::Scalar => "scalar",
            },
            if !use_line_parallel {
                "global-stages"
            } else if hierarchical_axis_enabled(plan.fft_width)
                || hierarchical_axis_enabled(plan.fft_height)
            {
                "four-step"
            } else if fused_dimensions_supported(context, plan.fft_width, plan.fft_height) {
                "fused"
            } else {
                "global-line"
            },
            if build_psf { "build" } else { "hit" },
            operation_count,
            plan.workspace_bytes as f64 / MIB as f64,
        );
    }
    for channel in 0..3u32 {
        if build_psf {
            let kernel_size = 2 * plan.radius + 1;
            dispatch(
                channel,
                &plan.tiles[0],
                pass(OP_PSF_ROWS, 0, 0, false, false),
                (1, plan.fft_height),
                graph,
            )?;
            dispatch(
                channel,
                &plan.tiles[0],
                pass(OP_PSF_TOTALS, 0, 0, false, false),
                (1, 1),
                graph,
            )?;
            dispatch(
                channel,
                &plan.tiles[0],
                pass(OP_PSF_NORMALIZE, 0, 0, false, false),
                (kernel_size, kernel_size),
                graph,
            )?;
        }
        if build_psf {
            let total_stages = plan.log_width + plan.log_height;
            let mut forward_stage = 0u32;
            let mut source_side = 0u32;
            for (operation, stages, dimension, lines) in [
                (OP_FFT_ROWS, plan.log_width, plan.fft_width, plan.fft_height),
                (
                    OP_FFT_COLUMNS,
                    plan.log_height,
                    plan.fft_height,
                    plan.fft_width,
                ),
            ] {
                let forward = if operation == OP_FFT_ROWS {
                    OP_PSF_FORWARD_ROWS
                } else {
                    OP_PSF_FORWARD_COLUMNS
                };
                if use_line_parallel {
                    dispatch(
                        channel,
                        &plan.tiles[0],
                        pass(forward, 0, source_side, false, operation == OP_FFT_COLUMNS),
                        (dimension / 2, lines),
                        graph,
                    )?;
                    source_side = fused_source_side_after_axis(source_side, dimension);
                    continue;
                }
                for stage in 0..stages {
                    forward_stage += 1;
                    dispatch(
                        channel,
                        &plan.tiles[0],
                        pass(
                            forward,
                            ((dimension / 2) >> stage) as u32,
                            source_side,
                            false,
                            forward_stage == total_stages,
                        ),
                        (dimension / 2, lines),
                        graph,
                    )?;
                    source_side ^= 1;
                }
            }
            if !use_line_parallel {
                debug_assert_eq!(forward_stage, total_stages);
            }
        }

        if build_psf && real_b_half_psf {
            let spectrum_width = plan.fft_width / 2 + 1;
            let full_psf_side =
                u32::from(use_line_parallel && hierarchical_axis_enabled(plan.fft_height));
            dispatch(
                channel,
                &plan.tiles[0],
                real_b_pass(
                    OP_REAL_B_PSF_HALF_SPECTRUM,
                    0,
                    full_psf_side,
                    false,
                    plan.fft_width,
                ),
                (spectrum_width, plan.fft_height),
                graph,
            )?;
        }

        if psf_only {
            continue;
        }
        // In paired mode channel zero waits until the next outer iteration has
        // built G's complete transformed PSF. That iteration processes R+jG as
        // one signal; channel two uses either real-B or the ordinary scalar path.
        if packing.packs_rg() && channel == 0 {
            continue;
        }
        let channel = if packing.packs_rg() && channel == 1 {
            0
        } else {
            channel
        };
        for tile in &plan.tiles {
            if packing == DiffusionChannelPacking::RgPairRealB && channel == 2 {
                let half_width = plan.fft_width / 2;
                let spectrum_width = half_width + 1;
                // Pack B's adjacent real pixels into width-N/2 complex rows.
                dispatch(
                    channel,
                    tile,
                    real_b_pass(OP_REAL_INPUT_SETUP, 0, 0, false, half_width),
                    (half_width, plan.fft_height),
                    graph,
                )?;
                let mut source_side = 0u32;
                record_real_b_fft_axis(
                    &mut dispatch,
                    graph,
                    channel,
                    tile,
                    OP_FFT_ROWS,
                    half_width,
                    plan.fft_height,
                    half_width,
                    false,
                    use_line_parallel,
                    &mut source_side,
                )?;
                // Read the packed transform from one plane and emit N/2+1
                // unique bins into the other plane before complex columns.
                dispatch(
                    channel,
                    tile,
                    real_b_pass(OP_REAL_FORWARD_EXPAND, 0, source_side, false, half_width),
                    (spectrum_width, plan.fft_height),
                    graph,
                )?;
                source_side ^= 1;
                record_real_b_fft_axis(
                    &mut dispatch,
                    graph,
                    channel,
                    tile,
                    OP_FFT_COLUMNS,
                    plan.fft_height,
                    spectrum_width,
                    spectrum_width,
                    false,
                    use_line_parallel,
                    &mut source_side,
                )?;
                dispatch(
                    channel,
                    tile,
                    real_b_pass(OP_MULTIPLY, 0, source_side, false, spectrum_width),
                    (spectrum_width, plan.fft_height),
                    graph,
                )?;
                record_real_b_fft_axis(
                    &mut dispatch,
                    graph,
                    channel,
                    tile,
                    OP_FFT_COLUMNS,
                    plan.fft_height,
                    spectrum_width,
                    spectrum_width,
                    true,
                    use_line_parallel,
                    &mut source_side,
                )?;
                // Restore width-N/2 packed rows before the ordinary inverse FFT.
                dispatch(
                    channel,
                    tile,
                    real_b_pass(OP_REAL_INVERSE_PACK, 0, source_side, false, spectrum_width),
                    (half_width, plan.fft_height),
                    graph,
                )?;
                source_side ^= 1;
                record_real_b_fft_axis(
                    &mut dispatch,
                    graph,
                    channel,
                    tile,
                    OP_FFT_ROWS,
                    half_width,
                    plan.fft_height,
                    half_width,
                    true,
                    use_line_parallel,
                    &mut source_side,
                )?;
                dispatch(
                    channel,
                    tile,
                    real_b_pass(OP_CROP, 0, source_side, false, half_width),
                    (tile.tile.width(), tile.tile.height()),
                    graph,
                )?;
                continue;
            }
            // INPUT_SETUP writes only signal_a. The transformed PSF remains intact.
            dispatch(
                channel,
                tile,
                pass(OP_INPUT_SETUP, 0, 0, false, false),
                (plan.fft_width, plan.fft_height),
                graph,
            )?;
            let mut source_side = 0u32;
            for (operation, stages, dimension, lines) in [
                (OP_FFT_ROWS, plan.log_width, plan.fft_width, plan.fft_height),
                (
                    OP_FFT_COLUMNS,
                    plan.log_height,
                    plan.fft_height,
                    plan.fft_width,
                ),
            ] {
                if use_line_parallel {
                    dispatch(
                        channel,
                        tile,
                        pass(operation, 0, source_side, false, false),
                        (dimension / 2, lines),
                        graph,
                    )?;
                    source_side = fused_source_side_after_axis(source_side, dimension);
                    continue;
                }
                for stage in 0..stages {
                    dispatch(
                        channel,
                        tile,
                        pass(
                            operation,
                            ((dimension / 2) >> stage) as u32,
                            source_side,
                            false,
                            false,
                        ),
                        (dimension / 2, lines),
                        graph,
                    )?;
                    source_side ^= 1;
                }
            }
            dispatch(
                channel,
                tile,
                pass(OP_MULTIPLY, 0, source_side, false, false),
                (plan.fft_width, plan.fft_height),
                graph,
            )?;
            if packing.packs_rg() && channel == 0 {
                // Packed Hermitian recovery reads opposite bins. Its shader
                // writes the other plane to avoid same-dispatch peer races.
                source_side ^= 1;
            }
            for (operation, stages, dimension, lines) in [
                (OP_FFT_ROWS, plan.log_width, plan.fft_width, plan.fft_height),
                (
                    OP_FFT_COLUMNS,
                    plan.log_height,
                    plan.fft_height,
                    plan.fft_width,
                ),
            ] {
                if use_line_parallel {
                    dispatch(
                        channel,
                        tile,
                        pass(operation, 0, source_side, true, false),
                        (dimension / 2, lines),
                        graph,
                    )?;
                    source_side = fused_source_side_after_axis(source_side, dimension);
                    continue;
                }
                for stage in 0..stages {
                    dispatch(
                        channel,
                        tile,
                        pass(
                            operation,
                            ((dimension / 2) >> stage) as u32,
                            source_side,
                            true,
                            false,
                        ),
                        (dimension / 2, lines),
                        graph,
                    )?;
                    source_side ^= 1;
                }
            }
            // Scalar forward/inverse axes have the same stage parity and finish
            // in A. Packed multiplication adds exactly one safe plane exchange.
            debug_assert_eq!(source_side, u32::from(packing.packs_rg() && channel == 0));
            dispatch(
                channel,
                tile,
                pass(OP_CROP, 0, source_side, false, false),
                (tile.tile.width(), tile.tile.height()),
                graph,
            )?;
        }
    }
    Ok(graph.operation_count() - initial_operations)
}

struct DiffusionTiledRun {
    samples: Vec<f32>,
    report: ExecutionReport,
    operation_count: usize,
    plan: DiffusionTiledPlan,
}

#[allow(clippy::too_many_arguments)]
fn run_tiled_case_cached_with_packing(
    context: &GpuContext,
    image: &RgbImage,
    p: &DiffusionFilterParams,
    pixel_size_um: f64,
    tiles: &[DiffusionTile],
    output_layout: DiffusionOutputLayout,
    psf_cache: &mut DiffusionPsfCache,
    packing: DiffusionChannelPacking,
) -> Result<DiffusionTiledRun> {
    // All scalar/device-limit rejection precedes source/output allocation.
    let plan = DiffusionTiledPlan::new(
        image.width,
        image.height,
        p,
        pixel_size_um,
        tiles,
        output_layout,
    )?;
    plan.validate_memory(context.max_band_bytes(), context.max_live_bytes())?;
    let input_values: Vec<f32> = image.data.iter().map(|value| *value as f32).collect();
    let input = allocate_buffer(context, plan.source_bytes())?;
    input.write_raw(&input_values)?;
    let output = allocate_buffer(context, plan.output_bytes())?;
    let kernel = diffusion_tiled_kernel(context)?;
    let mut graph = ComputeGraph::new(context, plan.maximum_operation_count())?;
    let mut workspace = DiffusionTiledWorkspace::default();
    let operation_count = record_diffusion_tiled_impl(
        context,
        &mut graph,
        &kernel,
        None,
        &mut workspace,
        psf_cache,
        &plan,
        &input,
        &output,
        packing,
        false,
    )?;
    let report = graph.finish()?;
    let mut samples = vec![0.0; plan.output_values];
    output.read_f32(&mut samples)?;
    Ok(DiffusionTiledRun {
        samples,
        report,
        operation_count,
        plan,
    })
}

#[allow(clippy::too_many_arguments)]
fn run_tiled_case_cached(
    context: &GpuContext,
    image: &RgbImage,
    p: &DiffusionFilterParams,
    pixel_size_um: f64,
    tiles: &[DiffusionTile],
    output_layout: DiffusionOutputLayout,
    psf_cache: &mut DiffusionPsfCache,
) -> Result<DiffusionTiledRun> {
    run_tiled_case_cached_with_packing(
        context,
        image,
        p,
        pixel_size_um,
        tiles,
        output_layout,
        psf_cache,
        DiffusionChannelPacking::Scalar,
    )
}

fn run_tiled_case(
    context: &GpuContext,
    image: &RgbImage,
    p: &DiffusionFilterParams,
    pixel_size_um: f64,
    tiles: &[DiffusionTile],
    output_layout: DiffusionOutputLayout,
) -> Result<DiffusionTiledRun> {
    run_tiled_case_cached(
        context,
        image,
        p,
        pixel_size_um,
        tiles,
        output_layout,
        &mut DiffusionPsfCache::default(),
    )
}

fn check_close(label: &str, actual: &[f32], expected: &[f64]) {
    assert_eq!(actual.len(), expected.len(), "{label}: output length");
    let mut maximum = 0.0f64;
    let mut worst = 0usize;
    for (index, (&actual, &expected)) in actual.iter().zip(expected).enumerate() {
        assert!(actual.is_finite(), "{label}: non-finite component {index}");
        let error = (actual as f64 - expected).abs();
        if error > maximum {
            maximum = error;
            worst = index;
        }
    }
    eprintln!("{label}: max_abs={maximum:.9e} at component {worst}");
    assert!(
        maximum <= TILED_DIFFUSION_TOLERANCE,
        "{label}: component {worst}: expected {}, got {}, max_abs={maximum}",
        expected[worst],
        actual[worst]
    );
}

#[cfg(test)]
fn configured(family: &str, strength: f64) -> DiffusionFilterParams {
    DiffusionFilterParams {
        active: true,
        filter_family: family.to_string(),
        strength,
        spatial_scale: 0.075,
        halo_warmth: 0.0,
        core_intensity: 1.0,
        core_size: 1.0,
        halo_intensity: 1.0,
        halo_size: 1.0,
        bloom_intensity: 1.0,
        bloom_size: 1.0,
    }
}

#[cfg(test)]
fn diverse_rgb(width: usize, height: usize) -> RgbImage {
    RgbImage::from_fn(width, height, |x, y| {
        let pixel = y * width + x;
        [
            ((pixel * 43 + 7) % 127) as f64 / 91.0 - 0.08,
            ((pixel * 29 + 19) % 113) as f64 / 137.0 + 0.015,
            ((pixel * 61 + 3) % 109) as f64 / 83.0 - 0.12,
        ]
    })
}

#[cfg(test)]
fn packed_expected(expected: &RgbImage, tiles: &[DiffusionTile]) -> Vec<f64> {
    let mut values = Vec::new();
    for &tile in tiles {
        for y in tile.y0..tile.y1 {
            for x in tile.x0..tile.x1 {
                values.extend(expected.pixel(x, y));
            }
        }
    }
    values
}

#[cfg(test)]
fn check_whole(
    context: &GpuContext,
    label: &str,
    image: &RgbImage,
    p: &DiffusionFilterParams,
    pixel_size_um: f64,
    tile_width: usize,
    tile_height: usize,
) -> DiffusionTiledRun {
    let tiles =
        covering_diffusion_tiles(image.width, image.height, tile_width, tile_height).unwrap();
    let expected =
        spektrafilm::model::diffusion::apply_diffusion_filter_um(image, p, pixel_size_um);
    let run = run_tiled_case(
        context,
        image,
        p,
        pixel_size_um,
        &tiles,
        DiffusionOutputLayout::WholeImage,
    )
    .unwrap();
    check_close(label, &run.samples, &expected.data);
    assert_eq!(run.report.frame_submissions, 1, "{label}: submissions");
    assert_eq!(run.report.copies, 0, "{label}: host/device copies");
    assert_eq!(run.report.dispatches, run.operation_count);
    assert_eq!(run.report.operations, run.operation_count);
    assert_eq!(run.operation_count, run.plan.maximum_operation_count());
    run
}

#[test]
fn transformed_psf_hit_matches_fresh_build_for_new_input_bit_for_bit() {
    let Some(context) = GpuContext::new() else {
        return;
    };
    let first_image = diverse_rgb(23, 17);
    let second_image = RgbImage::new(
        23,
        17,
        first_image
            .data
            .iter()
            .map(|value| value * 0.63 + 0.017)
            .collect(),
    )
    .unwrap();
    let mut p = configured("glimmerglass", 0.7);
    p.spatial_scale = 0.3;
    p.halo_warmth = 0.4;
    let tiles = covering_diffusion_tiles(23, 17, 11, 9).unwrap();
    let mut cache = DiffusionPsfCache::default();
    let cold = run_tiled_case_cached(
        &context,
        &first_image,
        &p,
        500.0,
        &tiles,
        DiffusionOutputLayout::WholeImage,
        &mut cache,
    )
    .unwrap();
    let warm = run_tiled_case_cached(
        &context,
        &second_image,
        &p,
        500.0,
        &tiles,
        DiffusionOutputLayout::WholeImage,
        &mut cache,
    )
    .unwrap();
    let fresh = run_tiled_case(
        &context,
        &second_image,
        &p,
        500.0,
        &tiles,
        DiffusionOutputLayout::WholeImage,
    )
    .unwrap();

    assert_eq!(warm.samples, fresh.samples);
    assert_eq!(warm.report.frame_submissions, 1);
    assert_eq!(warm.report.copies, 0);
    assert_eq!(cache.entries.len(), 1);
    assert_eq!(
        cold.operation_count - warm.operation_count,
        3 * (3 + (cold.plan.log_width + cold.plan.log_height) as usize),
        "a hit must skip exactly the three-channel PSF build"
    );
}

#[test]
fn paired_psf_descriptor_gate_is_inclusive_and_overflow_safe() {
    assert!(paired_psf_range_supported_with_limit(64, 128));
    assert!(!paired_psf_range_supported_with_limit(65, 128));
    assert!(!paired_psf_range_supported_with_limit(u64::MAX, u64::MAX));
}

#[test]
fn paired_real_channels_match_cpu_and_scalar_for_every_diffusion_family() {
    let Some(context) = GpuContext::new() else {
        eprintln!("no Vulkan 1.1 compute adapter; skipping packed diffusion comparison");
        return;
    };
    let image = diverse_rgb(47, 35);
    let tiles = covering_diffusion_tiles(47, 35, 17, 13).unwrap();
    for (index, family) in ["glimmerglass", "black_pro_mist", "pro_mist", "cinebloom"]
        .into_iter()
        .enumerate()
    {
        let mut p = configured(family, 0.65);
        p.spatial_scale = 0.18 + index as f64 * 0.03;
        p.halo_warmth = 0.55 - index as f64 * 0.25;
        p.halo_intensity = 0.8 + index as f64 * 0.1;
        let expected = spektrafilm::model::diffusion::apply_diffusion_filter_um(&image, &p, 500.0);
        let scalar = run_tiled_case(
            &context,
            &image,
            &p,
            500.0,
            &tiles,
            DiffusionOutputLayout::WholeImage,
        )
        .unwrap();
        for (packing, label) in [
            (DiffusionChannelPacking::RgPair, "rg+b"),
            (DiffusionChannelPacking::RgPairRealB, "rg+b-real"),
        ] {
            let packed = run_tiled_case_cached_with_packing(
                &context,
                &image,
                &p,
                500.0,
                &tiles,
                DiffusionOutputLayout::WholeImage,
                &mut DiffusionPsfCache::default(),
                packing,
            )
            .unwrap();
            check_close(
                &format!("{label}{family} versus scalar CPU reference"),
                &packed.samples,
                &expected.data,
            );
            let scalar_difference = packed
                .samples
                .iter()
                .zip(&scalar.samples)
                .map(|(actual, expected)| f64::from((actual - expected).abs()))
                .fold(0.0, f64::max);
            eprintln!("{label}{family} versus scalar GPU: max_abs={scalar_difference:.9e}");
            assert!(scalar_difference <= TILED_DIFFUSION_TOLERANCE);
            assert_eq!(packed.report.frame_submissions, 1);
            assert_eq!(packed.report.copies, 0);
            assert_eq!(packed.report.dispatches, packed.operation_count);
            assert_eq!(
                scalar.operation_count - packed.operation_count,
                tiles.len() * (3 + 2 * (scalar.plan.log_width + scalar.plan.log_height) as usize)
                    - (3 * usize::from(
                        packing == DiffusionChannelPacking::RgPairRealB
                            && std::env::var_os("SPEKTRAFILM_DIFFUSION_REAL_B_PSF")
                                .is_none_or(|value| value != "0"),
                    )),
                "one R/G pair replaces two scalar schedules; real B copies three compact PSFs"
            );
        }
    }
}

#[test]
fn real_b_flat_input_preserves_constant_planes() {
    let Some(context) = GpuContext::new() else {
        return;
    };
    let image = RgbImage::new(
        8,
        4,
        [0.2, 0.4, 0.6]
            .into_iter()
            .cycle()
            .take(8 * 4 * 3)
            .collect(),
    )
    .unwrap();
    let tiles = vec![DiffusionTile::new(0, 0, 8, 4)];
    let p = configured("glimmerglass", 0.65);
    let real = run_tiled_case_cached_with_packing(
        &context,
        &image,
        &p,
        500.0,
        &tiles,
        DiffusionOutputLayout::WholeImage,
        &mut DiffusionPsfCache::default(),
        DiffusionChannelPacking::RgPairRealB,
    )
    .unwrap();
    check_close("real B flat input", &real.samples, &image.data);
}

#[test]
fn paired_real_channels_are_reproducible_across_cold_warm_and_fresh_psfs() {
    let Some(context) = GpuContext::new() else {
        return;
    };
    let image = diverse_rgb(31, 23);
    let tiles = covering_diffusion_tiles(31, 23, 13, 11).unwrap();
    let mut p = configured("pro_mist", 0.5);
    p.spatial_scale = 0.25;
    p.halo_warmth = -0.45;
    let run = |cache: &mut DiffusionPsfCache, packing| {
        run_tiled_case_cached_with_packing(
            &context,
            &image,
            &p,
            500.0,
            &tiles,
            DiffusionOutputLayout::WholeImage,
            cache,
            packing,
        )
        .unwrap()
    };
    for packing in [
        DiffusionChannelPacking::RgPair,
        DiffusionChannelPacking::RgPairRealB,
    ] {
        let mut cache = DiffusionPsfCache::default();
        let cold = run(&mut cache, packing);
        let warm = run(&mut cache, packing);
        let fresh = run(&mut DiffusionPsfCache::default(), packing);
        assert_eq!(cold.samples, warm.samples);
        assert_eq!(warm.samples, fresh.samples);
        assert_eq!(warm.report.frame_submissions, 1);
        assert_eq!(warm.report.copies, 0);
        assert_eq!(
            cold.operation_count - warm.operation_count,
            3 * (3 + (cold.plan.log_width + cold.plan.log_height) as usize)
                + 3 * usize::from(
                    packing == DiffusionChannelPacking::RgPairRealB
                        && std::env::var_os("SPEKTRAFILM_DIFFUSION_REAL_B_PSF")
                            .is_none_or(|value| value != "0"),
                ),
            "a warm run skips all three PSFs and their compact copies"
        );
    }
}

#[test]
fn real_b_psf_cache_stores_all_real_inputs_half_spectrum() {
    let Some(context) = GpuContext::new() else {
        return;
    };
    let key = PsfCacheKey {
        family: 0,
        radius: 3,
        fft_width: 8,
        fft_height: 4,
        pixel_size: 100.0f32.to_bits(),
        spatial_scale: 1.0f32.to_bits(),
        halo_warmth: 0.0f32.to_bits(),
        knobs0: [1.0f32.to_bits(); 4],
        knobs1: [1.0f32.to_bits(); 2],
        real_b_half_spectrum: true,
    };
    let (build, planes, rg_pair) = cache_select_for_test(&context, key);
    assert!(build);
    assert_eq!(rg_pair.size, 2 * (8 / 2 + 1) * 4 * 8);
    for plane in planes {
        assert_eq!(plane.size, (8 / 2 + 1) * 4 * 8);
    }
}

fn cache_select_for_test(
    context: &GpuContext,
    key: PsfCacheKey,
) -> (bool, [Arc<GpuBuffer>; 3], Arc<GpuBuffer>) {
    DiffusionPsfCache::default()
        .select(
            context,
            key,
            key.fft_width as u64 * key.fft_height as u64 * 8,
        )
        .unwrap()
}

#[test]
fn descriptor_limited_diffusion_prefers_global_stages() {
    assert_eq!(
        DiffusionFftExecution::Automatic.for_packed_support(false),
        DiffusionFftExecution::GlobalStages
    );
    assert_eq!(
        DiffusionFftExecution::Automatic.for_packed_support(true),
        DiffusionFftExecution::Automatic
    );
    assert_eq!(
        DiffusionFftExecution::GlobalStages.for_packed_support(true),
        DiffusionFftExecution::GlobalStages
    );
}

#[test]
fn diffusion_workspace_uses_unmapped_gpu_storage_by_default() {
    if std::env::var_os("SPEKTRAFILM_GPU_DEVICE_LOCAL").is_some_and(|value| value == "0") {
        eprintln!("explicit host-placement rollback; skipping GPU-only storage test");
        return;
    }
    let Some(context) = GpuContext::new() else {
        return;
    };
    let buffer = allocate_workspace_buffer(&context, 16).unwrap();
    let error = buffer.read_f32(&mut [0.0f32; 4]).unwrap_err();
    assert!(error.to_string().contains("no host mapping"), "{error}");
}

#[test]
fn transformed_psf_cache_is_bounded_to_two_lru_keys() {
    let Some(context) = GpuContext::new() else {
        return;
    };
    let base = PsfCacheKey {
        family: 0,
        radius: 3,
        fft_width: 8,
        fft_height: 8,
        pixel_size: 100.0f32.to_bits(),
        spatial_scale: 1.0f32.to_bits(),
        halo_warmth: 0.0f32.to_bits(),
        knobs0: [1.0f32.to_bits(); 4],
        knobs1: [1.0f32.to_bits(); 2],
        real_b_half_spectrum: false,
    };
    let key = |family| PsfCacheKey { family, ..base };
    let mut cache = DiffusionPsfCache::default();
    assert!(cache.select(&context, key(0), 64).unwrap().0);
    assert!(cache.select(&context, key(1), 64).unwrap().0);
    assert!(!cache.select(&context, key(0), 64).unwrap().0);
    assert!(cache.select(&context, key(2), 64).unwrap().0);
    assert_eq!(cache.entries.len(), MAX_CACHED_PSF_KEYS);
    assert_eq!(cache.entries[0].key, key(0));
    assert_eq!(cache.entries[1].key, key(2));
}

#[test]
fn growing_diffusion_workspace_drops_the_previous_pair_before_allocating() {
    const CHILD: &str = "SPEKTRAFILM_DIFFUSION_WORKSPACE_GROWTH_CHILD";
    if std::env::var_os(CHILD).is_some() {
        let Some(context) = GpuContext::new() else {
            return;
        };
        let mut workspace = DiffusionTiledWorkspace::default();
        workspace.ensure(&context, 8).unwrap();
        let before = GpuContext::allocation_stats();

        workspace.ensure(&context, 16).unwrap();

        let after = GpuContext::allocation_stats();
        assert_eq!(workspace.complex_values, 16);
        assert_eq!(
            after.peak_live_bytes,
            before.live_bytes * 2,
            "the peak contains only the old pair or the new pair, never both"
        );
        return;
    }
    // Other tests retain process-global prepared state. Isolate this exact
    // high-water assertion rather than turning unrelated Vulkan memory into a
    // false workspace-growth signal under parallel or serial full-suite runs.
    let status = std::process::Command::new(std::env::current_exe().unwrap())
        .arg("reference::diffusion_tiled::growing_diffusion_workspace_drops_the_previous_pair_before_allocating")
        .args(["--exact", "--test-threads=1", "--nocapture"])
        .env(CHILD, "1")
        .status()
        .unwrap();
    assert!(status.success(), "workspace-growth child failed: {status}");
}

#[test]
fn transformed_psf_byte_budget_evicts_before_replacement_allocation() {
    let Some(context) = GpuContext::new() else {
        return;
    };
    let base = PsfCacheKey {
        family: 0,
        radius: 3,
        fft_width: 8,
        fft_height: 8,
        pixel_size: 100.0f32.to_bits(),
        spatial_scale: 1.0f32.to_bits(),
        halo_warmth: 0.0f32.to_bits(),
        knobs0: [1.0f32.to_bits(); 4],
        knobs1: [1.0f32.to_bits(); 2],
        real_b_half_spectrum: false,
    };
    let key = |family| PsfCacheKey { family, ..base };
    let entry_bytes = 3 * 64;
    let mut cache = DiffusionPsfCache::default().with_byte_limit(2 * entry_bytes);
    assert!(cache.select(&context, key(0), 64).unwrap().0);
    assert!(cache.select(&context, key(1), 64).unwrap().0);
    assert!(!cache.select(&context, key(0), 64).unwrap().0);
    let before = GpuContext::allocation_stats();

    assert!(cache.select(&context, key(2), 64).unwrap().0);

    let after = GpuContext::allocation_stats();
    assert_eq!(cache.entries.len(), 2);
    assert_eq!(cache.entries[0].key, key(0));
    assert_eq!(cache.entries[1].key, key(2));
    assert_eq!(
        after.peak_live_bytes, before.peak_live_bytes,
        "a third complete PSF must not be allocated before LRU eviction"
    );
}

#[test]
fn tiled_shader_compiles_as_vulkan_11_spirv_13() {
    let words = crate::context::compile_vulkan_11_conforming(
        DIFFUSION_TILED_SHADER,
        "reference-diffusion-tiled",
    )
    .unwrap();
    assert_eq!(words[0], 0x0723_0203);
    assert_eq!(words[1] & 0xffff_0000, 0x0001_0000);
    assert_eq!((words[1] >> 8) & 0xff, 3);
}

#[test]
fn scalar_26mp_plan_is_bounded_and_performs_no_allocation() {
    // 6000*4400 = 26.4 MP. Cinebloom at this pixel pitch gives r=20 exactly.
    let mut p = configured("cinebloom", 1.0);
    p.spatial_scale = 1.0;
    let (tile_width, tile_height) = suggested_diffusion_tile_size(20);
    assert_eq!((tile_width, tile_height), (256, 256));
    let tiles = covering_diffusion_tiles(6000, 4400, tile_width, tile_height).unwrap();
    let plan = DiffusionTiledPlan::new(
        6000,
        4400,
        &p,
        1000.0,
        &tiles,
        DiffusionOutputLayout::WholeImage,
    )
    .unwrap();
    assert_eq!(plan.radius, 20);
    assert_eq!((plan.fft_width, plan.fft_height), (512, 512));
    assert_eq!(plan.workspace_bytes, 10 * MIB);
    assert_eq!(plan.full_flat_workspace_bytes, 6 * 1024 * MIB);
    assert!(plan.full_flat_workspace_bytes > 600 * plan.workspace_bytes);
    plan.validate_memory(64 * MIB, 3 * 1024 * MIB).unwrap();

    let full_flat = DiffusionTiledPlan::new(
        6000,
        4400,
        &p,
        1000.0,
        &[DiffusionTile::new(0, 0, 6000, 4400)],
        DiffusionOutputLayout::WholeImage,
    )
    .unwrap();
    assert!(full_flat.validate_memory(64 * MIB, 8 * 1024 * MIB).is_err());
    assert!(plan.validate_memory(1024, 64 * MIB).is_err());
}

#[test]
fn invalid_rectangles_unknown_families_and_large_radii_are_rejected() {
    let p = configured("pro_mist", 1.0);
    for tile in [
        DiffusionTile::new(0, 0, 0, 4),
        DiffusionTile::new(2, 0, 1, 4),
        DiffusionTile::new(0, 0, 9, 4),
        DiffusionTile::new(0, 3, 4, 9),
    ] {
        assert!(DiffusionTiledPlan::new(
            8,
            8,
            &p,
            200.0,
            &[tile],
            DiffusionOutputLayout::WholeImage,
        )
        .is_err());
    }
    let mut unknown = p.clone();
    unknown.filter_family = "unknown_custom".to_string();
    assert!(DiffusionTiledPlan::new(
        8,
        8,
        &unknown,
        200.0,
        &[DiffusionTile::new(0, 0, 8, 8)],
        DiffusionOutputLayout::WholeImage,
    )
    .is_err());

    // Scalar plan only: radius 2047 selects 16384 FFT axes, but no huge image
    // or PSF allocation is attempted before the explicit workspace rejection.
    let mut enormous = configured("cinebloom", 1.0);
    enormous.spatial_scale = 1_000_000.0;
    let enormous = DiffusionTiledPlan::new(
        4096,
        4096,
        &enormous,
        1.0,
        &[DiffusionTile::new(0, 0, 4096, 4096)],
        DiffusionOutputLayout::WholeImage,
    )
    .unwrap();
    assert_eq!(enormous.radius, 2047);
    assert!(enormous.validate_memory(64 * MIB, 3 * 1024 * MIB).is_err());
}

#[test]
fn odd_64_by_96_nonuniform_tiles_match_full_cpu_with_custom_warmth_and_knobs() {
    let Some(context) = GpuContext::new() else {
        eprintln!("no Vulkan 1.1 compute adapter; skipping tiled 64x96 test");
        return;
    };
    let image = diverse_rgb(64, 96);
    let mut p = configured("cinebloom", 0.85);
    p.spatial_scale = 1.0;
    p.halo_warmth = -0.4;
    p.core_intensity = 0.35;
    p.halo_intensity = 2.1;
    p.bloom_intensity = 0.7;
    p.core_size = 0.55;
    p.halo_size = 1.7;
    let xs = [0, 1, 17, 31, 63, 64];
    let ys = [0, 3, 29, 64, 95, 96];
    let mut tiles = Vec::new();
    for y in ys.windows(2) {
        for x in xs.windows(2) {
            tiles.push(DiffusionTile::new(x[0], y[0], x[1], y[1]));
        }
    }
    let expected = spektrafilm::model::diffusion::apply_diffusion_filter_um(&image, &p, 1000.0);
    let run = run_tiled_case(
        &context,
        &image,
        &p,
        1000.0,
        &tiles,
        DiffusionOutputLayout::WholeImage,
    )
    .unwrap();
    assert_eq!(run.plan.radius, 20);
    check_close(
        "64x96 r=20 nonuniform whole tiles",
        &run.samples,
        &expected.data,
    );
    assert_eq!(run.report.frame_submissions, 1);
    assert_eq!(run.report.copies, 0);
    assert_eq!(run.operation_count, run.plan.maximum_operation_count());
}

#[test]
fn arbitrary_packed_border_interior_rectangles_match_full_cpu_for_every_family() {
    let Some(context) = GpuContext::new() else {
        eprintln!("no Vulkan 1.1 compute adapter; skipping packed-family test");
        return;
    };
    let image = diverse_rgb(19, 15);
    let tiles = [
        DiffusionTile::new(0, 0, 1, 1),
        DiffusionTile::new(18, 14, 19, 15),
        DiffusionTile::new(0, 4, 7, 15),
        DiffusionTile::new(7, 0, 19, 3),
        DiffusionTile::new(5, 3, 17, 13),
        DiffusionTile::new(9, 7, 10, 8),
    ];
    for (index, family) in ["glimmerglass", "black_pro_mist", "pro_mist", "cinebloom"]
        .into_iter()
        .enumerate()
    {
        let mut p = configured(family, 0.375 + index as f64 * 0.25);
        p.spatial_scale = 0.3;
        p.halo_warmth = [-1.9, 0.0, 0.7, 1.85][index];
        let expected = spektrafilm::model::diffusion::apply_diffusion_filter_um(&image, &p, 500.0);
        let expected = packed_expected(&expected, &tiles);
        let run = run_tiled_case(
            &context,
            &image,
            &p,
            500.0,
            &tiles,
            DiffusionOutputLayout::PackedTiles,
        )
        .unwrap();
        check_close(family, &run.samples, &expected);
        assert_eq!(run.report.frame_submissions, 1);
        assert_eq!(run.report.copies, 0);
    }
}

#[test]
fn zero_total_zero_group_flat_energy_and_exact_bypass_match_cpu() {
    let Some(context) = GpuContext::new() else {
        eprintln!("no Vulkan 1.1 compute adapter; skipping tiled fallback test");
        return;
    };
    let image = diverse_rgb(17, 15);
    let mut fallback = configured("cinebloom", 1.0);
    fallback.core_intensity = 0.0;
    fallback.halo_intensity = -2.0;
    fallback.bloom_intensity = 0.0;
    fallback.core_size = 0.000001;
    fallback.halo_size = 0.4;
    fallback.bloom_size = 0.025;
    fallback.halo_warmth = -2.7;
    check_whole(
        &context,
        "zero-total retains family weights",
        &image,
        &fallback,
        260.0,
        8,
        7,
    );

    let mut zero_group = configured("glimmerglass", 2.0);
    zero_group.core_intensity = 3.0;
    zero_group.halo_intensity = 0.0;
    zero_group.bloom_intensity = 0.25;
    zero_group.core_size = 0.45;
    zero_group.halo_size = 2.5;
    zero_group.bloom_size = 0.01;
    zero_group.halo_warmth = 1.3;
    check_whole(
        &context,
        "zero-active halo and independent knobs",
        &image,
        &zero_group,
        210.0,
        5,
        11,
    );

    let flat = RgbImage::filled(15, 13, [0.184, 0.37, 0.82]);
    check_whole(
        &context,
        "per-channel flat energy",
        &flat,
        &configured("black_pro_mist", 1.0),
        190.0,
        4,
        9,
    );

    for (label, p) in [
        ("inactive", DiffusionFilterParams::default()),
        ("zero strength", {
            let mut p = configured("cinebloom", 1.0);
            p.strength = 0.0;
            p
        }),
        ("zero spatial scale", {
            let mut p = configured("cinebloom", 1.0);
            p.spatial_scale = 0.0;
            p
        }),
    ] {
        let tiles = covering_diffusion_tiles(image.width, image.height, 7, 5).unwrap();
        let run = run_tiled_case(
            &context,
            &image,
            &p,
            200.0,
            &tiles,
            DiffusionOutputLayout::WholeImage,
        )
        .unwrap();
        for (&actual, &expected) in run.samples.iter().zip(&image.data) {
            assert_eq!(actual, expected as f32, "{label}: bypass changed a sample");
        }
        assert_eq!(run.operation_count, tiles.len() * 3);
        assert_eq!(run.report.frame_submissions, 1);
        assert_eq!(run.report.copies, 0);
    }
}

#[test]
fn one_pixel_and_single_row_reflection_match_full_cpu() {
    let Some(context) = GpuContext::new() else {
        eprintln!("no Vulkan 1.1 compute adapter; skipping degenerate tiled test");
        return;
    };
    for (width, height) in [(1, 1), (1, 7), (7, 1), (2, 3)] {
        let image = diverse_rgb(width, height);
        let mut p = configured("pro_mist", 0.6);
        p.halo_warmth = 1.1;
        check_whole(
            &context,
            "one-pixel/single-row whole-image reflection",
            &image,
            &p,
            170.0,
            1,
            2,
        );
    }
}

#[test]
fn wide_tall_and_capped_small_images_match_full_cpu() {
    let Some(context) = GpuContext::new() else {
        eprintln!("no Vulkan 1.1 compute adapter; skipping rectangular tiled test");
        return;
    };
    for (width, height, tile_width, tile_height) in [(37, 9, 16, 4), (9, 37, 4, 16), (19, 15, 7, 6)]
    {
        let image = diverse_rgb(width, height);
        let mut p = configured("black_pro_mist", 0.7);
        p.spatial_scale = 1.0;
        p.halo_warmth = 0.9;
        check_whole(
            &context,
            "wide/tall/radius-cap reflection",
            &image,
            &p,
            300.0,
            tile_width,
            tile_height,
        );
    }
}
