//! Device-gated fused-axis Stockham transforms for tiled diffusion.
//!
//! The six bindings and immutable 144-byte `DiffusionParams` view are exactly
//! those of `diffusion_tiled`. Only one whole row or column FFT axis is replaced.
//! PSF setup, input setup, pointwise multiply, crop, and scatter continue to use
//! `diffusion_tiled_kernel`. No image/model work or twiddle generation runs on
//! the CPU, and unsupported configurations use the validated global Stockham
//! path rather than a CPU fallback. Axes beyond the shared-row limit use a
//! whole-line global-memory branch with 256 invocations and storage barriers;
//! it retains every butterfly and does not require a grid-wide barrier. Bounded
//! 4096/8192 axes default to a two-dispatch four-step transform with 64x64 or
//! 64x128 shared sub-transforms. `SPEKTRAFILM_DIFFUSION_HIERARCHICAL=0` restores
//! that previous whole-line path; unsupported oversized axes retain it too.
//! `SPEKTRAFILM_DIFFUSION_GLOBAL_STAGES=1` instead bypasses all three optimized
//! axis modes and records the original global Stockham stages for every axis.

use std::sync::Arc;

use ash::vk;
use spektrafilm::error::{Error, Result};

use crate::context::{GpuBuffer, GpuContext, Kernel};
use crate::graph::ComputeGraph;

const DIFFUSION_FUSED_SHADER: &str = include_str!("diffusion_fused.wgsl");
const DIFFUSION_FUSED_BINDING_COUNT: usize = 6;

pub(super) const FUSED_MAX_LINE: usize = 2048;
pub(super) const FUSED_COMPACT_MAX_LINE: usize = 1024;
pub(super) const FUSED_SHARED_BYTES: u32 = 32_768;
pub(super) const FUSED_COMPACT_SHARED_BYTES: u32 = 16_384;
pub(super) const FUSED_INVOCATIONS: u32 = 256;
// Fits both the full 2048-value and compact 1024-value workgroup arrays.
const HIERARCHICAL_VALUES: usize = 1024;
const DEFAULT_SHARED_MEMORY_BYTES: u32 = 49_152;
/// Bounded four-step axes currently covered by independent global-stage
/// differentials. Other oversized axes retain the existing global-line kernel.
pub(super) fn hierarchical_axis_enabled(n: usize) -> bool {
    matches!(n, 4096 | 8192)
        && std::env::var_os("SPEKTRAFILM_DIFFUSION_HIERARCHICAL").is_none_or(|value| value != "0")
}

fn hierarchical_workgroup_count(n: usize, lines: usize, phase: u32) -> Option<usize> {
    if !hierarchical_axis_enabled(n) || phase > 1 {
        return None;
    }
    let first_count = 64;
    let sub_transform = if phase == 0 {
        n / first_count
    } else {
        first_count
    };
    let transforms = if phase == 0 {
        first_count
    } else {
        n / first_count
    };
    let per_workgroup = HIERARCHICAL_VALUES / sub_transform;
    lines
        .checked_mul(transforms)
        .map(|count| count.div_ceil(per_workgroup))
}

fn hierarchical_column_workgroup_count(n: usize, lines: usize, phase: u32) -> Option<usize> {
    if !hierarchical_axis_enabled(n) || phase > 1 {
        return None;
    }
    let sub_transform = if phase == 0 { n / 64 } else { 64 };
    let transforms = if phase == 0 { 64 } else { n / 64 };
    let lines_per_workgroup = HIERARCHICAL_VALUES / sub_transform;
    // Column workgroups own adjacent physical lines. Unlike the former
    // transform-continuous mapping, a partial final line batch needs its own
    // complete set of transforms (not a fractional group count).
    lines.div_ceil(lines_per_workgroup).checked_mul(transforms)
}

fn hierarchical_long_axis_count(width: usize, height: usize) -> usize {
    usize::from(hierarchical_axis_enabled(width)) + usize::from(hierarchical_axis_enabled(height))
}

fn unsupported(message: impl Into<String>) -> Error {
    Error::Unsupported(message.into())
}

/// Pure, allocation-free capability check against actual or explicitly supplied
/// Vulkan limits. Dimension rejection precedes every potential GPU operation.
pub(super) fn preflight_fused_dimensions_with_limits(
    width: usize,
    height: usize,
    shared_memory_bytes: u32,
    max_invocations: u32,
    max_workgroup_x: u32,
) -> Result<()> {
    if width > FUSED_MAX_LINE || height > FUSED_MAX_LINE {
        return Err(unsupported(format!(
            "fused diffusion line exceeds {FUSED_MAX_LINE}: got {width}x{height}; fixed shared row_a/row_b capacity is {FUSED_SHARED_BYTES} bytes"
        )));
    }
    if width < 2 || height < 2 || !width.is_power_of_two() || !height.is_power_of_two() {
        return Err(Error::InvalidParameter(format!(
            "fused diffusion axes must be power-of-two lengths >=2, got {width}x{height}"
        )));
    }
    let shared_limit = shared_memory_bytes.min(DEFAULT_SHARED_MEMORY_BYTES);
    let required_shared_bytes = if width.max(height) <= FUSED_COMPACT_MAX_LINE {
        FUSED_COMPACT_SHARED_BYTES
    } else {
        FUSED_SHARED_BYTES
    };
    if required_shared_bytes > shared_limit {
        return Err(unsupported(format!(
            "fused diffusion requires {required_shared_bytes} shared bytes, device allows {shared_memory_bytes}"
        )));
    }
    if FUSED_INVOCATIONS > max_invocations || FUSED_INVOCATIONS > max_workgroup_x {
        return Err(unsupported(format!(
            "fused diffusion requires {FUSED_INVOCATIONS} workgroup invocations in x, device allows {max_invocations} total and x={max_workgroup_x}"
        )));
    }
    // Both axes are <=2048, below Vulkan's minimum maxComputeWorkGroupCount.x
    // guarantee of 65,535; graph.dispatch scales the logical extent by eight
    // below to obtain exactly line_count workgroups without changing graph.rs.
    Ok(())
}

/// Preflight using the selected adapter's actual workgroup and shared-memory limits.
pub(super) fn preflight_fused_dimensions(
    context: &GpuContext,
    width: usize,
    height: usize,
) -> Result<()> {
    preflight_fused_dimensions_with_limits(
        width,
        height,
        context.max_compute_shared_memory_bytes(),
        context.max_compute_workgroup_invocations(),
        context.max_compute_workgroup_size_x(),
    )
}

pub(super) fn fused_dimensions_supported(
    context: &GpuContext,
    width: usize,
    height: usize,
) -> bool {
    preflight_fused_dimensions(context, width, height).is_ok()
}

/// Large-axis mode uses the same 256-thread workgroups and ABI without touching
/// its workgroup row arrays. The compact 16 KiB pipeline can run this existing
/// global-memory branch on adapters that cannot reserve the full 32 KiB arrays.
pub(super) fn global_line_dimensions_supported(
    context: &GpuContext,
    width: usize,
    height: usize,
) -> bool {
    !fused_dimensions_supported(context, width, height)
        && width >= 2
        && height >= 2
        && width.is_power_of_two()
        && height.is_power_of_two()
        && FUSED_COMPACT_SHARED_BYTES <= context.max_compute_shared_memory_bytes()
        && FUSED_INVOCATIONS <= context.max_compute_workgroup_invocations()
        && FUSED_INVOCATIONS <= context.max_compute_workgroup_size_x()
}

/// Build the strict Vulkan 1.1 / SPIR-V 1.3 fused-axis kernel with the global
/// tiled diffusion ABI. No context or pipeline is modified by this function.
pub(super) fn diffusion_fused_kernel(context: &GpuContext) -> Result<Kernel> {
    Kernel::new_conforming(
        context,
        "reference-diffusion-fused-stockham-axis",
        DIFFUSION_FUSED_SHADER,
        DIFFUSION_FUSED_BINDING_COUNT,
    )
}

/// The same Stockham butterfly with only its static workgroup capacity changed.
/// For lines longer than 1024 its existing global-memory branch is still valid.
pub(super) fn diffusion_fused_compact_kernel(context: &GpuContext) -> Result<Kernel> {
    let source = DIFFUSION_FUSED_SHADER.replacen(
        "const MAX_LINE: u32 = 2048u;",
        "const MAX_LINE: u32 = 1024u;",
        1,
    );
    assert_ne!(source, DIFFUSION_FUSED_SHADER, "compact FFT marker missing");
    Kernel::new_conforming(
        context,
        "reference-diffusion-fused-stockham-axis-1024",
        &source,
        DIFFUSION_FUSED_BINDING_COUNT,
    )
}

#[allow(clippy::too_many_arguments)] // Preserve the existing six-binding call shape.
fn dispatch_fused_axis(
    graph: &mut ComputeGraph<'_>,
    kernel: &Kernel,
    parameters: &Arc<GpuBuffer>,
    source: &Arc<GpuBuffer>,
    destination: &Arc<GpuBuffer>,
    signal_a: &Arc<GpuBuffer>,
    signal_b: &Arc<GpuBuffer>,
    psf_cache: &Arc<GpuBuffer>,
    line_count: usize,
) -> Result<()> {
    let logical_width = line_count.checked_mul(8).ok_or_else(|| {
        unsupported("fused diffusion logical dispatch width overflows host indexing")
    })?;
    // ComputeGraph divides both extents by eight. The fused WGSL workgroup is
    // 256x1x1, so this produces exactly line_count x 1 real workgroups. Unlike
    // the global path, `width` here is a logical group count, not pixel count.
    graph.dispatch(
        kernel,
        &[
            parameters,
            source,
            destination,
            signal_a,
            signal_b,
            psf_cache,
        ],
        logical_width,
        8,
    )
}

/// Dispatch one complete `OP_FFT_ROWS`/`OP_PSF_FORWARD_ROWS` axis. The uniform
/// view is produced by the parent's existing `plan.params(tile, pass)`; fft.z is
/// intentionally ignored by the fused shader because all half-spans are derived
/// internally. `height` is the number of independent row workgroups.
#[allow(clippy::too_many_arguments)] // Preserve the existing six-binding call shape.
pub(super) fn dispatch_fused_rows(
    graph: &mut ComputeGraph<'_>,
    kernel: &Kernel,
    parameters: &Arc<GpuBuffer>,
    source: &Arc<GpuBuffer>,
    destination: &Arc<GpuBuffer>,
    signal_a: &Arc<GpuBuffer>,
    signal_b: &Arc<GpuBuffer>,
    psf_cache: &Arc<GpuBuffer>,
    width: usize,
    height: usize,
    phase: u32,
) -> Result<()> {
    let workgroups = hierarchical_workgroup_count(width, height, phase).unwrap_or(height);
    dispatch_fused_axis(
        graph,
        kernel,
        parameters,
        source,
        destination,
        signal_a,
        signal_b,
        psf_cache,
        workgroups,
    )
}

/// Dispatch one complete column axis. `width` is the number of independent
/// column workgroups. Global destination/source strides remain in params.
#[allow(clippy::too_many_arguments)] // Preserve the existing six-binding call shape.
pub(super) fn dispatch_fused_columns(
    graph: &mut ComputeGraph<'_>,
    kernel: &Kernel,
    parameters: &Arc<GpuBuffer>,
    source: &Arc<GpuBuffer>,
    destination: &Arc<GpuBuffer>,
    signal_a: &Arc<GpuBuffer>,
    signal_b: &Arc<GpuBuffer>,
    psf_cache: &Arc<GpuBuffer>,
    width: usize,
    height: usize,
    phase: u32,
) -> Result<()> {
    let workgroups = hierarchical_column_workgroup_count(height, width, phase).unwrap_or(width);
    dispatch_fused_axis(
        graph,
        kernel,
        parameters,
        source,
        destination,
        signal_a,
        signal_b,
        psf_cache,
        workgroups,
    )
}

/// Host-side parity after replacing one `log2(n)` global-stage sequence. Cache
/// mode has no signal output, but tracking this value still matches the old loop.
pub(super) fn fused_source_side_after_axis(source_side: u32, n: usize) -> u32 {
    if hierarchical_axis_enabled(n) {
        // Four-step phases use A=(s -> s^1), B=(s^1 -> s) for both supported
        // long lengths. This avoids in-place transposition on the 8192 path.
        source_side
    } else {
        source_side ^ (n.trailing_zeros() & 1)
    }
}

/// Fresh fully rebuilt three-channel graph operation count after replacing each
/// square Stockham sequence by one fused row or column dispatch.
pub(super) fn fused_operation_count(
    context: &GpuContext,
    fft_width: usize,
    fft_height: usize,
    tile_count: usize,
) -> Option<usize> {
    if !fused_dimensions_supported(context, fft_width, fft_height)
        && !global_line_dimensions_supported(context, fft_width, fft_height)
    {
        return None;
    }
    let long_axes = hierarchical_long_axis_count(fft_width, fft_height);
    tile_count
        .checked_mul(7 + 2 * long_axes)
        .and_then(|operations| operations.checked_add(5 + long_axes))
        .and_then(|operations| operations.checked_mul(3))
}

#[cfg(test)]
mod tests {
    use super::super::diffusion_tiled::{
        covering_diffusion_tiles, diffusion_tiled_kernel, record_diffusion_tiled,
        record_diffusion_tiled_packed, record_diffusion_tiled_real_b, DiffusionChannelPacking,
        DiffusionFftExecution, DiffusionPsfCache, DiffusionTile, DiffusionTiledPlan,
        DiffusionTiledWorkspace,
    };
    use super::*;
    use crate::context::UniformArena;
    use spektrafilm::model::diffusion::diffusion_filter_scatter;
    use spektrafilm::params::DiffusionFilterParams;
    use spektrafilm::RgbImage;

    const OP_PSF_ROWS: u32 = 0;
    const OP_FFT_ROWS: u32 = 1;
    const OP_FFT_COLUMNS: u32 = 2;
    const OP_MULTIPLY: u32 = 3;
    const OP_CROP: u32 = 4;
    const OP_INPUT_SETUP: u32 = 5;
    const OP_PSF_TOTALS: u32 = 7;
    const OP_PSF_NORMALIZE: u32 = 8;
    const OP_PSF_FORWARD_ROWS: u32 = 9;
    const OP_PSF_FORWARD_COLUMNS: u32 = 10;

    #[repr(C)]
    #[derive(Clone, Copy, Default, bytemuck::Pod, bytemuck::Zeroable)]
    struct CandidateParams {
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

    const _: () = assert!(std::mem::size_of::<CandidateParams>() == 144);

    #[derive(Clone, Copy)]
    struct CandidatePass {
        operation: u32,
        source_side: u32,
        inverse: bool,
        cache_psf: bool,
    }

    fn pass(operation: u32, source_side: u32, inverse: bool, cache_psf: bool) -> CandidatePass {
        CandidatePass {
            operation,
            source_side,
            inverse,
            cache_psf,
        }
    }

    fn family_id(name: &str) -> u32 {
        match name {
            "glimmerglass" => 0,
            "black_pro_mist" => 1,
            "pro_mist" => 2,
            "cinebloom" => 3,
            _ => unreachable!("candidate tests use known production families"),
        }
    }

    // Same scalar projection as DiffusionTiledPlan::params, independently formed
    // here because that private method belongs to the unmodified parent module.
    fn candidate_params(
        plan: &DiffusionTiledPlan,
        p: &DiffusionFilterParams,
        pixel_size_um: f64,
        tile: &DiffusionTile,
        pass: CandidatePass,
        channel: u32,
    ) -> CandidateParams {
        let radius = plan.radius as i32;
        let expanded_width = tile.width() + 2 * plan.radius;
        let expanded_height = tile.height() + 2 * plan.radius;
        CandidateParams {
            image: [
                plan.width as u32,
                plan.height as u32,
                plan.radius as u32,
                pass.operation,
            ],
            fft: [
                plan.fft_width as u32,
                plan.fft_height as u32,
                0, // Fused shader derives every half-span internally.
                pass.source_side,
            ],
            control: [
                u32::from(pass.inverse),
                family_id(&p.filter_family),
                u32::from(pass.cache_psf),
                0,
            ],
            scales: [
                pixel_size_um as f32,
                p.spatial_scale as f32,
                diffusion_filter_scatter(p.strength, &p.filter_family) as f32,
                p.halo_warmth as f32,
            ],
            knobs0: [
                p.core_intensity as f32,
                p.halo_intensity as f32,
                p.bloom_intensity as f32,
                p.core_size as f32,
            ],
            knobs1: [p.halo_size as f32, p.bloom_size as f32, 0.0, 0.0],
            expanded: [
                tile.x0 as i32 - radius,
                tile.y0 as i32 - radius,
                expanded_width as i32,
                expanded_height as i32,
            ],
            tile: [
                tile.width() as u32,
                tile.height() as u32,
                tile.x0 as u32,
                tile.y0 as u32,
            ],
            destination: [
                plan.width as u32,
                (tile.y0 * plan.width + tile.x0) as u32,
                channel,
                0,
            ],
        }
    }

    fn configured() -> DiffusionFilterParams {
        DiffusionFilterParams {
            active: true,
            filter_family: "cinebloom".to_string(),
            strength: 1.0,
            spatial_scale: 1.0,
            halo_warmth: -0.35,
            core_intensity: 1.0,
            core_size: 1.0,
            halo_intensity: 1.0,
            halo_size: 1.0,
            bloom_intensity: 1.0,
            bloom_size: 1.0,
        }
    }

    fn active_fixture(width: usize, height: usize) -> (RgbImage, Vec<DiffusionTile>) {
        let image = RgbImage::from_fn(width, height, |x, y| {
            let pixel = y * width + x;
            let impulse = if x == width / 3 + 1 && y == height / 4 + 2 {
                0.37
            } else {
                0.0
            };
            [
                ((pixel * 43 + 7) % 127) as f64 / 319.0 - 0.08 + impulse,
                ((pixel * 29 + 19) % 113) as f64 / 401.0 + 0.015 - impulse * 0.4,
                ((pixel * 61 + 3) % 109) as f64 / 283.0 - 0.12 + impulse * 0.2,
            ]
        });
        (image, vec![DiffusionTile::new(0, 0, width, height)])
    }

    fn storage(context: &GpuContext, bytes: u64) -> Result<Arc<GpuBuffer>> {
        Ok(Arc::new(context.buffer(
            bytes.max(4),
            vk::BufferUsageFlags::STORAGE_BUFFER,
        )?))
    }

    fn uniform_stride(context: &GpuContext) -> u64 {
        (std::mem::size_of::<CandidateParams>() as u64)
            .next_multiple_of(context.uniform_buffer_offset_alignment())
    }

    #[allow(clippy::too_many_arguments)]
    fn dispatch_candidate(
        context: &GpuContext,
        graph: &mut ComputeGraph<'_>,
        global: &Kernel,
        fused: &Kernel,
        arena: &mut UniformArena,
        buffers: &[Arc<GpuBuffer>; 5],
        plan: &DiffusionTiledPlan,
        p: &DiffusionFilterParams,
        tile: &DiffusionTile,
        pass: CandidatePass,
        channel: u32,
        width: usize,
        height: usize,
        use_fused: bool,
    ) -> Result<()> {
        let _ = context; // Retained only to mirror the production dispatch caller's scope.
        let mut value = candidate_params(plan, p, 1000.0, tile, pass, channel);
        let long_axis = use_fused.then_some(match pass.operation {
            OP_FFT_ROWS | OP_PSF_FORWARD_ROWS => plan.fft_width,
            OP_FFT_COLUMNS | OP_PSF_FORWARD_COLUMNS => plan.fft_height,
            _ => 0,
        });
        if long_axis.is_some_and(|n| n > FUSED_MAX_LINE && !hierarchical_axis_enabled(n)) {
            value.fft[2] = 2;
        }
        let parameters = arena.push(&value)?;
        let [source, destination, signal_a, signal_b, psf_cache] = buffers;
        if use_fused {
            match pass.operation {
                OP_FFT_ROWS | OP_PSF_FORWARD_ROWS => {
                    dispatch_fused_rows(
                        graph,
                        fused,
                        &parameters,
                        source,
                        destination,
                        signal_a,
                        signal_b,
                        psf_cache,
                        plan.fft_width,
                        plan.fft_height,
                        value.fft[2],
                    )?;
                }
                OP_FFT_COLUMNS | OP_PSF_FORWARD_COLUMNS => {
                    dispatch_fused_columns(
                        graph,
                        fused,
                        &parameters,
                        source,
                        destination,
                        signal_a,
                        signal_b,
                        psf_cache,
                        plan.fft_width,
                        plan.fft_height,
                        value.fft[2],
                    )?;
                }
                _ => unreachable!("only FFT operations use fused kernel"),
            }
        }
        if use_fused && long_axis.is_some_and(hierarchical_axis_enabled) {
            let mut second = value;
            second.fft[2] = 1;
            second.fft[3] ^= 1;
            let parameters = arena.push(&second)?;
            match pass.operation {
                OP_FFT_ROWS | OP_PSF_FORWARD_ROWS => dispatch_fused_rows(
                    graph,
                    fused,
                    &parameters,
                    source,
                    destination,
                    signal_a,
                    signal_b,
                    psf_cache,
                    plan.fft_width,
                    plan.fft_height,
                    1,
                )?,
                OP_FFT_COLUMNS | OP_PSF_FORWARD_COLUMNS => dispatch_fused_columns(
                    graph,
                    fused,
                    &parameters,
                    source,
                    destination,
                    signal_a,
                    signal_b,
                    psf_cache,
                    plan.fft_width,
                    plan.fft_height,
                    1,
                )?,
                _ => unreachable!("only FFT operations use fused kernel"),
            }
        }
        if !use_fused {
            graph.dispatch(
                global,
                &[
                    &parameters,
                    source,
                    destination,
                    signal_a,
                    signal_b,
                    psf_cache,
                ],
                width,
                height,
            )?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_lines)]
    fn run_fused_whole_image(
        context: &GpuContext,
        image: &RgbImage,
        p: &DiffusionFilterParams,
        tiles: &[DiffusionTile],
        plan: &DiffusionTiledPlan,
        global: &Kernel,
        fused: &Kernel,
    ) -> Result<(Vec<f32>, usize)> {
        let input_values: Vec<f32> = image.data.iter().map(|value| *value as f32).collect();
        let source = storage(context, plan.source_bytes())?;
        source.write_raw(&input_values)?;
        let destination = storage(context, plan.output_bytes())?;
        let signal_a = storage(context, plan.complex_bytes)?;
        let signal_b = storage(context, plan.complex_bytes)?;
        let psf_cache = storage(context, plan.complex_bytes)?;
        let buffers = [source, destination, signal_a, signal_b, psf_cache];
        let long_axes = hierarchical_long_axis_count(plan.fft_width, plan.fft_height);
        let operation_count = 3 * (5 + long_axes + tiles.len() * (7 + 2 * long_axes));
        let mut graph = ComputeGraph::new(context, operation_count)?;
        let mut arena =
            UniformArena::new(context, uniform_stride(context) * operation_count as u64)?;
        let (source_buffer, destination_buffer) = (&buffers[0], &buffers[1]);
        for channel in 0..3u32 {
            // The three PSF-construction ops and the final scatter/crop remain
            // the actual unmodified global production kernel calls.
            dispatch_candidate(
                context,
                &mut graph,
                global,
                fused,
                &mut arena,
                &buffers,
                plan,
                p,
                &tiles[0],
                pass(OP_PSF_ROWS, 0, false, false),
                channel,
                1,
                plan.fft_height,
                false,
            )?;
            dispatch_candidate(
                context,
                &mut graph,
                global,
                fused,
                &mut arena,
                &buffers,
                plan,
                p,
                &tiles[0],
                pass(OP_PSF_TOTALS, 0, false, false),
                channel,
                1,
                1,
                false,
            )?;
            dispatch_candidate(
                context,
                &mut graph,
                global,
                fused,
                &mut arena,
                &buffers,
                plan,
                p,
                &tiles[0],
                pass(OP_PSF_NORMALIZE, 0, false, false),
                channel,
                2 * plan.radius + 1,
                2 * plan.radius + 1,
                false,
            )?;
            let mut psf_side = 0;
            for (operation, dimension) in [
                (OP_PSF_FORWARD_ROWS, plan.fft_width),
                (OP_PSF_FORWARD_COLUMNS, plan.fft_height),
            ] {
                let cache = operation == OP_PSF_FORWARD_COLUMNS;
                dispatch_candidate(
                    context,
                    &mut graph,
                    global,
                    fused,
                    &mut arena,
                    &buffers,
                    plan,
                    p,
                    &tiles[0],
                    pass(operation, psf_side, false, cache),
                    channel,
                    0,
                    0,
                    true,
                )?;
                psf_side = fused_source_side_after_axis(psf_side, dimension);
            }
            let _ = psf_side; // Final cache write has no signal-side output to consume.

            for tile in tiles {
                dispatch_candidate(
                    context,
                    &mut graph,
                    global,
                    fused,
                    &mut arena,
                    &buffers,
                    plan,
                    p,
                    tile,
                    pass(OP_INPUT_SETUP, 0, false, false),
                    channel,
                    plan.fft_width,
                    plan.fft_height,
                    false,
                )?;
                let mut side = 0;
                for (operation, dimension) in [
                    (OP_FFT_ROWS, plan.fft_width),
                    (OP_FFT_COLUMNS, plan.fft_height),
                ] {
                    dispatch_candidate(
                        context,
                        &mut graph,
                        global,
                        fused,
                        &mut arena,
                        &buffers,
                        plan,
                        p,
                        tile,
                        pass(operation, side, false, false),
                        channel,
                        0,
                        0,
                        true,
                    )?;
                    side = fused_source_side_after_axis(side, dimension);
                }
                dispatch_candidate(
                    context,
                    &mut graph,
                    global,
                    fused,
                    &mut arena,
                    &buffers,
                    plan,
                    p,
                    tile,
                    pass(OP_MULTIPLY, side, false, false),
                    channel,
                    plan.fft_width,
                    plan.fft_height,
                    false,
                )?;
                for (operation, dimension) in [
                    (OP_FFT_ROWS, plan.fft_width),
                    (OP_FFT_COLUMNS, plan.fft_height),
                ] {
                    dispatch_candidate(
                        context,
                        &mut graph,
                        global,
                        fused,
                        &mut arena,
                        &buffers,
                        plan,
                        p,
                        tile,
                        pass(operation, side, true, false),
                        channel,
                        0,
                        0,
                        true,
                    )?;
                    side = fused_source_side_after_axis(side, dimension);
                }
                debug_assert_eq!(side, 0);
                dispatch_candidate(
                    context,
                    &mut graph,
                    global,
                    fused,
                    &mut arena,
                    &buffers,
                    plan,
                    p,
                    tile,
                    pass(OP_CROP, side, false, false),
                    channel,
                    tile.width(),
                    tile.height(),
                    false,
                )?;
            }
        }
        assert_eq!(graph.operation_count(), operation_count);
        let report = graph.finish()?;
        assert_eq!(report.frame_submissions, 1);
        assert_eq!(report.copies, 0);
        assert_eq!(report.dispatches, operation_count);
        let mut output = vec![0.0f32; image.data.len()];
        destination_buffer.read_f32(&mut output)?;
        // Avoid warnings about borrowing the two output owners above; their
        // actual data always comes from the one caller destination allocation.
        let _ = source_buffer;
        Ok((output, operation_count))
    }

    fn run_integrated_fused(
        context: &GpuContext,
        image: &RgbImage,
        plan: &DiffusionTiledPlan,
        global: &Kernel,
        fused: &Kernel,
        packing: DiffusionChannelPacking,
    ) -> Result<(Vec<f32>, usize)> {
        let input_values: Vec<f32> = image.data.iter().map(|value| *value as f32).collect();
        let source = storage(context, plan.source_bytes())?;
        source.write_raw(&input_values)?;
        let destination = storage(context, plan.output_bytes())?;
        let scalar_operation_count = plan.maximum_operation_count_with_fused(context, true);
        let operation_count = match packing {
            DiffusionChannelPacking::Scalar => scalar_operation_count,
            DiffusionChannelPacking::RgPair => {
                let long_axes = hierarchical_long_axis_count(plan.fft_width, plan.fft_height);
                scalar_operation_count - plan.tile_count() * (7 + 2 * long_axes)
            }
            DiffusionChannelPacking::RgPairRealB => {
                let long_axes = hierarchical_long_axis_count(plan.fft_width, plan.fft_height);
                let additional_real_b_savings = 4 * long_axes
                    - 2 * usize::from(hierarchical_axis_enabled(plan.fft_width / 2))
                    - 2 * usize::from(hierarchical_axis_enabled(plan.fft_height));
                scalar_operation_count - plan.tile_count() * (5 + additional_real_b_savings)
                    + 3 * usize::from(
                        std::env::var_os("SPEKTRAFILM_DIFFUSION_REAL_B_PSF")
                            .is_none_or(|value| value != "0"),
                    )
            }
        };
        let mut graph = ComputeGraph::new(context, scalar_operation_count)?;
        let mut workspace = DiffusionTiledWorkspace::default();
        let mut psf_cache = DiffusionPsfCache::default();
        let recorded = if packing == DiffusionChannelPacking::RgPairRealB {
            record_diffusion_tiled_real_b(
                context,
                &mut graph,
                global,
                Some(fused),
                &mut workspace,
                &mut psf_cache,
                plan,
                &source,
                &destination,
            )?
        } else if packing == DiffusionChannelPacking::RgPair {
            record_diffusion_tiled_packed(
                context,
                &mut graph,
                global,
                Some(fused),
                &mut workspace,
                &mut psf_cache,
                plan,
                &source,
                &destination,
            )?
        } else {
            record_diffusion_tiled(
                context,
                &mut graph,
                global,
                Some(fused),
                &mut workspace,
                &mut psf_cache,
                plan,
                &source,
                &destination,
            )?
        };
        assert_eq!(recorded, operation_count);
        let report = graph.finish()?;
        assert_eq!(report.frame_submissions, 1);
        assert_eq!(report.copies, 0);
        assert_eq!(report.dispatches, operation_count);
        let mut output = vec![0.0f32; image.data.len()];
        destination.read_f32(&mut output)?;
        Ok((output, recorded))
    }

    fn run_forced_global_stages(
        context: &GpuContext,
        image: &RgbImage,
        plan: &DiffusionTiledPlan,
        global: &Kernel,
        fused: &Kernel,
    ) -> Result<(Vec<f32>, usize)> {
        let input_values: Vec<f32> = image.data.iter().map(|value| *value as f32).collect();
        let source = storage(context, plan.source_bytes())?;
        source.write_raw(&input_values)?;
        let destination = storage(context, plan.output_bytes())?;
        let operation_count = plan.maximum_operation_count_with_fused(context, true);
        let mut graph = ComputeGraph::new(context, operation_count)?;
        let mut workspace = DiffusionTiledWorkspace::default();
        let mut psf_cache = DiffusionPsfCache::default();
        let recorded = record_diffusion_tiled(
            context,
            &mut graph,
            global,
            Some(fused),
            &mut workspace,
            &mut psf_cache,
            plan,
            &source,
            &destination,
        )?;
        let report = graph.finish()?;
        assert_eq!(report.frame_submissions, 1);
        assert_eq!(report.copies, 0);
        assert_eq!(report.dispatches, recorded);
        let mut output = vec![0.0f32; image.data.len()];
        destination.read_f32(&mut output)?;
        Ok((output, recorded))
    }

    fn run_comparison_with_tolerance(
        width: usize,
        height: usize,
        tiles: Vec<DiffusionTile>,
        image: RgbImage,
        tolerance: Option<f64>,
    ) -> (usize, usize) {
        let Some(context) = GpuContext::new() else {
            eprintln!("no Vulkan 1.1 compute adapter; skipping fused candidate comparison");
            return (0, 0);
        };
        let p = configured();
        let plan = DiffusionTiledPlan::new(
            width,
            height,
            &p,
            1000.0,
            &tiles,
            super::super::diffusion_tiled::DiffusionOutputLayout::WholeImage,
        )
        .unwrap();
        assert_eq!(plan.radius, 20);
        assert!(
            fused_dimensions_supported(&context, plan.fft_width, plan.fft_height)
                || global_line_dimensions_supported(&context, plan.fft_width, plan.fft_height),
            "unsupported candidate FFT geometry {}x{}",
            plan.fft_width,
            plan.fft_height
        );
        let global = diffusion_tiled_kernel(&context).unwrap();
        let fused = if plan.fft_width <= FUSED_COMPACT_MAX_LINE
            && plan.fft_height <= FUSED_COMPACT_MAX_LINE
        {
            diffusion_fused_compact_kernel(&context).unwrap()
        } else if fused_dimensions_supported(&context, FUSED_MAX_LINE, FUSED_MAX_LINE) {
            diffusion_fused_kernel(&context).unwrap()
        } else {
            diffusion_fused_compact_kernel(&context).unwrap()
        };

        let input_values: Vec<f32> = image.data.iter().map(|value| *value as f32).collect();
        let source = storage(&context, plan.source_bytes()).unwrap();
        source.write_raw(&input_values).unwrap();
        let expected = storage(&context, plan.output_bytes()).unwrap();
        let mut workspace = DiffusionTiledWorkspace::default();
        let mut psf_cache = DiffusionPsfCache::default();
        let mut global_graph = ComputeGraph::new(&context, plan.maximum_operation_count()).unwrap();
        let global_operations = record_diffusion_tiled(
            &context,
            &mut global_graph,
            &global,
            None,
            &mut workspace,
            &mut psf_cache,
            &plan,
            &source,
            &expected,
        )
        .unwrap();
        let report = global_graph.finish().unwrap();
        assert_eq!(report.frame_submissions, 1);
        assert_eq!(report.dispatches, global_operations);
        let mut expected_values = vec![0.0f32; image.data.len()];
        expected.read_f32(&mut expected_values).unwrap();

        let (actual, fused_operations) =
            run_fused_whole_image(&context, &image, &p, &tiles, &plan, &global, &fused).unwrap();
        let (integrated, integrated_operations) = run_integrated_fused(
            &context,
            &image,
            &plan,
            &global,
            &fused,
            DiffusionChannelPacking::Scalar,
        )
        .unwrap();
        assert_eq!(actual.len(), expected_values.len());
        assert_eq!(integrated_operations, fused_operations);
        for (index, ((actual, integrated), expected)) in actual
            .iter()
            .zip(&integrated)
            .zip(&expected_values)
            .enumerate()
        {
            if let Some(tolerance) = tolerance {
                assert!(
                    f64::from((actual - expected).abs()) <= tolerance,
                    "candidate fused/global mismatch at component {index}: {actual} vs {expected}"
                );
                assert!(
                    f64::from((integrated - expected).abs()) <= tolerance,
                    "integrated fused/global mismatch at component {index}: {integrated} vs {expected}"
                );
                assert_eq!(
                    actual.to_bits(),
                    integrated.to_bits(),
                    "independent hierarchical recordings disagree at component {index}: {actual} vs {integrated}"
                );
            } else {
                assert_eq!(
                    actual.to_bits(),
                    expected.to_bits(),
                    "candidate fused/global mismatch at component {index}: {actual} vs {expected}"
                );
                assert_eq!(
                    integrated.to_bits(),
                    expected.to_bits(),
                    "integrated fused/global mismatch at component {index}: {integrated} vs {expected}"
                );
            }
        }
        eprintln!(
            "fused candidate {}x{} image, {}x{} FFT, {} tiles: tolerance={:?}; global_dispatches={}, fused_dispatches={}, one submission each",
            width,
            height,
            plan.fft_width,
            plan.fft_height,
            tiles.len(),
            tolerance,
            global_operations,
            fused_operations,
        );
        (global_operations, fused_operations)
    }

    fn run_comparison(width: usize, height: usize, tiles: Vec<DiffusionTile>, image: RgbImage) {
        let _ = run_comparison_with_tolerance(width, height, tiles, image, None);
    }

    #[test]
    fn forced_global_stages_match_independent_original_on_small_and_large_axes() {
        let Some(context) = GpuContext::new() else {
            eprintln!("no Vulkan 1.1 adapter; skipping forced global-stage comparison");
            return;
        };
        let global = diffusion_tiled_kernel(&context).unwrap();
        let fused = if fused_dimensions_supported(&context, FUSED_MAX_LINE, FUSED_MAX_LINE) {
            diffusion_fused_kernel(&context).unwrap()
        } else {
            diffusion_fused_compact_kernel(&context).unwrap()
        };
        let p = configured();
        for (fft_width, fft_height) in [(512usize, 256usize), (8192, 128)] {
            let (image, tiles) = active_fixture(fft_width - 4 * 20, fft_height - 4 * 20);
            let plan = DiffusionTiledPlan::new(
                image.width,
                image.height,
                &p,
                1000.0,
                &tiles,
                super::super::diffusion_tiled::DiffusionOutputLayout::WholeImage,
            )
            .unwrap();
            let debug_global = std::env::var_os("SPEKTRAFILM_DIFFUSION_GLOBAL_STAGES")
                .is_some_and(|value| value == "1");
            assert_eq!(
                plan.fft_execution,
                if debug_global {
                    DiffusionFftExecution::GlobalStages
                } else {
                    DiffusionFftExecution::Automatic
                }
            );
            assert!(
                fused_dimensions_supported(&context, plan.fft_width, plan.fft_height)
                    || global_line_dimensions_supported(&context, plan.fft_width, plan.fft_height),
                "optimized candidate must be available for {}x{} to prove the bypass",
                plan.fft_width,
                plan.fft_height
            );

            let input_values: Vec<f32> = image.data.iter().map(|value| *value as f32).collect();
            let source = storage(&context, plan.source_bytes()).unwrap();
            source.write_raw(&input_values).unwrap();
            let expected = storage(&context, plan.output_bytes()).unwrap();
            let mut workspace = DiffusionTiledWorkspace::default();
            let mut psf_cache = DiffusionPsfCache::default();
            let mut original_graph =
                ComputeGraph::new(&context, plan.maximum_operation_count()).unwrap();
            let expected_operations = record_diffusion_tiled(
                &context,
                &mut original_graph,
                &global,
                None,
                &mut workspace,
                &mut psf_cache,
                &plan,
                &source,
                &expected,
            )
            .unwrap();
            original_graph.finish().unwrap();
            let mut expected_values = vec![0.0f32; image.data.len()];
            expected.read_f32(&mut expected_values).unwrap();

            let mut forced_plan = plan.clone();
            forced_plan.fft_execution = DiffusionFftExecution::GlobalStages;
            let (actual, actual_operations) =
                run_forced_global_stages(&context, &image, &forced_plan, &global, &fused).unwrap();
            assert_eq!(actual_operations, expected_operations);
            assert_eq!(actual_operations, plan.maximum_operation_count());
            for (index, (actual, expected)) in actual.iter().zip(&expected_values).enumerate() {
                assert_eq!(
                    actual.to_bits(),
                    expected.to_bits(),
                    "forced global stages disagree with the independent original at {fft_width}x{fft_height}, component {index}: {actual} vs {expected}"
                );
            }
        }
    }

    #[test]
    fn capability_rejection_is_explicit_before_gpu_allocation() {
        let below = preflight_fused_dimensions_with_limits(2048, 512, 49_152, 1024, 1024);
        assert!(below.is_ok(), "legal profile rejected: {below:?}");
        let oversized = preflight_fused_dimensions_with_limits(2049, 512, 49_152, 1024, 1024)
            .expect_err("2049 must be rejected without a graph/allocation");
        assert!(matches!(oversized, Error::Unsupported(_)), "{oversized:?}");
        assert!(
            oversized.to_string().contains("exceeds 2048"),
            "{oversized}"
        );
        let compact = preflight_fused_dimensions_with_limits(1024, 512, 16_384, 256, 256);
        assert!(
            compact.is_ok(),
            "16 KiB compact profile rejected: {compact:?}"
        );
        let compact_insufficient =
            preflight_fused_dimensions_with_limits(1024, 512, 16_383, 256, 256)
                .expect_err("one-byte-short compact shared limit must be rejected");
        assert!(matches!(compact_insufficient, Error::Unsupported(_)));
        assert!(
            compact_insufficient.to_string().contains("requires 16384"),
            "{compact_insufficient}"
        );
        let insufficient = preflight_fused_dimensions_with_limits(2048, 256, 32_767, 256, 256)
            .expect_err("one-byte-short full shared limit must be rejected");
        assert!(matches!(insufficient, Error::Unsupported(_)));
        assert!(
            insufficient.to_string().contains("requires 32768"),
            "{insufficient}"
        );
        let insufficient_threads =
            preflight_fused_dimensions_with_limits(512, 256, 49_152, 255, 256)
                .expect_err("255 invocations must be rejected");
        assert!(matches!(insufficient_threads, Error::Unsupported(_)));
    }

    #[test]
    fn selected_adapter_meets_fused_resource_contract() {
        let Some(context) = GpuContext::new() else {
            eprintln!("no Vulkan 1.1 adapter; skipping actual limit query");
            return;
        };
        assert!(
            fused_dimensions_supported(&context, 2048, 512)
                || global_line_dimensions_supported(&context, 2048, 512)
        );
        let oversized = preflight_fused_dimensions(&context, 2049, 512)
            .expect_err("context-backed 2049 preflight must reject before dispatch/allocation");
        assert!(matches!(oversized, Error::Unsupported(_)));
        // Test-only independent query cross-checks the selected context limits.
        let entry = unsafe { ash::Entry::load() }.unwrap();
        let app = vk::ApplicationInfo::default().api_version(vk::API_VERSION_1_1);
        let instance = unsafe {
            entry.create_instance(
                &vk::InstanceCreateInfo::default().application_info(&app),
                None,
            )
        }
        .unwrap();
        let physical_devices = unsafe { instance.enumerate_physical_devices() }.unwrap();
        let properties = physical_devices
            .into_iter()
            .map(|physical| unsafe { instance.get_physical_device_properties(physical) })
            .find(|properties| {
                properties.vendor_id == context.info().vendor
                    && properties.device_id == context.info().device
            })
            .expect("selected adapter must be discoverable for test limit query");
        let shared_geometry = if fused_dimensions_supported(&context, 2048, 512) {
            (2048, 512)
        } else {
            (1024, 512)
        };
        preflight_fused_dimensions_with_limits(
            shared_geometry.0,
            shared_geometry.1,
            properties.limits.max_compute_shared_memory_size,
            properties.limits.max_compute_work_group_invocations,
            properties.limits.max_compute_work_group_size[0],
        )
        .unwrap();
        eprintln!(
            "actual fused limits: shared={}, invocations={}, size={:?}",
            properties.limits.max_compute_shared_memory_size,
            properties.limits.max_compute_work_group_invocations,
            properties.limits.max_compute_work_group_size,
        );
        unsafe { instance.destroy_instance(None) };
    }

    #[test]
    fn operation_accounting_tracks_fused_availability_and_global_fallback() {
        let Some(context) = GpuContext::new() else {
            eprintln!("no Vulkan 1.1 adapter; skipping accounting query");
            return;
        };
        let p = configured();
        let cases = [
            (432usize, 176usize, 512usize, 256usize),
            (3500, 176, 4096, 256),
        ];
        for (width, height, fft_width, fft_height) in cases {
            let tiles = vec![DiffusionTile::new(0, 0, width, height)];
            let plan = DiffusionTiledPlan::new(
                width,
                height,
                &p,
                1000.0,
                &tiles,
                super::super::diffusion_tiled::DiffusionOutputLayout::WholeImage,
            )
            .unwrap();
            assert_eq!((plan.fft_width, plan.fft_height), (fft_width, fft_height));
            let global = plan.maximum_operation_count();
            assert_eq!(
                plan.maximum_operation_count_with_fused(&context, false),
                global
            );
            let expected = if fused_dimensions_supported(&context, fft_width, fft_height)
                || global_line_dimensions_supported(&context, fft_width, fft_height)
            {
                let long_axes = hierarchical_long_axis_count(fft_width, fft_height);
                3 * (5 + long_axes + 7 + 2 * long_axes)
            } else {
                global
            };
            assert_eq!(
                plan.maximum_operation_count_with_fused(&context, true),
                expected
            );
        }
    }

    #[test]
    fn fused_shader_compiles_as_vulkan11_spirv13() {
        let words = crate::context::compile_vulkan_11_conforming(
            DIFFUSION_FUSED_SHADER,
            "diffusion-fused-candidate",
        )
        .unwrap();
        assert_eq!(words[0], 0x0723_0203);
        assert_eq!(words[1] & 0xffff_0000, 0x0001_0000);
        assert_eq!((words[1] >> 8) & 0xff, 3);
    }

    #[test]
    fn compact_16k_shared_axes_match_full_kernel_bit_for_bit() {
        let Some(context) = GpuContext::new() else {
            return;
        };
        if !fused_dimensions_supported(&context, FUSED_MAX_LINE, FUSED_MAX_LINE) {
            eprintln!("full 32 KiB FFT pipeline unavailable; skipping compact/full comparison");
            return;
        }
        let global = diffusion_tiled_kernel(&context).unwrap();
        let full = diffusion_fused_kernel(&context).unwrap();
        let compact = diffusion_fused_compact_kernel(&context).unwrap();
        let (fft_width, fft_height) = (1024usize, 256usize);
        let (image, tiles) = active_fixture(fft_width - 80, fft_height - 80);
        let p = configured();
        let plan = DiffusionTiledPlan::new(
            image.width,
            image.height,
            &p,
            1000.0,
            &tiles,
            super::super::diffusion_tiled::DiffusionOutputLayout::WholeImage,
        )
        .unwrap();
        assert_eq!((plan.fft_width, plan.fft_height), (fft_width, fft_height));
        for packing in [
            DiffusionChannelPacking::Scalar,
            DiffusionChannelPacking::RgPairRealB,
        ] {
            let (expected, expected_operations) =
                run_integrated_fused(&context, &image, &plan, &global, &full, packing).unwrap();
            let (actual, actual_operations) =
                run_integrated_fused(&context, &image, &plan, &global, &compact, packing).unwrap();
            assert_eq!(actual_operations, expected_operations);
            for (index, (actual, expected)) in actual.iter().zip(&expected).enumerate() {
                assert_eq!(
                    actual.to_bits(),
                    expected.to_bits(),
                    "compact/full {packing:?} mismatch at component {index}: {actual} vs {expected}"
                );
            }
        }
    }

    #[test]
    fn all_requested_non_square_axes_match_actual_global_tiled_output() {
        for (fft_width, fft_height) in [
            (512, 256),
            (256, 512),
            (1024, 256),
            (256, 1024),
            (2048, 512),
            (512, 2048),
        ] {
            // r=20 from configured() at pixel_size=1000; output + 4r selects
            // exactly the requested power-of-two FFT dimensions.
            let width = fft_width - 4 * 20;
            let height = fft_height - 4 * 20;
            let (image, tiles) = active_fixture(width, height);
            run_comparison(width, height, tiles, image);
        }
    }

    #[test]
    fn paired_real_channels_match_fused_scalar_on_shared_and_global_line_axes() {
        let Some(context) = GpuContext::new() else {
            eprintln!("no Vulkan 1.1 adapter; skipping packed fused comparison");
            return;
        };
        let global = diffusion_tiled_kernel(&context).unwrap();
        let fused = if fused_dimensions_supported(&context, FUSED_MAX_LINE, FUSED_MAX_LINE) {
            diffusion_fused_kernel(&context).unwrap()
        } else {
            diffusion_fused_compact_kernel(&context).unwrap()
        };
        let p = configured();
        // 512x4096 exercises hierarchical real-B columns with 257 physical
        // lines and the compact-PSF copy's final partial line batch.
        for (fft_width, fft_height) in [(512usize, 256usize), (4096, 256), (512, 4096), (8192, 128)]
        {
            let width = fft_width - 4 * 20;
            let height = fft_height - 4 * 20;
            let (image, tiles) = active_fixture(width, height);
            let plan = DiffusionTiledPlan::new(
                width,
                height,
                &p,
                1000.0,
                &tiles,
                super::super::diffusion_tiled::DiffusionOutputLayout::WholeImage,
            )
            .unwrap();
            let (scalar, scalar_operations) = run_integrated_fused(
                &context,
                &image,
                &plan,
                &global,
                &fused,
                DiffusionChannelPacking::Scalar,
            )
            .unwrap();
            let (packed, packed_operations) = run_integrated_fused(
                &context,
                &image,
                &plan,
                &global,
                &fused,
                DiffusionChannelPacking::RgPair,
            )
            .unwrap();
            let maximum = scalar
                .iter()
                .zip(&packed)
                .map(|(expected, actual)| f64::from((actual - expected).abs()))
                .fold(0.0, f64::max);
            eprintln!(
                "packed fused {fft_width}x{fft_height}: max_abs={maximum:.9e}, dispatches {scalar_operations} -> {packed_operations}"
            );
            assert!(maximum <= 1e-5);
            let long_axes = hierarchical_long_axis_count(fft_width, fft_height);
            assert_eq!(scalar_operations - packed_operations, 7 + 2 * long_axes);
            let (real_b, real_b_operations) = run_integrated_fused(
                &context,
                &image,
                &plan,
                &global,
                &fused,
                DiffusionChannelPacking::RgPairRealB,
            )
            .unwrap();
            let real_b_maximum = scalar
                .iter()
                .zip(&real_b)
                .map(|(expected, actual)| f64::from((actual - expected).abs()))
                .fold(0.0, f64::max);
            eprintln!(
                "real-B fused {fft_width}x{fft_height}: max_abs={real_b_maximum:.9e}, dispatches {scalar_operations} -> {real_b_operations}"
            );
            assert!(real_b_maximum <= 1e-5);
            let real_b_difference = 2 + 4 * long_axes
                - 2 * usize::from(hierarchical_axis_enabled(fft_width / 2))
                - 2 * usize::from(hierarchical_axis_enabled(fft_height));
            assert_eq!(scalar_operations - real_b_operations, real_b_difference);
        }
    }

    #[test]
    fn hierarchical_long_axes_match_global_stages_within_diffusion_tolerance() {
        for (fft_width, fft_height) in [(4096usize, 256usize), (512, 4096), (8192, 128)] {
            let width = fft_width - 4 * 20;
            let height = fft_height - 4 * 20;
            let (image, tiles) = active_fixture(width, height);
            let rollback = std::env::var_os("SPEKTRAFILM_DIFFUSION_HIERARCHICAL")
                .is_some_and(|value| value == "0");
            let (_, fused_operations) = run_comparison_with_tolerance(
                width,
                height,
                tiles.clone(),
                image,
                if rollback { None } else { Some(1e-5) },
            );
            if fused_operations == 0 {
                return;
            }
            let long_axes = hierarchical_long_axis_count(fft_width, fft_height);
            assert_eq!(
                fused_operations,
                3 * (5 + long_axes + tiles.len() * (7 + 2 * long_axes)),
                "each hierarchical axis needs two dependent sub-transform phases"
            );
        }
    }

    #[test]
    fn hierarchical_8192_rows_match_global_stages_within_diffusion_tolerance() {
        let (fft_width, fft_height) = (8192usize, 128usize);
        let width = fft_width - 4 * 20;
        let height = fft_height - 4 * 20;
        let (image, tiles) = active_fixture(width, height);
        let rollback = std::env::var_os("SPEKTRAFILM_DIFFUSION_HIERARCHICAL")
            .is_some_and(|value| value == "0");
        let (_, fused_operations) = run_comparison_with_tolerance(
            width,
            height,
            tiles.clone(),
            image,
            if rollback { None } else { Some(1e-5) },
        );
        if fused_operations == 0 {
            return;
        }
        let long_axes = hierarchical_long_axis_count(fft_width, fft_height);
        assert_eq!(
            fused_operations,
            3 * (5 + long_axes + tiles.len() * (7 + 2 * long_axes)),
            "the 8192-row case must retain its complete fused operation schedule"
        );
    }

    #[test]
    fn bordered_split_tiles_and_off_center_impulses_are_bit_identical() {
        let width = 151;
        let height = 123;
        let (image, _) = active_fixture(width, height);
        let xs = [0, 1, 57, 128, 151];
        let ys = [0, 3, 64, 122, 123];
        let mut tiles = Vec::new();
        for y in ys.windows(2) {
            for x in xs.windows(2) {
                tiles.push(DiffusionTile::new(x[0], y[0], x[1], y[1]));
            }
        }
        // Also exercise the existing tile-covering helper on a second phase of
        // off-center data; all global destination bases stay in whole-image layout.
        run_comparison(width, height, tiles, image.clone());
        let tiles = covering_diffusion_tiles(width, height, 37, 29).unwrap();
        run_comparison(width, height, tiles, image);
    }
}
