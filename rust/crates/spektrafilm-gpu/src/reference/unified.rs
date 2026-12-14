//! Unified prepared reference simulation and Python-fixture accounting.
//!
//! This is intentionally separate from `full.rs`: that backend bakes pointwise
//! CPU segments and applies camera effects in the wrong domain. Here immutable
//! profile preparation is a reported GPU setup graph, while each frame is one
//! dependent compute graph with exactly one readback of its selected final tap.
//! Unsupported branches are rejected; there is no CPU-model fallback.

mod prepared_cache;
#[path = "scanner_calibration.rs"]
mod scanner_calibration;

use super::*;

pub(crate) use prepared_cache::{prepare_cached, simulate_cached};

use std::sync::{Arc, Mutex, OnceLock};

use super::diffusion_fused::{
    diffusion_fused_compact_kernel, diffusion_fused_kernel, fused_dimensions_supported,
    FUSED_COMPACT_MAX_LINE, FUSED_MAX_LINE,
};
use super::diffusion_tiled::{
    covering_diffusion_tiles, diffusion_tiled_kernel, packed_diffusion_supported,
    real_b_diffusion_supported, record_diffusion_tiled, record_diffusion_tiled_packed,
    record_diffusion_tiled_real_b, record_transformed_psfs, suggested_diffusion_tile_size,
    DiffusionOutputLayout, DiffusionPsfCache, DiffusionTile, DiffusionTiledPlan,
    DiffusionTiledWorkspace,
};
use super::preprocess::{
    PreprocessDeviceState, PreprocessPlan, PreprocessReferenceState, FRAME_STATUS_VALUES,
};

use spektrafilm::color::cam16::{Cam16Context, MATRIX_16};
use spektrafilm::color::jzazbz::{xyz_to_jzazbz, LMS_P_TO_IZAZBZ, LMS_TO_XYZ, XYZ_TO_LMS};
use spektrafilm::color::xy_to_xyz;
use spektrafilm::error::{Error, Result};
use spektrafilm::model::color_filters::{compute_band_pass_filter, DichroicFilters};
use spektrafilm::model::diffusion::{diffusion_filter_halo_px, diffusion_filter_scatter};
use spektrafilm::params::DiffusionFilterParams;
use spektrafilm::runtime::stages::{nanmax_columns, nanmin_columns};
use spektrafilm::util::optical_scale::canonical_pixel_scale;
use spektrafilm::{
    RuntimePhotoParams, Simulator, TAP_CMY_FILM, TAP_CMY_PRINT, TAP_LOG_E_FILM, TAP_LOG_E_PRINT,
    TAP_RGB_IN, TAP_RGB_OUT, TAP_RGB_PRE,
};

const UNIFIED_SHADER: &str = concat!(
    include_str!("numeric.wgsl"),
    "\n",
    include_str!("transfer.wgsl"),
    "\n",
    include_str!("unified.wgsl")
);
const UNIFIED_MIDGRAY_SHADER: &str = concat!(
    include_str!("numeric.wgsl"),
    "\n",
    include_str!("unified_midgray.wgsl")
);
const UNIFIED_ENLARGER_SHADER: &str = include_str!("unified_enlarger.wgsl");
const HANATOS_SETUP_SHADER: &str = concat!(
    include_str!("hanatos_common.wgsl"),
    "\n",
    include_str!("hanatos_setup.wgsl")
);
const HANATOS_TABLE_SHADER: &str = concat!(
    include_str!("hanatos_common.wgsl"),
    "\n",
    include_str!("hanatos_table.wgsl")
);
const HANATOS_REMAP_SHADER: &str = concat!(
    include_str!("oklab.wgsl"),
    "\n",
    include_str!("hanatos_io_remap.wgsl")
);
const HANATOS_CMAX_SHADER: &str = concat!(
    include_str!("oklab.wgsl"),
    "\n",
    include_str!("hanatos_io_cmax.wgsl")
);
const HANATOS_FORWARD_SHADER: &str = concat!(
    include_str!("numeric.wgsl"),
    "\n",
    include_str!("transfer.wgsl"),
    "\n",
    include_str!("hanatos_forward.wgsl")
);
const PRINTING_CURVES_SHADER: &str = concat!(
    include_str!("numeric.wgsl"),
    "\n",
    include_str!("printing_curves.wgsl")
);
const NATIVE_ENLARGER_SETUP_SHADER: &str = include_str!("native_enlarger_setup.wgsl");
const NATIVE_ENLARGER_PREPARE_SHADER: &str = include_str!("native_enlarger_prepare.wgsl");
const NATIVE_ENLARGER_RUNTIME_SHADER: &str = include_str!("native_enlarger_runtime.wgsl");
const NATIVE_SCANNER_CUBE_SHADER: &str = concat!(
    include_str!("numeric.wgsl"),
    "\n",
    include_str!("native_scanner_common.wgsl"),
    "\n",
    include_str!("native_scanner_cube.wgsl")
);
const NATIVE_SCANNER_SLOPES_SHADER: &str = concat!(
    include_str!("native_scanner_common.wgsl"),
    "\n",
    include_str!("native_scanner_slopes.wgsl")
);
const NATIVE_SCANNER_CELLS_SHADER: &str = concat!(
    include_str!("native_scanner_common.wgsl"),
    "\n",
    include_str!("native_scanner_cells.wgsl")
);
const NATIVE_SCANNER_EVAL_SHADER: &str = concat!(
    include_str!("native_scanner_common.wgsl"),
    "\n",
    include_str!("native_scanner_eval.wgsl")
);
const CAM16_BUILDER_SHADER: &str = concat!(
    include_str!("cam16.wgsl"),
    "\n",
    include_str!("cam16_cmax.wgsl")
);
const CAM16_OUTPUT_SHADER: &str = concat!(
    include_str!("cam16.wgsl"),
    "\n",
    include_str!("cam16_output.wgsl")
);
const UNIFIED_OKLRAB_SHADER: &str = concat!(
    include_str!("numeric.wgsl"),
    "\n",
    include_str!("transfer.wgsl"),
    "\n",
    include_str!("oklab.wgsl"),
    "\n",
    include_str!("oklrab.wgsl")
);
const UNIFIED_OKLRAB_CMAX_SHADER: &str = concat!(
    include_str!("numeric.wgsl"),
    "\n",
    include_str!("oklab.wgsl"),
    "\n",
    include_str!("oklrab_cmax.wgsl")
);
const UNIFIED_JZAZBZ_SHADER: &str = concat!(
    include_str!("jzazbz_common.wgsl"),
    "\n",
    include_str!("jzazbz_accurate.wgsl"),
    "\n",
    include_str!("jzazbz_output.wgsl")
);
const UNIFIED_JZAZBZ_CMAX_SHADER: &str = concat!(
    include_str!("jzazbz_common.wgsl"),
    "\n",
    include_str!("jzazbz_accurate.wgsl"),
    "\n",
    include_str!("unified_jzazbz_cmax.wgsl")
);
const DIR_SHADER: &str = include_str!("halation_dir.wgsl");
const FILTER_SHADER: &str = include_str!("filters.wgsl");
const BOOST_SHADER: &str = include_str!("halation_boost.wgsl");
const HALATION_SHADER: &str = include_str!("halation_compose.wgsl");
const STOCHASTIC_SHADER: &str = include_str!("stochastic.wgsl");
const PRINT_GLARE_SHADER: &str = include_str!("print_glare.wgsl");
const DIFFUSION_SHADER: &str = include_str!("diffusion.wgsl");

const HANATOS_SIZE: usize = 192;
const HANATOS_BANDS: usize = 81;
const CMAX_VALUES: usize = 64 * 720;
const BISECTIONS: usize = 18;
const CAM16_CMAX_UPPER: f64 = 150.0;
const OKLRAB_CMAX_UPPER: f32 = 0.5;
const JZAZBZ_CMAX_UPPER: f32 = 0.3;
const JZAZBZ_GRID: [f32; 4] = [0.002, 0.18, -std::f32::consts::PI, std::f32::consts::TAU];
const TOLERANCE: f64 = 2e-4;

fn unsupported(reason: impl Into<String>) -> Error {
    Error::Unsupported(format!("unified prepared reference: {}", reason.into()))
}

fn require(condition: bool, reason: impl Into<String>) -> Result<()> {
    if condition {
        Ok(())
    } else {
        Err(unsupported(reason))
    }
}

fn upload(context: &GpuContext, values: &[f32]) -> Result<Arc<GpuBuffer>> {
    let buffer = Arc::new(context.buffer(
        std::mem::size_of_val(values) as u64,
        vk::BufferUsageFlags::STORAGE_BUFFER,
    )?);
    buffer.write_raw(values)?;
    Ok(buffer)
}

fn upload_f64(context: &GpuContext, values: &[f64]) -> Result<Arc<GpuBuffer>> {
    let bytes = values
        .len()
        .checked_mul(std::mem::size_of::<f32>())
        .ok_or_else(|| unsupported("f64 upload size overflow"))?;
    let buffer = Arc::new(context.buffer(bytes as u64, vk::BufferUsageFlags::STORAGE_BUFFER)?);
    buffer.write_f32_from_f64(values)?;
    Ok(buffer)
}

fn upload_spectral(context: &GpuContext, values: &[f64]) -> Result<Arc<GpuBuffer>> {
    // Preserve NaNs: spectral transport deliberately maps uncovered bands to
    // zero transmission using IEEE bit inspection in WGSL.
    upload_f64(context, values)
}

fn uniform<T: Copy>(context: &GpuContext, value: &T) -> Result<Arc<GpuBuffer>> {
    let buffer = Arc::new(context.buffer(
        std::mem::size_of::<T>() as u64,
        vk::BufferUsageFlags::UNIFORM_BUFFER,
    )?);
    buffer.write(value)?;
    Ok(buffer)
}

fn frame_buffer(_context: &GpuContext, values: usize) -> Result<Arc<GpuBuffer>> {
    frame_buffer_impl(values, false)
}

fn device_frame_buffer(_context: &GpuContext, values: usize) -> Result<Arc<GpuBuffer>> {
    // Explicit allocation-policy rollback for scientific/device differentials.
    // It changes memory placement only, never shader arithmetic or CPU fallback.
    let gpu_only =
        std::env::var_os("SPEKTRAFILM_GPU_DEVICE_LOCAL").is_none_or(|value| value != "0");
    frame_buffer_impl(values, gpu_only)
}

fn frame_buffer_impl(values: usize, gpu_only: bool) -> Result<Arc<GpuBuffer>> {
    let bytes = values
        .checked_mul(std::mem::size_of::<f32>())
        .ok_or_else(|| unsupported("frame buffer size overflow"))?;
    // Generic graph tests can read deferred results; the production frame
    // recorder separately marks intermediates that have no host access.
    Ok(Arc::new(if gpu_only {
        GpuBuffer::deferred_gpu_only(bytes as u64)
    } else {
        GpuBuffer::deferred(bytes as u64)
    }))
}

fn vec4(values: [f64; 3]) -> [f32; 4] {
    [values[0] as f32, values[1] as f32, values[2] as f32, 0.0]
}

/// Three-Gaussian exponential fit ratios, mirrored from
/// `reference/filters.wgsl` so the host can select the legacy FIR/IIR branch
/// per component.
fn exponential_mixture_ratio(component: u32) -> f64 {
    match component {
        0 => 0.5360,
        1 => 1.5236,
        _ => 2.7684,
    }
}

fn transfer_id(name: Option<&str>, direction: &str) -> Result<u32> {
    match name {
        None | Some("linear_function") => Ok(0),
        Some(name) => {
            let id = cctf_id(Some(name));
            require(
                id != 0,
                format!("{direction} CCTF {name:?} has no WGSL branch"),
            )?;
            Ok(id)
        }
    }
}

fn tap_rank(tap: Option<&str>) -> Result<usize> {
    match tap.unwrap_or(TAP_RGB_OUT) {
        TAP_RGB_IN => Ok(0),
        TAP_RGB_PRE => Ok(1),
        TAP_LOG_E_FILM => Ok(2),
        TAP_CMY_FILM => Ok(3),
        TAP_LOG_E_PRINT => Ok(4),
        TAP_CMY_PRINT => Ok(5),
        TAP_RGB_OUT => Ok(6),
        other => Err(unsupported(format!("unknown collection tap {other:?}"))),
    }
}

#[repr(C)]
#[derive(Clone, Copy, Default, bytemuck::Pod, bytemuck::Zeroable)]
struct PointParams {
    width: u32,
    height: u32,
    operation: u32,
    flags: u32,
    value: [f32; 4],
    grade: [f32; 4],
    luminance_weights: [f32; 4],
}
const _: () = assert!(std::mem::size_of::<PointParams>() == 64);

#[repr(C)]
#[derive(Clone, Copy, Default, bytemuck::Pod, bytemuck::Zeroable)]
struct MidgrayParams {
    width: u32,
    height: u32,
    point_count: u32,
    _pad: u32,
    curve: [f32; 4],
}
const _: () = assert!(std::mem::size_of::<MidgrayParams>() == 32);

#[repr(C)]
#[derive(Clone, Copy, Default, bytemuck::Pod, bytemuck::Zeroable)]
struct EnlargerParams {
    width: u32,
    height: u32,
    lut_size: u32,
    flags: u32,
    bounds_min: [f32; 4],
    bounds_max: [f32; 4],
    filter_cc: [f32; 4],
    preflash_cc_exposure: [f32; 4],
}
const _: () = assert!(std::mem::size_of::<EnlargerParams>() == 80);

#[repr(C)]
#[derive(Clone, Copy, Default, bytemuck::Pod, bytemuck::Zeroable)]
struct PrintCurveParams {
    point_count: u32,
    layer_count: u32,
    morph_active: u32,
    positive: u32,
    gamma: [f32; 4],
    channel_gamma: [f32; 4],
}
const _: () = assert!(std::mem::size_of::<PrintCurveParams>() == 48);

#[repr(C)]
#[derive(Clone, Copy, Default, bytemuck::Pod, bytemuck::Zeroable)]
struct ScannerParams {
    resolution: u32,
    bands: u32,
    sample_count: u32,
    row_stride: u32,
    data_min: [f32; 4],
    data_max: [f32; 4],
    normalization: f32,
    _pad0: f32,
    _pad1: f32,
    _pad2: f32,
}
const _: () = assert!(std::mem::size_of::<ScannerParams>() == 64);

#[repr(C)]
#[derive(Clone, Copy, Default, bytemuck::Pod, bytemuck::Zeroable)]
struct HanatosBuildParams {
    size: u32,
    bands: u32,
    apply_window: u32,
    apply_surface: u32,
    window_uv: [f32; 4],
    surface_center: [f32; 4],
    surface_coefficients: [[f32; 4]; 12],
}

#[repr(C)]
#[derive(Clone, Copy, Default, bytemuck::Pod, bytemuck::Zeroable)]
struct HanatosForwardParams {
    width: u32,
    height: u32,
    cctf: u32,
    _pad: u32,
    rgb_to_xyz: [[f32; 4]; 3],
    cat16: [[f32; 4]; 3],
}

#[repr(C)]
#[derive(Clone, Copy, Default, bytemuck::Pod, bytemuck::Zeroable)]
struct RemapParams {
    size: u32,
    algorithm: u32,
    locus_count: u32,
    _pad: u32,
    knee: [f32; 4],
    reference_xy: [f32; 4],
    m2_inverse: [[f32; 4]; 3],
    m1_inverse: [[f32; 4]; 3],
}
const _: () = assert!(std::mem::size_of::<RemapParams>() == 144);

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Cam16Params {
    width: u32,
    height: u32,
    _reserved0: u32,
    _reserved1: u32,
    rgb_to_xyz: [[f32; 4]; 3],
    xyz_to_rgb: [[f32; 4]; 3],
    matrix16: [[f32; 4]; 3],
    inverse16: [[f32; 4]; 3],
    d_rgb: [f32; 4],
    view0: [f32; 4],
    view1: [f32; 4],
    view2: [f32; 4],
    knee: [f32; 4],
    lightness: [f32; 4],
    domain: [f32; 4],
}
const _: () = assert!(std::mem::size_of::<Cam16Params>() == 320);

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct JzazbzOutputParams {
    width: u32,
    height: u32,
    flags: u32,
    _pad: u32,
    rgb_to_xyz: [[f32; 4]; 3],
    xyz_to_rgb: [[f32; 4]; 3],
    xyz_to_lms: [[f32; 4]; 3],
    lms_to_xyz: [[f32; 4]; 3],
    izazbz_to_lms_p: [[f32; 4]; 3],
    knee: [f32; 4],
    lightness: [f32; 4],
    grid: [f32; 4],
    rgb_to_xyz_residual: [[f32; 4]; 3],
    xyz_to_rgb_residual: [[f32; 4]; 3],
    xyz_to_lms_residual: [[f32; 4]; 3],
    lms_to_xyz_residual: [[f32; 4]; 3],
    izazbz_to_lms_p_residual: [[f32; 4]; 3],
}
const _: () = assert!(std::mem::size_of::<JzazbzOutputParams>() == 544);

fn shader_matrix_residual(matrix: [[f64; 3]; 3]) -> [[f32; 4]; 3] {
    let mut columns = [[0.0f32; 4]; 3];
    for column in 0..3 {
        for row in 0..3 {
            let high = matrix[row][column] as f32;
            columns[column][row] = (matrix[row][column] - high as f64) as f32;
        }
    }
    columns
}

#[repr(C)]
#[derive(Clone, Copy, Default, bytemuck::Pod, bytemuck::Zeroable)]
struct DirParams {
    width: u32,
    height: u32,
    point_count: u32,
    operation: u32,
    flags: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
    matrix_donor: [[f32; 4]; 3],
    diffusion: [f32; 4],
    curve: [f32; 4],
}
const _: () = assert!(std::mem::size_of::<DirParams>() == 112);

#[repr(C)]
#[derive(Clone, Copy, Default, bytemuck::Pod, bytemuck::Zeroable)]
struct FilterParams {
    width: u32,
    height: u32,
    operation: u32,
    component: u32,
    sigma: [f32; 4],
}
const _: () = assert!(std::mem::size_of::<FilterParams>() == 32);

#[repr(C)]
#[derive(Clone, Copy, Default, bytemuck::Pod, bytemuck::Zeroable)]
struct BoostParams {
    width: u32,
    height: u32,
    operation: u32,
    _padding: u32,
    controls: [f32; 4],
}
const _: () = assert!(std::mem::size_of::<BoostParams>() == 32);

#[repr(C)]
#[derive(Clone, Copy, Default, bytemuck::Pod, bytemuck::Zeroable)]
struct ComposeParams {
    width: u32,
    height: u32,
    operation: u32,
    bounce_index: u32,
    scatter_amount: f32,
    bounce_decay: f32,
    bounce_count: u32,
    flags: u32,
    scatter_tail_weight: [f32; 4],
    halation_strength: [f32; 4],
}
const _: () = assert!(std::mem::size_of::<ComposeParams>() == 64);

#[repr(C)]
#[derive(Clone, Copy, Default, bytemuck::Pod, bytemuck::Zeroable)]
struct StochasticParams {
    width: u32,
    height: u32,
    operation: u32,
    mode: u32,
    seed_lo: u32,
    seed_hi: u32,
    channel: u32,
    sublayer: u32,
    point_count: u32,
    n_sub_layers: u32,
    positive_film: u32,
    flags: u32,
    pixel_size_um: f32,
    particle_area_um2: f32,
    dye_blur: f32,
    micro_band_cell0: f32,
    grain_blur: f32,
    micro_band_cell1: f32,
    scalar_a: f32,
    scalar_b: f32,
    micro_band_amp0: f32,
    micro_band_amp1: f32,
    micro_variance: f32,
    micro_log_sigma: f32,
    micro_inv_std: f32,
    micro_pad0: f32,
    micro_pad1: f32,
    micro_pad2: f32,
    density_min: [f32; 4],
    density_max: [f32; 4],
    particle_scale: [f32; 4],
    particle_scale_layers: [f32; 4],
    uniformity: [f32; 4],
    illuminant_xyz: [f32; 4],
    density_max_layers: [[f32; 4]; 3],
    distribution: u32,
    watchdog: u32,
    _statistics_padding: [u32; 2],
}
const _: () = assert!(std::mem::size_of::<StochasticParams>() == 272);

#[repr(C)]
#[derive(Clone, Copy, Default, bytemuck::Pod, bytemuck::Zeroable)]
struct DiffusionParams {
    image: [u32; 4],
    fft: [u32; 4],
    control: [u32; 4],
    scales: [f32; 4],
    knobs0: [f32; 4],
    knobs1: [f32; 4],
}
const _: () = assert!(std::mem::size_of::<DiffusionParams>() == 96);

const OP_COPY: u32 = 0;
const OP_SCALE: u32 = 1;
const OP_LOG10: u32 = 2;
const OP_EXP10: u32 = 3;
const OP_UNSHARP: u32 = 4;
const OP_GRADE: u32 = 5;
const OP_PACK_OUTPUT: u32 = 6;

const OP_DIR_CURVE_MAXIMA: u32 = 1;
const OP_DIR_BUILD_CURVES: u32 = 2;
const OP_DIR_INITIAL_PROJECT: u32 = 3;
const OP_DIR_REDEVELOP: u32 = 4;
const DIR_POSITIVE: u32 = 1;
const DIR_DIFFUSION: u32 = 2;
const OP_FILTER_SETUP: u32 = 0;
const OP_FILTER_FIR_VERTICAL: u32 = 1;
const OP_FILTER_FIR_HORIZONTAL: u32 = 2;
const OP_FILTER_IIR_HORIZONTAL: u32 = 3;
const OP_FILTER_IIR_VERTICAL: u32 = 4;
const OP_FILTER_IIR_VERTICAL_ACCUMULATE: u32 = 6;
const OP_FILTER_FIR_HORIZONTAL_ACCUMULATE: u32 = 7;
const OP_HALATION_SCATTER: u32 = 1;
const OP_HALATION_BOUNCE: u32 = 2;
const OP_HALATION_FINAL: u32 = 3;
const OP_SINGLE_GRAIN: u32 = 5;
const OP_LAYER_GENERATE: u32 = 6;
const OP_LAYER_ACCUMULATE: u32 = 7;
const OP_MICRO: u32 = 8;
const OP_LAYER_FINISH: u32 = 9;
const OP_GLARE_FIELD: u32 = 10;
const OP_GLARE_ADD: u32 = 11;
const OP_CLEAR: u32 = 13;
const OP_DIFFUSION_SETUP: u32 = 0;
const OP_DIFFUSION_FFT_ROWS: u32 = 1;
const OP_DIFFUSION_FFT_COLUMNS: u32 = 2;
const OP_DIFFUSION_MULTIPLY: u32 = 3;
const OP_DIFFUSION_CROP: u32 = 4;
const FILTER_COEFFICIENT_BYTES: u64 = 4096;

struct SpectralPack {
    film_sensitivity: Arc<GpuBuffer>,
    film_channel_density: Arc<GpuBuffer>,
    film_base_density: Arc<GpuBuffer>,
    print_sensitivity: Arc<GpuBuffer>,
    source_illuminant: Arc<GpuBuffer>,
    dichroic: Arc<GpuBuffer>,
    scan_channel_density: Arc<GpuBuffer>,
    scan_base_density: Arc<GpuBuffer>,
    scan_illuminant: Arc<GpuBuffer>,
    cmfs: Arc<GpuBuffer>,
    print_curve_centers: Arc<GpuBuffer>,
    print_curve_amplitudes: Arc<GpuBuffer>,
    print_curve_sigmas: Arc<GpuBuffer>,
    print_log_exposure: Arc<GpuBuffer>,
    calibration_log_exposure: Arc<GpuBuffer>,
    calibration_reference_curves: Arc<GpuBuffer>,
    grain_interpolation: Arc<GpuBuffer>,
    placeholder: Arc<GpuBuffer>,
}

struct PreparedDevice {
    hanatos_response: Arc<GpuBuffer>,
    midgray: Arc<GpuBuffer>,
    compensated_midgray: Arc<GpuBuffer>,
    debug_midgray_raw: Arc<GpuBuffer>,
    pre_dir_curves: Arc<GpuBuffer>,
    print_axes: Arc<GpuBuffer>,
    print_curves: Arc<GpuBuffer>,
    enlarger_samples: Arc<GpuBuffer>,
    enlarger_slope_x: Arc<GpuBuffer>,
    enlarger_slope_y: Arc<GpuBuffer>,
    enlarger_slope_z: Arc<GpuBuffer>,
    enlarger_cell_min: Arc<GpuBuffer>,
    enlarger_cell_max: Arc<GpuBuffer>,
    scanner_cube: Arc<GpuBuffer>,
    scanner_slope_x: Arc<GpuBuffer>,
    scanner_slope_y: Arc<GpuBuffer>,
    scanner_slope_z: Arc<GpuBuffer>,
    scanner_cell_min: Arc<GpuBuffer>,
    scanner_cell_max: Arc<GpuBuffer>,
    scanner_calibration: Arc<GpuBuffer>,
    output_cmax: Arc<GpuBuffer>,
}

struct LazyKernel {
    label: &'static str,
    source: &'static str,
    binding_count: usize,
    pipeline: OnceLock<Kernel>,
}

impl LazyKernel {
    fn new(label: &'static str, source: &'static str, binding_count: usize) -> Self {
        Self {
            label,
            source,
            binding_count,
            pipeline: OnceLock::new(),
        }
    }

    fn get(&self, context: &GpuContext) -> Result<&Kernel> {
        if let Some(kernel) = self.pipeline.get() {
            return Ok(kernel);
        }
        let kernel = Kernel::new_conforming(context, self.label, self.source, self.binding_count)?;
        // Prepared execution is serialized in production. Racing first uses may
        // compile identical pipelines, but only one is retained; no graph can
        // observe a partially initialized kernel or alter its bindings.
        let _ = self.pipeline.set(kernel);
        Ok(self.pipeline.get().expect("lazy kernel was initialized"))
    }
}

struct UnifiedKernelCacheEntry {
    // Pipelines must drop before the context that owns their raw ash::Device.
    // Fast and full statistics are the only shader variants selected by a recipe.
    kernels: [Option<Arc<UnifiedKernels>>; 2],
    context: Arc<GpuContext>,
}

fn unified_kernel_cache() -> &'static Mutex<Option<UnifiedKernelCacheEntry>> {
    static CACHE: OnceLock<Mutex<Option<UnifiedKernelCacheEntry>>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(None))
}

struct UnifiedKernels {
    point: Kernel,
    midgray: Kernel,
    forward_mallett: Kernel,
    forward_hanatos: LazyKernel,
    hanatos_setup: LazyKernel,
    hanatos_table: LazyKernel,
    hanatos_remap: LazyKernel,
    hanatos_cmax: LazyKernel,
    development: Kernel,
    dir: Kernel,
    enlarger_direct: Kernel,
    enlarger_setup: Kernel,
    enlarger_prepare: Kernel,
    enlarger_runtime: Kernel,
    print_curve_build: Kernel,
    curve_apply: Kernel,
    spectrum: Kernel,
    scanner_cube: Kernel,
    scanner_slopes: Kernel,
    scanner_cells: Kernel,
    scanner_eval: Kernel,
    scanner_calibration: Kernel,
    output: Kernel,
    cam16_builder: LazyKernel,
    cam16_output: LazyKernel,
    oklch_builder: LazyKernel,
    oklrab_builder: LazyKernel,
    oklrab_output: LazyKernel,
    jzazbz_builder: LazyKernel,
    jzazbz_output: LazyKernel,
    filter: Kernel,
    boost: Kernel,
    halation: Kernel,
    stochastic: Kernel,
    print_glare: Kernel,
    diffusion: Kernel,
    diffusion_tiled: Kernel,
    diffusion_fused: Option<Kernel>,
    diffusion_fused_compact: Option<Kernel>,
    hybrid_mip: LazyKernel,
}

fn stochastic_workgroup_size() -> Result<[u32; 2]> {
    let Some(value) = std::env::var_os("SPEKTRAFILM_STOCHASTIC_WORKGROUP") else {
        return Ok([16, 8]);
    };
    match value.to_str() {
        Some("8x8") => Ok([8, 8]),
        Some("16x4") => Ok([16, 4]),
        Some("16x8") => Ok([16, 8]),
        Some("8x16") => Ok([8, 16]),
        Some("16x16") => Ok([16, 16]),
        _ => Err(unsupported(format!(
            "unknown SPEKTRAFILM_STOCHASTIC_WORKGROUP {:?}; expected 8x8, 16x4, 16x8, 8x16 or 16x16",
            value
        ))),
    }
}

fn fast_stochastic_shader() -> String {
    // This variant is selected only for settings.use_fast_stats=true. The two
    // legacy branches cannot then be selected at runtime, but WGSL still needs
    // declarations for their call sites. A stray non-fast request must produce
    // device-detected non-finite output, never a fabricated physical sample.
    format!(
        "{STOCHASTIC_SHADER}\n\
fn legacy_poisson_binomial_grain(\n\
    probability_input: f32, particles: f32, uniformity: f32,\n\
    density_max: f32, channel: u32, pixel: u32,\n\
) -> f32 {{\n\
    return bitcast<f32>(0x7fc00000u);\n\
}}\n\
fn gamma_beta_grain(\n\
    probability_input: f32, particles: f32, uniformity: f32,\n\
    density_max: f32, channel: u32, pixel: u32,\n\
) -> f32 {{\n\
    return bitcast<f32>(0x7fc00000u);\n\
}}\n"
    )
}

impl UnifiedKernels {
    /// Share only immutable device pipelines. Recipe-owned LUTs, profiles,
    /// uniforms, PSFs and all frame state remain outside this two-slot cache.
    fn shared(context: &Arc<GpuContext>, use_fast_stats: bool) -> Result<Arc<Self>> {
        let mut slot = unified_kernel_cache().lock().map_err(|_| {
            Error::Internal("unified device-kernel cache lock is poisoned".to_string())
        })?;
        let variant = usize::from(!use_fast_stats);
        if let Some(entry) = slot.as_ref() {
            if Arc::ptr_eq(&entry.context, context) {
                if let Some(kernels) = &entry.kernels[variant] {
                    return Ok(kernels.clone());
                }
            }
        }
        // A different device replaces the resident cache before allocating;
        // existing simulations retain their own Arc safely until they finish.
        if slot
            .as_ref()
            .is_some_and(|entry| !Arc::ptr_eq(&entry.context, context))
        {
            *slot = None;
        }
        let kernels = Arc::new(Self::new(context, use_fast_stats)?);
        match slot.as_mut() {
            Some(entry) => entry.kernels[variant] = Some(kernels.clone()),
            None => {
                let mut variants = [None, None];
                variants[variant] = Some(kernels.clone());
                *slot = Some(UnifiedKernelCacheEntry {
                    context: context.clone(),
                    kernels: variants,
                });
            }
        }
        Ok(kernels)
    }

    fn new(context: &GpuContext, use_fast_stats: bool) -> Result<Self> {
        let stochastic_source = if use_fast_stats {
            fast_stochastic_shader()
        } else {
            stochastic_shader_with_full_statistics()
        };
        let mut stochastic_workgroup = stochastic_workgroup_size()?;
        if std::env::var_os("SPEKTRAFILM_STOCHASTIC_WORKGROUP").is_none()
            && (stochastic_workgroup[0] * stochastic_workgroup[1]
                > context.max_compute_workgroup_invocations()
                || stochastic_workgroup[0] > context.max_compute_workgroup_size_x()
                || stochastic_workgroup[1] > context.max_compute_workgroup_size_y())
        {
            // The optimized default must still run on Vulkan's 8x8/64-invocation
            // baseline adapters. Explicit experimental requests stay strict.
            stochastic_workgroup = [8, 8];
        }
        let stochastic = Kernel::new_conforming_indexed(
            context,
            "unified-stochastic",
            &stochastic_source,
            7,
            stochastic_workgroup,
        )?;
        // Do not create a pipeline whose fixed workgroup allocation exceeds the
        // adapter's limits; global Stockham remains available in that case.
        let diffusion_fused = if fused_dimensions_supported(context, FUSED_MAX_LINE, FUSED_MAX_LINE)
        {
            Some(diffusion_fused_kernel(context)?)
        } else {
            None
        };
        let diffusion_fused_compact = if fused_dimensions_supported(
            context,
            FUSED_COMPACT_MAX_LINE,
            FUSED_COMPACT_MAX_LINE,
        ) {
            Some(diffusion_fused_compact_kernel(context)?)
        } else {
            None
        };
        Ok(Self {
            point: Kernel::new_conforming(context, "unified-point", UNIFIED_SHADER, 4)?,
            midgray: Kernel::new_conforming(context, "unified-midgray", UNIFIED_MIDGRAY_SHADER, 8)?,
            forward_mallett: Kernel::new_conforming(context, "unified-mallett", FORWARD_SHADER, 3)?,
            forward_hanatos: LazyKernel::new("unified-hanatos", HANATOS_FORWARD_SHADER, 4),
            hanatos_setup: LazyKernel::new("unified-hanatos-setup", HANATOS_SETUP_SHADER, 4),
            hanatos_table: LazyKernel::new("unified-hanatos-table", HANATOS_TABLE_SHADER, 4),
            hanatos_remap: LazyKernel::new("unified-hanatos-remap", HANATOS_REMAP_SHADER, 5),
            hanatos_cmax: LazyKernel::new("unified-hanatos-cmax", HANATOS_CMAX_SHADER, 4),
            development: Kernel::new_conforming(
                context,
                "unified-development",
                DEVELOPMENT_SHADER,
                6,
            )?,
            dir: Kernel::new_conforming(context, "unified-dir", DIR_SHADER, 10)?,
            enlarger_direct: Kernel::new_conforming(
                context,
                "unified-enlarger-direct",
                UNIFIED_ENLARGER_SHADER,
                10,
            )?,
            enlarger_setup: Kernel::new_conforming(
                context,
                "unified-enlarger-setup",
                NATIVE_ENLARGER_SETUP_SHADER,
                9,
            )?,
            enlarger_prepare: Kernel::new_conforming(
                context,
                "unified-enlarger-prepare",
                NATIVE_ENLARGER_PREPARE_SHADER,
                7,
            )?,
            enlarger_runtime: Kernel::new_conforming(
                context,
                "unified-enlarger-runtime",
                NATIVE_ENLARGER_RUNTIME_SHADER,
                9,
            )?,
            print_curve_build: Kernel::new_conforming(
                context,
                "unified-print-curves",
                PRINTING_CURVES_SHADER,
                7,
            )?,
            curve_apply: Kernel::new_conforming(context, "unified-curve-apply", CURVE_SHADER, 6)?,
            spectrum: Kernel::new_conforming(context, "unified-spectrum", SPECTRUM_SHADER, 7)?,
            scanner_cube: Kernel::new_conforming(
                context,
                "unified-scanner-cube",
                NATIVE_SCANNER_CUBE_SHADER,
                6,
            )?,
            scanner_slopes: Kernel::new_conforming(
                context,
                "unified-scanner-slopes",
                NATIVE_SCANNER_SLOPES_SHADER,
                5,
            )?,
            scanner_cells: Kernel::new_conforming(
                context,
                "unified-scanner-cells",
                NATIVE_SCANNER_CELLS_SHADER,
                4,
            )?,
            scanner_eval: Kernel::new_conforming(
                context,
                "unified-scanner-eval",
                NATIVE_SCANNER_EVAL_SHADER,
                9,
            )?,
            scanner_calibration: Kernel::new_conforming(
                context,
                "unified-scanner-calibration",
                scanner_calibration::SHADER,
                7,
            )?,
            output: Kernel::new_conforming(context, "unified-output", OUTPUT_SHADER, 4)?,
            cam16_builder: LazyKernel::new("unified-cam16-builder", CAM16_BUILDER_SHADER, 3),
            cam16_output: LazyKernel::new("unified-cam16-output", CAM16_OUTPUT_SHADER, 4),
            oklch_builder: LazyKernel::new("unified-oklch-builder", CMAX_SHADER, 3),
            oklrab_builder: LazyKernel::new(
                "unified-oklrab-builder",
                UNIFIED_OKLRAB_CMAX_SHADER,
                3,
            ),
            oklrab_output: LazyKernel::new("unified-oklrab-output", UNIFIED_OKLRAB_SHADER, 4),
            jzazbz_builder: LazyKernel::new(
                "unified-jzazbz-builder",
                UNIFIED_JZAZBZ_CMAX_SHADER,
                5,
            ),
            jzazbz_output: LazyKernel::new("unified-jzazbz-output", UNIFIED_JZAZBZ_SHADER, 5),
            filter: Kernel::new_conforming(context, "unified-filter", FILTER_SHADER, 6)?,
            boost: Kernel::new_conforming(context, "unified-boost", BOOST_SHADER, 4)?,
            halation: Kernel::new_conforming(context, "unified-halation", HALATION_SHADER, 5)?,
            stochastic,
            print_glare: Kernel::new_conforming(
                context,
                "unified-print-glare",
                PRINT_GLARE_SHADER,
                7,
            )?,
            diffusion: Kernel::new_conforming(context, "unified-diffusion", DIFFUSION_SHADER, 7)?,
            diffusion_tiled: diffusion_tiled_kernel(context)?,
            diffusion_fused,
            diffusion_fused_compact,
            hybrid_mip: LazyKernel::new(
                "hybrid-mip-prototype",
                super::hybrid_mip::HYBRID_MIP_SHADER,
                3,
            ),
        })
    }

    fn diffusion_fused_available(&self) -> bool {
        self.diffusion_fused.is_some()
            || (std::env::var_os("SPEKTRAFILM_DIFFUSION_COMPACT").is_none_or(|value| value != "0")
                && self.diffusion_fused_compact.is_some())
    }

    fn diffusion_fused_for(&self, width: usize, height: usize) -> Option<&Kernel> {
        if std::env::var_os("SPEKTRAFILM_DIFFUSION_COMPACT").is_some_and(|value| value == "0") {
            // With no full pipeline, None deliberately selects global stages
            // rather than the compact shader this rollback is meant to disable.
            return self.diffusion_fused.as_ref();
        }
        if width <= FUSED_COMPACT_MAX_LINE && height <= FUSED_COMPACT_MAX_LINE {
            self.diffusion_fused_compact
                .as_ref()
                .or(self.diffusion_fused.as_ref())
        } else {
            // If only the compact pipeline fits this adapter, lines beyond its
            // shared capacity use the shader's existing global-memory branch.
            self.diffusion_fused
                .as_ref()
                .or(self.diffusion_fused_compact.as_ref())
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct StageReport {
    name: &'static str,
    operations: usize,
}

#[derive(Clone, Debug)]
struct UnifiedExecutionReport {
    setup_submissions: Vec<crate::graph::ExecutionReport>,
    frame: crate::graph::ExecutionReport,
    stages: Vec<StageReport>,
    input_uploads: usize,
    final_output_readbacks: usize,
    intermediate_readbacks: usize,
    setup_host_readbacks: usize,
    cpu_model_invocations: usize,
    debug_captures: Vec<String>,
}

struct UnifiedOutput {
    image: RgbImage,
    execution: UnifiedExecutionReport,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum FrameExecutionPolicy {
    #[default]
    Automatic,
    SingleSubmission,
    Phased,
    Constrained,
}

impl FrameExecutionPolicy {
    fn from_env() -> Self {
        match std::env::var_os("SPEKTRAFILM_GPU_PHASED").as_deref() {
            Some(value) if value == "1" => Self::Phased,
            Some(value) if value == "0" => Self::SingleSubmission,
            _ => Self::Automatic,
        }
    }

    fn for_constrained_diffusion(self, constrained: bool) -> Self {
        match self {
            Self::Automatic if constrained => Self::Constrained,
            Self::Automatic => Self::SingleSubmission,
            explicit => explicit,
        }
    }
}

struct UnifiedState {
    parameters: RuntimePhotoParams,
    collect_rank: usize,
    point_count: usize,
    print_point_count: usize,
    axes: Arc<GpuBuffer>,
    curves: Arc<GpuBuffer>,
    midgray_curves: Arc<GpuBuffer>,
    mallett: MallettParams,
    hanatos_forward: HanatosForwardParams,
    hanatos_build: Option<HanatosBuildParams>,
    remap: Option<RemapParams>,
    locus: Arc<GpuBuffer>,
    exposure_multiplier: f32,
    dir_matrix: [[f32; 4]; 3],
    enlarger: EnlargerParams,
    print_curve: PrintCurveParams,
    scanner: ScannerParams,
    scanner_calibration: scanner_calibration::ScannerCalibration,
    spectrum: SpectrumParams,
    output_xyz_to_rgb: OutputParams,
    output_cctf: OutputParams,
    scan_illuminant_xyz: [f32; 4],
    cam16: Option<Cam16Params>,
    jzazbz: Option<JzazbzOutputParams>,
    spectral: SpectralPack,
}

impl UnifiedState {
    fn validate(parameters: &RuntimePhotoParams) -> Result<()> {
        require(
            parameters.taps.inject.is_none(),
            "custom tap injection is not unified; use original RGB input (tracker U-INJECT)",
        )?;
        require(
            !parameters.debug.lut_mode && !parameters.settings.preview_mode,
            "debug LUT remap and preview substitutions are not reference execution",
        )?;
        require(
            parameters.debug.return_film_log_raw != Some(true),
            "debug.return_film_log_raw is not a public prepared-reference tap",
        )?;
        // Calibration branching is checked before any GPU profile/scalar upload.
        // Negative scans are service-level no-ops; only negative paper currently
        // owns a device-prepared reference pack.
        scanner_calibration::select(parameters)?;
        require(
            parameters.settings.spectral_gaussian_blur == 0.0,
            "Hanatos source-spectrum Gaussian blur is not implemented (tracker U-HANATOS-BLUR)",
        )?;
        require(
            parameters.settings.rgb_to_raw_method == "mallett2019"
                || parameters.settings.rgb_to_raw_method == "hanatos2025",
            format!(
                "unknown RGB recovery method {:?}",
                parameters.settings.rgb_to_raw_method
            ),
        )?;
        require(
            parameters.film.data.log_sensitivity.len() == 81
                && parameters.film.data.channel_density.len() == 81
                && parameters.film.data.base_density.len() == 81
                && parameters.print.data.log_sensitivity.len() == 81,
            "profiles require complete 81-band spectral tables",
        )?;
        require(
            parameters.film.data.log_exposure.len() >= 2
                && parameters.print.data.log_exposure.len() >= 2,
            "film and print characteristic curves require at least two points",
        )?;
        require(
            parameters.film_render.density_curve_gamma.is_finite()
                && parameters.film_render.density_curve_gamma > 0.0,
            "film density-curve gamma must be finite and positive",
        )?;
        if parameters.settings.rgb_to_raw_method == "hanatos2025" {
            require(
                parameters
                    .film
                    .data
                    .hanatos2025_adaptation_window_params
                    .len()
                    < 8,
                "logiflex8 Hanatos windows are not implemented (tracker U-HANATOS-WINDOW)",
            )?;
            require(
                !(parameters.settings.apply_hanatos2025_adaptation_surface
                    && parameters
                        .film
                        .data
                        .hanatos2025_adaptation_surface_params
                        .iter()
                        .any(|row| row.len() > 15)),
                "poly4_warp_xy Hanatos surfaces are not implemented (tracker U-HANATOS-SURFACE)",
            )?;
            require(
                !parameters.io.input_gamut_compress.active
                    || parameters.io.input_gamut_compress.algorithm == "xy"
                    || parameters.io.input_gamut_compress.algorithm == "oklch",
                "Hanatos active IO supports xy and oklch only",
            )?;
        } else {
            require(!parameters.io.input_gamut_compress.active,
                "Mallett has no Hanatos TC input-gamut remap; disable io.input_gamut_compress rather than silently ignoring it")?;
        }
        require(
            matches!(
                parameters.io.output_gamut_compress.algorithm.as_str(),
                "off" | "aces_rgc" | "oklch" | "cam16ucs" | "oklrab" | "jzazbz"
            ),
            format!(
                "unknown or unimplemented unified output algorithm {:?}; supported algorithms are off, ACES RGC, Oklch, CAM16-UCS, Oklrab and JzAzBz",
                parameters.io.output_gamut_compress.algorithm
            ),
        )?;
        if parameters.io.scan_film {
            require(
                !parameters.print_render.density_curves_morph.active
                    || tap_rank(parameters.taps.collect.as_deref())? <= TAP_RANK_CMY_FILM,
                "print morph cannot affect a film scan",
            )?;
        }
        let input_space = find_rgb_space(&parameters.io.input_color_space)?;
        let output_space = find_rgb_space(&parameters.io.output_color_space)?;
        if parameters.io.input_cctf_decoding {
            transfer_id(input_space.cctf_decoding, "input decoding")?;
        }
        if parameters.io.output_cctf_encoding {
            transfer_id(output_space.cctf_encoding, "output encoding")?;
        }
        require(
            parameters.settings.lut_resolution >= 2 && parameters.settings.lut_resolution <= 64,
            "native PCHIP LUT resolution must be in 2..=64",
        )?;
        require(parameters.enlarger.lens_blur == 0.0,
            "nonzero enlarger.lens_blur is inert in the reference and must not be presented as an applied stage")?;
        Ok(())
    }

    fn new(context: &GpuContext, parameters: RuntimePhotoParams) -> Result<Self> {
        Self::validate(&parameters)?;
        let scanner_calibration = scanner_calibration::select(&parameters)?;
        let collect_rank = tap_rank(parameters.taps.collect.as_deref())?;
        let point_count = parameters.film.data.log_exposure.len();
        let print_point_count = parameters.print.data.log_exposure.len();
        if scanner_calibration == scanner_calibration::ScannerCalibration::NegativePrint {
            require(
                parameters.print.data.density_curves.len() == print_point_count
                    && parameters
                        .print
                        .data
                        .density_curves
                        .iter()
                        .all(|row| row.len() == 3),
                "scanner calibration requires RGB rows on the original measured print curves",
            )?;
        }
        let gamma = parameters.film_render.density_curve_gamma;
        let mut minima = [f64::INFINITY; 3];
        for row in &parameters.film.data.density_curves {
            require(row.len() == 3, "film curves must be RGB")?;
            for c in 0..3 {
                minima[c] = minima[c].min(row[c]);
            }
        }
        let mut axes = Vec::with_capacity(point_count * 3);
        let mut curves = Vec::with_capacity(point_count * 3);
        for channel in 0..3 {
            for (index, exposure) in parameters.film.data.log_exposure.iter().enumerate() {
                axes.push((exposure / gamma) as f32);
                curves.push(
                    (parameters.film.data.density_curves[index][channel] - minima[channel]) as f32,
                );
            }
        }
        let axes = upload(context, &axes)?;
        let curves = upload(context, &curves)?;
        let mut original_curves = Vec::with_capacity(point_count * 3);
        for channel in 0..3 {
            for row in &parameters.film.data.density_curves {
                original_curves.push(row[channel] as f32);
            }
        }
        let midgray_curves = upload(context, &original_curves)?;

        let mut sensitivity: Vec<Vec<f64>> = parameters
            .film
            .data
            .log_sensitivity
            .iter()
            .map(|row| {
                row.iter()
                    .map(|v| if v.is_nan() { 0.0 } else { 10.0f64.powf(*v) })
                    .collect()
            })
            .collect();
        let reference_illuminant = standard_illuminant(&parameters.film.info.reference_illuminant)?;
        if parameters.camera.filter_uv[0] > 0.0 || parameters.camera.filter_ir[0] > 0.0 {
            let band =
                compute_band_pass_filter(parameters.camera.filter_uv, parameters.camera.filter_ir);
            let mut norm = [0.0; 3];
            let mut denom = [0.0; 3];
            for band_index in 0..81 {
                for channel in 0..3 {
                    norm[channel] += sensitivity[band_index][channel]
                        * band[band_index]
                        * reference_illuminant[band_index];
                    denom[channel] +=
                        sensitivity[band_index][channel] * reference_illuminant[band_index];
                }
            }
            for band_index in 0..81 {
                for channel in 0..3 {
                    let normalization = if denom[channel] != 0.0 {
                        norm[channel] / denom[channel]
                    } else {
                        1.0
                    };
                    sensitivity[band_index][channel] *= band[band_index] / normalization;
                }
            }
        }
        let mut mallett_matrix = [[0.0; 3]; 3];
        let mut midgray = [0.0; 3];
        for band in 0..81 {
            for basis in 0..3 {
                for channel in 0..3 {
                    mallett_matrix[basis][channel] += MALLETT2019_BASIS[band][basis]
                        * reference_illuminant[band]
                        * sensitivity[band][channel];
                }
            }
            for channel in 0..3 {
                midgray[channel] += reference_illuminant[band] * 0.184 * sensitivity[band][channel];
            }
        }
        let input_space = find_rgb_space(&parameters.io.input_color_space)?;
        let linear_srgb = find_rgb_space("sRGB")?;
        let mallett_adaptation =
            chromatic_adaptation_matrix(input_space.whitepoint, linear_srgb.whitepoint, "CAT02")?;
        let weights = luminance_weights(&parameters.io.input_color_space)?;
        let input_transfer = if parameters.io.input_cctf_decoding {
            transfer_id(input_space.cctf_decoding, "input decoding")?
        } else {
            0
        };
        let adjust = &parameters.input_adjust;
        let mallett = MallettParams {
            width: 0,
            height: 0,
            decode_adjust: u32::from(parameters.io.input_cctf_decoding && !adjust.is_identity()),
            decode_transform: u32::from(parameters.io.input_cctf_decoding && adjust.is_identity()),
            grade: [
                adjust.saturation as f32,
                adjust.contrast as f32,
                2.0f32.powf(adjust.brightness_ev as f32),
                f32::from_bits(input_transfer),
            ],
            luminance_weights: [weights[0] as f32, weights[1] as f32, weights[2] as f32, 0.0],
            input_matrix: shader_matrix(input_space.matrix_rgb_to_xyz),
            adaptation_matrix: shader_matrix(mallett_adaptation),
            output_matrix: shader_matrix(linear_srgb.matrix_xyz_to_rgb),
            mallett_matrix: shader_matrix(mallett_matrix),
            midgray_divisor: [midgray[1] as f32, 0.0, 0.0, 0.0],
        };
        let reference_xy = spektrafilm::color::illuminant_xy_from_spectrum(&reference_illuminant);
        let cat16 = if reference_xy == input_space.whitepoint {
            [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
        } else {
            chromatic_adaptation_matrix(input_space.whitepoint, reference_xy, "CAT16")?
        };
        let hanatos_forward = HanatosForwardParams {
            width: 0,
            height: 0,
            cctf: if adjust.is_identity() {
                input_transfer
            } else {
                0
            },
            _pad: 0,
            rgb_to_xyz: shader_matrix(input_space.matrix_rgb_to_xyz),
            cat16: shader_matrix(cat16),
        };
        let hanatos_build = (parameters.settings.rgb_to_raw_method == "hanatos2025").then(|| {
            let window = &parameters.film.data.hanatos2025_adaptation_window_params;
            let p = |index: usize, default: f64| window.get(index).copied().unwrap_or(default);
            let center = spektrafilm::util::spectral_upsampling::tri2quad(reference_xy);
            let mut coefficients = [0.0f32; 48];
            for channel in 0..3 {
                for index in 0..15 {
                    coefficients[channel * 15 + index] = parameters
                        .film
                        .data
                        .hanatos2025_adaptation_surface_params
                        .get(channel)
                        .and_then(|row| row.get(index))
                        .copied()
                        .unwrap_or(0.0)
                        as f32;
                }
            }
            HanatosBuildParams {
                size: HANATOS_SIZE as u32,
                bands: HANATOS_BANDS as u32,
                apply_window: u32::from(parameters.settings.apply_hanatos2025_adaptation_window),
                apply_surface: u32::from(parameters.settings.apply_hanatos2025_adaptation_surface),
                window_uv: [
                    p(0, 0.0) as f32,
                    p(1, 1.0) as f32,
                    p(2, 780.0) as f32,
                    p(3, 1.0) as f32,
                ],
                surface_center: [
                    center[0] as f32,
                    center[1] as f32,
                    reference_xy[0] as f32,
                    reference_xy[1] as f32,
                ],
                surface_coefficients: coefficients.as_chunks::<4>().0.to_vec().try_into().unwrap(),
            }
        });
        let locus_points = spektrafilm::color::spectral_locus_xy();
        let locus = upload(
            context,
            &locus_points
                .iter()
                .flat_map(|p| [p[0] as f32, p[1] as f32])
                .collect::<Vec<_>>(),
        )?;
        let remap = (parameters.settings.rgb_to_raw_method == "hanatos2025"
            && parameters.io.input_gamut_compress.active)
            .then(|| {
                let spec = &parameters.io.input_gamut_compress;
                RemapParams {
                    size: HANATOS_SIZE as u32,
                    algorithm: if spec.algorithm == "xy" { 0 } else { 1 },
                    locus_count: locus_points.len() as u32,
                    _pad: 0,
                    knee: [
                        spec.knee[0] as f32,
                        spec.knee[1] as f32,
                        spec.knee[2] as f32,
                        0.0,
                    ],
                    reference_xy: [reference_xy[0] as f32, reference_xy[1] as f32, 0.0, 0.0],
                    m2_inverse: shader_matrix(mat_inv(&OKLAB_M2)),
                    m1_inverse: shader_matrix(mat_inv(&OKLAB_M1)),
                }
            });

        let enlarger_minimum = parameters.film_render.grain.density_min.map(|v| -v);
        let enlarger_maximum = nanmax_columns(&parameters.film.data.density_curves);
        let (scanner_min, scanner_max, scan_illuminant, scan_channel_density, scan_base_density) =
            if parameters.io.scan_film {
                (
                    enlarger_minimum,
                    enlarger_maximum,
                    standard_illuminant(&parameters.film.info.viewing_illuminant)?,
                    parameters.film.data.channel_density.concat(),
                    parameters.film.data.base_density.clone(),
                )
            } else {
                (
                    nanmin_columns(&parameters.print.data.density_curves),
                    nanmax_columns(&parameters.print.data.density_curves),
                    standard_illuminant(&parameters.print.info.viewing_illuminant)?,
                    parameters.print.data.channel_density.concat(),
                    parameters.print.data.base_density.clone(),
                )
            };
        for (label, minimum, maximum) in [
            ("enlarger", enlarger_minimum, enlarger_maximum),
            ("scanner", scanner_min, scanner_max),
        ] {
            require(
                (0..3).all(|c| {
                    minimum[c].is_finite() && maximum[c].is_finite() && maximum[c] > minimum[c]
                }),
                format!("{label} native LUT domain is not finite and increasing"),
            )?;
        }
        let scanner_normalization = 1.0
            / scan_illuminant
                .iter()
                .enumerate()
                .map(|(index, value)| value * CMFS[index][1])
                .sum::<f64>();
        let ill_xyz = illuminant_xyz(&scan_illuminant).map(|v| v * scanner_normalization);
        let ill_xy = xyz_to_xy(ill_xyz);
        let output_space = find_rgb_space(&parameters.io.output_color_space)?;
        let cat = if ill_xy == output_space.whitepoint {
            [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
        } else {
            chromatic_adaptation_matrix(ill_xy, output_space.whitepoint, "CAT02")?
        };
        let gamut = &parameters.io.output_gamut_compress;
        let output_transfer = if parameters.io.output_cctf_encoding {
            transfer_id(output_space.cctf_encoding, "output encoding")?
        } else {
            0
        };
        let identity = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        let aces = u32::from(gamut.algorithm == "aces_rgc");
        let oklab_output = u32::from(matches!(gamut.algorithm.as_str(), "oklch" | "oklrab"));
        let output_xyz_to_rgb = OutputParams {
            width: 0,
            height: 0,
            flags: u32::from(ill_xy != output_space.whitepoint)
                | 2
                | (aces * 4)
                | (oklab_output * 8)
                | (oklab_output * u32::from(gamut.lightness_compression.is_some()) * 32),
            _pad: 0,
            output_matrix: shader_matrix(output_space.matrix_xyz_to_rgb),
            cat_matrix: shader_matrix(cat),
            knee: [
                gamut.knee[0] as f32,
                gamut.knee[1] as f32,
                gamut.knee[2] as f32,
                0.0,
            ],
            cctf: [0.0; 4],
            rgb_to_xyz: shader_matrix(output_space.matrix_rgb_to_xyz),
            oklab_m2_inverse: shader_matrix(mat_inv(&OKLAB_M2)),
            oklab_m1_inverse: shader_matrix(mat_inv(&OKLAB_M1)),
            lightness: gamut
                .lightness_compression
                .map_or([0.0; 4], |v| [v[0] as f32, v[1] as f32, v[2] as f32, 1.0]),
        };
        let output_cctf = OutputParams {
            flags: 0,
            output_matrix: shader_matrix(identity),
            cat_matrix: shader_matrix(identity),
            cctf: [f32::from_bits(output_transfer), 0.0, 0.0, 0.0],
            ..output_xyz_to_rgb
        };
        let cam16 = (gamut.algorithm == "cam16ucs").then(|| {
            cam16_profile(
                &parameters.io.output_color_space,
                0,
                0,
                gamut.knee,
                gamut.lightness_compression,
            )
        });
        let jzazbz = (gamut.algorithm == "jzazbz").then(|| {
            let izazbz_to_lms_p = mat_inv(&LMS_P_TO_IZAZBZ);
            let white_xyz = xy_to_xyz(output_space.whitepoint);
            let jz_white = xyz_to_jzazbz(white_xyz.map(|value| value * 100.0))[0];
            JzazbzOutputParams {
                width: 0,
                height: 0,
                flags: u32::from(gamut.lightness_compression.is_some()),
                _pad: 0,
                rgb_to_xyz: shader_matrix(output_space.matrix_rgb_to_xyz),
                xyz_to_rgb: shader_matrix(output_space.matrix_xyz_to_rgb),
                xyz_to_lms: shader_matrix(XYZ_TO_LMS),
                lms_to_xyz: shader_matrix(LMS_TO_XYZ),
                izazbz_to_lms_p: shader_matrix(izazbz_to_lms_p),
                knee: [
                    gamut.knee[0] as f32,
                    gamut.knee[1] as f32,
                    gamut.knee[2] as f32,
                    0.0,
                ],
                lightness: gamut.lightness_compression.map_or([0.0; 4], |values| {
                    [
                        values[0] as f32,
                        values[1] as f32,
                        values[2] as f32,
                        jz_white as f32,
                    ]
                }),
                grid: JZAZBZ_GRID,
                rgb_to_xyz_residual: shader_matrix_residual(output_space.matrix_rgb_to_xyz),
                xyz_to_rgb_residual: shader_matrix_residual(output_space.matrix_xyz_to_rgb),
                xyz_to_lms_residual: shader_matrix_residual(XYZ_TO_LMS),
                lms_to_xyz_residual: shader_matrix_residual(LMS_TO_XYZ),
                izazbz_to_lms_p_residual: shader_matrix_residual(izazbz_to_lms_p),
            }
        });
        let morph = &parameters.print_render.density_curves_morph;
        let print_curve = PrintCurveParams {
            point_count: print_point_count as u32,
            layer_count: 3,
            morph_active: u32::from(morph.active),
            positive: u32::from(parameters.print.is_positive()),
            gamma: [
                morph.gamma_factor as f32,
                morph.gamma_factor_fast as f32,
                morph.gamma_factor_slow as f32,
                morph.developer_exhaustion as f32,
            ],
            channel_gamma: [
                morph.gamma_factor_red as f32,
                morph.gamma_factor_green as f32,
                morph.gamma_factor_blue as f32,
                0.0,
            ],
        };
        let filters = DichroicFilters::new("custom")?;
        let enlarger = EnlargerParams {
            width: 0,
            height: 0,
            lut_size: parameters.settings.lut_resolution as u32,
            flags: u32::from(parameters.enlarger.normalize_print_exposure)
                | (u32::from(parameters.enlarger.print_exposure_compensation) << 1),
            bounds_min: vec4(enlarger_minimum),
            bounds_max: vec4(enlarger_maximum),
            filter_cc: [
                parameters.enlarger.c_filter_neutral as f32,
                (parameters.enlarger.m_filter_neutral + parameters.enlarger.m_filter_shift) as f32,
                (parameters.enlarger.y_filter_neutral + parameters.enlarger.y_filter_shift) as f32,
                0.0,
            ],
            preflash_cc_exposure: [
                parameters.enlarger.c_filter_neutral as f32,
                (parameters.enlarger.m_filter_neutral + parameters.enlarger.preflash_m_filter_shift)
                    as f32,
                (parameters.enlarger.y_filter_neutral + parameters.enlarger.preflash_y_filter_shift)
                    as f32,
                parameters.enlarger.preflash_exposure as f32,
            ],
        };
        let spectrum = SpectrumParams {
            width: 0,
            height: 0,
            bands: 81,
            log_output: 1,
            normalization: scanner_normalization as f32,
            _pad0: 0.0,
            _pad1: 0.0,
            _pad2: 0.0,
        };
        let scanner = ScannerParams {
            resolution: parameters.settings.lut_resolution as u32,
            bands: 81,
            sample_count: 0,
            row_stride: 1,
            data_min: vec4(scanner_min),
            data_max: vec4(scanner_max),
            normalization: scanner_normalization as f32,
            _pad0: 0.0,
            _pad1: 0.0,
            _pad2: 0.0,
        };
        let response_weights: Vec<f32> =
            CMFS.iter().flat_map(|cmf| cmf.map(|v| v as f32)).collect();
        let model = &parameters.print.data.density_curves_model;
        require(model.centers.len() == 3 && model.amplitudes.len() == 3 && model.sigmas.len() == 3
            && model.centers.iter().chain(model.amplitudes.iter()).chain(model.sigmas.iter()).all(|row| row.len() == 3),
            "the unified printer currently requires the three-channel/three-layer fitted paper model")?;
        let mut grain_interpolation = Vec::new();
        if parameters.film_render.grain.sublayers_active {
            require(
                parameters.film.data.density_curves_layers.len() == point_count
                    && parameters
                        .film
                        .data
                        .density_curves_layers
                        .iter()
                        .all(|row| row.len() == 3 && row.iter().all(|channel| channel.len() == 3)),
                "layered grain requires RGB × three-sublayer interpolation tables",
            )?;
            for (index, row) in parameters.film.data.density_curves.iter().enumerate() {
                for channel in 0..3 {
                    grain_interpolation.push((row[channel] - minima[channel]) as f32);
                    for layer in parameters.film.data.density_curves_layers[index]
                        .iter()
                        .take(3)
                    {
                        grain_interpolation.push(layer[channel] as f32);
                    }
                }
            }
        } else {
            grain_interpolation = vec![0.0; 4];
        }
        let placeholder = upload(context, &[0.0])?;
        let calibration_log_exposure = match scanner_calibration {
            scanner_calibration::ScannerCalibration::NegativePrint => {
                upload_spectral(context, &parameters.print.data.log_exposure)?
            }
            scanner_calibration::ScannerCalibration::PositiveFilm => {
                upload_spectral(context, &parameters.film.data.log_exposure)?
            }
            _ => placeholder.clone(),
        };
        let calibration_reference_curves = match scanner_calibration {
            scanner_calibration::ScannerCalibration::NegativePrint => {
                upload_spectral(context, &parameters.print.data.density_curves.concat())?
            }
            scanner_calibration::ScannerCalibration::PositiveFilm => {
                upload_spectral(context, &parameters.film.data.density_curves.concat())?
            }
            _ => placeholder.clone(),
        };
        let spectral = SpectralPack {
            film_sensitivity: upload_f64(context, &sensitivity.concat())?,
            film_channel_density: upload_spectral(
                context,
                &parameters.film.data.channel_density.concat(),
            )?,
            film_base_density: upload_spectral(context, &parameters.film.data.base_density)?,
            print_sensitivity: upload_f64(context, &sensitivity_for_print(&parameters))?,
            source_illuminant: upload_spectral(
                context,
                &standard_illuminant(&parameters.enlarger.illuminant)?,
            )?,
            dichroic: upload_spectral(context, &filters.filters.concat())?,
            scan_channel_density: upload_spectral(context, &scan_channel_density)?,
            scan_base_density: upload_spectral(context, &scan_base_density)?,
            scan_illuminant: upload_spectral(context, &scan_illuminant)?,
            cmfs: upload(context, &response_weights)?,
            print_curve_centers: upload_spectral(context, &model.centers.concat())?,
            print_curve_amplitudes: upload_spectral(context, &model.amplitudes.concat())?,
            print_curve_sigmas: upload_spectral(context, &model.sigmas.concat())?,
            print_log_exposure: upload_spectral(context, &parameters.print.data.log_exposure)?,
            calibration_log_exposure,
            calibration_reference_curves,
            grain_interpolation: upload(context, &grain_interpolation)?,
            placeholder,
        };
        let mut matrix = compute_dir_couplers_matrix(&parameters.film_render.dir_couplers);
        for row in &mut matrix {
            for value in row {
                *value *= parameters.film_render.dir_couplers.amount;
            }
        }
        let dir_matrix = matrix.map(|row| [row[0] as f32, row[1] as f32, row[2] as f32, 0.0]);
        Ok(Self {
            exposure_multiplier: 2.0f64.powf(parameters.camera.exposure_compensation_ev) as f32,
            parameters,
            collect_rank,
            point_count,
            print_point_count,
            axes,
            curves,
            midgray_curves,
            mallett,
            hanatos_forward,
            hanatos_build,
            remap,
            locus,
            dir_matrix,
            enlarger,
            print_curve,
            scanner,
            scanner_calibration,
            spectrum,
            output_xyz_to_rgb,
            output_cctf,
            scan_illuminant_xyz: [ill_xyz[0] as f32, ill_xyz[1] as f32, ill_xyz[2] as f32, 0.0],
            cam16,
            jzazbz,
            spectral,
        })
    }
}

// Numeric tap ranks used in validation without making string constants into
// integer const expressions.
const TAP_RANK_CMY_FILM: usize = 3;

fn sensitivity_for_print(parameters: &RuntimePhotoParams) -> Vec<f64> {
    parameters
        .print
        .data
        .log_sensitivity
        .iter()
        .flat_map(|row| {
            row.iter().map(|value| {
                if value.is_nan() {
                    0.0
                } else {
                    10.0f64.powf(*value)
                }
            })
        })
        .collect()
}

fn cam16_profile(
    space: &str,
    width: usize,
    height: usize,
    knee: [f64; 3],
    lightness: Option<[f64; 3]>,
) -> Cam16Params {
    let space = find_rgb_space(space).unwrap();
    let white = xy_to_xyz(space.whitepoint);
    let context = Cam16Context::new(white, 64.0, 20.0);
    let jp_white = context.xyz_to_ucs(white)[0];
    Cam16Params {
        width: width as u32,
        height: height as u32,
        _reserved0: 0,
        _reserved1: 0,
        rgb_to_xyz: shader_matrix(space.matrix_rgb_to_xyz),
        xyz_to_rgb: shader_matrix(space.matrix_xyz_to_rgb),
        matrix16: shader_matrix(MATRIX_16),
        inverse16: shader_matrix(context.inverse_16),
        d_rgb: [
            context.d_rgb[0] as f32,
            context.d_rgb[1] as f32,
            context.d_rgb[2] as f32,
            0.0,
        ],
        view0: [
            context.f_l as f32,
            context.n as f32,
            context.n_bb as f32,
            context.n_cb as f32,
        ],
        view1: [
            context.a_w as f32,
            context.c as f32,
            context.z as f32,
            context.nc as f32,
        ],
        view2: [
            context.f_l.powf(0.25) as f32,
            (1.64 - 0.29_f64.powf(context.n)).powf(0.73) as f32,
            0.007,
            0.0228,
        ],
        knee: [knee[0] as f32, knee[1] as f32, knee[2] as f32, 0.0],
        lightness: lightness.map_or([0.0; 4], |v| [v[0] as f32, v[1] as f32, v[2] as f32, 1.0]),
        domain: [1.0, 110.0, CAM16_CMAX_UPPER as f32, jp_white as f32],
    }
}

struct UnifiedPreparedSimulation {
    state: UnifiedState,
    kernels: Arc<UnifiedKernels>,
    preprocess: PreprocessReferenceState,
    prepared: PreparedDevice,
    setup_submissions: Vec<crate::graph::ExecutionReport>,
    // Frame execution holds this lock through submission so an entry built by
    // one graph is never observed as complete by a concurrent frame.
    diffusion_psfs: Mutex<DiffusionPsfCache>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct UnifiedPrewarmReport {
    pub prepared_cache_hit: bool,
    pub camera_psf_cache_hit: Option<bool>,
    pub enlarger_psf_cache_hit: Option<bool>,
    pub diffusion_submissions: usize,
}

fn zeroes(context: &GpuContext, count: usize) -> Result<Arc<GpuBuffer>> {
    upload(context, &vec![0.0; count])
}

fn cube_values(resolution: usize) -> Result<usize> {
    resolution
        .checked_mul(resolution)
        .and_then(|v| v.checked_mul(resolution))
        .and_then(|v| v.checked_mul(3))
        .ok_or_else(|| unsupported("native cube size overflow"))
}

fn hanatos_source_spectra() -> Result<Vec<f32>> {
    require(
        spektrafilm::generated_data::HANATOS_SPECTRA_LUT_DIMS
            == [HANATOS_SIZE, HANATOS_SIZE, HANATOS_BANDS],
        "unexpected generated Hanatos source dimensions",
    )?;
    Ok(spektrafilm::generated_data::HANATOS_SPECTRA_LUT_F32
        .as_chunks::<4>()
        .0
        .iter()
        .map(|bytes| f32::from_le_bytes(*bytes))
        .collect())
}

impl UnifiedPreparedSimulation {
    fn new(context: &GpuContext, parameters: RuntimePhotoParams) -> Result<Self> {
        let kernels = Arc::new(UnifiedKernels::new(
            context,
            parameters.settings.use_fast_stats,
        )?);
        Self::with_kernels(context, parameters, kernels)
    }

    pub(super) fn new_shared(
        context: &Arc<GpuContext>,
        parameters: RuntimePhotoParams,
    ) -> Result<Self> {
        let kernels = UnifiedKernels::shared(context, parameters.settings.use_fast_stats)?;
        Self::with_kernels(context, parameters, kernels)
    }

    fn with_kernels(
        context: &GpuContext,
        parameters: RuntimePhotoParams,
        kernels: Arc<UnifiedKernels>,
    ) -> Result<Self> {
        let state = UnifiedState::new(context, parameters)?;
        let preprocess = PreprocessReferenceState::new(context)?;
        let (prepared, setup_submissions) = Self::prepare_device(context, &state, &kernels)?;
        Ok(Self {
            state,
            kernels,
            preprocess,
            prepared,
            setup_submissions,
            diffusion_psfs: Mutex::new(DiffusionPsfCache::default()),
        })
    }

    fn prepare_device(
        context: &GpuContext,
        state: &UnifiedState,
        kernels: &UnifiedKernels,
    ) -> Result<(PreparedDevice, Vec<crate::graph::ExecutionReport>)> {
        let resolution = state.parameters.settings.lut_resolution;
        let cube = cube_values(resolution)?;
        let cells = cube_values(resolution - 1)?;
        let hanatos_response = zeroes(context, HANATOS_SIZE * HANATOS_SIZE * 3)?;
        let midgray = zeroes(context, 81)?;
        let compensated_midgray = zeroes(context, 81)?;
        let debug_midgray_raw = zeroes(context, 6)?;
        let pre_dir_curves = zeroes(context, state.point_count * 3 + 4)?;
        let print_axes = zeroes(context, state.print_point_count * 3)?;
        let print_curves = zeroes(context, state.print_point_count * 3)?;
        let native_table = |enabled, values| {
            if enabled {
                zeroes(context, values)
            } else {
                Ok(state.spectral.placeholder.clone())
            }
        };
        let use_enlarger_lut = state.parameters.settings.use_enlarger_lut;
        let use_scanner_lut = state.parameters.settings.use_scanner_lut;
        let enlarger_samples = native_table(use_enlarger_lut, cube)?;
        let enlarger_slope_x = native_table(use_enlarger_lut, cube)?;
        let enlarger_slope_y = native_table(use_enlarger_lut, cube)?;
        let enlarger_slope_z = native_table(use_enlarger_lut, cube)?;
        let enlarger_cell_min = native_table(use_enlarger_lut, cells)?;
        let enlarger_cell_max = native_table(use_enlarger_lut, cells)?;
        let scanner_cube = native_table(use_scanner_lut, cube)?;
        let scanner_slope_x = native_table(use_scanner_lut, cube)?;
        let scanner_slope_y = native_table(use_scanner_lut, cube)?;
        let scanner_slope_z = native_table(use_scanner_lut, cube)?;
        let scanner_cell_min = native_table(use_scanner_lut, cells)?;
        let scanner_cell_max = native_table(use_scanner_lut, cells)?;
        let negative_calibration_active = state.scanner_calibration
            == scanner_calibration::ScannerCalibration::NegativePrint
            && state.collect_rank > TAP_RANK_CMY_FILM
            && !state.parameters.io.scan_film;
        let positive_calibration_active = state.scanner_calibration
            == scanner_calibration::ScannerCalibration::PositiveFilm
            && state.collect_rank >= 2;
        let calibration_active = negative_calibration_active || positive_calibration_active;
        let scanner_calibration = if calibration_active {
            zeroes(context, scanner_calibration::PACK_VALUES)?
        } else {
            state.spectral.placeholder.clone()
        };
        let needs_output_cmax = state.cam16.is_some()
            || state.jzazbz.is_some()
            || matches!(
                state.parameters.io.output_gamut_compress.algorithm.as_str(),
                "oklch" | "oklrab"
            );
        let output_cmax = zeroes(context, if needs_output_cmax { CMAX_VALUES } else { 1 })?;

        // Setup is split into two explicit submissions only when Hanatos owns a
        // large response table; remaining profile tables share the second graph.
        // Neither graph reads a scalar or image back to the host.
        let mut reports = Vec::new();
        let response = if let Some(build) = state.hanatos_build {
            let original = zeroes(context, HANATOS_SIZE * HANATOS_SIZE * 3)?;
            let prepared_sensitivity = zeroes(context, 81 * 3)?;
            let sensor = state.spectral.film_sensitivity.clone();
            let illuminant = upload_spectral(
                context,
                &standard_illuminant(&state.parameters.film.info.reference_illuminant)?,
            )?;
            let source = upload(context, &hanatos_source_spectra()?)?;
            let build_uniform = uniform(context, &build)?;
            let mut graph = ComputeGraph::new(context, 24)?;
            graph.dispatch(
                kernels.hanatos_setup.get(context)?,
                &[&build_uniform, &sensor, &illuminant, &prepared_sensitivity],
                81,
                1,
            )?;
            graph.dispatch(
                kernels.hanatos_table.get(context)?,
                &[&build_uniform, &source, &prepared_sensitivity, &original],
                HANATOS_SIZE,
                HANATOS_SIZE,
            )?;
            let selected = if let Some(remap) = state.remap {
                let remap_uniform = uniform(context, &remap)?;
                let lower = if remap.algorithm == 1 {
                    zeroes(context, CMAX_VALUES)?
                } else {
                    upload(context, &[0.0])?
                };
                let upper = if remap.algorithm == 1 {
                    upload(context, &vec![0.5; CMAX_VALUES])?
                } else {
                    upload(context, &[0.0])?
                };
                if remap.algorithm == 1 {
                    for _ in 0..BISECTIONS {
                        graph.dispatch(
                            kernels.hanatos_cmax.get(context)?,
                            &[&remap_uniform, &state.locus, &lower, &upper],
                            720,
                            64,
                        )?;
                    }
                }
                graph.dispatch(
                    kernels.hanatos_remap.get(context)?,
                    &[
                        &remap_uniform,
                        &original,
                        &hanatos_response,
                        &state.locus,
                        &lower,
                    ],
                    HANATOS_SIZE,
                    HANATOS_SIZE,
                )?;
                hanatos_response.clone()
            } else {
                original
            };
            reports.push(graph.finish()?);
            selected
        } else {
            hanatos_response.clone()
        };

        let mut graph = ComputeGraph::new(context, 64)?;
        // Print balancing is prepared even for scans only when printing is
        // requested; tap-limited film/log cases avoid unnecessary work.
        if state.collect_rank > TAP_RANK_CMY_FILM && !state.parameters.io.scan_film {
            let compensation = 2.0f64.powf(state.parameters.camera.exposure_compensation_ev);
            let mid_input = upload(
                context,
                &[
                    0.184,
                    0.184,
                    0.184,
                    (0.184 * compensation) as f32,
                    (0.184 * compensation) as f32,
                    (0.184 * compensation) as f32,
                ],
            )?;
            let mid_raw = debug_midgray_raw.clone();
            if state.hanatos_build.is_some() {
                let mut fp = state.hanatos_forward;
                fp.width = 2;
                fp.height = 1;
                let input_space = find_rgb_space("sRGB")?;
                let illuminant =
                    standard_illuminant(&state.parameters.film.info.reference_illuminant)?;
                let reference = spektrafilm::color::illuminant_xy_from_spectrum(&illuminant);
                let cat = if reference == input_space.whitepoint {
                    [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
                } else {
                    chromatic_adaptation_matrix(input_space.whitepoint, reference, "CAT16")?
                };
                fp.rgb_to_xyz = shader_matrix(input_space.matrix_rgb_to_xyz);
                fp.cat16 = shader_matrix(cat);
                fp.cctf = 0;
                let fp = uniform(context, &fp)?;
                graph.dispatch(
                    kernels.forward_hanatos.get(context)?,
                    &[&fp, &mid_input, &response, &mid_raw],
                    2,
                    1,
                )?;
            } else {
                let mut mp = state.mallett;
                mp.width = 2;
                mp.height = 1;
                let input_space = find_rgb_space("sRGB")?;
                let reference = find_rgb_space("sRGB")?;
                mp.input_matrix = shader_matrix(input_space.matrix_rgb_to_xyz);
                mp.adaptation_matrix =
                    shader_matrix([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]);
                mp.output_matrix = shader_matrix(reference.matrix_xyz_to_rgb);
                mp.decode_adjust = 0;
                mp.decode_transform = 0;
                mp.grade = [1.0, 1.0, 1.0, 0.0];
                let mp = uniform(context, &mp)?;
                graph.dispatch(&kernels.forward_mallett, &[&mp, &mid_input, &mid_raw], 2, 1)?;
            }
            let mid_params = uniform(
                context,
                &MidgrayParams {
                    width: 2,
                    height: 1,
                    point_count: state.point_count as u32,
                    _pad: 0,
                    curve: [1.0, 0.0, 0.0, 0.0],
                },
            )?;
            graph.dispatch(
                &kernels.midgray,
                &[
                    &mid_params,
                    &mid_raw,
                    &state.axes,
                    &state.midgray_curves,
                    &state.spectral.film_channel_density,
                    &state.spectral.film_base_density,
                    &midgray,
                    &compensated_midgray,
                ],
                2,
                1,
            )?;
        }
        if state.parameters.film_render.dir_couplers.active && state.collect_rank > 2 {
            let dir_params = |operation| {
                uniform(
                    context,
                    &DirParams {
                        width: 0,
                        height: 0,
                        point_count: state.point_count as u32,
                        operation,
                        flags: if state.parameters.film.is_positive() {
                            DIR_POSITIVE
                        } else {
                            0
                        },
                        _pad0: 0,
                        _pad1: 0,
                        _pad2: 0,
                        matrix_donor: state.dir_matrix,
                        diffusion: [0.0; 4],
                        curve: [
                            (1.0 / state.parameters.film_render.density_curve_gamma) as f32,
                            0.0,
                            0.0,
                            0.0,
                        ],
                    },
                )
            };
            let p = dir_params(OP_DIR_CURVE_MAXIMA)?;
            graph.dispatch(
                &kernels.dir,
                &[
                    &p,
                    &state.curves,
                    &state.axes,
                    &state.curves,
                    &pre_dir_curves,
                    &state.spectral.placeholder,
                    &state.spectral.placeholder,
                    &state.spectral.placeholder,
                    &state.spectral.placeholder,
                    &state.spectral.placeholder,
                ],
                1,
                1,
            )?;
            let p = dir_params(OP_DIR_BUILD_CURVES)?;
            graph.dispatch(
                &kernels.dir,
                &[
                    &p,
                    &state.curves,
                    &state.axes,
                    &state.curves,
                    &pre_dir_curves,
                    &state.spectral.placeholder,
                    &state.spectral.placeholder,
                    &state.spectral.placeholder,
                    &state.spectral.placeholder,
                    &state.spectral.placeholder,
                ],
                state.point_count,
                3,
            )?;
        }
        if state.collect_rank > TAP_RANK_CMY_FILM && !state.parameters.io.scan_film {
            let curve_params = uniform(context, &state.print_curve)?;
            graph.dispatch(
                &kernels.print_curve_build,
                &[
                    &curve_params,
                    &state.spectral.print_curve_centers,
                    &state.spectral.print_curve_amplitudes,
                    &state.spectral.print_curve_sigmas,
                    &state.spectral.print_log_exposure,
                    &print_axes,
                    &print_curves,
                ],
                state.print_point_count,
                3,
            )?;
            if state.parameters.settings.use_enlarger_lut {
                let params = uniform(context, &state.enlarger)?;
                graph.dispatch(
                    &kernels.enlarger_setup,
                    &[
                        &params,
                        &state.spectral.film_channel_density,
                        &state.spectral.film_base_density,
                        &state.spectral.print_sensitivity,
                        &state.spectral.source_illuminant,
                        &state.spectral.dichroic,
                        &midgray,
                        &compensated_midgray,
                        &enlarger_samples,
                    ],
                    resolution,
                    resolution * resolution,
                )?;
                graph.dispatch(
                    &kernels.enlarger_prepare,
                    &[
                        &params,
                        &enlarger_samples,
                        &enlarger_slope_x,
                        &enlarger_slope_y,
                        &enlarger_slope_z,
                        &enlarger_cell_min,
                        &enlarger_cell_max,
                    ],
                    resolution,
                    resolution * resolution,
                )?;
            }
            if negative_calibration_active {
                // PrintingStage installs two explicit 1x1 reference exposures
                // before correction. Evaluate those exposures on-device through
                // the direct enlarger (also when the frame uses its native LUT),
                // develop with original measured curves, then reuse the already
                // validated 81-band spectrum kernel. None is read by the host.
                let reference_input = upload(
                    context,
                    &[
                        state.enlarger.bounds_min[0],
                        state.enlarger.bounds_min[1],
                        state.enlarger.bounds_min[2],
                        state.enlarger.bounds_max[0],
                        state.enlarger.bounds_max[1],
                        state.enlarger.bounds_max[2],
                    ],
                )?;
                let reference_raw = zeroes(context, scanner_calibration::REFERENCE_VALUES)?;
                let reference_cmy = zeroes(context, scanner_calibration::REFERENCE_VALUES)?;
                let reference_log_xyz = zeroes(context, scanner_calibration::REFERENCE_VALUES)?;
                let enlarger = uniform(
                    context,
                    &EnlargerParams {
                        width: 2,
                        height: 1,
                        ..state.enlarger
                    },
                )?;
                graph.dispatch(
                    &kernels.enlarger_direct,
                    &[
                        &enlarger,
                        &reference_input,
                        &state.spectral.film_channel_density,
                        &state.spectral.film_base_density,
                        &state.spectral.print_sensitivity,
                        &state.spectral.source_illuminant,
                        &state.spectral.dichroic,
                        &midgray,
                        &compensated_midgray,
                        &reference_raw,
                    ],
                    2,
                    1,
                )?;
                let develop = uniform(
                    context,
                    &scanner_calibration::params(
                        &state.parameters,
                        scanner_calibration::OP_DEVELOP_REFERENCES,
                        2,
                        1,
                    ),
                )?;
                graph.dispatch(
                    &kernels.scanner_calibration,
                    &[
                        &develop,
                        &state.spectral.calibration_log_exposure,
                        &state.spectral.calibration_reference_curves,
                        &state.spectral.scan_base_density,
                        &scanner_calibration,
                        &reference_raw,
                        &reference_cmy,
                    ],
                    2,
                    1,
                )?;
                let spectrum = uniform(
                    context,
                    &SpectrumParams {
                        width: 2,
                        height: 1,
                        ..state.spectrum
                    },
                )?;
                graph.dispatch(
                    &kernels.spectrum,
                    &[
                        &spectrum,
                        &reference_cmy,
                        &state.spectral.scan_channel_density,
                        &state.spectral.scan_base_density,
                        &state.spectral.scan_illuminant,
                        &state.spectral.cmfs,
                        &reference_log_xyz,
                    ],
                    2,
                    1,
                )?;
                let finalize = uniform(
                    context,
                    &scanner_calibration::params(
                        &state.parameters,
                        scanner_calibration::OP_FINALIZE,
                        1,
                        1,
                    ),
                )?;
                graph.dispatch(
                    &kernels.scanner_calibration,
                    &[
                        &finalize,
                        &state.spectral.calibration_log_exposure,
                        &state.spectral.calibration_reference_curves,
                        &state.spectral.scan_base_density,
                        &scanner_calibration,
                        &reference_log_xyz,
                        &reference_raw,
                    ],
                    1,
                    1,
                )?;
            }
        }
        if positive_calibration_active {
            // Positive scans use the film's maximum measured density as black
            // and zero density as white. No print stage or host scalar readback
            // participates in these two 1x1 film references.
            let black = nanmax_columns(&state.parameters.film.data.density_curves);
            let reference_cmy = upload(
                context,
                &[
                    black[0] as f32,
                    black[1] as f32,
                    black[2] as f32,
                    0.0,
                    0.0,
                    0.0,
                ],
            )?;
            let reference_log_xyz = zeroes(context, scanner_calibration::REFERENCE_VALUES)?;
            let calibration_output = zeroes(context, scanner_calibration::REFERENCE_VALUES)?;
            let spectrum = uniform(
                context,
                &SpectrumParams {
                    width: 2,
                    height: 1,
                    ..state.spectrum
                },
            )?;
            graph.dispatch(
                &kernels.spectrum,
                &[
                    &spectrum,
                    &reference_cmy,
                    &state.spectral.scan_channel_density,
                    &state.spectral.scan_base_density,
                    &state.spectral.scan_illuminant,
                    &state.spectral.cmfs,
                    &reference_log_xyz,
                ],
                2,
                1,
            )?;
            let finalize = uniform(
                context,
                &scanner_calibration::params(
                    &state.parameters,
                    scanner_calibration::OP_FINALIZE,
                    1,
                    1,
                ),
            )?;
            graph.dispatch(
                &kernels.scanner_calibration,
                &[
                    &finalize,
                    &state.spectral.calibration_log_exposure,
                    &state.spectral.calibration_reference_curves,
                    &state.spectral.scan_base_density,
                    &scanner_calibration,
                    &reference_log_xyz,
                    &calibration_output,
                ],
                1,
                1,
            )?;
        }
        if state.collect_rank >= 4 && state.parameters.settings.use_scanner_lut {
            let scanner = uniform(
                context,
                &ScannerParams {
                    sample_count: 1,
                    ..state.scanner
                },
            )?;
            graph.dispatch(
                &kernels.scanner_cube,
                &[
                    &scanner,
                    &state.spectral.scan_channel_density,
                    &state.spectral.scan_base_density,
                    &state.spectral.scan_illuminant,
                    &state.spectral.cmfs,
                    &scanner_cube,
                ],
                resolution * resolution * resolution,
                1,
            )?;
            graph.dispatch(
                &kernels.scanner_slopes,
                &[
                    &scanner,
                    &scanner_cube,
                    &scanner_slope_x,
                    &scanner_slope_y,
                    &scanner_slope_z,
                ],
                resolution * resolution * resolution,
                1,
            )?;
            graph.dispatch(
                &kernels.scanner_cells,
                &[
                    &scanner,
                    &scanner_cube,
                    &scanner_cell_min,
                    &scanner_cell_max,
                ],
                (resolution - 1) * (resolution - 1) * (resolution - 1),
                1,
            )?;
        }
        if let Some(cam) = state.cam16 {
            let upper = upload(context, &vec![CAM16_CMAX_UPPER as f32; CMAX_VALUES])?;
            let profile = uniform(
                context,
                &cam16_profile(
                    &state.parameters.io.output_color_space,
                    720,
                    64,
                    state.parameters.io.output_gamut_compress.knee,
                    None,
                ),
            )?;
            let _ = cam;
            for _ in 0..BISECTIONS {
                graph.dispatch(
                    kernels.cam16_builder.get(context)?,
                    &[&profile, &output_cmax, &upper],
                    720,
                    64,
                )?;
            }
        } else if matches!(
            state.parameters.io.output_gamut_compress.algorithm.as_str(),
            "oklch" | "oklrab"
        ) {
            let output_space = find_rgb_space(&state.parameters.io.output_color_space)?;
            let profile = uniform(
                context,
                &CmaxParams {
                    width: 720,
                    height: 64,
                    chroma_upper: OKLRAB_CMAX_UPPER,
                    _pad: 0,
                    output_matrix: shader_matrix(output_space.matrix_xyz_to_rgb),
                    m2_inverse: shader_matrix(mat_inv(&OKLAB_M2)),
                    m1_inverse: shader_matrix(mat_inv(&OKLAB_M1)),
                },
            )?;
            let upper = upload(context, &vec![OKLRAB_CMAX_UPPER; CMAX_VALUES])?;
            let builder = if state.parameters.io.output_gamut_compress.algorithm == "oklrab" {
                kernels.oklrab_builder.get(context)?
            } else {
                kernels.oklch_builder.get(context)?
            };
            for _ in 0..BISECTIONS {
                graph.dispatch(builder, &[&profile, &output_cmax, &upper], 720, 64)?;
            }
        } else if let Some(jzazbz) = state.jzazbz {
            let profile = uniform(
                context,
                &JzazbzOutputParams {
                    width: 720,
                    height: 64,
                    ..jzazbz
                },
            )?;
            let upper = upload(context, &vec![JZAZBZ_CMAX_UPPER; CMAX_VALUES])?;
            let scratch = zeroes(context, CMAX_VALUES)?;
            for _ in 0..BISECTIONS {
                graph.dispatch(
                    kernels.jzazbz_builder.get(context)?,
                    &[
                        &profile,
                        &output_cmax,
                        &upper,
                        &state.spectral.placeholder,
                        &scratch,
                    ],
                    720,
                    64,
                )?;
            }
        }
        if graph.operation_count() > 0 {
            reports.push(graph.finish()?);
        }

        Ok((
            PreparedDevice {
                hanatos_response: response,
                midgray,
                compensated_midgray,
                debug_midgray_raw,
                pre_dir_curves,
                print_axes,
                print_curves,
                enlarger_samples,
                enlarger_slope_x,
                enlarger_slope_y,
                enlarger_slope_z,
                enlarger_cell_min,
                enlarger_cell_max,
                scanner_cube,
                scanner_slope_x,
                scanner_slope_y,
                scanner_slope_z,
                scanner_cell_min,
                scanner_cell_max,
                scanner_calibration,
                output_cmax,
            },
            reports,
        ))
    }
}

struct FrameRecorder<'a> {
    context: &'a GpuContext,
    diffusion_psfs: &'a mut DiffusionPsfCache,
    graph: ComputeGraph<'a>,
    graph_capacity: usize,
    policy: FrameExecutionPolicy,
    completed_operations: usize,
    completed_reports: Vec<crate::graph::ExecutionReport>,
    width: usize,
    height: usize,
    pixel_size_um: f64,
    /// Host-visible preprocessing storage whose last GPU read precedes the
    /// final pack. It can become the sole output/status readback allocation.
    input_readback: Option<Arc<GpuBuffer>>,
    diagnostics: Arc<GpuBuffer>,
    filter_scratch: Arc<GpuBuffer>,
    filter_destination: Arc<GpuBuffer>,
    filter_coefficients: Arc<GpuBuffer>,
    filter_null_accumulator: Arc<GpuBuffer>,
    diffusion_scratch: Option<(usize, [Arc<GpuBuffer>; 4])>,
    diffusion_tiled_workspace: DiffusionTiledWorkspace,
    arenas: Vec<Arc<GpuBuffer>>,
    stages: Vec<StageReport>,
}

impl<'a> FrameRecorder<'a> {
    fn new(
        context: &'a GpuContext,
        diffusion_psfs: &'a mut DiffusionPsfCache,
        width: usize,
        height: usize,
        pixel_size_um: f64,
        capacity: usize,
    ) -> Result<Self> {
        Self::new_with_policy(
            context,
            diffusion_psfs,
            width,
            height,
            pixel_size_um,
            capacity,
            FrameExecutionPolicy::from_env(),
        )
    }

    fn new_with_policy(
        context: &'a GpuContext,
        diffusion_psfs: &'a mut DiffusionPsfCache,
        width: usize,
        height: usize,
        pixel_size_um: f64,
        capacity: usize,
        policy: FrameExecutionPolicy,
    ) -> Result<Self> {
        let graph_capacity = 512usize.saturating_add(capacity);
        let graph = Self::graph_for_policy(context, graph_capacity, policy)?;
        Ok(Self {
            context,
            diffusion_psfs,
            graph,
            graph_capacity,
            policy,
            completed_operations: 0,
            completed_reports: Vec::new(),
            width,
            height,
            pixel_size_um,
            input_readback: None,
            diagnostics: zeroes(context, 4)?,
            filter_scratch: device_frame_buffer(context, width * height * 3)?,
            filter_destination: device_frame_buffer(context, width * height * 3)?,
            filter_coefficients: Arc::new(context.buffer(
                FILTER_COEFFICIENT_BYTES,
                vk::BufferUsageFlags::STORAGE_BUFFER,
            )?),
            // Standalone Gaussian/component-3 bindings never accumulate. Keep
            // a valid placeholder, not a full RGB zero-filled plane.
            filter_null_accumulator: zeroes(context, 1)?,
            diffusion_scratch: None,
            diffusion_tiled_workspace: DiffusionTiledWorkspace::default(),
            arenas: Vec::new(),
            stages: Vec::new(),
        })
    }

    fn graph_for_policy(
        context: &'a GpuContext,
        capacity: usize,
        policy: FrameExecutionPolicy,
    ) -> Result<ComputeGraph<'a>> {
        let mut graph = ComputeGraph::new(context, capacity)?;
        if policy == FrameExecutionPolicy::Constrained {
            graph.submit_operations_individually();
        }
        Ok(graph)
    }

    fn allocate_size(&mut self, width: usize, height: usize) -> Result<Arc<GpuBuffer>> {
        let buffer = device_frame_buffer(self.context, width * height * 3)?;
        self.arenas.push(buffer.clone());
        Ok(buffer)
    }

    fn allocate(&mut self) -> Result<Arc<GpuBuffer>> {
        self.allocate_size(self.width, self.height)
    }

    fn mark(&mut self, name: &'static str) {
        // Labels live beside the operation stream, so timestamp collection does
        // not change dispatch counts, capacity, barriers, or production readback.
        self.graph.mark_timestamp(name);
        let end = self.completed_operations + self.graph.operation_count();
        let start = self
            .stages
            .iter()
            .map(|stage| stage.operations)
            .sum::<usize>();
        self.stages.push(StageReport {
            name,
            operations: end - start,
        });
    }

    fn finish_phase_if_requested(
        &mut self,
        persistent: &Arc<GpuBuffer>,
        label: &'static str,
    ) -> Result<()> {
        if !matches!(
            self.policy,
            FrameExecutionPolicy::Phased | FrameExecutionPolicy::Constrained
        ) || self.graph.operation_count() == 0
        {
            return Ok(());
        }
        let replacement = Self::graph_for_policy(self.context, self.graph_capacity, self.policy)?;
        let graph = std::mem::replace(&mut self.graph, replacement);
        let phase = self.completed_reports.len();
        let trace = std::env::var_os("SPEKTRAFILM_GPU_TRACE").is_some();
        let started = std::time::Instant::now();
        if trace {
            eprintln!(
                "[gpu-phase] begin phase={phase} name={label} operations={}",
                graph.operation_count()
            );
        }
        let report = graph.finish().map_err(|error| {
            if trace {
                eprintln!("[gpu-phase] failed phase={phase} name={label}: {error}");
            }
            error
        })?;
        if trace {
            eprintln!(
                "[gpu-phase] complete phase={phase} name={label} submissions={} duration_ms={}",
                report.frame_submissions,
                started.elapsed().as_millis()
            );
        }
        // The fence above proves the producer is complete. The result's physical
        // backing stays bound while dead phase views leave the next lifetime plan.
        persistent.mark_persistent()?;
        self.completed_operations += report.operations;
        self.completed_reports.push(report);
        self.arenas.clear();
        self.diffusion_scratch = None;
        self.diffusion_tiled_workspace = DiffusionTiledWorkspace::default();
        let old_scratch = std::mem::replace(
            &mut self.filter_scratch,
            self.filter_null_accumulator.clone(),
        );
        let old_destination = std::mem::replace(
            &mut self.filter_destination,
            self.filter_null_accumulator.clone(),
        );
        // Drop both old owners before allocating the next phase's scratch pair.
        drop((old_scratch, old_destination));
        self.filter_scratch = device_frame_buffer(self.context, self.width * self.height * 3)?;
        self.filter_destination = device_frame_buffer(self.context, self.width * self.height * 3)?;
        Ok(())
    }
}

fn merge_frame_reports(
    reports: impl IntoIterator<Item = crate::graph::ExecutionReport>,
) -> crate::graph::ExecutionReport {
    let mut merged = crate::graph::ExecutionReport {
        frame_submissions: 0,
        operations: 0,
        dispatches: 0,
        copies: 0,
        fills: 0,
        stage_timings: Vec::new(),
    };
    for report in reports {
        let operation_offset = merged.operations;
        merged.frame_submissions += report.frame_submissions;
        merged.operations += report.operations;
        merged.dispatches += report.dispatches;
        merged.copies += report.copies;
        merged.fills += report.fills;
        merged
            .stage_timings
            .extend(report.stage_timings.into_iter().map(|mut timing| {
                timing.end_operation += operation_offset;
                timing
            }));
    }
    merged
}

#[derive(Clone, Copy)]
struct DiffusionPlan {
    family: u32,
    radius: usize,
    scatter: f64,
    fft_width: usize,
    fft_height: usize,
    log_width: u32,
    log_height: u32,
    complex_values: usize,
    image_values: usize,
}

impl DiffusionPlan {
    fn new(
        width: usize,
        height: usize,
        p: &DiffusionFilterParams,
        pixel_size_um: f64,
    ) -> Result<Self> {
        let family = match p.filter_family.as_str() {
            "glimmerglass" => 0,
            "black_pro_mist" => 1,
            "pro_mist" => 2,
            "cinebloom" => 3,
            other => {
                return Err(unsupported(format!(
                    "unknown diffusion family {other:?}; refusing representative-Gaussian fallback"
                )))
            }
        };
        require(
            pixel_size_um.is_finite() && pixel_size_um > 0.0,
            "diffusion pixel size must be positive and finite",
        )?;
        let scatter = diffusion_filter_scatter(p.strength, &p.filter_family);
        let radius = diffusion_filter_halo_px(p, pixel_size_um, width, height);
        require(
            radius > 0 && scatter > 0.0,
            "active diffusion must have a nonzero PSF",
        )?;
        let overflow =
            || unsupported("reflected FFT diffusion dimensions exceed addressable limits");
        let diameter = radius
            .checked_mul(2)
            .and_then(|v| v.checked_add(1))
            .ok_or_else(overflow)?;
        let padding = radius.checked_mul(2).ok_or_else(overflow)?;
        let padded_width = width.checked_add(padding).ok_or_else(overflow)?;
        let padded_height = height.checked_add(padding).ok_or_else(overflow)?;
        let linear_width = padded_width
            .checked_add(diameter - 1)
            .ok_or_else(overflow)?;
        let linear_height = padded_height
            .checked_add(diameter - 1)
            .ok_or_else(overflow)?;
        let fft_width = linear_width
            .checked_next_power_of_two()
            .ok_or_else(overflow)?;
        let fft_height = linear_height
            .checked_next_power_of_two()
            .ok_or_else(overflow)?;
        let complex_values = fft_width
            .checked_mul(fft_height)
            .and_then(|v| v.checked_mul(3))
            .and_then(|v| v.checked_mul(2))
            .ok_or_else(overflow)?;
        let image_values = width
            .checked_mul(height)
            .and_then(|v| v.checked_mul(3))
            .ok_or_else(overflow)?;
        Ok(Self {
            family,
            radius,
            scatter,
            fft_width,
            fft_height,
            log_width: fft_width.trailing_zeros(),
            log_height: fft_height.trailing_zeros(),
            complex_values,
            image_values,
        })
    }
}

#[derive(Clone, Copy)]
struct DiffusionPass {
    operation: u32,
    half_span: u32,
    source_side: u32,
    inverse: bool,
    transform_psf: bool,
}

fn diffusion_pass(
    operation: u32,
    half_span: u32,
    source_side: u32,
    inverse: bool,
    transform_psf: bool,
) -> DiffusionPass {
    DiffusionPass {
        operation,
        half_span,
        source_side,
        inverse,
        transform_psf,
    }
}

fn unified_diffusion_tiles(
    p: &DiffusionFilterParams,
    width: usize,
    height: usize,
    pixel_size_um: f64,
    per_complex_buffer_limit: u64,
) -> Result<(Vec<DiffusionTile>, usize)> {
    super::diffusion_schedule::plan_diffusion_tiles(
        p,
        width,
        height,
        pixel_size_um,
        per_complex_buffer_limit,
    )
}

fn unified_frame_diffusion_tiles(
    context: &GpuContext,
    p: &DiffusionFilterParams,
    width: usize,
    height: usize,
    pixel_size_um: f64,
) -> Result<(Vec<DiffusionTile>, usize, bool)> {
    let original_limit = context.max_band_bytes();
    match unified_diffusion_tiles(p, width, height, pixel_size_um, original_limit) {
        Ok((tiles, operations)) => Ok((tiles, operations, false)),
        Err(original) => {
            let compact_real_b = std::env::var_os("SPEKTRAFILM_DIFFUSION_PACKED")
                .is_none_or(|value| value != "0")
                && std::env::var_os("SPEKTRAFILM_DIFFUSION_REAL_B")
                    .is_none_or(|value| value != "0")
                && std::env::var_os("SPEKTRAFILM_DIFFUSION_REAL_B_PSF")
                    .is_none_or(|value| value != "0");
            if !compact_real_b {
                return Err(original);
            }
            // Only the half-spectrum real-B representation makes larger PSF
            // geometries viable within the unchanged aggregate live budget.
            // Try its larger bounded grid solely after the ordinary cap fails.
            let expanded_limit = (context.max_live_bytes() / 4)
                .min(context.max_buffer_size())
                .max(original_limit);
            unified_diffusion_tiles(p, width, height, pixel_size_um, expanded_limit)
                .map(|(tiles, operations)| (tiles, operations, true))
                .map_err(|_| original)
        }
    }
}

#[allow(dead_code)]
fn legacy_unified_diffusion_tiles(
    p: &DiffusionFilterParams,
    width: usize,
    height: usize,
    pixel_size_um: f64,
) -> Result<(Vec<DiffusionTile>, usize)> {
    if !p.active || p.strength <= 0.0 || p.spatial_scale <= 0.0 {
        return Ok((Vec::new(), 0));
    }
    let radius = diffusion_filter_halo_px(p, pixel_size_um, width, height);
    let (suggested_width, suggested_height) = suggested_diffusion_tile_size(radius);
    let (tile_width, tile_height) = if radius >= 256 {
        // Tiny tiles would turn the complete frame into hundreds of thousands
        // of dependent dispatches. Large-radius cases retain a 256-pixel core
        // and reject any excessive FFT/arena plan instead.
        (256, 256)
    } else {
        (suggested_width, suggested_height)
    };
    let tiles = covering_diffusion_tiles(width, height, tile_width, tile_height)?;
    let mut fft_width = 1usize;
    let mut fft_height = 1usize;
    for tile in &tiles {
        let padded = radius.saturating_mul(4);
        fft_width = fft_width.max(
            tile.width()
                .saturating_add(padded)
                .checked_next_power_of_two()
                .ok_or_else(|| unsupported("tiled FFT width overflow"))?,
        );
        fft_height = fft_height.max(
            tile.height()
                .saturating_add(padded)
                .checked_next_power_of_two()
                .ok_or_else(|| unsupported("tiled FFT height overflow"))?,
        );
    }
    // Each tile pays input setup, forward row/column stages, multiplication,
    // inverse row/column stages, and crop. One more slot covers PSF setup.
    let per_tile = 3usize
        .saturating_add(2 * fft_width.trailing_zeros() as usize)
        .saturating_add(2 * fft_height.trailing_zeros() as usize);
    let operation_estimate = (3usize
        .saturating_add(fft_width.trailing_zeros() as usize)
        .saturating_add(fft_height.trailing_zeros() as usize))
    .saturating_mul(3)
    .saturating_add(3 * tiles.len().saturating_mul(per_tile));
    require(
        operation_estimate <= 48 * 1024,
        format!(
            "tiled diffusion needs {operation_estimate} dispatches, exceeding the explicit per-stage graph limit; radius={radius}, tile={tile_width}x{tile_height}"
        ),
    )?;
    Ok((tiles, operation_estimate))
}

impl UnifiedPreparedSimulation {
    fn record_diffusion(
        &self,
        frame: &mut FrameRecorder<'_>,
        source: &Arc<GpuBuffer>,
        p: &DiffusionFilterParams,
        camera: bool,
    ) -> Result<Arc<GpuBuffer>> {
        if !p.active || p.strength <= 0.0 || p.spatial_scale <= 0.0 {
            return Ok(source.clone());
        }
        let mip_scale = if camera {
            std::env::var_os("SPEKTRAFILM_HYBRID_CAMERA_MIP")
                .and_then(|value| value.to_str().and_then(|value| value.parse::<usize>().ok()))
                .filter(|value| matches!(value, 2 | 4 | 8))
                .unwrap_or(1)
        } else {
            1
        };
        let source = if mip_scale > 1 {
            let coarse_size = (
                frame.width.div_ceil(mip_scale),
                frame.height.div_ceil(mip_scale),
            );
            let coarse = frame.allocate_size(coarse_size.0, coarse_size.1)?;
            super::hybrid_mip::record_mip_resize(
                frame.context,
                &mut frame.graph,
                self.kernels.hybrid_mip.get(frame.context)?,
                source,
                &coarse,
                (frame.width, frame.height),
                coarse_size,
                super::hybrid_mip::MipDirection::Minify,
            )?;
            if std::env::var_os("SPEKTRAFILM_GPU_TRACE").is_some() {
                eprintln!(
                    "[hybrid-mip] coarse={}x{} full={}x{} scale={mip_scale}",
                    coarse_size.0, coarse_size.1, frame.width, frame.height
                );
            }
            coarse
        } else {
            source.clone()
        };
        let diffusion_size = if mip_scale > 1 {
            (
                frame.width.div_ceil(mip_scale),
                frame.height.div_ceil(mip_scale),
            )
        } else {
            (frame.width, frame.height)
        };
        let pixel_size_um =
            self.pixel_size_um(frame) * frame.width as f64 / diffusion_size.0 as f64;
        let (tiles, _, expanded_per_buffer_budget) = unified_frame_diffusion_tiles(
            frame.context,
            p,
            diffusion_size.0,
            diffusion_size.1,
            pixel_size_um,
        )?;
        let mut plan = DiffusionTiledPlan::new(
            diffusion_size.0,
            diffusion_size.1,
            p,
            pixel_size_um,
            &tiles,
            DiffusionOutputLayout::WholeImage,
        )?;
        plan.expanded_per_buffer_budget = expanded_per_buffer_budget;
        plan.fft_execution = plan
            .fft_execution
            .for_packed_support(packed_diffusion_supported(frame.context, &plan));
        let output = frame.allocate_size(diffusion_size.0, diffusion_size.1)?;
        // Preserve NaNs if any driver fault leaves a destination channel unwritten.
        frame.graph.fill_nan(&output)?;
        let packed = std::env::var_os("SPEKTRAFILM_DIFFUSION_PACKED")
            .is_none_or(|value| value != "0")
            && packed_diffusion_supported(frame.context, &plan);
        let real_b = packed
            && real_b_diffusion_supported(&plan)
            && std::env::var_os("SPEKTRAFILM_DIFFUSION_REAL_B").is_none_or(|value| value != "0");
        let fused = self
            .kernels
            .diffusion_fused_for(plan.fft_width, plan.fft_height);
        if real_b {
            record_diffusion_tiled_real_b(
                frame.context,
                &mut frame.graph,
                &self.kernels.diffusion_tiled,
                fused,
                &mut frame.diffusion_tiled_workspace,
                &mut *frame.diffusion_psfs,
                &plan,
                &source,
                &output,
            )?;
        } else if packed {
            record_diffusion_tiled_packed(
                frame.context,
                &mut frame.graph,
                &self.kernels.diffusion_tiled,
                fused,
                &mut frame.diffusion_tiled_workspace,
                &mut *frame.diffusion_psfs,
                &plan,
                &source,
                &output,
            )?;
        } else {
            record_diffusion_tiled(
                frame.context,
                &mut frame.graph,
                &self.kernels.diffusion_tiled,
                fused,
                &mut frame.diffusion_tiled_workspace,
                &mut *frame.diffusion_psfs,
                &plan,
                &source,
                &output,
            )?;
        }
        if mip_scale == 1 {
            return Ok(output);
        }
        let reconstructed = frame.allocate()?;
        super::hybrid_mip::record_mip_resize(
            frame.context,
            &mut frame.graph,
            self.kernels.hybrid_mip.get(frame.context)?,
            &output,
            &reconstructed,
            diffusion_size,
            (frame.width, frame.height),
            super::hybrid_mip::MipDirection::Reconstruct,
        )?;
        Ok(reconstructed)
    }

    #[allow(dead_code)]
    fn record_flat_diffusion_reference(
        &self,
        frame: &mut FrameRecorder<'_>,
        source: &Arc<GpuBuffer>,
        p: &DiffusionFilterParams,
    ) -> Result<Arc<GpuBuffer>> {
        if !p.active || p.strength <= 0.0 || p.spatial_scale <= 0.0 {
            return Ok(source.clone());
        }
        let pixel_size = self.pixel_size_um(frame);
        let plan = DiffusionPlan::new(frame.width, frame.height, p, pixel_size)?;
        let complex_bytes = (plan.complex_values * 4) as u64;
        let total_bytes = complex_bytes * 4 + (plan.image_values * 8) as u64;
        require(complex_bytes <= frame.context.max_band_bytes() && total_bytes <= frame.context.max_buffer_size(),
            format!("reflected FFT diffusion needs {complex_bytes} bytes per plane and {total_bytes} total"))?;
        let output = frame.allocate()?;
        let [signal_a, signal_b, psf_a, psf_b] = match &frame.diffusion_scratch {
            Some((values, [a, b, c, d])) if *values == plan.complex_values => {
                [a.clone(), b.clone(), c.clone(), d.clone()]
            }
            _ => {
                let buffers = [
                    device_frame_buffer(frame.context, plan.complex_values)?,
                    device_frame_buffer(frame.context, plan.complex_values)?,
                    device_frame_buffer(frame.context, plan.complex_values)?,
                    device_frame_buffer(frame.context, plan.complex_values)?,
                ];
                frame.diffusion_scratch = Some((plan.complex_values, buffers.clone()));
                buffers
            }
        };
        let dispatch = |pass: DiffusionPass,
                        dimensions: (usize, usize),
                        graph: &mut ComputeGraph<'_>|
         -> Result<()> {
            let params = uniform(
                frame.context,
                &DiffusionParams {
                    image: [
                        frame.width as u32,
                        frame.height as u32,
                        plan.radius as u32,
                        pass.operation,
                    ],
                    fft: [
                        plan.fft_width as u32,
                        plan.fft_height as u32,
                        pass.half_span,
                        pass.source_side,
                    ],
                    control: [
                        u32::from(pass.inverse),
                        plan.family,
                        u32::from(pass.transform_psf),
                        0,
                    ],
                    scales: [
                        pixel_size as f32,
                        p.spatial_scale as f32,
                        plan.scatter as f32,
                        p.halo_warmth as f32,
                    ],
                    knobs0: [
                        p.core_intensity as f32,
                        p.halo_intensity as f32,
                        p.bloom_intensity as f32,
                        p.core_size as f32,
                    ],
                    knobs1: [p.halo_size as f32, p.bloom_size as f32, 0.0, 0.0],
                },
            )?;
            graph.dispatch(
                &self.kernels.diffusion,
                &[
                    &params, source, &output, &signal_a, &signal_b, &psf_a, &psf_b,
                ],
                dimensions.0,
                dimensions.1,
            )
        };
        dispatch(
            diffusion_pass(OP_DIFFUSION_SETUP, 0, 0, false, false),
            (3, 1),
            &mut frame.graph,
        )?;
        let mut source_side = 0;
        for (operation, stages, dimension, lines) in [
            (
                OP_DIFFUSION_FFT_ROWS,
                plan.log_width,
                plan.fft_width,
                plan.fft_height,
            ),
            (
                OP_DIFFUSION_FFT_COLUMNS,
                plan.log_height,
                plan.fft_height,
                plan.fft_width,
            ),
        ] {
            for stage in 0..stages {
                dispatch(
                    diffusion_pass(
                        operation,
                        ((dimension / 2) >> stage) as u32,
                        source_side,
                        false,
                        true,
                    ),
                    (dimension / 2, lines * 3),
                    &mut frame.graph,
                )?;
                source_side ^= 1;
            }
        }
        dispatch(
            diffusion_pass(OP_DIFFUSION_MULTIPLY, 0, source_side, false, false),
            (plan.fft_width, plan.fft_height),
            &mut frame.graph,
        )?;
        for (operation, stages, dimension, lines) in [
            (
                OP_DIFFUSION_FFT_ROWS,
                plan.log_width,
                plan.fft_width,
                plan.fft_height,
            ),
            (
                OP_DIFFUSION_FFT_COLUMNS,
                plan.log_height,
                plan.fft_height,
                plan.fft_width,
            ),
        ] {
            for stage in 0..stages {
                dispatch(
                    diffusion_pass(
                        operation,
                        ((dimension / 2) >> stage) as u32,
                        source_side,
                        true,
                        false,
                    ),
                    (dimension / 2, lines * 3),
                    &mut frame.graph,
                )?;
                source_side ^= 1;
            }
        }
        dispatch(
            diffusion_pass(OP_DIFFUSION_CROP, 0, source_side, true, false),
            (frame.width, frame.height),
            &mut frame.graph,
        )?;
        Ok(output)
    }

    #[allow(clippy::too_many_arguments)]
    fn filter_pass(
        &self,
        frame: &mut FrameRecorder<'_>,
        source: &Arc<GpuBuffer>,
        scratch: &Arc<GpuBuffer>,
        destination: &Arc<GpuBuffer>,
        coefficients: &Arc<GpuBuffer>,
        accumulator: &Arc<GpuBuffer>,
        sigma: [f64; 3],
        component: u32,
        legacy: bool,
        legacy_iir: bool,
    ) -> Result<()> {
        // Revised filters use one continuous area-integrated FIR. The deferred
        // DIR operator (#57) opts into its pre-#53 per-component FIR/IIR switch
        // so a 4096 tail does not become a ~100-pixel-radius FIR.
        let needs_iir = legacy && legacy_iir;
        let all_iir = legacy && legacy_iir;
        let vertical_operation = if component < 3 {
            OP_FILTER_IIR_VERTICAL_ACCUMULATE
        } else {
            OP_FILTER_IIR_VERTICAL
        };
        let horizontal_operation = if !needs_iir && component < 3 {
            OP_FILTER_FIR_HORIZONTAL_ACCUMULATE
        } else {
            OP_FILTER_FIR_HORIZONTAL
        };
        for (operation, dispatch) in [
            (OP_FILTER_SETUP, (3, 1)),
            (OP_FILTER_FIR_VERTICAL, (frame.width, frame.height)),
            (horizontal_operation, (frame.width, frame.height)),
            (
                OP_FILTER_IIR_HORIZONTAL,
                (64, frame.height.div_ceil(64) * 8),
            ),
            (vertical_operation, (64, frame.width.div_ceil(64) * 8)),
        ] {
            if all_iir
                && (operation == OP_FILTER_FIR_VERTICAL || operation == OP_FILTER_FIR_HORIZONTAL)
            {
                continue;
            }
            if !needs_iir
                && (operation == OP_FILTER_IIR_HORIZONTAL || operation == vertical_operation)
            {
                continue;
            }
            let params = uniform(
                frame.context,
                &FilterParams {
                    width: frame.width as u32,
                    height: frame.height as u32,
                    operation,
                    component,
                    sigma: [
                        sigma[0] as f32,
                        sigma[1] as f32,
                        sigma[2] as f32,
                        if legacy { -4.5 } else { 4.5 },
                    ],
                },
            )?;
            frame.graph.dispatch(
                &self.kernels.filter,
                &[
                    &params,
                    source,
                    scratch,
                    destination,
                    coefficients,
                    accumulator,
                ],
                dispatch.0,
                dispatch.1,
            )?;
        }
        Ok(())
    }

    fn gaussian(
        &self,
        frame: &mut FrameRecorder<'_>,
        source: &Arc<GpuBuffer>,
        sigma: [f64; 3],
        legacy: bool,
    ) -> Result<Arc<GpuBuffer>> {
        require(
            sigma.iter().all(|v| v.is_finite() && *v >= 0.0),
            "Gaussian sigma must be finite and non-negative",
        )?;
        let scratch = frame.filter_scratch.clone();
        let destination = frame.allocate()?;
        let coefficients = frame.filter_coefficients.clone();
        let accumulator = self.state.spectral.placeholder.clone();
        self.filter_pass(
            frame,
            source,
            &scratch,
            &destination,
            &coefficients,
            &accumulator,
            sigma,
            3,
            legacy,
            legacy && sigma.iter().all(|value| *value >= 3.0),
        )?;
        Ok(destination)
    }

    fn exponential(
        &self,
        frame: &mut FrameRecorder<'_>,
        source: &Arc<GpuBuffer>,
        decay: [f64; 3],
        legacy: bool,
    ) -> Result<Arc<GpuBuffer>> {
        require(
            decay.iter().all(|v| v.is_finite() && *v >= 0.0),
            "exponential decay must be finite and non-negative",
        )?;
        let accumulator = frame.allocate()?;
        for component in 0..3 {
            let scratch = frame.filter_scratch.clone();
            let destination = frame.filter_destination.clone();
            let coefficients = frame.filter_coefficients.clone();
            // The finalized vertical pass adds this component before the next
            // one reuses destination/scratch. Per-pixel addition order remains
            // component 0, then 1, then 2 with the unchanged FP32 expression.
            self.filter_pass(
                frame,
                source,
                &scratch,
                &destination,
                &coefficients,
                &accumulator,
                decay,
                component,
                legacy,
                legacy
                    && decay
                        .iter()
                        .all(|value| value * exponential_mixture_ratio(component) >= 3.0),
            )?;
        }
        Ok(accumulator)
    }

    fn record_boost(
        &self,
        frame: &mut FrameRecorder<'_>,
        source: &Arc<GpuBuffer>,
    ) -> Result<Arc<GpuBuffer>> {
        let halation = &self.state.parameters.film_render.halation;
        if halation.boost_ev == 0.0 {
            return Ok(source.clone());
        }
        let output = frame.allocate()?;
        let state = zeroes(frame.context, 8)?;
        for (operation, dispatch) in [(0, (1, 1)), (1, (frame.width, frame.height))] {
            let params = uniform(
                frame.context,
                &BoostParams {
                    width: frame.width as u32,
                    height: frame.height as u32,
                    operation,
                    _padding: 0,
                    controls: [
                        halation.boost_ev as f32,
                        halation.boost_range as f32,
                        halation.protect_ev as f32,
                        0.184,
                    ],
                },
            )?;
            frame.graph.dispatch(
                &self.kernels.boost,
                &[&params, source, &output, &state],
                dispatch.0,
                dispatch.1,
            )?;
        }
        Ok(output)
    }

    #[allow(clippy::too_many_arguments)]
    fn halation_compose(
        &self,
        frame: &mut FrameRecorder<'_>,
        operation: u32,
        bounce: usize,
        total_strength: [f64; 3],
        base: &Arc<GpuBuffer>,
        first: &Arc<GpuBuffer>,
        second: &Arc<GpuBuffer>,
        destination: &Arc<GpuBuffer>,
    ) -> Result<()> {
        let halation = &self.state.parameters.film_render.halation;
        let params = uniform(
            frame.context,
            &ComposeParams {
                width: frame.width as u32,
                height: frame.height as u32,
                operation,
                bounce_index: bounce as u32,
                scatter_amount: halation.scatter_amount as f32,
                bounce_decay: halation.halation_bounce_decay as f32,
                bounce_count: halation.halation_n_bounces as u32,
                flags: u32::from(halation.halation_renormalize),
                scatter_tail_weight: vec4(halation.scatter_tail_weight),
                halation_strength: vec4(total_strength),
            },
        )?;
        frame.graph.dispatch(
            &self.kernels.halation,
            &[&params, base, first, second, destination],
            frame.width,
            frame.height,
        )
    }

    fn record_halation(
        &self,
        frame: &mut FrameRecorder<'_>,
        source: &Arc<GpuBuffer>,
    ) -> Result<Arc<GpuBuffer>> {
        let halation = &self.state.parameters.film_render.halation;
        if !halation.active {
            return Ok(source.clone());
        }
        let pixel_size = self.pixel_size_um(frame);
        let total_strength = halation
            .halation_strength
            .map(|v| v * halation.halation_amount);
        let core_sigma = halation
            .scatter_core_um
            .map(|v| v * halation.scatter_spatial_scale / pixel_size);
        let tail_decay = halation
            .scatter_tail_um
            .map(|v| v * halation.scatter_spatial_scale / pixel_size);
        let scatter_active = halation.scatter_amount > 0.0
            && (core_sigma.iter().any(|v| *v > 0.0) || tail_decay.iter().any(|v| *v > 0.0));
        let scattered = if scatter_active {
            let core = self.gaussian(frame, source, core_sigma.map(|v| v.max(1e-6)), false)?;
            let tail = self.exponential(frame, source, tail_decay.map(|v| v.max(1e-6)), false)?;
            let output = frame.allocate()?;
            self.halation_compose(
                frame,
                OP_HALATION_SCATTER,
                0,
                total_strength,
                source,
                &core,
                &tail,
                &output,
            )?;
            output
        } else {
            source.clone()
        };
        let first_sigma = halation
            .halation_first_sigma_um
            .map(|v| v * halation.halation_spatial_scale / pixel_size);
        if halation.halation_n_bounces == 0
            || !total_strength.iter().any(|v| *v > 0.0)
            || !first_sigma.iter().any(|v| *v > 0.0)
        {
            return Ok(scattered);
        }
        let accumulated = frame.allocate()?;
        let mut last_blur = scattered.clone();
        for bounce in 1..=halation.halation_n_bounces {
            last_blur = self.gaussian(
                frame,
                &scattered,
                first_sigma.map(|v| (v * (bounce as f64).sqrt()).max(1e-6)),
                false,
            )?;
            self.halation_compose(
                frame,
                OP_HALATION_BOUNCE,
                bounce,
                total_strength,
                &scattered,
                &last_blur,
                &accumulated,
                &accumulated,
            )?;
        }
        // OP_FINAL does not read its second image. Reuse the completed bounce
        // accumulator instead of materializing another full-frame destination.
        let output = accumulated;
        self.halation_compose(
            frame,
            OP_HALATION_FINAL,
            0,
            total_strength,
            &scattered,
            &last_blur,
            &output,
            &output,
        )?;
        Ok(output)
    }

    fn pixel_size_um(&self, frame: &FrameRecorder<'_>) -> f64 {
        frame.pixel_size_um
    }

    #[allow(clippy::too_many_arguments)]
    fn stochastic_dispatch(
        &self,
        frame: &mut FrameRecorder<'_>,
        parameters: StochasticParams,
        input: &Arc<GpuBuffer>,
        work_a: &Arc<GpuBuffer>,
        work_b: &Arc<GpuBuffer>,
        accumulated: &Arc<GpuBuffer>,
        output: &Arc<GpuBuffer>,
        curves: &Arc<GpuBuffer>,
    ) -> Result<()> {
        let params = uniform(frame.context, &parameters)?;
        frame.graph.dispatch(
            &self.kernels.stochastic,
            &[&params, input, work_a, work_b, accumulated, output, curves],
            frame.width,
            frame.height,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn print_glare_dispatch(
        &self,
        frame: &mut FrameRecorder<'_>,
        parameters: StochasticParams,
        input: &Arc<GpuBuffer>,
        work_a: &Arc<GpuBuffer>,
        work_b: &Arc<GpuBuffer>,
        accumulated: &Arc<GpuBuffer>,
        output: &Arc<GpuBuffer>,
        curves: &Arc<GpuBuffer>,
    ) -> Result<()> {
        let params = uniform(frame.context, &parameters)?;
        frame.graph.dispatch(
            &self.kernels.print_glare,
            &[&params, input, work_a, work_b, accumulated, output, curves],
            frame.width,
            frame.height,
        )
    }

    fn record_grain(
        &self,
        frame: &mut FrameRecorder<'_>,
        source: &Arc<GpuBuffer>,
        seed: u64,
    ) -> Result<Arc<GpuBuffer>> {
        let grain = &self.state.parameters.film_render.grain;
        if !grain.active {
            return Ok(source.clone());
        }
        require(
            grain.particle_area_um2 > 0.0
                && grain.particle_area_um2.is_finite()
                && grain
                    .particle_scale
                    .iter()
                    .chain(grain.particle_scale_layers.iter())
                    .all(|v| v.is_finite() && *v > 0.0)
                && grain.uniformity.iter().all(|v| v.is_finite() && *v >= 0.0),
            "active grain requires positive finite particle areas/scales",
        )?;
        let pixel_size = self.pixel_size_um(frame) as f32;
        let micro = spektrafilm::model::microstructure::bands(
            grain.micro_structure,
            self.pixel_size_um(frame),
        );
        let gpu = micro.gpu_values();
        let work_a = frame.allocate()?;
        let work_b = frame.allocate()?;
        // Single-layer grain writes only `output`; sublayers clear and then
        // accumulate a real image-sized buffer in the existing OP_CLEAR pass.
        let accumulated = if grain.sublayers_active {
            frame.allocate()?
        } else {
            frame.diagnostics.clone()
        };
        let output = frame.allocate()?;
        let curves = self.state.spectral.grain_interpolation.clone();
        let mut params = StochasticParams {
            width: frame.width as u32,
            height: frame.height as u32,
            operation: if grain.sublayers_active {
                OP_CLEAR
            } else {
                OP_SINGLE_GRAIN
            },
            mode: 0,
            seed_lo: seed as u32,
            seed_hi: (seed >> 32) as u32,
            channel: 0,
            sublayer: 0,
            point_count: self.state.point_count as u32,
            n_sub_layers: grain.n_sub_layers.max(1) as u32,
            positive_film: u32::from(self.state.parameters.film.is_positive()),
            flags: 0,
            pixel_size_um: pixel_size,
            particle_area_um2: grain.particle_area_um2 as f32,
            dye_blur: grain.blur_dye_clouds_um as f32,
            micro_band_cell0: gpu.band_cell_um[0],
            grain_blur: grain.blur as f32,
            micro_band_cell1: gpu.band_cell_um[1],
            scalar_a: 0.0,
            scalar_b: 0.0,
            micro_band_amp0: gpu.band_amplitude[0],
            micro_band_amp1: gpu.band_amplitude[1],
            micro_variance: gpu.variance,
            micro_log_sigma: gpu.log_sigma,
            micro_inv_std: gpu.inv_std,
            micro_pad0: 0.0,
            micro_pad1: 0.0,
            micro_pad2: 0.0,
            density_min: vec4(grain.density_min),
            density_max: [0.0; 4],
            particle_scale: vec4(grain.particle_scale),
            particle_scale_layers: vec4(grain.particle_scale_layers),
            uniformity: vec4(grain.uniformity),
            illuminant_xyz: [0.0; 4],
            density_max_layers: [[0.0; 4]; 3],
            distribution: u32::from(!self.state.parameters.settings.use_fast_stats),
            watchdog: 65_536,
            _statistics_padding: [0; 2],
        };
        if !grain.sublayers_active {
            let mut maxima = [f64::NEG_INFINITY; 3];
            for row in &self.state.parameters.film.data.density_curves {
                for channel in 0..3 {
                    maxima[channel] = maxima[channel].max(
                        row[channel]
                            - self
                                .state
                                .parameters
                                .film
                                .data
                                .density_curves
                                .iter()
                                .map(|r| r[channel])
                                .fold(f64::INFINITY, f64::min),
                    );
                }
            }
            // The stochastic single-layer kernel expects density_min + max curve.
            for channel in 0..3 {
                params.density_max[channel] = (grain.density_min[channel] + maxima[channel]) as f32;
            }
            let diagnostics = frame.diagnostics.clone();
            self.stochastic_dispatch(
                frame,
                params,
                source,
                &diagnostics,
                &diagnostics,
                &accumulated,
                &output,
                &curves,
            )?;
            return if grain.blur > 0.0 {
                let scale = canonical_pixel_scale(
                    self.pixel_size_um(frame),
                    self.state.parameters.camera.film_format_mm,
                );
                let sigma = grain.blur * scale;
                if sigma > 0.0 {
                    self.gaussian(frame, &output, [sigma; 3], false)
                } else {
                    Ok(output)
                }
            } else {
                Ok(output)
            };
        }

        for sublayer in 0..3 {
            for channel in 0..3 {
                let maximum = self
                    .state
                    .parameters
                    .film
                    .data
                    .density_curves_layers
                    .iter()
                    .map(|row| row[sublayer][channel])
                    .fold(f64::NEG_INFINITY, f64::max);
                params.density_max_layers[sublayer][channel] = maximum as f32;
            }
        }
        self.stochastic_dispatch(
            frame,
            params,
            source,
            &work_a,
            &work_b,
            &accumulated,
            &output,
            &curves,
        )?;
        for channel in 0..3 {
            for sublayer in 0..3 {
                let dye_sigma = if grain.blur_dye_clouds_um > 0.0 {
                    let total: f64 = (0..3)
                        .map(|layer| f64::from(params.density_max_layers[layer][channel]))
                        .sum();
                    let fraction = f64::from(params.density_max_layers[sublayer][channel]) / total;
                    let particles = f64::from(pixel_size * pixel_size) * fraction
                        / (grain.particle_area_um2
                            * grain.particle_scale[channel]
                            * grain.particle_scale_layers[sublayer]);
                    let maximum = f64::from(params.density_max_layers[sublayer][channel])
                        + fraction * grain.density_min[channel];
                    let sigma = grain.blur_dye_clouds_um * (maximum / particles).sqrt();
                    (sigma.is_finite() && sigma > 0.0).then_some(sigma)
                } else {
                    None
                };
                params.operation = OP_LAYER_GENERATE;
                params.channel = channel as u32;
                params.sublayer = sublayer as u32;
                // Only the no-dye-filter branch accumulates in GENERATE. Any
                // Gaussian keeps the original GENERATE/filter/ACCUMULATE path.
                params.flags = u32::from(dye_sigma.is_none());
                self.stochastic_dispatch(
                    frame,
                    params,
                    source,
                    &work_a,
                    &work_b,
                    &accumulated,
                    &output,
                    &curves,
                )?;
                if let Some(sigma) = dye_sigma {
                    let scratch = frame.filter_scratch.clone();
                    let coefficients = frame.filter_coefficients.clone();
                    let unused_accumulator = frame.filter_null_accumulator.clone();
                    self.filter_pass(
                        frame,
                        &work_a,
                        &scratch,
                        &work_b,
                        &coefficients,
                        &unused_accumulator,
                        [sigma; 3],
                        3,
                        false,
                        false,
                    )?;
                    params.operation = OP_LAYER_ACCUMULATE;
                    params.flags = 1;
                    self.stochastic_dispatch(
                        frame,
                        params,
                        source,
                        &work_a,
                        &work_b,
                        &accumulated,
                        &output,
                        &curves,
                    )?;
                }
            }
        }
        let micro_active = micro.active();
        if micro_active {
            params.operation = OP_MICRO;
            params.channel = 0;
            params.sublayer = 0;
            params.flags = 0;
            self.stochastic_dispatch(
                frame,
                params,
                source,
                &work_a,
                &work_b,
                &accumulated,
                &output,
                &curves,
            )?;
        }
        params.operation = OP_LAYER_FINISH;
        params.flags = 0;
        let diagnostics = frame.diagnostics.clone();
        self.stochastic_dispatch(
            frame,
            params,
            source,
            &work_a,
            &diagnostics,
            &accumulated,
            &output,
            &curves,
        )?;
        if grain.blur > 0.0 {
            let scale = canonical_pixel_scale(
                self.pixel_size_um(frame),
                self.state.parameters.camera.film_format_mm,
            );
            let sigma = grain.blur * scale;
            if sigma > 0.0 {
                self.gaussian(frame, &output, [sigma; 3], false)
            } else {
                Ok(output)
            }
        } else {
            Ok(output)
        }
    }

    fn record_glare(
        &self,
        frame: &mut FrameRecorder<'_>,
        source: &Arc<GpuBuffer>,
        seed: u64,
    ) -> Result<Arc<GpuBuffer>> {
        let glare = &self.state.parameters.print_render.glare;
        if self.state.parameters.io.scan_film || !glare.active || glare.percent <= 0.0 {
            return Ok(source.clone());
        }
        let work_a = frame.allocate()?;
        let output = frame.allocate()?;
        // print_glare.wgsl never reads work_b or accumulated. Keep valid tiny
        // descriptor ranges without reserving two dead full-RGB buffers.
        let unused = self.state.spectral.placeholder.clone();
        let curves = unused.clone();
        let mut params = StochasticParams {
            width: frame.width as u32,
            height: frame.height as u32,
            operation: OP_GLARE_FIELD,
            seed_lo: seed as u32,
            seed_hi: (seed >> 32) as u32,
            scalar_a: glare.percent as f32,
            scalar_b: glare.roughness as f32,
            illuminant_xyz: self.state.scan_illuminant_xyz,
            ..StochasticParams::default()
        };
        self.print_glare_dispatch(
            frame, params, source, &work_a, &unused, &unused, &output, &curves,
        )?;
        let blurred = glare.blur > 0.0;
        let filtered = if blurred {
            Some(self.gaussian(frame, &work_a, [glare.blur; 3], false)?)
        } else {
            None
        };
        params.operation = OP_GLARE_ADD;
        params.flags = u32::from(blurred);
        let diagnostics = frame.diagnostics.clone();
        let (field_a, field_b) = if blurred {
            (
                &diagnostics,
                filtered.as_ref().expect("active glare blur was recorded"),
            )
        } else {
            (&work_a, &diagnostics)
        };
        self.print_glare_dispatch(
            frame, params, source, field_a, field_b, &unused, &output, &curves,
        )?;
        Ok(output)
    }

    #[allow(clippy::too_many_arguments)]
    fn point(
        &self,
        recorder: &mut FrameRecorder<'_>,
        operation: u32,
        flags: u32,
        value: [f32; 4],
        grade: [f32; 4],
        luminance_weights: [f32; 4],
        a: &Arc<GpuBuffer>,
        b: &Arc<GpuBuffer>,
        output: &Arc<GpuBuffer>,
    ) -> Result<()> {
        let params = uniform(
            recorder.context,
            &PointParams {
                width: recorder.width as u32,
                height: recorder.height as u32,
                operation,
                flags,
                value,
                grade,
                luminance_weights,
            },
        )?;
        recorder.graph.dispatch(
            &self.kernels.point,
            &[&params, a, b, output],
            recorder.width,
            recorder.height,
        )
    }

    fn scanner_calibration_point(
        &self,
        recorder: &mut FrameRecorder<'_>,
        operation: u32,
        input: &Arc<GpuBuffer>,
        output: &Arc<GpuBuffer>,
    ) -> Result<()> {
        let params = uniform(
            recorder.context,
            &scanner_calibration::params(
                &self.state.parameters,
                operation,
                recorder.width,
                recorder.height,
            ),
        )?;
        let placeholder = &self.state.spectral.placeholder;
        recorder.graph.dispatch(
            &self.kernels.scanner_calibration,
            &[
                &params,
                placeholder,
                placeholder,
                placeholder,
                &self.prepared.scanner_calibration,
                input,
                output,
            ],
            recorder.width,
            recorder.height,
        )
    }

    fn prewarm_diffusion(
        &self,
        context: &GpuContext,
        input_width: usize,
        input_height: usize,
    ) -> Result<([Option<bool>; 2], usize)> {
        let mut diffusion_psfs = self.diffusion_psfs.lock().map_err(|_| {
            Error::Internal("unified transformed-PSF cache lock is poisoned".to_string())
        })?;
        let result =
            self.record_prewarm_diffusion(context, input_width, input_height, &mut diffusion_psfs);
        if result.is_err() {
            diffusion_psfs.clear();
        }
        result
    }

    fn record_prewarm_diffusion(
        &self,
        context: &GpuContext,
        input_width: usize,
        input_height: usize,
        diffusion_psfs: &mut DiffusionPsfCache,
    ) -> Result<([Option<bool>; 2], usize)> {
        require(
            input_width > 0 && input_height > 0,
            "PSF prewarm dimensions must be nonzero",
        )?;
        let preprocess = PreprocessPlan::new(&self.state.parameters, input_width, input_height)?;
        let width = preprocess.output_width;
        let height = preprocess.output_height;
        let pixel_size_um = preprocess.pixel_size_um;
        let parameters = [
            &self.state.parameters.camera.diffusion_filter,
            &self.state.parameters.enlarger.diffusion_filter,
        ];
        let mut plans = Vec::new();
        let mut cache_hits = [None, None];
        let mut graph_capacity = 0usize;
        for (index, p) in parameters.into_iter().enumerate() {
            if !p.active || p.strength <= 0.0 || p.spatial_scale <= 0.0 {
                continue;
            }
            let (tiles, _, expanded_per_buffer_budget) =
                unified_frame_diffusion_tiles(context, p, width, height, pixel_size_um)?;
            let mut plan = DiffusionTiledPlan::new(
                width,
                height,
                p,
                pixel_size_um,
                &tiles,
                DiffusionOutputLayout::WholeImage,
            )?;
            plan.expanded_per_buffer_budget = expanded_per_buffer_budget;
            plan.fft_execution = plan
                .fft_execution
                .for_packed_support(packed_diffusion_supported(context, &plan));
            graph_capacity =
                graph_capacity.saturating_add(plan.maximum_operation_count_with_fused(
                    context,
                    self.kernels.diffusion_fused_available(),
                ));
            plans.push((index, plan));
        }
        if plans.is_empty() {
            return Ok((cache_hits, 0));
        }

        // PSF construction never reads source or writes destination. Tiny valid
        // bindings avoid allocating or uploading a synthetic full-size image.
        let source = Arc::new(context.buffer(4, vk::BufferUsageFlags::STORAGE_BUFFER)?);
        let destination = Arc::new(context.buffer(4, vk::BufferUsageFlags::STORAGE_BUFFER)?);
        let mut graph = ComputeGraph::new(context, graph_capacity.max(1))?;
        let mut workspace = DiffusionTiledWorkspace::default();
        for (index, plan) in &plans {
            let fused = self
                .kernels
                .diffusion_fused_for(plan.fft_width, plan.fft_height);
            let operations = record_transformed_psfs(
                context,
                &mut graph,
                &self.kernels.diffusion_tiled,
                fused,
                &mut workspace,
                diffusion_psfs,
                plan,
                &source,
                &destination,
            )?;
            cache_hits[*index] = Some(operations == 0);
        }
        if graph.operation_count() == 0 {
            return Ok((cache_hits, 0));
        }
        let report = graph.finish()?;
        debug_assert_eq!(report.frame_submissions, 1);
        Ok((cache_hits, 1))
    }

    fn execute(&self, context: &GpuContext, input: &RgbImage) -> Result<UnifiedOutput> {
        self.execute_with_seed(context, input, 0)
    }

    fn execute_with_seed(
        &self,
        context: &GpuContext,
        input: &RgbImage,
        seed: u64,
    ) -> Result<UnifiedOutput> {
        self.execute_with_seed_policy(context, input, seed, FrameExecutionPolicy::from_env())
    }

    fn execute_with_seed_policy(
        &self,
        context: &GpuContext,
        input: &RgbImage,
        seed: u64,
        policy: FrameExecutionPolicy,
    ) -> Result<UnifiedOutput> {
        let mut diffusion_psfs = self.diffusion_psfs.lock().map_err(|_| {
            Error::Internal("unified transformed-PSF cache lock is poisoned".to_string())
        })?;
        let result =
            self.execute_with_seed_cached(context, input, seed, policy, &mut diffusion_psfs);
        if result.is_err() {
            // A failed recording/submission may have partially transformed a
            // newly selected entry. Never expose it to a later frame.
            diffusion_psfs.clear();
        }
        result
    }

    fn execute_with_seed_cached(
        &self,
        context: &GpuContext,
        input: &RgbImage,
        seed: u64,
        policy: FrameExecutionPolicy,
        diffusion_psfs: &mut DiffusionPsfCache,
    ) -> Result<UnifiedOutput> {
        require(
            input.width > 0 && input.height > 0 && input.data.iter().all(|v| v.is_finite()),
            "frames must be non-empty and finite",
        )?;
        if self.state.collect_rank == 0 {
            let (width, height) = (input.width, input.height);
            let pixel_size =
                self.state.parameters.camera.film_format_mm * 1000.0 / width.max(height) as f64;
            let mut frame = FrameRecorder::new_with_policy(
                context,
                &mut *diffusion_psfs,
                width,
                height,
                pixel_size,
                2,
                policy,
            )?;
            let input_gpu = upload_f64(context, &input.data)?;
            let current = frame.allocate()?;
            self.point(
                &mut frame, OP_COPY, 0, [0.0; 4], [0.0; 4], [0.0; 4], &input_gpu, &input_gpu,
                &current,
            )?;
            frame.mark(TAP_RGB_IN);
            return self.finish(context, frame, current);
        }

        let plan = PreprocessPlan::new(&self.state.parameters, input.width, input.height)?;
        let (width, height) = (plan.output_width, plan.output_height);
        let (tiled_operation_capacity, diffusion_workspace_values, constrained_diffusion) = [
            &self.state.parameters.camera.diffusion_filter,
            &self.state.parameters.enlarger.diffusion_filter,
        ]
        .into_iter()
        .try_fold(
            (0usize, 0usize, false),
            |(total, max_workspace, constrained), p| {
                let (tiles, operations, expanded_per_buffer_budget) =
                    unified_frame_diffusion_tiles(context, p, width, height, plan.pixel_size_um)?;
                if operations == 0 {
                    return Ok::<_, Error>((total, max_workspace, constrained));
                }
                let mut tiled_plan = DiffusionTiledPlan::new(
                    width,
                    height,
                    p,
                    plan.pixel_size_um,
                    &tiles,
                    DiffusionOutputLayout::WholeImage,
                )?;
                tiled_plan.expanded_per_buffer_budget = expanded_per_buffer_budget;
                let packed_supported = packed_diffusion_supported(context, &tiled_plan);
                tiled_plan.fft_execution = tiled_plan
                    .fft_execution
                    .for_packed_support(packed_supported);
                let operations = tiled_plan.maximum_operation_count_with_fused(
                    context,
                    self.kernels.diffusion_fused_available(),
                );
                Ok::<_, Error>((
                    total.saturating_add(operations),
                    max_workspace.max(tiled_plan.complex_values),
                    constrained || !packed_supported,
                ))
            },
        )?;
        let policy = policy.for_constrained_diffusion(constrained_diffusion);
        let mut frame = FrameRecorder::new_with_policy(
            context,
            &mut *diffusion_psfs,
            width,
            height,
            plan.pixel_size_um,
            tiled_operation_capacity,
            policy,
        )?;
        if policy == FrameExecutionPolicy::SingleSubmission && diffusion_workspace_values > 0 {
            frame
                .diffusion_tiled_workspace
                .ensure(context, diffusion_workspace_values)?;
        }
        let PreprocessDeviceState { rgb_pre, .. } =
            self.preprocess
                .record(context, &plan, input, &mut frame.graph)?;
        let input_gpu = rgb_pre.clone();
        frame.input_readback = Some(input_gpu.clone());
        let mut current = rgb_pre;
        frame.mark(TAP_RGB_PRE);
        if self.state.collect_rank == 1 {
            return self.finish(context, frame, current);
        }

        let raw = frame.allocate()?;
        if self.state.hanatos_build.is_some() {
            let mut fp = self.state.hanatos_forward;
            fp.width = width as u32;
            fp.height = height as u32;
            let source = if self.state.parameters.input_adjust.is_identity() {
                input_gpu.clone()
            } else {
                let graded = frame.allocate()?;
                let adjust = &self.state.parameters.input_adjust;
                let weights = luminance_weights(&self.state.parameters.io.input_color_space)?;
                let grade = [
                    adjust.saturation as f32,
                    adjust.contrast as f32,
                    2.0f32.powf(adjust.brightness_ev as f32),
                    f32::from_bits(fp.cctf),
                ];
                self.point(
                    &mut frame,
                    OP_GRADE,
                    u32::from(self.state.parameters.io.input_cctf_decoding),
                    [0.0; 4],
                    grade,
                    [weights[0] as f32, weights[1] as f32, weights[2] as f32, 0.0],
                    &current,
                    &current,
                    &graded,
                )?;
                fp.cctf = 0;
                graded
            };
            let fp = uniform(context, &fp)?;
            frame.graph.dispatch(
                self.kernels.forward_hanatos.get(frame.context)?,
                &[&fp, &source, &self.prepared.hanatos_response, &raw],
                width,
                height,
            )?;
        } else {
            let mp = uniform(
                context,
                &MallettParams {
                    width: width as u32,
                    height: height as u32,
                    ..self.state.mallett
                },
            )?;
            frame.graph.dispatch(
                &self.kernels.forward_mallett,
                &[&mp, &current, &raw],
                width,
                height,
            )?;
        }
        frame.mark("spectral RGB to film raw");

        current = frame.allocate()?;
        self.point(
            &mut frame,
            OP_SCALE,
            0,
            [self.state.exposure_multiplier, 0.0, 0.0, 0.0],
            [0.0; 4],
            [0.0; 4],
            &raw,
            &raw,
            &current,
        )?;
        frame.mark("camera exposure compensation");
        drop(raw);

        current = self.record_boost(&mut frame, &current)?;
        frame.mark("device-max highlight boost");
        current = self.record_diffusion(
            &mut frame,
            &current,
            &self.state.parameters.camera.diffusion_filter,
            true,
        )?;
        frame.mark("camera reflected FFT diffusion");
        if self.state.parameters.camera.lens_blur_um > 0.0 {
            let sigma = self.state.parameters.camera.lens_blur_um / self.pixel_size_um(&frame);
            current = self.gaussian(&mut frame, &current, [sigma; 3], false)?;
        }
        frame.mark("camera lens blur");
        current = self.record_halation(&mut frame, &current)?;
        frame.mark("halation scatter and normalized bounces");
        if self.state.scanner_calibration == scanner_calibration::ScannerCalibration::PositiveFilm {
            let calibrated = frame.allocate()?;
            self.scanner_calibration_point(
                &mut frame,
                scanner_calibration::OP_FILM_EXPOSURE,
                &current,
                &calibrated,
            )?;
            current = calibrated;
            frame.mark("positive film black/white exposure correction");
        }
        frame.finish_phase_if_requested(&current, "camera-spatial")?;

        let log_film = frame.allocate()?;
        self.point(
            &mut frame, OP_LOG10, 0, [0.0; 4], [0.0; 4], [0.0; 4], &current, &current, &log_film,
        )?;
        frame.mark(TAP_LOG_E_FILM);
        if self.state.collect_rank == 2 {
            return self.finish(context, frame, log_film);
        }
        drop(current);

        let cmy = frame.allocate()?;
        if self.state.parameters.film_render.dir_couplers.active {
            // Initial density is only a projection temporary inside the shader;
            // retain its binding slot without a dead full-frame allocation.
            let correction = frame.allocate()?;
            let dir = &self.state.parameters.film_render.dir_couplers;
            let pixel_size = self.pixel_size_um(&frame);
            let (diffusion, tail) = if dir.diffusion_size_um > 0.0 {
                (
                    dir.diffusion_size_um / pixel_size,
                    dir.diffusion_tail_um / pixel_size,
                )
            } else {
                (0.0, 0.0)
            };
            let dir_uniform = |operation| {
                uniform(
                    context,
                    &DirParams {
                        width: width as u32,
                        height: height as u32,
                        point_count: self.state.point_count as u32,
                        operation,
                        flags: (if self.state.parameters.film.is_positive() {
                            DIR_POSITIVE
                        } else {
                            0
                        }) | (if diffusion > 0.0 { DIR_DIFFUSION } else { 0 }),
                        _pad0: 0,
                        _pad1: 0,
                        _pad2: 0,
                        matrix_donor: self.state.dir_matrix,
                        diffusion: [
                            diffusion as f32,
                            tail as f32,
                            dir.diffusion_tail_weight as f32,
                            0.0,
                        ],
                        curve: [
                            (1.0 / self.state.parameters.film_render.density_curve_gamma) as f32,
                            0.0,
                            0.0,
                            0.0,
                        ],
                    },
                )
            };
            let p = dir_uniform(OP_DIR_INITIAL_PROJECT)?;
            frame.graph.dispatch(
                &self.kernels.dir,
                &[
                    &p,
                    &log_film,
                    &self.state.axes,
                    &self.state.curves,
                    &self.prepared.pre_dir_curves,
                    &self.state.spectral.placeholder,
                    &correction,
                    &self.state.spectral.placeholder,
                    &self.state.spectral.placeholder,
                    &cmy,
                ],
                width,
                height,
            )?;
            let (gaussian, exponential) = if diffusion > 0.0 {
                (
                    self.gaussian(&mut frame, &correction, [diffusion; 3], true)?,
                    self.exponential(&mut frame, &correction, [tail; 3], true)?,
                )
            } else {
                (
                    self.state.spectral.placeholder.clone(),
                    self.state.spectral.placeholder.clone(),
                )
            };
            let p = dir_uniform(OP_DIR_REDEVELOP)?;
            frame.graph.dispatch(
                &self.kernels.dir,
                &[
                    &p,
                    &log_film,
                    &self.state.axes,
                    &self.state.curves,
                    &self.prepared.pre_dir_curves,
                    &self.state.spectral.placeholder,
                    &correction,
                    &gaussian,
                    &exponential,
                    &cmy,
                ],
                width,
                height,
            )?;
        } else {
            let development = uniform(
                context,
                &Params {
                    width: width as u32,
                    height: height as u32,
                    point_count: self.state.point_count as u32,
                    flags: 0,
                    matrix_donor: [[0.0; 4]; 3],
                    density_max: [0.0; 4],
                },
            )?;
            frame.graph.dispatch(
                &self.kernels.development,
                &[
                    &development,
                    &log_film,
                    &self.state.axes,
                    &self.state.curves,
                    &cmy,
                    &self.state.spectral.placeholder,
                ],
                width,
                height,
            )?;
        }
        drop(log_film);
        let cmy = self.record_grain(&mut frame, &cmy, seed)?;
        frame.mark("DIR/grain/micro film development");
        if self.state.collect_rank == 3 {
            return self.finish(context, frame, cmy);
        }
        frame.finish_phase_if_requested(&cmy, "film-development")?;

        let density_for_scan = if self.state.parameters.io.scan_film {
            cmy.clone()
        } else {
            let enlarger_log = frame.allocate()?;
            let enlarger = uniform(
                context,
                &EnlargerParams {
                    width: width as u32,
                    height: height as u32,
                    ..self.state.enlarger
                },
            )?;
            if self.state.parameters.settings.use_enlarger_lut {
                frame.graph.dispatch(
                    &self.kernels.enlarger_runtime,
                    &[
                        &enlarger,
                        &cmy,
                        &self.prepared.enlarger_samples,
                        &self.prepared.enlarger_slope_x,
                        &self.prepared.enlarger_slope_y,
                        &self.prepared.enlarger_slope_z,
                        &self.prepared.enlarger_cell_min,
                        &self.prepared.enlarger_cell_max,
                        &enlarger_log,
                    ],
                    width,
                    height,
                )?;
            } else {
                frame.graph.dispatch(
                    &self.kernels.enlarger_direct,
                    &[
                        &enlarger,
                        &cmy,
                        &self.state.spectral.film_channel_density,
                        &self.state.spectral.film_base_density,
                        &self.state.spectral.print_sensitivity,
                        &self.state.spectral.source_illuminant,
                        &self.state.spectral.dichroic,
                        &self.prepared.midgray,
                        &self.prepared.compensated_midgray,
                        &enlarger_log,
                    ],
                    width,
                    height,
                )?;
            }
            frame.mark("native/direct enlarger exposure");
            let print_scaled = frame.allocate()?;
            if self.state.scanner_calibration
                == scanner_calibration::ScannerCalibration::NegativePrint
            {
                self.scanner_calibration_point(
                    &mut frame,
                    scanner_calibration::OP_PRINT_EXPOSURE,
                    &enlarger_log,
                    &print_scaled,
                )?;
            } else {
                let print_linear = frame.allocate()?;
                self.point(
                    &mut frame,
                    OP_EXP10,
                    0,
                    [0.0; 4],
                    [0.0; 4],
                    [0.0; 4],
                    &enlarger_log,
                    &enlarger_log,
                    &print_linear,
                )?;
                self.point(
                    &mut frame,
                    OP_SCALE,
                    0,
                    [
                        self.state.parameters.enlarger.print_exposure as f32,
                        0.0,
                        0.0,
                        0.0,
                    ],
                    [0.0; 4],
                    [0.0; 4],
                    &print_linear,
                    &print_linear,
                    &print_scaled,
                )?;
            }
            let print_spatial = self.record_diffusion(
                &mut frame,
                &print_scaled,
                &self.state.parameters.enlarger.diffusion_filter,
                false,
            )?;
            frame.mark("enlarger reflected FFT diffusion in linear exposure");
            let log_print = frame.allocate()?;
            self.point(
                &mut frame,
                OP_LOG10,
                0,
                [0.0; 4],
                [0.0; 4],
                [0.0; 4],
                &print_spatial,
                &print_spatial,
                &log_print,
            )?;
            frame.mark(TAP_LOG_E_PRINT);
            if self.state.collect_rank == 4 {
                return self.finish(context, frame, log_print);
            }
            let cmy_print = frame.allocate()?;
            let apply = uniform(
                context,
                &Params {
                    width: width as u32,
                    height: height as u32,
                    point_count: self.state.print_point_count as u32,
                    flags: 0,
                    matrix_donor: [[0.0; 4]; 3],
                    density_max: [0.0; 4],
                },
            )?;
            frame.graph.dispatch(
                &self.kernels.curve_apply,
                &[
                    &apply,
                    &log_print,
                    &self.prepared.print_axes,
                    &self.prepared.print_curves,
                    &cmy_print,
                    &self.state.spectral.placeholder,
                ],
                width,
                height,
            )?;
            frame.mark(TAP_CMY_PRINT);
            if self.state.collect_rank == 5 {
                return self.finish(context, frame, cmy_print);
            }
            cmy_print
        };
        drop(cmy);
        frame.finish_phase_if_requested(&density_for_scan, "print-development")?;

        let log_xyz = frame.allocate()?;
        if self.state.parameters.settings.use_scanner_lut {
            let scanner = uniform(
                context,
                &ScannerParams {
                    sample_count: (width * height) as u32,
                    row_stride: width as u32,
                    ..self.state.scanner
                },
            )?;
            frame.graph.dispatch(
                &self.kernels.scanner_eval,
                &[
                    &scanner,
                    &density_for_scan,
                    &self.prepared.scanner_cube,
                    &self.prepared.scanner_slope_x,
                    &self.prepared.scanner_slope_y,
                    &self.prepared.scanner_slope_z,
                    &self.prepared.scanner_cell_min,
                    &self.prepared.scanner_cell_max,
                    &log_xyz,
                ],
                width,
                height,
            )?;
        } else {
            let spectrum = uniform(
                context,
                &SpectrumParams {
                    width: width as u32,
                    height: height as u32,
                    ..self.state.spectrum
                },
            )?;
            frame.graph.dispatch(
                &self.kernels.spectrum,
                &[
                    &spectrum,
                    &density_for_scan,
                    &self.state.spectral.scan_channel_density,
                    &self.state.spectral.scan_base_density,
                    &self.state.spectral.scan_illuminant,
                    &self.state.spectral.cmfs,
                    &log_xyz,
                ],
                width,
                height,
            )?;
        }
        drop(density_for_scan);
        frame.mark("scanner CMY to log XYZ");

        let glare_enabled = !self.state.parameters.io.scan_film
            && self.state.parameters.print_render.glare.active
            && self.state.parameters.print_render.glare.percent > 0.0;
        let calibration_enabled = matches!(
            self.state.scanner_calibration,
            scanner_calibration::ScannerCalibration::NegativePrint
                | scanner_calibration::ScannerCalibration::PositiveFilm
        );
        let output_source = if calibration_enabled {
            // Fused OP_EXP10 + XYZ black/white correction precedes both glare
            // and the existing CAT02/output gamut/CCTF ordering.
            let xyz = frame.allocate()?;
            self.scanner_calibration_point(
                &mut frame,
                scanner_calibration::OP_XYZ_CORRECTION,
                &log_xyz,
                &xyz,
            )?;
            if glare_enabled {
                self.record_glare(&mut frame, &xyz, seed)?
            } else {
                xyz
            }
        } else if glare_enabled {
            let xyz = frame.allocate()?;
            self.point(
                &mut frame, OP_EXP10, 0, [0.0; 4], [0.0; 4], [0.0; 4], &log_xyz, &log_xyz, &xyz,
            )?;
            self.record_glare(&mut frame, &xyz, seed)?
        } else {
            log_xyz
        };
        frame.mark("printing-only XYZ illuminant glare");

        let linear_rgb = frame.allocate()?;
        let mut output_values = self.state.output_xyz_to_rgb;
        if glare_enabled || calibration_enabled {
            output_values.flags &= !2;
        }
        let output = uniform(
            context,
            &OutputParams {
                width: width as u32,
                height: height as u32,
                ..output_values
            },
        )?;
        let cmax = if self.state.cam16.is_some()
            || self.state.jzazbz.is_some()
            || matches!(
                self.state
                    .parameters
                    .io
                    .output_gamut_compress
                    .algorithm
                    .as_str(),
                "oklch" | "oklrab"
            ) {
            &self.prepared.output_cmax
        } else {
            &self.state.spectral.placeholder
        };
        let output_kernel = if self.state.parameters.io.output_gamut_compress.algorithm == "oklrab"
        {
            self.kernels.oklrab_output.get(frame.context)?
        } else {
            &self.kernels.output
        };
        frame.graph.dispatch(
            output_kernel,
            &[&output, &output_source, &linear_rgb, cmax],
            width,
            height,
        )?;
        if self.state.parameters.io.output_gamut_compress.algorithm == "oklrab" {
            frame.mark("XYZ/CAT02 and Oklrab output compression");
        } else {
            frame.mark("XYZ illuminant/CAT02 to linear output RGB");
        }

        current = linear_rgb;
        if let Some(cam) = self.state.cam16 {
            let compressed = frame.allocate()?;
            let cam = uniform(
                context,
                &Cam16Params {
                    width: width as u32,
                    height: height as u32,
                    ..cam
                },
            )?;
            frame.graph.dispatch(
                self.kernels.cam16_output.get(frame.context)?,
                &[&cam, &current, &compressed, &self.prepared.output_cmax],
                width,
                height,
            )?;
            frame.mark("CAM16-UCS output compression");
            current = compressed;
        }
        if let Some(jzazbz) = self.state.jzazbz {
            let compressed = frame.allocate()?;
            let scratch = device_frame_buffer(context, width * height)?;
            let jzazbz = uniform(
                context,
                &JzazbzOutputParams {
                    width: width as u32,
                    height: height as u32,
                    ..jzazbz
                },
            )?;
            frame.graph.dispatch(
                self.kernels.jzazbz_output.get(frame.context)?,
                &[
                    &jzazbz,
                    &current,
                    &compressed,
                    &self.prepared.output_cmax,
                    &scratch,
                ],
                width,
                height,
            )?;
            frame.mark("JzAzBz output compression");
            current = compressed;
        }

        let scanner_scale = canonical_pixel_scale(
            self.pixel_size_um(&frame),
            self.state.parameters.camera.film_format_mm,
        );
        if self.state.parameters.scanner.lens_blur > 0.0 {
            current = self.gaussian(
                &mut frame,
                &current,
                [self.state.parameters.scanner.lens_blur * scanner_scale; 3],
                false,
            )?;
        }
        frame.mark("scanner linear-RGB lens blur");
        let [unsharp_sigma, unsharp_amount] = self.state.parameters.scanner.unsharp_mask;
        let unsharp_sigma = unsharp_sigma * scanner_scale;
        if unsharp_sigma > 0.0 && unsharp_amount > 0.0 {
            let blurred = self.gaussian(&mut frame, &current, [unsharp_sigma; 3], false)?;
            let sharpened = frame.allocate()?;
            self.point(
                &mut frame,
                OP_UNSHARP,
                0,
                [unsharp_amount as f32, 0.0, 0.0, 0.0],
                [0.0; 4],
                [0.0; 4],
                &current,
                &blurred,
                &sharpened,
            )?;
            current = sharpened;
        }
        frame.mark("scanner linear-RGB unsharp mask");

        if self.state.output_cctf.cctf[0].to_bits() != 0 {
            let encoded = frame.allocate()?;
            let cctf = uniform(
                context,
                &OutputParams {
                    width: width as u32,
                    height: height as u32,
                    ..self.state.output_cctf
                },
            )?;
            frame.graph.dispatch(
                &self.kernels.output,
                &[&cctf, &current, &encoded, &self.state.spectral.placeholder],
                width,
                height,
            )?;
            frame.mark("output CCTF");
            current = encoded;
        }
        frame.mark(TAP_RGB_OUT);
        self.finish(context, frame, current)
    }

    fn finish(
        &self,
        context: &GpuContext,
        mut frame: FrameRecorder<'_>,
        output: Arc<GpuBuffer>,
    ) -> Result<UnifiedOutput> {
        let (width, height) = (frame.width, frame.height);
        let samples = width * height * 3;
        let packed_bytes = (samples + FRAME_STATUS_VALUES)
            .checked_mul(std::mem::size_of::<f32>())
            .ok_or_else(|| unsupported("output readback size overflow"))?;
        // Unlike frame intermediates, the selected output and status words need
        // a persistent host mapping for the sole production readback. The input
        // is dead by this final dispatch, so its padded host allocation avoids a
        // second full-frame host buffer. Early diagnostic taps may select the
        // input itself and therefore require a distinct destination.
        let packed = match frame.input_readback.clone() {
            Some(input)
                if input.size >= packed_bytes as u64
                    && !input.is_deferred()
                    && !Arc::ptr_eq(&input, &output) =>
            {
                input
            }
            _ => {
                Arc::new(context.buffer(packed_bytes as u64, vk::BufferUsageFlags::STORAGE_BUFFER)?)
            }
        };
        let diagnostics = frame.diagnostics.clone();
        self.point(
            &mut frame,
            OP_PACK_OUTPUT,
            0,
            [0.0; 4],
            [0.0; 4],
            [0.0; 4],
            &output,
            &diagnostics,
            &packed,
        )?;
        frame.mark("device status packed with selected final tap");
        let stages = std::mem::take(&mut frame.stages);
        let completed_reports = std::mem::take(&mut frame.completed_reports);
        let submission_started = std::time::Instant::now();
        let trace = std::env::var_os("SPEKTRAFILM_GPU_TRACE").is_some();
        if trace {
            eprintln!(
                "[gpu-phase] begin phase=final name=output operations={}",
                frame.graph.operation_count()
            );
        }
        let final_report = frame.graph.finish().map_err(|error| {
            if trace {
                eprintln!("[gpu-phase] failed phase=final name=output: {error}");
            }
            error
        })?;
        if trace {
            eprintln!("[gpu-phase] complete phase=final name=output");
        }
        let report = merge_frame_reports(
            completed_reports
                .into_iter()
                .chain(std::iter::once(final_report)),
        );
        if std::env::var_os("SPEKTRAFILM_GPU_TRACE").is_some() {
            eprintln!(
                "[gpu-timing] submit+read={:.3}s",
                submission_started.elapsed().as_secs_f64()
            );
        }
        let mut values = vec![0.0f64; samples + FRAME_STATUS_VALUES];
        // Production execution's sole host read: selected tap plus four status
        // words in the same buffer. Fixed-size scratch converts directly to the
        // final f64 allocation; there is no separate scalar synchronization.
        packed.read_f32_as_f64(&mut values)?;
        require(
            values[samples..].iter().all(|value| *value == 0.0),
            "device stochastic sampler reported a domain/numeric/watchdog error; samples are never capped or approximated",
        )?;
        require(
            values[..samples].iter().all(|value| value.is_finite()),
            "device produced non-finite output",
        )?;
        values.truncate(samples);
        let image = RgbImage::new(width, height, values)?;
        Ok(UnifiedOutput {
            image,
            execution: UnifiedExecutionReport {
                setup_submissions: self.setup_submissions.clone(),
                frame: report,
                stages,
                input_uploads: 1,
                final_output_readbacks: 1,
                intermediate_readbacks: 0,
                setup_host_readbacks: 0,
                cpu_model_invocations: 0,
                debug_captures: Vec::new(),
            },
        })
    }
}

/// Prepare the exact recipe and only its missing transformed PSFs. No image is
/// uploaded, convolved or read back; an already-warm geometry makes no submission.
pub(crate) fn prewarm_diffusion_cached(
    context: &Arc<GpuContext>,
    input_width: usize,
    input_height: usize,
    parameters: RuntimePhotoParams,
) -> Result<UnifiedPrewarmReport> {
    let (simulation, prepared_cache_hit) = prepared_cache::acquire_cached(context, parameters)?;
    let ([camera_psf_cache_hit, enlarger_psf_cache_hit], diffusion_submissions) =
        simulation.prewarm_diffusion(context, input_width, input_height)?;
    Ok(UnifiedPrewarmReport {
        prepared_cache_hit,
        camera_psf_cache_hit,
        enlarger_psf_cache_hit,
        diffusion_submissions,
    })
}

/// Execute one original input frame through GPU preprocessing and the unified
/// device stage graph. No CPU model stage is invoked, and the only completed
/// frame readback is the selected output tap.
pub(crate) fn simulate(
    context: &GpuContext,
    image: &RgbImage,
    parameters: RuntimePhotoParams,
) -> Result<RgbImage> {
    let trace = std::env::var_os("SPEKTRAFILM_GPU_TRACE").is_some();
    let started = std::time::Instant::now();
    let prepared = UnifiedPreparedSimulation::new(context, parameters)?;
    let preparation = started.elapsed();
    let frame_started = std::time::Instant::now();
    let output = prepared.execute(context, image)?;
    if trace {
        eprintln!(
            "[gpu-timing] prepare={:.3}s frame={:.3}s",
            preparation.as_secs_f64(),
            frame_started.elapsed().as_secs_f64()
        );
    }
    Ok(output.image)
}

// Effect composition and fixture harness follow below.

fn deterministic_parameters(scan_film: bool, method: &str) -> RuntimePhotoParams {
    let mut parameters = init_params("kodak_portra_400", "kodak_portra_endura").unwrap();
    parameters.io.scan_film = scan_film;
    parameters.io.input_color_space = "ProPhoto RGB".to_string();
    parameters.io.input_cctf_decoding = false;
    parameters.io.output_color_space = "sRGB".to_string();
    parameters.io.output_cctf_encoding = true;
    parameters.io.output_gamut_compress.algorithm = "off".to_string();
    parameters.io.input_gamut_compress.active = method == "hanatos2025";
    parameters.io.crop = false;
    parameters.io.upscale_factor = 1.0;
    parameters.camera.auto_exposure = false;
    parameters.camera.exposure_compensation_ev = 0.0;
    parameters.settings.rgb_to_raw_method = method.to_string();
    parameters.settings.use_fast_stats = true;
    parameters.settings.use_enlarger_lut = false;
    parameters.settings.use_scanner_lut = false;
    parameters.settings.lut_resolution = 4;
    parameters.debug.deactivate_spatial_effects = true;
    parameters.debug.deactivate_stochastic_effects = true;
    spektrafilm::runtime::params_builder::digest_params(&parameters)
}

fn unified_test_image() -> RgbImage {
    RgbImage::from_fn(8, 4, |x, y| {
        let pixel = y * 8 + x;
        let level = 0.015 + pixel as f64 * 0.021;
        [
            level * (0.65 + 0.015 * (x % 5) as f64),
            level * (0.82 + 0.012 * (y % 4) as f64),
            level * (1.07 + 0.025 * ((x + 2 * y) % 7) as f64),
        ]
    })
}

fn unified_output_gamut_image() -> RgbImage {
    const PALETTE: [[f64; 3]; 12] = [
        [0.62, 0.31, 0.17],
        [0.08, 0.38, 0.14],
        [0.12, 0.30, 0.68],
        [0.72, 0.58, 0.08],
        [0.48, 0.09, 0.22],
        [0.08, 0.48, 0.46],
        [0.78, 0.68, 0.52],
        [0.22, 0.08, 0.38],
        [0.32, 0.52, 0.76],
        [0.68, 0.22, 0.08],
        [0.15, 0.16, 0.18],
        [0.84, 0.82, 0.76],
    ];
    RgbImage::from_fn(12, 6, |x, y| {
        let scale = 0.18 + 0.78 * ((x + 2 * y) % 9) as f64 / 8.0;
        PALETTE[(x + 3 * y) % PALETTE.len()].map(|value| value * scale)
    })
}

fn max_abs(actual: &[f64], expected: &[f64]) -> f64 {
    actual
        .iter()
        .zip(expected)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f64, f64::max)
}

fn assert_report(output: &UnifiedOutput) {
    assert_eq!(output.execution.frame.frame_submissions, 1);
    assert_eq!(
        output.execution.frame.operations,
        output.execution.frame.dispatches + output.execution.frame.fills
    );
    assert_eq!(output.execution.frame.copies, 0);
    assert_eq!(output.execution.input_uploads, 1);
    assert_eq!(output.execution.final_output_readbacks, 1);
    assert_eq!(output.execution.intermediate_readbacks, 0);
    assert_eq!(output.execution.setup_host_readbacks, 0);
    assert_eq!(output.execution.cpu_model_invocations, 0);
    assert!(output.execution.debug_captures.is_empty());
    assert_eq!(
        output
            .execution
            .stages
            .iter()
            .map(|stage| stage.operations)
            .sum::<usize>(),
        output.execution.frame.operations
    );
    for report in &output.execution.setup_submissions {
        assert_eq!(report.frame_submissions, 1);
        assert_eq!(report.operations, report.dispatches);
        assert_eq!(report.copies, 0);
    }
}

const PYTHON_FIXTURES: [&str; 21] = [
    "diffusion_gray",
    "diffusion_green",
    "fast_cmy",
    "fast_edge",
    "fast_fuji",
    "fast_gray",
    "fast_green",
    "fast_log",
    "fast_lut_green",
    "fast_random",
    "fast_scanfilm",
    "gamut_aces_green",
    "gamut_off_green",
    "gamut_oklch_green",
    "input_srgb_green",
    "lut_mode_green",
    "output_p3_green",
    "positive_scan",
    "preflash_green",
    "print_morph_green",
    "spatial_gray",
];

fn fixture_json_string(meta: &str, key: &str) -> Option<String> {
    let needle = format!("\"{key}\"");
    let tail = &meta[meta.find(&needle)? + needle.len()..];
    let colon = tail.find(':')?;
    let tail = tail[colon + 1..].trim_start();
    if tail.starts_with("null") {
        return None;
    }
    let tail = tail.strip_prefix('"')?;
    let end = tail.find('"')?;
    Some(tail[..end].to_string())
}

fn fixture_json_bool(meta: &str, key: &str) -> Option<bool> {
    let needle = format!("\"{key}\"");
    let tail = &meta[meta.find(&needle)? + needle.len()..];
    let colon = tail.find(':')?;
    let tail = tail[colon + 1..].trim_start();
    if tail.starts_with("true") {
        Some(true)
    } else if tail.starts_with("false") {
        Some(false)
    } else {
        None
    }
}

fn fixture_json_f64(meta: &str, key: &str) -> Option<f64> {
    let needle = format!("\"{key}\"");
    let tail = &meta[meta.find(&needle)? + needle.len()..];
    let colon = tail.find(':')?;
    let tail = tail[colon + 1..].trim_start();
    let end =
        tail.find(|c: char| !(c.is_ascii_digit() || matches!(c, '-' | '+' | '.' | 'e' | 'E')))?;
    tail[..end].parse().ok()
}

fn fixture_dir() -> std::path::PathBuf {
    std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures")
}

fn load_python_fixture(name: &str) -> (RgbImage, Vec<f64>, RuntimePhotoParams) {
    let meta = std::fs::read_to_string(fixture_dir().join(format!("{name}.json"))).unwrap();
    let bytes = std::fs::read(fixture_dir().join(format!("{name}.bin"))).unwrap();
    let width = u32::from_le_bytes(bytes[0..4].try_into().unwrap()) as usize;
    let height = u32::from_le_bytes(bytes[4..8].try_into().unwrap()) as usize;
    let count = width * height * 3;
    assert_eq!(bytes.len(), 8 + count * 16, "{name}: binary length");
    let mut input = Vec::with_capacity(count);
    let mut expected = Vec::with_capacity(count);
    let mut offset = 8;
    for _ in 0..count {
        input.push(f64::from_le_bytes(
            bytes[offset..offset + 8].try_into().unwrap(),
        ));
        offset += 8;
    }
    for _ in 0..count {
        expected.push(f64::from_le_bytes(
            bytes[offset..offset + 8].try_into().unwrap(),
        ));
        offset += 8;
    }
    let mut parameters = init_params(
        &fixture_json_string(&meta, "film").unwrap(),
        &fixture_json_string(&meta, "print").unwrap(),
    )
    .unwrap();
    parameters.debug.deactivate_spatial_effects = !fixture_json_bool(&meta, "spatial").unwrap();
    parameters.debug.deactivate_stochastic_effects =
        !fixture_json_bool(&meta, "stochastic").unwrap();
    parameters.settings.use_enlarger_lut = fixture_json_bool(&meta, "use_enlarger_lut").unwrap();
    parameters.settings.use_scanner_lut = fixture_json_bool(&meta, "use_scanner_lut").unwrap();
    parameters.settings.lut_resolution =
        fixture_json_f64(&meta, "lut_resolution").unwrap_or(17.0) as usize;
    parameters.enlarger.preflash_exposure =
        fixture_json_f64(&meta, "preflash_exposure").unwrap_or(0.0);
    parameters.camera.diffusion_filter.active =
        fixture_json_bool(&meta, "camera_diffusion_active").unwrap_or(false);
    parameters.camera.diffusion_filter.strength =
        fixture_json_f64(&meta, "camera_diffusion_strength").unwrap_or(0.5);
    parameters.camera.diffusion_filter.spatial_scale =
        fixture_json_f64(&meta, "camera_diffusion_spatial_scale").unwrap_or(1.0);
    if let Some(family) = fixture_json_string(&meta, "camera_diffusion_family") {
        parameters.camera.diffusion_filter.filter_family = family;
    }
    parameters.print_render.density_curves_morph.active =
        fixture_json_bool(&meta, "print_morph_active").unwrap_or(false);
    parameters.print_render.density_curves_morph.gamma_factor =
        fixture_json_f64(&meta, "print_morph_gamma").unwrap_or(1.0);
    parameters
        .print_render
        .density_curves_morph
        .developer_exhaustion = fixture_json_f64(&meta, "print_morph_exhaustion").unwrap_or(0.0);
    parameters.io.upscale_factor = 1.0;
    parameters.io.crop = false;
    parameters.camera.auto_exposure = false;
    parameters.camera.exposure_compensation_ev = 0.0;
    parameters.io.scan_film = fixture_json_bool(&meta, "scan_film").unwrap();
    parameters.io.input_color_space = fixture_json_string(&meta, "input_color_space").unwrap();
    parameters.io.output_color_space = fixture_json_string(&meta, "output_color_space").unwrap();
    parameters.io.input_cctf_decoding = fixture_json_bool(&meta, "input_cctf_decoding").unwrap();
    parameters.io.output_cctf_encoding = fixture_json_bool(&meta, "output_cctf_encoding").unwrap();
    parameters.io.input_gamut_compress.algorithm =
        fixture_json_string(&meta, "input_gamut").unwrap();
    parameters.io.input_gamut_compress.active =
        fixture_json_bool(&meta, "input_gamut_active").unwrap();
    parameters.io.output_gamut_compress.algorithm =
        fixture_json_string(&meta, "output_gamut").unwrap();
    parameters.taps.collect = fixture_json_string(&meta, "collect");
    let parameters = spektrafilm::runtime::params_builder::digest_params(&parameters);
    (
        RgbImage::new(width, height, input).unwrap(),
        expected,
        parameters,
    )
}

#[test]
fn unified_shaders_compile_as_vulkan_11_spirv() {
    for (name, shader) in [
        ("point", UNIFIED_SHADER),
        ("midgray", UNIFIED_MIDGRAY_SHADER),
        ("direct-enlarger", UNIFIED_ENLARGER_SHADER),
        ("scanner-calibration", scanner_calibration::SHADER),
        ("print-glare", PRINT_GLARE_SHADER),
        ("hanatos-setup", HANATOS_SETUP_SHADER),
        ("hanatos-table", HANATOS_TABLE_SHADER),
        ("hanatos-remap", HANATOS_REMAP_SHADER),
        ("cam16", CAM16_OUTPUT_SHADER),
        ("oklrab", UNIFIED_OKLRAB_SHADER),
        ("oklrab-cmax", UNIFIED_OKLRAB_CMAX_SHADER),
        ("jzazbz", UNIFIED_JZAZBZ_SHADER),
        ("jzazbz-cmax", UNIFIED_JZAZBZ_CMAX_SHADER),
    ] {
        let words = crate::context::compile_vulkan_11_conforming(shader, name).unwrap();
        assert_eq!(words[0], 0x0723_0203, "{name}");
        assert_eq!(words[1] & 0xffff_0000, 0x0001_0000, "{name}");
        assert_eq!((words[1] >> 8) & 0xff, 3, "{name}");
    }
}

#[test]
fn unused_hanatos_and_output_kernels_stay_deferred() {
    let Some(context) = GpuContext::new() else {
        return;
    };
    let parameters = deterministic_parameters(false, "mallett2019");
    let prepared = UnifiedPreparedSimulation::new(&context, parameters.clone()).unwrap();
    prepared.execute(&context, &unified_test_image()).unwrap();
    for lazy in [
        &prepared.kernels.forward_hanatos,
        &prepared.kernels.hanatos_setup,
        &prepared.kernels.hanatos_table,
        &prepared.kernels.hanatos_remap,
        &prepared.kernels.hanatos_cmax,
        &prepared.kernels.cam16_builder,
        &prepared.kernels.cam16_output,
        &prepared.kernels.oklch_builder,
        &prepared.kernels.oklrab_builder,
        &prepared.kernels.oklrab_output,
        &prepared.kernels.jzazbz_builder,
        &prepared.kernels.jzazbz_output,
    ] {
        assert!(
            lazy.pipeline.get().is_none(),
            "{} compiled unexpectedly",
            lazy.label
        );
    }

    let mut cam16 = parameters;
    cam16.io.output_gamut_compress.algorithm = "cam16ucs".to_string();
    let prepared = UnifiedPreparedSimulation::new(&context, cam16).unwrap();
    prepared.execute(&context, &unified_test_image()).unwrap();
    assert!(prepared.kernels.cam16_builder.pipeline.get().is_some());
    assert!(prepared.kernels.cam16_output.pipeline.get().is_some());
    assert!(prepared.kernels.forward_hanatos.pipeline.get().is_none());
    assert!(prepared.kernels.oklrab_output.pipeline.get().is_none());
    assert!(prepared.kernels.jzazbz_output.pipeline.get().is_none());
}

#[test]
fn dedicated_print_glare_kernel_matches_stochastic_bits() {
    let Some(context) = GpuContext::new() else {
        return;
    };
    let original = Kernel::new_conforming(
        &context,
        "unified-stochastic-glare-oracle",
        &stochastic_shader_with_full_statistics(),
        7,
    )
    .unwrap();
    let dedicated = Kernel::new_conforming(
        &context,
        "unified-print-glare-oracle",
        PRINT_GLARE_SHADER,
        7,
    )
    .unwrap();
    let source_data = (0..8 * 4 * 3)
        .map(|index| 0.013 + index as f32 * 0.0007)
        .collect::<Vec<_>>();
    let mut results = Vec::new();
    for kernel in [&original, &dedicated] {
        let source = upload(&context, &source_data).unwrap();
        let work_a = zeroes(&context, source_data.len()).unwrap();
        let work_b = zeroes(&context, source_data.len()).unwrap();
        let accumulated = zeroes(&context, source_data.len()).unwrap();
        let output = zeroes(&context, source_data.len()).unwrap();
        let curves = upload(&context, &[0.0]).unwrap();
        let mut params = StochasticParams {
            width: 8,
            height: 4,
            operation: OP_GLARE_FIELD,
            seed_lo: 0x4d59_5df4,
            seed_hi: 0xd0f3_3173,
            scalar_a: 0.03,
            scalar_b: 0.7,
            illuminant_xyz: [0.95047, 1.0, 1.08883, 0.0],
            ..StochasticParams::default()
        };
        let field_params = uniform(&context, &params).unwrap();
        params.operation = OP_GLARE_ADD;
        let add_params = uniform(&context, &params).unwrap();
        let mut graph = ComputeGraph::new(&context, 2).unwrap();
        graph
            .dispatch(
                kernel,
                &[
                    &field_params,
                    &source,
                    &work_a,
                    &work_b,
                    &accumulated,
                    &output,
                    &curves,
                ],
                8,
                4,
            )
            .unwrap();
        graph
            .dispatch(
                kernel,
                &[
                    &add_params,
                    &source,
                    &work_a,
                    &work_b,
                    &accumulated,
                    &output,
                    &curves,
                ],
                8,
                4,
            )
            .unwrap();
        let report = graph.finish().unwrap();
        assert_eq!(report.frame_submissions, 1);
        assert_eq!(report.operations, 2);
        let mut field = vec![0.0; source_data.len()];
        let mut rgb = vec![0.0; source_data.len()];
        work_a.read_f32(&mut field).unwrap();
        output.read_f32(&mut rgb).unwrap();
        results.push((field, rgb));
    }
    assert_eq!(results[0].0, results[1].0, "glare field bits");
    assert_eq!(results[0].1, results[1].1, "post-glare XYZ bits");
}

#[test]
fn unified_mallett_scan_and_native_print_match_reference_in_one_frame_submission() {
    let Some(context) = GpuContext::new() else {
        eprintln!("no Vulkan 1.1 compute adapter; skipping unified prepared tests");
        return;
    };
    let mut failures = Vec::new();
    for (scan_film, native) in [(true, false), (false, false), (false, true)] {
        let mut parameters = deterministic_parameters(scan_film, "mallett2019");
        parameters.settings.use_enlarger_lut = native;
        parameters.settings.use_scanner_lut = native;
        let prepared = UnifiedPreparedSimulation::new(&context, parameters.clone()).unwrap();
        let output = prepared.execute(&context, &unified_test_image()).unwrap();
        let expected = Simulator::new(parameters)
            .unwrap()
            .process_preprocessed(&unified_test_image())
            .unwrap();
        let error = max_abs(&output.image.data, &expected.data);
        assert_report(&output);
        assert!(output.image.data.iter().all(|v| v.is_finite()));
        println!("unified Mallett scan={scan_film} native={native}: max_abs={error:.9e}, frame ops={}, setup ops={:?}",
            output.execution.frame.operations,
            output.execution.setup_submissions.iter().map(|r| r.operations).collect::<Vec<_>>());
        if error > TOLERANCE {
            failures.push(format!(
                "Mallett scan={scan_film} native={native}: max_abs={error}"
            ));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn unified_negative_print_black_white_calibration_matches_reference() {
    let Some(context) = GpuContext::new() else {
        return;
    };
    for (native, black, white) in [
        (false, true, false),
        (false, false, true),
        (false, true, true),
        (true, true, false),
        (true, false, true),
        (true, true, true),
    ] {
        let mut parameters = deterministic_parameters(false, "mallett2019");
        parameters.settings.use_enlarger_lut = native;
        parameters.settings.use_scanner_lut = native;
        parameters.scanner.black_correction = black;
        parameters.scanner.white_correction = white;
        parameters.scanner.black_level = 0.1002;
        parameters.scanner.white_level = 0.98;
        let prepared = UnifiedPreparedSimulation::new(&context, parameters.clone()).unwrap();
        let output = prepared.execute(&context, &unified_test_image()).unwrap();
        let expected = Simulator::new(parameters)
            .unwrap()
            .process_preprocessed(&unified_test_image())
            .unwrap();
        let error = max_abs(&output.image.data, &expected.data);
        assert_report(&output);
        println!("calibrated negative print native={native} black={black} white={white}: max_abs={error:.9e}");
        assert!(
            error <= TOLERANCE,
            "native={native} black={black} white={white}: {error}"
        );
    }
}

#[test]
fn unified_negative_scan_black_white_flags_are_an_exact_identity_noop() {
    let Some(context) = GpuContext::new() else {
        return;
    };
    let baseline_parameters = deterministic_parameters(true, "mallett2019");
    let baseline = UnifiedPreparedSimulation::new(&context, baseline_parameters)
        .unwrap()
        .execute(&context, &unified_test_image())
        .unwrap();
    for (black, white) in [(true, false), (false, true), (true, true)] {
        let mut parameters = deterministic_parameters(true, "mallett2019");
        parameters.scanner.black_correction = black;
        parameters.scanner.white_correction = white;
        let output = UnifiedPreparedSimulation::new(&context, parameters)
            .unwrap()
            .execute(&context, &unified_test_image())
            .unwrap();
        assert_report(&output);
        assert_eq!(output.image.data, baseline.image.data);
        assert_eq!(
            output.execution.frame.operations,
            baseline.execution.frame.operations
        );
        assert_eq!(
            output
                .execution
                .setup_submissions
                .iter()
                .map(|report| report.operations)
                .sum::<usize>(),
            baseline
                .execution
                .setup_submissions
                .iter()
                .map(|report| report.operations)
                .sum::<usize>()
        );
    }
}

#[test]
fn unified_midgray_debug_capture_is_named_and_separate_from_frame_reads() {
    use spektrafilm::runtime::services::{EnlargerService, SpectralLUTService};
    use spektrafilm::runtime::stages::FilmingStage;
    let Some(context) = GpuContext::new() else {
        return;
    };
    let parameters = deterministic_parameters(false, "mallett2019");
    let prepared = UnifiedPreparedSimulation::new(&context, parameters.clone()).unwrap();
    let mut spectra = Vec::new();
    for buffer in [
        &prepared.prepared.midgray,
        &prepared.prepared.compensated_midgray,
    ] {
        let mut values = vec![0.0f32; 81];
        buffer.read_f32(&mut values).unwrap();
        spectra.push(values);
    }
    let mut raw = [0.0f32; 6];
    prepared
        .prepared
        .debug_midgray_raw
        .read_f32(&mut raw)
        .unwrap();
    println!("debug/midgray-raw (third setup read): {raw:?}");
    let sensitivity: Vec<Vec<f64>> = parameters
        .film
        .data
        .log_sensitivity
        .iter()
        .map(|row| {
            row.iter()
                .map(|v| if v.is_nan() { 0.0 } else { 10.0f64.powf(*v) })
                .collect()
        })
        .collect();
    let expected_raw = rgb_to_raw_mallett2019(
        &RgbImage::new(2, 1, vec![0.184, 0.184, 0.184, 0.184, 0.184, 0.184]).unwrap(),
        &sensitivity,
        "sRGB",
        false,
        &parameters.film.info.reference_illuminant,
    )
    .unwrap();
    println!("debug/midgray-raw expected: {:?}", expected_raw.data);
    let debug_captures = [
        "debug/midgray-raw",
        "debug/midgray-spectrum",
        "debug/compensated-midgray-spectrum",
    ];
    assert_eq!(debug_captures.len(), 3); // Exactly three separate setup-only reads.
    let filming = FilmingStage {
        film: parameters.film.clone(),
        film_render: parameters.film_render.clone(),
        camera: parameters.camera.clone(),
        io: parameters.io.clone(),
        settings: parameters.settings.clone(),
        input_adjust: parameters.input_adjust.clone(),
        rng_seed: 0,
        micro_seed: 0,
        highlight_max: None,
    };
    let mut lut = SpectralLUTService::new(parameters.settings.lut_resolution);
    let mut enlarger = EnlargerService::new(parameters.enlarger.clone());
    filming
        .compute_density_spectral_midgray_to_balance_print(&mut lut, &mut enlarger)
        .unwrap();
    let expected = [
        &enlarger.density_spectral_midgray.as_ref().unwrap().data,
        &enlarger
            .density_spectral_midgray_comp
            .as_ref()
            .unwrap()
            .data,
    ];
    for (index, actual) in spectra.iter().enumerate() {
        let error = actual
            .iter()
            .zip(expected[index].iter())
            .filter_map(|(a, b)| {
                if a.is_finite() && b.is_finite() {
                    Some((*a as f64 - b).abs())
                } else {
                    None
                }
            })
            .fold(0.0f64, f64::max);
        let mut worst = 0;
        let mut worst_error = -1.0f64;
        for (band, (a, b)) in actual.iter().zip(expected[index].iter()).enumerate() {
            if a.is_finite() && b.is_finite() && (*a as f64 - b).abs() > worst_error {
                worst = band;
                worst_error = (*a as f64 - b).abs();
            }
        }
        println!(
            "{}: finite max_abs={error:.9e} worst band={worst} actual={} expected={}",
            debug_captures[index + 1],
            actual[worst],
            expected[index][worst]
        );
        assert!(error <= TOLERANCE, "{}: {error}", debug_captures[index + 1]);
    }
}

#[test]
fn unified_print_log_tap_and_exposure_normalization_are_differentially_visible() {
    let Some(context) = GpuContext::new() else {
        return;
    };
    for normalize in [false, true] {
        let mut parameters = deterministic_parameters(false, "mallett2019");
        parameters.enlarger.normalize_print_exposure = normalize;
        parameters.enlarger.print_exposure_compensation = normalize;
        parameters.taps.collect = Some(TAP_LOG_E_PRINT.to_string());
        let prepared = UnifiedPreparedSimulation::new(&context, parameters.clone()).unwrap();
        let output = prepared.execute(&context, &unified_test_image()).unwrap();
        let expected = Simulator::new(parameters)
            .unwrap()
            .process_between(&unified_test_image(), TAP_RGB_PRE, TAP_LOG_E_PRINT)
            .unwrap();
        let error = max_abs(&output.image.data, &expected.data);
        println!("print log normalize={normalize}: max_abs={error:.9e}");
        assert!(
            error <= TOLERANCE,
            "print log normalize={normalize}: {error}"
        );
    }
}

#[test]
fn unified_nonidentity_grade_hanatos_active_io_and_cam16_are_composed() {
    let Some(context) = GpuContext::new() else {
        eprintln!("no Vulkan 1.1 compute adapter; skipping unified IO tests");
        return;
    };
    let mut mallett = deterministic_parameters(true, "mallett2019");
    mallett.input_adjust = InputAdjustParams {
        brightness_ev: 0.4,
        contrast: 1.25,
        saturation: 0.7,
    };
    let prepared = UnifiedPreparedSimulation::new(&context, mallett.clone()).unwrap();
    let output = prepared.execute(&context, &unified_test_image()).unwrap();
    let expected = Simulator::new(mallett)
        .unwrap()
        .process_preprocessed(&unified_test_image())
        .unwrap();
    let error = max_abs(&output.image.data, &expected.data);
    assert_report(&output);
    println!("unified Mallett nonidentity grade: max_abs={error:.9e}");
    assert!(error <= TOLERANCE, "nonidentity Mallett: max_abs={error}");

    for scan_film in [true, false] {
        let mut hanatos = deterministic_parameters(scan_film, "hanatos2025");
        hanatos.io.output_gamut_compress.algorithm = "cam16ucs".to_string();
        hanatos.settings.use_enlarger_lut = !scan_film;
        hanatos.settings.use_scanner_lut = !scan_film;
        let prepared = UnifiedPreparedSimulation::new(&context, hanatos.clone()).unwrap();
        let output = prepared.execute(&context, &unified_test_image()).unwrap();
        let expected = Simulator::new(hanatos)
            .unwrap()
            .process_preprocessed(&unified_test_image())
            .unwrap();
        let error = max_abs(&output.image.data, &expected.data);
        assert_report(&output);
        assert!(output
            .execution
            .stages
            .iter()
            .any(|stage| stage.name == "CAM16-UCS output compression"));
        println!("unified Hanatos active xy + CAM16 scan={scan_film}: max_abs={error:.9e}");
        assert!(
            error <= TOLERANCE,
            "Hanatos/CAM16 scan={scan_film}: max_abs={error}"
        );
    }
}

#[test]
fn unified_oklrab_scan_print_and_nonidentity_controls_match_reference() {
    let Some(context) = GpuContext::new() else {
        eprintln!("no Vulkan 1.1 compute adapter; skipping unified Oklrab tests");
        return;
    };
    let input = unified_output_gamut_image();
    for (scan_film, lightness) in [
        (true, Some([0.62, 0.96, 1.83])),
        (false, Some([0.62, 0.96, 1.83])),
        (false, None),
    ] {
        let mut parameters = deterministic_parameters(scan_film, "mallett2019");
        parameters.io.output_gamut_compress.algorithm = "oklrab".to_string();
        parameters.io.output_gamut_compress.knee = [0.61, 1.03, 1.79];
        parameters.io.output_gamut_compress.lightness_compression = lightness;
        let prepared = UnifiedPreparedSimulation::new(&context, parameters.clone()).unwrap();
        let output = prepared.execute(&context, &input).unwrap();
        let expected = Simulator::new(parameters)
            .unwrap()
            .process_preprocessed(&input)
            .unwrap();
        let error = max_abs(&output.image.data, &expected.data);
        let setup_submissions = output.execution.setup_submissions.len();
        let setup_operations = output
            .execution
            .setup_submissions
            .iter()
            .map(|report| report.operations)
            .sum::<usize>();
        assert_report(&output);
        assert_eq!(setup_submissions, 1);
        assert!(setup_operations >= BISECTIONS);
        assert!(output.execution.stages.iter().any(|stage| {
            stage.name == "XYZ/CAT02 and Oklrab output compression" && stage.operations == 1
        }));
        println!(
            "unified Oklrab scan={scan_film} lightness={lightness:?}: max_abs={error:.9e}, setup_submissions={setup_submissions}, setup_operations={setup_operations}, frame_submissions={}, frame_operations={}, final_readbacks={}",
            output.execution.frame.frame_submissions,
            output.execution.frame.operations,
            output.execution.final_output_readbacks,
        );
        assert!(error <= TOLERANCE, "Oklrab scan={scan_film}: {error}");
    }
}

#[test]
fn unified_jzazbz_scan_print_and_nonidentity_controls_match_reference() {
    let Some(context) = GpuContext::new() else {
        eprintln!("no Vulkan 1.1 compute adapter; skipping unified JzAzBz tests");
        return;
    };
    let input = unified_output_gamut_image();
    for (scan_film, lightness) in [
        (true, Some([0.64, 0.97, 1.91])),
        (false, Some([0.64, 0.97, 1.91])),
        (false, None),
    ] {
        let mut parameters = deterministic_parameters(scan_film, "mallett2019");
        parameters.io.output_gamut_compress.algorithm = "jzazbz".to_string();
        parameters.io.output_gamut_compress.knee = [0.59, 1.02, 1.73];
        parameters.io.output_gamut_compress.lightness_compression = lightness;
        let prepared = UnifiedPreparedSimulation::new(&context, parameters.clone()).unwrap();
        let output = prepared.execute(&context, &input).unwrap();
        let expected = Simulator::new(parameters)
            .unwrap()
            .process_preprocessed(&input)
            .unwrap();
        let error = max_abs(&output.image.data, &expected.data);
        let worst = output
            .image
            .data
            .iter()
            .zip(&expected.data)
            .enumerate()
            .max_by(|(_, (a, b)), (_, (c, d))| (*a - *b).abs().total_cmp(&(*c - *d).abs()))
            .unwrap();
        let setup_submissions = output.execution.setup_submissions.len();
        let setup_operations = output
            .execution
            .setup_submissions
            .iter()
            .map(|report| report.operations)
            .sum::<usize>();
        assert_report(&output);
        assert_eq!(setup_submissions, 1);
        assert!(setup_operations >= BISECTIONS);
        assert!(output
            .execution
            .stages
            .iter()
            .any(|stage| { stage.name == "JzAzBz output compression" && stage.operations == 1 }));
        println!(
            "unified JzAzBz scan={scan_film} lightness={lightness:?}: max_abs={error:.9e}, setup_submissions={setup_submissions}, setup_operations={setup_operations}, frame_submissions={}, frame_operations={}, final_readbacks={}",
            output.execution.frame.frame_submissions,
            output.execution.frame.operations,
            output.execution.final_output_readbacks,
        );
        println!(
            "JzAzBz worst component={} actual={:.12} expected={:.12}",
            worst.0, worst.1 .0, worst.1 .1
        );
        assert!(error <= TOLERANCE, "JzAzBz scan={scan_film}: {error}");
    }
}

#[test]
fn python_fixture_matrix_is_complete_with_no_missing_branches() {
    let Some(context) = GpuContext::new() else {
        eprintln!("no Vulkan 1.1 compute adapter; Python fixture census not executed");
        return;
    };
    let actual_files = std::fs::read_dir(fixture_dir())
        .unwrap()
        .filter_map(|entry| {
            entry.ok().and_then(|entry| {
                let path = entry.path();
                (path.extension().and_then(|s| s.to_str()) == Some("json"))
                    .then(|| path.file_stem().unwrap().to_string_lossy().into_owned())
            })
        })
        .collect::<std::collections::BTreeSet<_>>();
    let listed = PYTHON_FIXTURES
        .into_iter()
        .map(str::to_string)
        .collect::<std::collections::BTreeSet<_>>();
    assert_eq!(actual_files, listed, "the 21-entry fixture census is stale");

    let mut errors = Vec::new();
    let mut passed = 0usize;
    let mut tracker = std::collections::BTreeMap::new();
    for name in PYTHON_FIXTURES {
        let (input, expected, parameters) = load_python_fixture(name);
        if let Err(error) = UnifiedState::validate(&parameters) {
            tracker.insert(name, error.to_string());
            continue;
        }
        let prepared = match UnifiedPreparedSimulation::new(&context, parameters) {
            Ok(prepared) => prepared,
            Err(error) => {
                tracker.insert(name, format!("prepare: {error}"));
                continue;
            }
        };
        let output = match prepared.execute(&context, &input) {
            Ok(output) => output,
            Err(error) => {
                tracker.insert(name, format!("execute: {error}"));
                continue;
            }
        };
        assert_report(&output);
        let error = max_abs(&output.image.data, &expected);
        println!("Python fixture {name}: max_abs={error:.9e}");
        if error <= TOLERANCE && output.image.data.iter().all(|v| v.is_finite()) {
            passed += 1;
        } else {
            errors.push(format!("{name}: max_abs={error:.9e}"));
        }
    }
    for (name, reason) in &tracker {
        println!("Python fixture tracker {name}: {reason}");
    }
    println!("UNIFIED PYTHON FIXTURE STATUS: {passed}/21 passed, {} explicitly tracked. Complete means the 21 checked-in cases only, not unrestricted configuration acceptance", tracker.len());
    assert!(
        errors.is_empty(),
        "feasible fixture failures:\n{}",
        errors.join("\n")
    );
    assert!(
        tracker.is_empty(),
        "fixture coverage regressed: {tracker:?}"
    );
    assert_eq!(passed, PYTHON_FIXTURES.len());
}

fn full_effects_parameters() -> RuntimePhotoParams {
    let mut parameters = init_params("kodak_portra_400", "kodak_portra_endura").unwrap();
    parameters.io.scan_film = false;
    parameters.io.input_color_space = "ProPhoto RGB".to_string();
    parameters.io.input_cctf_decoding = false;
    parameters.io.output_color_space = "sRGB".to_string();
    parameters.io.output_cctf_encoding = true;
    parameters.io.output_gamut_compress.algorithm = "cam16ucs".to_string();
    parameters.io.input_gamut_compress.active = false;
    parameters.io.crop = false;
    parameters.io.upscale_factor = 1.0;
    parameters.camera.auto_exposure = false;
    parameters.camera.film_format_mm = 0.012;
    parameters.camera.exposure_compensation_ev = 0.125;
    parameters.camera.diffusion_filter.active = true;
    parameters.camera.diffusion_filter.strength = 0.35;
    parameters.camera.lens_blur_um = 0.75;
    parameters.film_render.halation.active = true;
    parameters.film_render.halation.boost_ev = 0.2;
    parameters.film_render.dir_couplers.active = true;
    parameters.film_render.grain.active = true;
    parameters.film_render.grain.sublayers_active = true;
    parameters.print_render.glare.active = true;
    parameters.enlarger.diffusion_filter.active = true;
    parameters.enlarger.diffusion_filter.strength = 0.25;
    parameters.enlarger.diffusion_filter.filter_family = "cinebloom".to_string();
    parameters.settings.rgb_to_raw_method = "mallett2019".to_string();
    parameters.settings.use_fast_stats = true;
    parameters.settings.use_enlarger_lut = true;
    parameters.settings.use_scanner_lut = true;
    parameters.settings.lut_resolution = 4;
    parameters.scanner.lens_blur = 0.55;
    parameters.scanner.unsharp_mask = [0.65, 0.35];
    spektrafilm::runtime::params_builder::digest_params(&parameters)
}

fn calibrated_full_effects_parameters() -> RuntimePhotoParams {
    let mut parameters = full_effects_parameters();
    parameters.scanner.black_correction = true;
    parameters.scanner.white_correction = false;
    parameters.scanner.black_level = 0.1002;
    parameters.scanner.white_level = 0.98;
    parameters
}

fn calibrated_full_effects_image() -> RgbImage {
    RgbImage::from_fn(64, 48, |x, y| {
        let u = x as f64 / 63.0;
        let v = y as f64 / 47.0;
        [
            0.025 + 0.61 * u + 0.035 * v,
            0.018 + 0.49 * v + 0.052 * u,
            0.021 + 0.27 * (u + v),
        ]
    })
}

#[test]
fn calibrated_fixture_outputs_match_reference_without_fallback() {
    let Some(context) = GpuContext::new() else {
        return;
    };
    for name in ["gamut_off_green", "fast_green"] {
        let (input, _, mut parameters) = load_python_fixture(name);
        parameters.scanner.black_correction = true;
        parameters.scanner.white_correction = false;
        parameters.scanner.black_level = 0.1002;
        parameters.scanner.white_level = 0.98;
        parameters.settings.use_enlarger_lut = false;
        parameters.settings.use_scanner_lut = false;
        let expected = Simulator::new(parameters.clone())
            .unwrap()
            .process_preprocessed(&input)
            .unwrap();
        let prepared = UnifiedPreparedSimulation::new(&context, parameters.clone()).unwrap();
        let output = prepared.execute(&context, &input).unwrap();
        assert_report(&output);
        let error = max_abs(&output.image.data, &expected.data);
        println!("calibrated {name}: max_abs={error:.9e}");
        assert!(error <= TOLERANCE, "calibrated {name}: {error}");
    }
}

#[test]
fn camera_uv_ir_filtering_matches_reference_for_both_spectral_upsamplers() {
    let Some(context) = GpuContext::new() else {
        return;
    };
    let input = unified_output_gamut_image();
    for method in ["mallett2019", "hanatos2025"] {
        let mut parameters = deterministic_parameters(false, method);
        parameters.camera.filter_uv = [0.62, 410.0, 8.0];
        parameters.camera.filter_ir = [0.38, 675.0, 15.0];
        let expected = Simulator::new(parameters.clone())
            .unwrap()
            .process_preprocessed(&input)
            .unwrap();
        let output = UnifiedPreparedSimulation::new(&context, parameters)
            .unwrap()
            .execute(&context, &input)
            .unwrap();
        assert_report(&output);
        let error = max_abs(&output.image.data, &expected.data);
        println!("camera UV/IR {method}: max_abs={error:.9e}");
        assert!(error <= TOLERANCE, "camera UV/IR {method}: {error}");
    }
}

#[test]
fn positive_scan_black_white_calibration_matches_reference() {
    let Some(context) = GpuContext::new() else {
        return;
    };
    let input = unified_output_gamut_image();
    for (black, white) in [(true, false), (false, true), (true, true)] {
        for use_luts in [false, true] {
            let mut parameters =
                init_params("kodak_ektachrome_100", "kodak_portra_endura").unwrap();
            parameters.io.scan_film = true;
            parameters.io.input_color_space = "ProPhoto RGB".to_string();
            parameters.io.input_cctf_decoding = false;
            parameters.io.output_color_space = "sRGB".to_string();
            parameters.io.output_cctf_encoding = true;
            parameters.io.output_gamut_compress.algorithm = "off".to_string();
            parameters.io.input_gamut_compress.active = false;
            parameters.io.crop = false;
            parameters.io.upscale_factor = 1.0;
            parameters.camera.auto_exposure = false;
            parameters.settings.rgb_to_raw_method = "mallett2019".to_string();
            parameters.settings.lut_resolution = 5;
            parameters.settings.use_enlarger_lut = use_luts;
            parameters.settings.use_scanner_lut = use_luts;
            parameters.debug.deactivate_spatial_effects = true;
            parameters.debug.deactivate_stochastic_effects = true;
            parameters.scanner.black_correction = black;
            parameters.scanner.white_correction = white;
            parameters.scanner.black_level = 0.035;
            parameters.scanner.white_level = 0.91;
            let parameters = spektrafilm::runtime::params_builder::digest_params(&parameters);
            let expected = Simulator::new(parameters.clone())
                .unwrap()
                .process_preprocessed(&input)
                .unwrap();
            let output = UnifiedPreparedSimulation::new(&context, parameters)
                .unwrap()
                .execute(&context, &input)
                .unwrap();
            assert_report(&output);
            let error = max_abs(&output.image.data, &expected.data);
            println!(
                "positive scan calibration black={black} white={white} luts={use_luts}: max_abs={error:.9e}"
            );
            assert!(
                error <= TOLERANCE,
                "positive scan calibration black={black} white={white} luts={use_luts}: {error}"
            );
        }
    }
}

#[test]
fn disabled_native_luts_do_not_allocate_resolution_sized_tables() {
    const CHILD: &str = "SPEKTRAFILM_GPU_ISOLATE_DISABLED_LUT_ALLOCATION";
    if !crate::test_support::isolate(
        "reference::unified::disabled_native_luts_do_not_allocate_resolution_sized_tables",
        CHILD,
    ) {
        return;
    }
    let Some(context) = GpuContext::new() else {
        return;
    };
    let allocation_delta = |resolution| {
        let mut parameters = deterministic_parameters(false, "mallett2019");
        parameters.settings.use_enlarger_lut = false;
        parameters.settings.use_scanner_lut = false;
        parameters.settings.lut_resolution = resolution;
        let before = GpuContext::allocation_stats();
        let prepared = UnifiedPreparedSimulation::new(&context, parameters).unwrap();
        let after = GpuContext::allocation_stats();
        drop(prepared);
        after.total_allocated_bytes - before.total_allocated_bytes
    };

    assert_eq!(allocation_delta(4), allocation_delta(9));
}

#[test]
fn calibrated_native_full_effects_are_strict_and_finite() {
    let Some(context) = GpuContext::new() else {
        return;
    };
    let parameters = calibrated_full_effects_parameters();
    assert!(parameters.film_render.halation.active);
    assert!(parameters.camera.diffusion_filter.active);
    assert!(parameters.enlarger.diffusion_filter.active);
    assert!(parameters.film_render.grain.active);
    assert!(parameters.print_render.glare.active);
    let input = calibrated_full_effects_image();
    let output = UnifiedPreparedSimulation::new(&context, parameters)
        .unwrap()
        .execute(&context, &input)
        .unwrap();
    assert_report(&output);
    assert!(output.image.data.iter().all(|value| value.is_finite()));
}

fn run_calibrated_cache_check() {
    let Some(context) = GpuContext::new().map(Arc::new) else {
        return;
    };
    let parameters = calibrated_full_effects_parameters();
    let input = calibrated_full_effects_image();
    let prepared = UnifiedPreparedSimulation::new(&context, parameters.clone()).unwrap();
    let direct = prepared.execute(&context, &input).unwrap();
    assert_report(&direct);

    // These calls exercise the actual bounded prepared-cache entry point. The
    // device-built m/q/exposure pack is immutable across cold and warm runs.
    let cold = simulate_cached(&context, &input, parameters.clone()).unwrap();
    let warm = simulate_cached(&context, &input, parameters).unwrap();
    assert_eq!(cold.data, warm.data);
    assert_eq!(cold.data, direct.image.data);
}

#[test]
fn calibrated_prepared_cache_is_bit_exact() {
    const CHILD: &str = "SPEKTRAFILM_UNIFIED_CACHE_TEST_CHILD";
    if std::env::var_os(CHILD).is_some() {
        run_calibrated_cache_check();
        return;
    }

    // The process-wide test cache can otherwise evict a locally owned Vulkan
    // context in the unrelated shared-cache unit test. Keep this two-run cache
    // check in its own process, without changing production cache ownership.
    let status = std::process::Command::new(std::env::current_exe().unwrap())
        .arg("reference::unified::calibrated_prepared_cache_is_bit_exact")
        .args(["--exact", "--test-threads=1", "--nocapture"])
        .env(CHILD, "1")
        .status()
        .unwrap();
    assert!(status.success(), "calibrated cache child failed: {status}");
}

#[test]
fn full_effects_seeded_frame_is_finite_deterministic_and_fully_accounted() {
    let Some(context) = GpuContext::new() else {
        return;
    };
    let parameters = full_effects_parameters();
    let prepared = UnifiedPreparedSimulation::new(&context, parameters).unwrap();
    let input = unified_test_image();
    let seed = 0x4d59_5df4_d0f3_3173;
    let first = prepared.execute_with_seed(&context, &input, seed).unwrap();
    let second = prepared.execute_with_seed(&context, &input, seed).unwrap();
    let different = prepared
        .execute_with_seed(&context, &input, seed ^ 1)
        .unwrap();
    assert_report(&first);
    assert_report(&second);
    assert_report(&different);
    assert_eq!(
        first.image.data, second.image.data,
        "same-seed Philox streams must be reproducible"
    );
    assert!(
        second.execution.frame.operations < first.execution.frame.operations,
        "camera and enlarger transformed PSFs must both survive into the next frame"
    );
    assert!(first.image.data.iter().all(|v| v.is_finite()));
    let seed_delta = max_abs(&first.image.data, &different.image.data);
    assert!(
        seed_delta > 1e-7,
        "seed change had no measurable grain/glare effect"
    );
    let stages = first
        .execution
        .stages
        .iter()
        .map(|stage| (stage.name, stage.operations))
        .collect::<std::collections::BTreeMap<_, _>>();
    for required in [
        "device-max highlight boost",
        "camera reflected FFT diffusion",
        "camera lens blur",
        "halation scatter and normalized bounces",
        "DIR/grain/micro film development",
        "enlarger reflected FFT diffusion in linear exposure",
        "printing-only XYZ illuminant glare",
        "CAM16-UCS output compression",
        "scanner linear-RGB lens blur",
        "scanner linear-RGB unsharp mask",
        "output CCTF",
    ] {
        assert!(
            stages.get(required).copied().unwrap_or(0) > 0,
            "required stage {required:?} was not dispatched"
        );
    }
    println!("seeded full effects: one frame + {} dispatches, {} setup submissions, same-seed exact, seed Δmax={seed_delta:.9e}, final reads=1",
        first.execution.frame.operations, first.execution.setup_submissions.len());
}

#[test]
fn automatic_frame_policy_respects_explicit_submission_choices() {
    assert_eq!(
        FrameExecutionPolicy::Automatic.for_constrained_diffusion(true),
        FrameExecutionPolicy::Constrained
    );
    assert_eq!(
        FrameExecutionPolicy::Automatic.for_constrained_diffusion(false),
        FrameExecutionPolicy::SingleSubmission
    );
    for policy in [
        FrameExecutionPolicy::SingleSubmission,
        FrameExecutionPolicy::Phased,
    ] {
        assert_eq!(policy.for_constrained_diffusion(true), policy);
    }
}

#[test]
fn phased_full_effects_match_the_single_submission_graph_bit_for_bit() {
    let Some(context) = GpuContext::new() else {
        eprintln!("no Vulkan 1.1 compute adapter; skipping phased frame test");
        return;
    };
    let parameters = full_effects_parameters();
    let input = unified_test_image();
    let seed = 0x4d59_5df4_d0f3_3173;
    let single = UnifiedPreparedSimulation::new(&context, parameters.clone())
        .unwrap()
        .execute_with_seed(&context, &input, seed)
        .unwrap();
    let phased = UnifiedPreparedSimulation::new(&context, parameters)
        .unwrap()
        .execute_with_seed_policy(&context, &input, seed, FrameExecutionPolicy::Phased)
        .unwrap();

    assert_eq!(phased.image.data, single.image.data);
    assert_report(&single);
    assert_eq!(phased.execution.frame.frame_submissions, 4);
    assert_eq!(
        phased.execution.frame.operations, single.execution.frame.operations,
        "phase fences must not add arithmetic operations"
    );
    assert_eq!(
        phased.execution.frame.operations,
        phased.execution.frame.dispatches + phased.execution.frame.fills
    );
    assert_eq!(phased.execution.frame.copies, single.execution.frame.copies);
    assert_eq!(phased.execution.input_uploads, 1);
    assert_eq!(phased.execution.final_output_readbacks, 1);
    assert_eq!(phased.execution.intermediate_readbacks, 0);
    assert_eq!(phased.execution.cpu_model_invocations, 0);
    assert_eq!(
        phased
            .execution
            .stages
            .iter()
            .map(|stage| stage.operations)
            .sum::<usize>(),
        phased.execution.frame.operations
    );
}

#[test]
fn constrained_stochastic_submissions_preserve_seeded_output() {
    let Some(context) = GpuContext::new() else {
        return;
    };
    let input = RgbImage::from_fn(32, 40, |x, y| {
        let u = x as f64 / 31.0;
        let v = y as f64 / 39.0;
        [0.03 + 0.65 * u, 0.04 + 0.55 * v, 0.02 + 0.45 * (u + v)]
    });
    let mut parameters = deterministic_parameters(false, "mallett2019");
    parameters.film_render.grain.active = true;
    parameters.film_render.grain.sublayers_active = true;
    let prepared = UnifiedPreparedSimulation::new(&context, parameters).unwrap();
    let single = prepared
        .execute_with_seed_policy(&context, &input, 41, FrameExecutionPolicy::SingleSubmission)
        .unwrap();
    let phased = prepared
        .execute_with_seed_policy(&context, &input, 41, FrameExecutionPolicy::Constrained)
        .unwrap();

    assert_eq!(phased.image.data, single.image.data);
    assert_eq!(
        phased.execution.frame.operations,
        single.execution.frame.operations
    );
    assert_eq!(
        phased.execution.frame.frame_submissions, phased.execution.frame.operations,
        "every constrained operation must complete in its own fenced submission"
    );
}

#[test]
fn rgb_rank_boundaries_collect_taps_and_unsupported_branches_are_explicit() {
    let Some(context) = GpuContext::new() else {
        return;
    };
    for (tap, rank) in [
        (TAP_RGB_IN, 0),
        (TAP_RGB_PRE, 1),
        (TAP_LOG_E_FILM, 2),
        (TAP_CMY_FILM, 3),
        (TAP_LOG_E_PRINT, 4),
        (TAP_CMY_PRINT, 5),
        (TAP_RGB_OUT, 6),
    ] {
        assert_eq!(tap_rank(Some(tap)).unwrap(), rank);
    }
    let input = unified_test_image();
    for collect in [
        TAP_RGB_IN,
        TAP_RGB_PRE,
        TAP_LOG_E_FILM,
        TAP_CMY_FILM,
        TAP_LOG_E_PRINT,
        TAP_CMY_PRINT,
        TAP_RGB_OUT,
    ] {
        let mut parameters = deterministic_parameters(false, "mallett2019");
        parameters.taps.collect = Some(collect.to_string());
        let prepared = UnifiedPreparedSimulation::new(&context, parameters.clone()).unwrap();
        let output = prepared.execute(&context, &input).unwrap();
        let expected = if matches!(collect, TAP_RGB_IN | TAP_RGB_PRE) {
            input.clone()
        } else {
            Simulator::new(parameters)
                .unwrap()
                .process_between(&input, TAP_RGB_PRE, collect)
                .unwrap()
        };
        let error = max_abs(&output.image.data, &expected.data);
        assert_report(&output);
        println!("tap rank {collect}: max_abs={error:.9e}");
        assert!(error <= TOLERANCE, "{collect}: {error}");
    }
    let assert_rejected = |mutate: &dyn Fn(&mut RuntimePhotoParams), needle: &str| {
        let mut parameters = deterministic_parameters(true, "mallett2019");
        mutate(&mut parameters);
        let error = UnifiedState::validate(&parameters).unwrap_err().to_string();
        assert!(error.contains(needle), "expected {needle:?} in {error:?}");
    };
    assert_rejected(
        &|p| p.taps.inject = Some(TAP_CMY_FILM.to_string()),
        "U-INJECT",
    );
    assert_rejected(
        &|p| p.settings.spectral_gaussian_blur = 1.0,
        "U-HANATOS-BLUR",
    );
    assert_rejected(
        &|p| p.io.output_gamut_compress.algorithm = "unknown_output".to_string(),
        "unknown or unimplemented unified output algorithm",
    );
    for (label, reason) in [
        ("U-INJECT", "custom tap injection"),
        ("U-HANATOS-BLUR", "source-spectrum Gaussian blur"),
        ("U-HANATOS-WINDOW", "custom logiflex8 windows"),
        ("U-HANATOS-SURFACE", "poly4_warp_xy surfaces"),
    ] {
        println!("general acceptance tracker {label}: {reason}");
    }
}

#[test]
fn original_frame_preprocess_and_simulation_share_one_submission() {
    let Some(context) = GpuContext::new() else {
        return;
    };
    let input = RgbImage::from_fn(19, 13, |x, y| {
        let u = x as f64 / 18.0;
        let v = y as f64 / 12.0;
        [0.025 + 0.75 * u, 0.02 + 0.65 * v, 0.015 + 0.4 * (u + v)]
    });
    let mut parameters = deterministic_parameters(false, "mallett2019");
    parameters.camera.auto_exposure = true;
    parameters.camera.auto_exposure_method = "matrix".to_string();
    parameters.io.crop = true;
    parameters.io.crop_center = [0.47, 0.54];
    parameters.io.crop_size = [0.62, 0.58];
    parameters.io.upscale_factor = 1.5;
    let expected = Simulator::new(parameters.clone())
        .unwrap()
        .process(&input)
        .unwrap();
    let output = UnifiedPreparedSimulation::new(&context, parameters)
        .unwrap()
        .execute(&context, &input)
        .unwrap();
    assert_eq!(output.image.width, expected.width);
    assert_eq!(output.image.height, expected.height);
    assert_report(&output);
    assert!(output.execution.frame.operations >= 6);
    let error = max_abs(&output.image.data, &expected.data);
    println!("original-frame AE/crop/cubic-rescale/full simulation: max_abs={error:.9e}");
    assert!(error <= TOLERANCE, "original-frame preprocess: {error}");
}

#[test]
fn full_legacy_grain_is_deterministic_and_distinct_from_fast_grain() {
    let Some(context) = GpuContext::new() else {
        return;
    };
    let input = RgbImage::from_fn(256, 192, |x, y| {
        let u = x as f64 / 255.0;
        let v = y as f64 / 191.0;
        [0.03 + 0.65 * u, 0.04 + 0.55 * v, 0.02 + 0.45 * (u + v)]
    });
    let mut full = deterministic_parameters(false, "mallett2019");
    full.debug.deactivate_stochastic_effects = false;
    full.film_render.grain.active = true;
    full.settings.use_fast_stats = false;
    let prepared = UnifiedPreparedSimulation::new(&context, full.clone()).unwrap();
    let first = prepared.execute_with_seed(&context, &input, 41).unwrap();
    let second = prepared.execute_with_seed(&context, &input, 41).unwrap();
    assert_eq!(first.image.data, second.image.data);
    assert_report(&first);
    assert!(first.image.data.iter().all(|value| value.is_finite()));

    let mut fast = full;
    fast.settings.use_fast_stats = true;
    let fast = UnifiedPreparedSimulation::new(&context, fast)
        .unwrap()
        .execute_with_seed(&context, &input, 41)
        .unwrap();
    let difference = max_abs(&first.image.data, &fast.image.data);
    println!("unified full PTRS/BTPE grain: deterministic, fast/full max_delta={difference:.9e}");
    assert!(
        difference > 1e-6,
        "full statistics branch was not exercised"
    );
}

#[test]
fn large_frame_diffusion_plan_is_sized_without_allocating_images() {
    const CHILD: &str = "SPEKTRAFILM_GPU_ISOLATE_LARGE_FRAME_PLAN";
    if !crate::test_support::isolate(
        "reference::unified::large_frame_diffusion_plan_is_sized_without_allocating_images",
        CHILD,
    ) {
        return;
    }
    run_large_frame_diffusion_plan_check();
}

fn run_large_frame_diffusion_plan_check() {
    let mut parameters = full_effects_parameters();
    parameters.camera.film_format_mm = 35.0;
    parameters.camera.diffusion_filter.strength = 0.5;
    parameters.enlarger.diffusion_filter.filter_family = "black_pro_mist".to_string();
    let before = GpuContext::allocation_stats();
    let pixel_size_um = parameters.camera.film_format_mm * 1000.0 / 6000.0;
    let mut graph_capacity = 512usize;
    for p in [
        &parameters.camera.diffusion_filter,
        &parameters.enlarger.diffusion_filter,
    ] {
        let (tiles, operations) =
            unified_diffusion_tiles(p, 6000, 4500, pixel_size_um, 2 * 1024 * 1024 * 1024).unwrap();
        graph_capacity += operations;
        let plan = DiffusionTiledPlan::new(
            6000,
            4500,
            p,
            pixel_size_um,
            &tiles,
            DiffusionOutputLayout::WholeImage,
        )
        .unwrap();
        assert_eq!(plan.maximum_operation_count(), operations);
        assert!(plan.workspace_bytes <= 7 * 1024 * 1024 * 1024);
        assert!(plan.complex_bytes <= 2 * 1024 * 1024 * 1024);
        assert!(plan.source_bytes() > 300 * 1024 * 1024);
    }
    assert!(graph_capacity < 64 * 1024);
    let after = GpuContext::allocation_stats();
    assert_eq!(before.total_allocated_bytes, after.total_allocated_bytes);
    assert_eq!(before.live_bytes, after.live_bytes);
}

#[test]
fn iir_linear_lanes_match_legacy_launch_bit_for_bit_across_line_boundaries() {
    let Some(context) = GpuContext::new() else {
        eprintln!("no Vulkan 1.1 compute adapter; skipping linear-lane IIR test");
        return;
    };
    let kernel = Kernel::new_conforming(&context, "unified-linear-iir-test", FILTER_SHADER, 6)
        .expect("linear-lane filter shader must compile");

    for (width, height) in [(1usize, 1usize), (3, 5), (65, 67), (129, 131)] {
        let mut input = RgbImage::from_fn(width, height, |x, y| {
            let border = if x == 0 || y == 0 || x + 1 == width || y + 1 == height {
                1.0
            } else {
                0.0
            };
            let pixel = y * width + x;
            [
                border * 0.25 + ((pixel * 17 + 3) % 97) as f64 / 128.0,
                ((pixel * 29 + 7) % 89) as f64 / 256.0,
                border * 0.5 + ((pixel * 43 + 11) % 83) as f64 / 512.0,
            ]
        });
        input.set_pixel(width / 2, height / 2, [1.0, -0.5, 0.25]);
        let source_values = input
            .data
            .iter()
            .map(|value| *value as f32)
            .collect::<Vec<_>>();

        let execute = |optimized: bool| {
            let source = upload(&context, &source_values).unwrap();
            let scratch = frame_buffer(&context, source_values.len()).unwrap();
            let destination = frame_buffer(&context, source_values.len()).unwrap();
            let coefficients = Arc::new(
                context
                    .buffer(
                        FILTER_COEFFICIENT_BYTES,
                        vk::BufferUsageFlags::STORAGE_BUFFER,
                    )
                    .unwrap(),
            );
            let accumulator = zeroes(&context, source_values.len()).unwrap();
            let horizontal = if optimized {
                (64, height.div_ceil(64) * 8)
            } else {
                (1, height)
            };
            let vertical = if optimized {
                (64, width.div_ceil(64) * 8)
            } else {
                (width, 1)
            };
            let mut graph = ComputeGraph::new(&context, 5).unwrap();
            for (operation, dispatch) in [
                (OP_FILTER_SETUP, (3, 1)),
                (OP_FILTER_FIR_VERTICAL, (width, height)),
                (OP_FILTER_FIR_HORIZONTAL, (width, height)),
                (OP_FILTER_IIR_HORIZONTAL, horizontal),
                (OP_FILTER_IIR_VERTICAL, vertical),
            ] {
                let parameters = uniform(
                    &context,
                    &FilterParams {
                        width: width as u32,
                        height: height as u32,
                        operation,
                        component: 3,
                        sigma: [0.5, 3.0, 7.25, 3.0],
                    },
                )
                .unwrap();
                graph
                    .dispatch(
                        &kernel,
                        &[
                            &parameters,
                            &source,
                            &scratch,
                            &destination,
                            &coefficients,
                            &accumulator,
                        ],
                        dispatch.0,
                        dispatch.1,
                    )
                    .unwrap();
            }
            let report = graph.finish().unwrap();
            assert_eq!(report.operations, 5);
            assert_eq!(report.dispatches, 5);
            assert_eq!(report.copies, 0);
            let mut output = vec![0.0f32; source_values.len()];
            destination.read_f32(&mut output).unwrap();
            output
        };

        let legacy = execute(false);
        let optimized = execute(true);
        for (index, (legacy, optimized)) in legacy.iter().zip(&optimized).enumerate() {
            assert_eq!(
                legacy.to_bits(),
                optimized.to_bits(),
                "{width}x{height}: sample {index} differs between launch mappings"
            );
        }
    }
}

#[test]
fn unblurred_layer_fusion_preserves_philox_accumulation_bits_and_saves_nine_dispatches() {
    let Some(context) = GpuContext::new() else {
        eprintln!("no Vulkan 1.1 compute adapter; skipping layer-fusion parity test");
        return;
    };
    let kernel = Kernel::new_conforming(
        &context,
        "unified-layer-fusion-test",
        &stochastic_shader_with_full_statistics(),
        7,
    )
    .expect("layer-fusion stochastic shader must compile");
    let (width, height) = (8usize, 4usize);
    let image = unified_test_image();
    let source_values = image
        .data
        .iter()
        .map(|value| *value as f32)
        .collect::<Vec<_>>();
    let density_max_layers = [
        [0.9, 0.5, 0.3, 0.0],
        [0.8, 0.9, 0.7, 0.0],
        [0.5, 0.8, 1.4, 0.0],
    ];
    let mut curve_values = Vec::new();
    for (axis, scale) in [(-2.0f32, 0.25f32), (2.0, 1.0)] {
        for channel in 0..3 {
            curve_values.push(axis);
            for layer in &density_max_layers {
                curve_values.push(layer[channel] * scale);
            }
        }
    }

    let execute = |fused: bool| {
        let source = upload(&context, &source_values).unwrap();
        let work_a = frame_buffer(&context, source_values.len()).unwrap();
        let work_b = frame_buffer(&context, source_values.len()).unwrap();
        let accumulated = zeroes(&context, source_values.len()).unwrap();
        let output = frame_buffer(&context, source_values.len()).unwrap();
        let curves = upload(&context, &curve_values).unwrap();
        let diagnostics = zeroes(&context, 4).unwrap();
        let mut graph = ComputeGraph::new(&context, if fused { 11 } else { 20 }).unwrap();
        let mut parameters = StochasticParams {
            width: width as u32,
            height: height as u32,
            operation: OP_CLEAR,
            seed_lo: 0x9abc_def0,
            seed_hi: 0x1234_5678,
            point_count: 2,
            n_sub_layers: 3,
            pixel_size_um: 10.0,
            particle_area_um2: 0.2,
            density_min: [0.03, 0.06, 0.04, 0.0],
            particle_scale: [1.0, 0.8, 3.0, 0.0],
            particle_scale_layers: [3.0, 1.0, 0.3, 0.0],
            uniformity: [0.98, 0.97, 0.96, 0.0],
            density_max_layers,
            ..StochasticParams::default()
        };
        let mut dispatch = |parameters: StochasticParams, status: bool| {
            let parameters = uniform(&context, &parameters).unwrap();
            graph
                .dispatch(
                    &kernel,
                    &[
                        &parameters,
                        &source,
                        &work_a,
                        if status { &diagnostics } else { &work_b },
                        &accumulated,
                        &output,
                        &curves,
                    ],
                    width,
                    height,
                )
                .unwrap();
        };
        dispatch(parameters, false);
        for channel in 0..3 {
            for sublayer in 0..3 {
                parameters.operation = OP_LAYER_GENERATE;
                parameters.channel = channel;
                parameters.sublayer = sublayer;
                parameters.flags = u32::from(fused);
                dispatch(parameters, false);
                if !fused {
                    parameters.operation = OP_LAYER_ACCUMULATE;
                    parameters.flags = 0;
                    dispatch(parameters, false);
                }
            }
        }
        parameters.operation = OP_LAYER_FINISH;
        parameters.flags = 0;
        dispatch(parameters, true);
        let report = graph.finish().unwrap();
        assert_eq!(report.operations, if fused { 11 } else { 20 });
        assert_eq!(report.dispatches, report.operations);
        assert_eq!(report.copies, 0);
        let mut values = vec![0.0f32; source_values.len()];
        output.read_f32(&mut values).unwrap();
        values
    };

    let separate = execute(false);
    let fused = execute(true);
    for (index, (separate, fused)) in separate.iter().zip(&fused).enumerate() {
        assert_eq!(
            separate.to_bits(),
            fused.to_bits(),
            "fused layer sample {index} differs from separate accumulation"
        );
    }
}

#[test]
fn all_iir_filter_pass_skips_dead_fir_and_matches_legacy_bit_for_bit() {
    let Some(context) = GpuContext::new() else {
        eprintln!("no Vulkan 1.1 compute adapter; skipping all-IIR dispatch test");
        return;
    };
    let native =
        UnifiedPreparedSimulation::new(&context, deterministic_parameters(false, "mallett2019"))
            .expect("unified filter owner");
    let (width, height) = (65usize, 67usize);
    let sigma = [3.0f32, 7.25, 12.0];
    let source_values = (0..width * height * 3)
        .map(|index| ((index * 31 + 7) % 109) as f32 / 173.0 - 0.09)
        .collect::<Vec<_>>();
    let source = upload(&context, &source_values).unwrap();

    let execute = |optimized: bool| {
        let scratch = frame_buffer(&context, source_values.len()).unwrap();
        let destination = frame_buffer(&context, source_values.len()).unwrap();
        let accumulator = zeroes(&context, source_values.len()).unwrap();
        let coefficients = Arc::new(
            context
                .buffer(
                    FILTER_COEFFICIENT_BYTES,
                    vk::BufferUsageFlags::STORAGE_BUFFER,
                )
                .unwrap(),
        );
        if optimized {
            let mut diffusion_psfs = DiffusionPsfCache::default();
            let mut frame =
                FrameRecorder::new(&context, &mut diffusion_psfs, width, height, 100.0, 16)
                    .unwrap();
            native
                .filter_pass(
                    &mut frame,
                    &source,
                    &scratch,
                    &destination,
                    &coefficients,
                    &accumulator,
                    [
                        f64::from(sigma[0]),
                        f64::from(sigma[1]),
                        f64::from(sigma[2]),
                    ],
                    3,
                    false,
                    false,
                )
                .unwrap();
            assert_eq!(frame.graph.operation_count(), 3);
            frame.graph.finish().unwrap();
        } else {
            let mut graph = ComputeGraph::new(&context, 5).unwrap();
            for (operation, dispatch) in [
                (OP_FILTER_SETUP, (3, 1)),
                (OP_FILTER_FIR_VERTICAL, (width, height)),
                (OP_FILTER_FIR_HORIZONTAL, (width, height)),
                (OP_FILTER_IIR_HORIZONTAL, (64, height.div_ceil(64) * 8)),
                (OP_FILTER_IIR_VERTICAL, (64, width.div_ceil(64) * 8)),
            ] {
                let parameters = uniform(
                    &context,
                    &FilterParams {
                        width: width as u32,
                        height: height as u32,
                        operation,
                        component: 3,
                        sigma: [sigma[0], sigma[1], sigma[2], 3.0],
                    },
                )
                .unwrap();
                graph
                    .dispatch(
                        &native.kernels.filter,
                        &[
                            &parameters,
                            &source,
                            &scratch,
                            &destination,
                            &coefficients,
                            &accumulator,
                        ],
                        dispatch.0,
                        dispatch.1,
                    )
                    .unwrap();
            }
            graph.finish().unwrap();
        }
        (destination, accumulator)
    };

    let (legacy_destination, legacy_accumulator) = execute(false);
    let (optimized_destination, optimized_accumulator) = execute(true);
    for (buffer_index, (legacy, optimized)) in [
        (legacy_destination, optimized_destination),
        (legacy_accumulator, optimized_accumulator),
    ]
    .into_iter()
    .enumerate()
    {
        let mut legacy_values = vec![0.0f32; source_values.len()];
        let mut optimized_values = vec![0.0f32; source_values.len()];
        legacy.read_f32(&mut legacy_values).unwrap();
        optimized.read_f32(&mut optimized_values).unwrap();
        for (index, (legacy, optimized)) in legacy_values.iter().zip(&optimized_values).enumerate()
        {
            assert_eq!(
                legacy.to_bits(),
                optimized.to_bits(),
                "all-IIR output differs in buffer {buffer_index} component {index}"
            );
        }
    }
}

#[test]
fn fir_only_filter_pass_skips_iir_and_matches_legacy_bit_for_bit() {
    let Some(context) = GpuContext::new() else {
        eprintln!("no Vulkan 1.1 compute adapter; skipping FIR-only dispatch test");
        return;
    };
    let native =
        UnifiedPreparedSimulation::new(&context, deterministic_parameters(false, "mallett2019"))
            .expect("unified filter owner");
    let (width, height) = (65usize, 67usize);
    let sigma = [0.5f32, 1.25, 2.0];
    let source_values = (0..width * height * 3)
        .map(|index| ((index * 29 + 11) % 127) as f32 / 191.0 - 0.12)
        .collect::<Vec<_>>();

    let source = upload(&context, &source_values).unwrap();
    let scratch = frame_buffer(&context, source_values.len()).unwrap();
    let destination = frame_buffer(&context, source_values.len()).unwrap();
    let accumulator = zeroes(&context, source_values.len()).unwrap();
    let coefficients = Arc::new(
        context
            .buffer(
                FILTER_COEFFICIENT_BYTES,
                vk::BufferUsageFlags::STORAGE_BUFFER,
            )
            .unwrap(),
    );
    let mut legacy_graph = ComputeGraph::new(&context, 5).unwrap();
    for (operation, dispatch) in [
        (OP_FILTER_SETUP, (3, 1)),
        (OP_FILTER_FIR_VERTICAL, (width, height)),
        (OP_FILTER_FIR_HORIZONTAL, (width, height)),
        (OP_FILTER_IIR_HORIZONTAL, (64, height.div_ceil(64) * 8)),
        (
            OP_FILTER_IIR_VERTICAL_ACCUMULATE,
            (64, width.div_ceil(64) * 8),
        ),
    ] {
        let parameters = uniform(
            &context,
            &FilterParams {
                width: width as u32,
                height: height as u32,
                operation,
                component: 0,
                sigma: [sigma[0], sigma[1], sigma[2], 3.0],
            },
        )
        .unwrap();
        legacy_graph
            .dispatch(
                &native.kernels.filter,
                &[
                    &parameters,
                    &source,
                    &scratch,
                    &destination,
                    &coefficients,
                    &accumulator,
                ],
                dispatch.0,
                dispatch.1,
            )
            .unwrap();
    }
    legacy_graph.finish().unwrap();

    let fused_scratch = frame_buffer(&context, source_values.len()).unwrap();
    let fused_destination = frame_buffer(&context, source_values.len()).unwrap();
    let fused_accumulator = zeroes(&context, source_values.len()).unwrap();
    let mut diffusion_psfs = DiffusionPsfCache::default();
    let mut frame =
        FrameRecorder::new(&context, &mut diffusion_psfs, width, height, 100.0, 32).unwrap();
    native
        .filter_pass(
            &mut frame,
            &source,
            &fused_scratch,
            &fused_destination,
            &coefficients,
            &fused_accumulator,
            [
                f64::from(sigma[0]),
                f64::from(sigma[1]),
                f64::from(sigma[2]),
            ],
            0,
            false,
            false,
        )
        .unwrap();
    assert_eq!(frame.graph.operation_count(), 3);
    frame.graph.finish().unwrap();

    let mut legacy_values = vec![0.0f32; source_values.len() * 2];
    destination
        .read_f32(&mut legacy_values[..source_values.len()])
        .unwrap();
    accumulator
        .read_f32(&mut legacy_values[source_values.len()..])
        .unwrap();
    let mut fused_values = vec![0.0f32; source_values.len() * 2];
    fused_destination
        .read_f32(&mut fused_values[..source_values.len()])
        .unwrap();
    fused_accumulator
        .read_f32(&mut fused_values[source_values.len()..])
        .unwrap();
    for (index, (legacy, fused)) in legacy_values.iter().zip(&fused_values).enumerate() {
        assert_eq!(
            legacy.to_bits(),
            fused.to_bits(),
            "three-pass FIR/accumulation mismatch at component {index}"
        );
    }
}

#[test]
fn vertical_exponential_accumulation_matches_separate_pass_bit_for_bit() {
    let Some(context) = GpuContext::new() else {
        eprintln!("no Vulkan 1.1 compute adapter; skipping exponential-fusion parity test");
        return;
    };
    let kernel = Kernel::new_conforming(
        &context,
        "unified-exponential-fusion-test",
        FILTER_SHADER,
        6,
    )
    .expect("exponential-fusion filter shader must compile");
    let (width, height) = (65usize, 67usize);
    let image = RgbImage::from_fn(width, height, |x, y| {
        let pixel = y * width + x;
        [
            (if pixel == width * height / 2 {
                1.0
            } else {
                0.0
            }) + ((pixel * 13 + 5) % 71) as f64 / 256.0,
            ((pixel * 31 + 3) % 67) as f64 / 256.0,
            (if x == 0 || y == 0 { 0.5 } else { 0.0 }) + ((pixel * 47 + 9) % 61) as f64 / 512.0,
        ]
    });
    let source_values = image
        .data
        .iter()
        .map(|value| *value as f32)
        .collect::<Vec<_>>();
    let decay = [0.75f32, 1.8, 4.5];

    let execute = |fused: bool| {
        let source = upload(&context, &source_values).unwrap();
        let scratch = frame_buffer(&context, source_values.len()).unwrap();
        let destination = frame_buffer(&context, source_values.len()).unwrap();
        let coefficients = Arc::new(
            context
                .buffer(
                    FILTER_COEFFICIENT_BYTES,
                    vk::BufferUsageFlags::STORAGE_BUFFER,
                )
                .unwrap(),
        );
        let accumulator = zeroes(&context, source_values.len()).unwrap();
        let mut graph = ComputeGraph::new(&context, if fused { 15 } else { 18 }).unwrap();
        for component in 0..3 {
            let vertical = if fused {
                OP_FILTER_IIR_VERTICAL_ACCUMULATE
            } else {
                OP_FILTER_IIR_VERTICAL
            };
            for (operation, dispatch) in [
                (OP_FILTER_SETUP, (3, 1)),
                (OP_FILTER_FIR_VERTICAL, (width, height)),
                (OP_FILTER_FIR_HORIZONTAL, (width, height)),
                (OP_FILTER_IIR_HORIZONTAL, (64, height.div_ceil(64) * 8)),
                (vertical, (64, width.div_ceil(64) * 8)),
            ] {
                let parameters = uniform(
                    &context,
                    &FilterParams {
                        width: width as u32,
                        height: height as u32,
                        operation,
                        component,
                        sigma: [decay[0], decay[1], decay[2], 3.0],
                    },
                )
                .unwrap();
                graph
                    .dispatch(
                        &kernel,
                        &[
                            &parameters,
                            &source,
                            &scratch,
                            &destination,
                            &coefficients,
                            &accumulator,
                        ],
                        dispatch.0,
                        dispatch.1,
                    )
                    .unwrap();
            }
            if !fused {
                let parameters = uniform(
                    &context,
                    &FilterParams {
                        width: width as u32,
                        height: height as u32,
                        operation: 5,
                        component,
                        sigma: [decay[0], decay[1], decay[2], 3.0],
                    },
                )
                .unwrap();
                graph
                    .dispatch(
                        &kernel,
                        &[
                            &parameters,
                            &source,
                            &scratch,
                            &destination,
                            &coefficients,
                            &accumulator,
                        ],
                        width,
                        height,
                    )
                    .unwrap();
            }
        }
        let report = graph.finish().unwrap();
        assert_eq!(report.operations, if fused { 15 } else { 18 });
        assert_eq!(report.dispatches, report.operations);
        assert_eq!(report.copies, 0);
        let mut values = vec![0.0f32; source_values.len()];
        accumulator.read_f32(&mut values).unwrap();
        values
    };

    let separate = execute(false);
    let fused = execute(true);
    for (index, (separate, fused)) in separate.iter().zip(&fused).enumerate() {
        assert_eq!(
            separate.to_bits(),
            fused.to_bits(),
            "fused exponential sample {index} differs from separate accumulation"
        );
    }
}
