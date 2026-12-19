use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use ash::vk;
use spektrafilm::error::{Error, Result};
use spektrafilm::RgbImage;

use crate::balanced_spirv;
use crate::context::{GpuBuffer, GpuContext, Kernel, UniformArena};
use crate::graph::ComputeGraph;

use super::diffusion::DiffusionFit;
use super::dir::DirPlan;
use super::halation::{AxisFit, HalationFit};
use super::layout::{
    base_params, grain_params, layered_grain, output_params, HostTables, LayeredGrain, OutputParams,
};
use super::spatial::SpatialPreparation;
use super::{BalancedRecipe, MODEL_REVISION};
use crate::execution::{
    DeviceFacts, DeviceGeneration, EpochImageResult, ExecutionAdapter, ExecutionPlan,
    ExecutionReport, FrameGeometry, PersistentPlane, PlannedStage, ResultConsumer, ShellError,
    StageContract, Tile, HOST_CONVERSION_SCRATCH_BYTES,
};

#[cfg(test)]
const BASE_SHADER: &str = concat!(
    include_str!("tile.wgsl"),
    "\n",
    include_str!("../../reference/transfer.wgsl"),
    "\n",
    include_str!("base.wgsl")
);
#[cfg(test)]
const MIDGRAY_SHADER: &str = include_str!("midgray.wgsl");
#[cfg(test)]
const HALATION_SHADER: &str = concat!(
    include_str!("tile.wgsl"),
    "\n",
    include_str!("halation.wgsl")
);
#[cfg(test)]
const HALATION_RESAMPLE_SHADER: &str = include_str!("halation_resample.wgsl");
#[cfg(test)]
const BOOST_SHADER: &str = concat!(include_str!("tile.wgsl"), "\n", include_str!("boost.wgsl"));
#[cfg(test)]
const DIFFUSION_SHADER: &str = concat!(
    include_str!("tile.wgsl"),
    "\n",
    include_str!("diffusion.wgsl")
);
#[cfg(test)]
const SENSOR_DENOISE_ESTIMATE_SHADER: &str = concat!(
    include_str!("tile.wgsl"),
    "\n",
    include_str!("../../reference/transfer.wgsl"),
    "\n",
    include_str!("sensor_denoise_common.wgsl"),
    "\n",
    include_str!("sensor_denoise_estimate.wgsl")
);
#[cfg(test)]
const CHROMA_DENOISE_SHADER: &str = concat!(
    include_str!("tile.wgsl"),
    "\n",
    include_str!("../../reference/transfer.wgsl"),
    "\n",
    include_str!("sensor_denoise_common.wgsl"),
    "\n",
    include_str!("chroma_denoise.wgsl")
);
#[cfg(test)]
const LUMA_DENOISE_SHADER: &str = concat!(
    include_str!("tile.wgsl"),
    "\n",
    include_str!("../../reference/transfer.wgsl"),
    "\n",
    include_str!("sensor_denoise_common.wgsl"),
    "\n",
    include_str!("luma_denoise.wgsl")
);
#[cfg(test)]
const GRAIN_SHADER: &str = concat!(include_str!("tile.wgsl"), "\n", include_str!("grain.wgsl"));
#[cfg(test)]
const GRAIN_LAYERS_SHADER: &str = concat!(
    include_str!("tile.wgsl"),
    "\n",
    include_str!("grain_layers.wgsl")
);
#[cfg(test)]
const PRINT_GLARE_SHADER: &str = concat!(
    include_str!("tile.wgsl"),
    "\n",
    include_str!("print_glare.wgsl")
);
#[cfg(test)]
const PRINT_SHADER: &str = concat!(include_str!("tile.wgsl"), "\n", include_str!("print.wgsl"));
#[cfg(test)]
const SPECTRUM_SHADER: &str = concat!(include_str!("tile.wgsl"), "\n", include_str!("scan.wgsl"));
#[cfg(test)]
const TRANSFORM_SHADER: &str = concat!(
    include_str!("tile.wgsl"),
    "\n",
    include_str!("../../reference/transfer.wgsl"),
    "\n",
    include_str!("transform.wgsl")
);
#[cfg(test)]
const SCAN_PACK_SHADER: &str = concat!(
    include_str!("tile.wgsl"),
    "\n",
    include_str!("../../reference/transfer.wgsl"),
    "\n",
    include_str!("scan_pack.wgsl")
);
#[cfg(test)]
const TRANSFORM_PACK_SHADER: &str = concat!(
    include_str!("tile.wgsl"),
    "\n",
    include_str!("../../reference/transfer.wgsl"),
    "\n",
    include_str!("transform_pack.wgsl")
);
#[cfg(test)]
const PACK_SHADER: &str = concat!(
    include_str!("tile.wgsl"),
    "\n",
    include_str!("../../reference/transfer.wgsl"),
    "\n",
    include_str!("pack.wgsl")
);
#[cfg(test)]
const SPATIAL_FILTER_SHADER: &str = concat!(
    include_str!("tile.wgsl"),
    "\n",
    include_str!("spatial_filter.wgsl")
);
#[cfg(test)]
const DIR_SHADER: &str = concat!(include_str!("tile.wgsl"), "\n", include_str!("dir.wgsl"));

const UNIFORM_ARENA_BYTES: u64 = 256 * 1024;
/// Flush batched dispatches after this many operations so heavy multi-stage
/// recipes stay well below mobile GPU watchdog timeouts (Adreno KGSL / Mali)
/// while default 5-6 stage frames still execute in one submission.
const BATCH_FLUSH_OPS: usize = 10;
const BOOST_REDUCE_MAX_GROUPS: usize = 256;
const MIDGRAY_PREPARED_FLOATS: usize = 86;

/// Layout of `balanced/boost.wgsl`. `operation` selects pass-1 reduction (0),
/// pointwise apply (1), or pass-2 final reduction + setup (2).
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct BoostParams {
    width: u32,
    height: u32,
    operation: u32,
    partial_count: u32,
    controls: [f32; 4],
}
const _: () = assert!(std::mem::size_of::<BoostParams>() == 32);

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct SensorDenoiseParams {
    width: u32,
    height: u32,
    operation: u32,
    auto_mode: u32,
    strength: f32,
    iso: f32,
    decode_input: u32,
    transfer_id: u32,
    luma_weights: [f32; 4],
    filters: [f32; 4],
    noise_profile_a: [f32; 4],
    noise_profile_b: [f32; 4],
}
const _: () = assert!(std::mem::size_of::<SensorDenoiseParams>() == 96);
const SENSOR_DENOISE_STATE_FLOATS: usize = 1024;

#[repr(C)]
#[derive(Clone, Copy, Default, bytemuck::Pod, bytemuck::Zeroable)]
struct SpectrumParams {
    width: u32,
    height: u32,
    bands: u32,
    log_output: u32,
    normalization: f32,
    /// Scanner black/white affine Y correction, identity when inactive.
    correction_m: f32,
    correction_q: f32,
    correction_flags: u32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
    pad3: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default, bytemuck::Pod, bytemuck::Zeroable)]
struct HalationPassParams {
    width: u32,
    height: u32,
    axis: u32,
    bounce: u32,
    compose: u32,
    pad0: u32,
    kernel_offset: u32,
    windowed: u32,
    scatter_radii: [u32; 4],
    weights: [f32; 4],
    amount: [f32; 4],
    divisor: [f32; 4],
    identity: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Default, bytemuck::Pod, bytemuck::Zeroable)]
struct HalationResampleParams {
    width: u32,
    height: u32,
    source_width: u32,
    source_height: u32,
    mode: u32,
    destination_y0: u32,
    destination_y1: u32,
    source_y0: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default, bytemuck::Pod, bytemuck::Zeroable)]
struct DiffusionPassParams {
    width: u32,
    height: u32,
    source_width: u32,
    source_height: u32,
    operation: u32,
    factor: u32,
    radius: u32,
    kernel_offset: u32,
    chunk_origin: [u32; 2],
    pad: [u32; 2],
    scatter: [f32; 4],
    level_factors: [u32; 4],
    level_widths: [u32; 4],
    level_heights: [u32; 4],
    level_float_offsets: [u32; 4],
}
const _: () = assert!(std::mem::size_of::<DiffusionPassParams>() == 128);

#[repr(C)]
#[derive(Clone, Copy, Default, bytemuck::Pod, bytemuck::Zeroable)]
struct ScanPackParams {
    width: u32,
    height: u32,
    bands: u32,
    correction_flags: u32,
    normalization: f32,
    correction_m: f32,
    correction_q: f32,
    cctf_bits: u32,
    final_matrix: [[f32; 4]; 3],
}
const _: () = assert!(std::mem::size_of::<ScanPackParams>() == 80);

#[repr(C)]
#[derive(Clone, Copy, Default, bytemuck::Pod, bytemuck::Zeroable)]
struct TransformPackParams {
    width: u32,
    height: u32,
    cctf_bits: u32,
    pad0: u32,
    final_matrix: [[f32; 4]; 3],
}
const _: () = assert!(std::mem::size_of::<TransformPackParams>() == 64);

#[repr(C)]
#[derive(Clone, Copy, Default, bytemuck::Pod, bytemuck::Zeroable)]
struct TransformParams {
    width: u32,
    height: u32,
    flags: u32,
    pad: u32,
    output_matrix: [[f32; 4]; 3],
    cat_matrix: [[f32; 4]; 3],
    knee: [f32; 4],
    cctf: [f32; 4],
    rgb_to_xyz: [[f32; 4]; 3],
    oklab_m2_inverse: [[f32; 4]; 3],
    oklab_m1_inverse: [[f32; 4]; 3],
    lightness: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Default, bytemuck::Pod, bytemuck::Zeroable)]
struct PackParams {
    width: u32,
    height: u32,
    pad0: u32,
    pad1: u32,
    cctf: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Default, bytemuck::Pod, bytemuck::Zeroable)]
struct SpatialFilterParams {
    width: u32,
    height: u32,
    radius: u32,
    operation: u32,
    sigma: f32,
    amount: f32,
    pad0: u32,
    pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default, bytemuck::Pod, bytemuck::Zeroable)]
struct DirParams {
    width: u32,
    height: u32,
    point_count: u32,
    operation: u32,
    flags: u32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
    // Donor rows, receiver columns, already multiplied by p.amount.
    matrix_donor: [[f32; 4]; 3],
    // Normalized density maxima (r, g, b) and the exponential tail weight.
    constants: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Default, bytemuck::Pod, bytemuck::Zeroable)]
struct PrintGlareParams {
    width: u32,
    height: u32,
    radius: u32,
    operation: u32,
    seed_lo: u32,
    seed_hi: u32,
    percent: f32,
    roughness: f32,
    illuminant_xyz: [f32; 4],
}

/// Bounded separable reflect-blur kernel for the print-glare field.
///
/// The Reference branch is exactly this FIR for `0 <= sigma < 3` and switches
/// to a Young-van Vliet recurrence at 3, so revision 1 admits only the former.
/// Coefficients are accumulated in `f32` in tap order to stay bit-comparable
/// with the Reference setup pass.
fn print_glare_kernel(sigma: f32) -> (Vec<f32>, u32) {
    use spektrafilm::util::fast_gaussian_filter::{
        gaussian_kernel_area, GAUSSIAN_SUPPORT_TRUNCATE,
    };

    // Reference treats a zero sigma as an exact identity and never builds a
    // kernel; dividing by it here would poison every tap with NaN.
    if sigma <= 0.0 {
        return (vec![1.0], 0);
    }
    let (kernel, radius) = gaussian_kernel_area(f64::from(sigma), GAUSSIAN_SUPPORT_TRUNCATE);
    (
        kernel.into_iter().map(|value| value as f32).collect(),
        radius as u32,
    )
}

fn mul_shader_mat3(a: [[f32; 4]; 3], b: [[f32; 4]; 3]) -> [[f32; 4]; 3] {
    let mut out = [[0.0f32; 4]; 3];
    for col in 0..3 {
        for row in 0..3 {
            let mut sum = 0.0f64;
            for k in 0..3 {
                sum += f64::from(a[k][row]) * f64::from(b[col][k]);
            }
            out[col][row] = sum as f32;
        }
    }
    out
}

#[derive(Clone, Copy)]
struct DiffusionSlabEntry {
    factor: u32,
    offset: u64,
    bytes: u64,
}

fn diffusion_slab_layout(
    geometry: FrameGeometry,
    camera: Option<&PreparedDiffusion>,
    enlarger: Option<&PreparedDiffusion>,
) -> (Vec<DiffusionSlabEntry>, u64) {
    let factors = camera
        .into_iter()
        .chain(enlarger)
        .flat_map(|prepared| &prepared.fit.levels)
        .map(|level| level.factor)
        .collect::<BTreeSet<_>>();
    let mut entries = Vec::with_capacity(factors.len());
    let mut offset = 0u64;
    for factor in factors {
        let width = geometry.width().div_ceil(factor as usize);
        let height = geometry.height().div_ceil(factor as usize);
        let bytes = (width * height * 12) as u64;
        let aligned = bytes.div_ceil(256) * 256;
        entries.push(DiffusionSlabEntry {
            factor,
            offset,
            bytes,
        });
        offset += aligned;
    }
    (entries, offset)
}

fn transform_params(
    parameters: &spektrafilm::RuntimePhotoParams,
    coefficients: &OutputParams,
) -> Result<TransformParams> {
    let space = spektrafilm::color::find_rgb_space(&parameters.io.output_color_space)?;
    Ok(TransformParams {
        width: coefficients.width,
        height: coefficients.height,
        flags: 2 | coefficients.controls[1] as u32,
        pad: 0,
        output_matrix: coefficients.output_matrix,
        cat_matrix: coefficients.cat_matrix,
        knee: [0.0; 4],
        cctf: [coefficients.print_exposure[3], 0.0, 0.0, 0.0],
        rgb_to_xyz: crate::reference::shader_matrix(space.matrix_rgb_to_xyz),
        oklab_m2_inverse: crate::reference::shader_matrix(spektrafilm::color::mat_inv(
            &spektrafilm::color::oklab::M2,
        )),
        oklab_m1_inverse: crate::reference::shader_matrix(spektrafilm::color::mat_inv(
            &spektrafilm::color::oklab::M1,
        )),
        lightness: [0.0; 4],
    })
}

fn halation_pass_params(
    fit: &HalationFit,
    component: &AxisFit,
    component_index: u32,
    width: u32,
    height: u32,
    kernel_offset: u32,
    axis: u32,
    compose: u32,
    weighted: bool,
) -> HalationPassParams {
    HalationPassParams {
        width,
        height,
        axis,
        bounce: component_index,
        compose,
        pad0: u32::from(weighted),
        kernel_offset,
        scatter_radii: [
            component.radii[0],
            component.radii[1],
            component.radii[2],
            0,
        ],
        weights: component.weights,
        amount: fit.amount,
        divisor: fit.divisor,
        identity: fit.scatter_identity,
        ..HalationPassParams::default()
    }
}

fn sensor_noise_profile_uniform(
    parameters: &spektrafilm::RuntimePhotoParams,
) -> ([f32; 4], [f32; 4]) {
    match parameters.camera.sensor_denoise_noise_profile {
        Some(profile) => (
            [
                profile[0] as f32,
                profile[1] as f32,
                profile[2] as f32,
                profile[3] as f32,
            ],
            [profile[4] as f32, profile[5] as f32, 1.0, 0.0],
        ),
        None => ([0.0; 4], [0.0; 4]),
    }
}

fn shell_error(error: Error) -> ShellError {
    ShellError::Adapter(error.to_string())
}

fn required<T>(value: Option<T>, name: &str) -> std::result::Result<T, ShellError> {
    value.ok_or_else(|| ShellError::Adapter(format!("missing Balanced {name} reservation")))
}

type DispatchWindow = (
    usize,
    usize,
    Vec<Tile>,
    Vec<Arc<GpuBuffer>>,
    Option<Arc<GpuBuffer>>,
    bool,
);

#[allow(clippy::too_many_arguments)]
fn dispatch_window_tiles(
    graph: &mut ComputeGraph<'_>,
    context: &GpuContext,
    kernel: &Kernel,
    resources: &[&Arc<GpuBuffer>],
    dispatch_width: usize,
    dispatch_height: usize,
    stage: &PlannedStage,
    schedule_tiles: &[Tile],
    origins: &[Arc<GpuBuffer>],
    full_window_origin: Option<&Arc<GpuBuffer>>,
    striped: bool,
) -> std::result::Result<(), ShellError> {
    if stage.tiles.is_empty()
        || (!striped && stage.tiles != schedule_tiles)
        || schedule_tiles.is_empty()
        || origins.len() != schedule_tiles.len()
    {
        return Err(ShellError::Adapter(format!(
            "Balanced stage {} does not match its planned tile/origin schedule",
            stage.contract.name
        )));
    }
    let groups_x =
        u32::try_from(dispatch_width.div_ceil(kernel.dispatch_size[0])).unwrap_or(u32::MAX);
    let groups_y =
        u32::try_from(dispatch_height.div_ceil(kernel.dispatch_size[1])).unwrap_or(u32::MAX);
    let limits = context.max_compute_workgroup_count();
    if groups_x <= limits[0] && groups_y <= limits[1] {
        if let Some(full_origin) = full_window_origin {
            graph.ensure_capacity(1).map_err(shell_error)?;
            let mut bindings = resources.to_vec();
            bindings.push(full_origin);
            graph
                .dispatch(kernel, &bindings, dispatch_width, dispatch_height)
                .map_err(shell_error)?;
            return Ok(());
        }
    }
    graph
        .ensure_capacity(schedule_tiles.len())
        .map_err(shell_error)?;
    for (index, tile) in schedule_tiles.iter().enumerate() {
        let mut bindings = resources.to_vec();
        bindings.push(&origins[index]);
        graph
            .dispatch_tile(
                kernel,
                &bindings,
                tile.x1 - tile.x0,
                tile.y1 - tile.y0,
                index + 1 == schedule_tiles.len(),
            )
            .map_err(shell_error)?;
    }
    Ok(())
}

#[derive(Debug)]
pub struct BalancedOutput {
    pub rgb8: Vec<u8>,
    pub width: usize,
    pub height: usize,
    pub report: ExecutionReport,
    pub adapter_name: String,
    pub model_revision: u32,
}

#[derive(Clone)]
struct PreparedDiffusionPass {
    parameters: Arc<GpuBuffer>,
    operation: u32,
    level_index: Option<usize>,
    source_level_index: Option<usize>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TailFusion {
    None,
    ScanTransformPack,
    TransformPack,
}

#[derive(Clone)]
struct PreparedCanonicalHalation {
    full: Arc<HalationFit>,
    residual: Arc<HalationFit>,
    width: usize,
    height: usize,
    full_passes: Vec<Arc<GpuBuffer>>,
    residual_passes: Vec<Arc<GpuBuffer>>,
    source: Arc<GpuBuffer>,
    scratch: Arc<GpuBuffer>,
    result: Arc<GpuBuffer>,
    minify: Arc<GpuBuffer>,
    highpass: Arc<GpuBuffer>,
    add: Arc<GpuBuffer>,
}

#[derive(Clone)]
struct PreparedDiffusion {
    fit: Arc<DiffusionFit>,
    weights: Option<Arc<GpuBuffer>>,
    passes: Vec<PreparedDiffusionPass>,
}

#[derive(Clone)]
struct PreparedSpatialFilter {
    passes: Vec<Arc<GpuBuffer>>,
    combine: Option<Arc<GpuBuffer>>,
    taps: Arc<GpuBuffer>,
    iir: bool,
    stripe_passes: Vec<Arc<GpuBuffer>>,
}

/// Static host preparation for the three-layer grain model. `work_a` is the
/// single persistent full-frame plane; the stage destination canvas is reused as
/// the spatial-filter scratch until the finish pass overwrites it.
#[derive(Clone)]
struct PreparedLayeredGrain {
    layer_curves: Arc<GpuBuffer>,
    axes: Arc<GpuBuffer>,
    generate: Vec<Arc<GpuBuffer>>,
    accumulate: Vec<Arc<GpuBuffer>>,
    finish: Arc<GpuBuffer>,
    dye_filters: Vec<Option<PreparedSpatialFilter>>,
}

#[derive(Clone)]
struct DiffusionScratchLevel {
    factor: u32,
    source: Arc<GpuBuffer>,
    destination: Option<Arc<GpuBuffer>>,
    enlarger_destination: Option<Arc<GpuBuffer>>,
}

#[derive(Clone, Copy)]
enum DiffusionPasses {
    FullFrame,
    MinifyStripe(crate::execution::Stripe),
    FinishPyramid,
}

#[cfg(test)]
pub(crate) fn simulate(
    context: Arc<GpuContext>,
    image: RgbImage,
    parameters: &spektrafilm::RuntimePhotoParams,
    seed: u64,
) -> Result<BalancedOutput> {
    simulate_decoded(context, image, parameters, seed, 0)
}

pub(crate) fn simulate_decoded(
    context: Arc<GpuContext>,
    image: RgbImage,
    parameters: &spektrafilm::RuntimePhotoParams,
    seed: u64,
    preparation_peak_bytes: u64,
) -> Result<BalancedOutput> {
    let budget = super::adaptive_budget(&context);
    simulate_decoded_with_budget(
        context,
        image,
        parameters,
        seed,
        preparation_peak_bytes,
        budget,
    )
}

fn simulate_decoded_with_budget(
    context: Arc<GpuContext>,
    image: RgbImage,
    parameters: &spektrafilm::RuntimePhotoParams,
    seed: u64,
    preparation_peak_bytes: u64,
    budget: crate::execution::ResourceBudget,
) -> Result<BalancedOutput> {
    let recipe = BalancedRecipe::new(parameters)?;
    let geometry = input_geometry(image.width, image.height, image.data.len())?;
    let f64_bytes = (image.data.capacity() * std::mem::size_of::<f64>()) as u64;
    let facts = DeviceFacts::from_context(&context);
    let plan = recipe.plan_for_input(
        geometry,
        facts,
        budget,
        seed,
        crate::execution::FrameInputMemory::DecodedF64 {
            bytes: f64_bytes,
            preparation_peak_bytes,
        },
    )?;
    let (data, conversion_payload_bytes) = convert_decoded_input(image)?;
    let mut output = execute_input(context, recipe, data, &plan, seed)?;
    output.report.conversion_payload_bytes = conversion_payload_bytes;
    Ok(output)
}

fn convert_decoded_input(image: RgbImage) -> Result<(Vec<f32>, u64)> {
    let mut data = Vec::new();
    data.try_reserve_exact(image.data.len()).map_err(|error| {
        Error::Internal(format!(
            "MobileBalanced f32 input allocation failed: {error}"
        ))
    })?;
    data.extend(image.data.iter().map(|value| *value as f32));
    let conversion_payload_bytes = (image.data.capacity() * std::mem::size_of::<f64>()
        + data.capacity() * std::mem::size_of::<f32>()) as u64;
    Ok((data, conversion_payload_bytes))
}

/// Entry point for a caller already holding interleaved f32 RGB.
pub(crate) fn simulate_f32(
    context: Arc<GpuContext>,
    width: usize,
    height: usize,
    image: Vec<f32>,
    parameters: &spektrafilm::RuntimePhotoParams,
    seed: u64,
) -> Result<BalancedOutput> {
    let budget = super::adaptive_budget(&context);
    simulate_f32_with_budget(context, width, height, image, parameters, seed, budget)
}

fn simulate_f32_with_budget(
    context: Arc<GpuContext>,
    width: usize,
    height: usize,
    image: Vec<f32>,
    parameters: &spektrafilm::RuntimePhotoParams,
    seed: u64,
    budget: crate::execution::ResourceBudget,
) -> Result<BalancedOutput> {
    let recipe = BalancedRecipe::new(parameters)?;
    let geometry = input_geometry(width, height, image.len())?;
    let facts = DeviceFacts::from_context(&context);
    let plan = recipe.plan_for_input(
        geometry,
        facts,
        budget,
        seed,
        crate::execution::FrameInputMemory::DirectF32 {
            bytes: (image.capacity() * std::mem::size_of::<f32>()) as u64,
        },
    )?;
    execute_input(context, recipe, image, &plan, seed)
}

fn input_geometry(width: usize, height: usize, samples: usize) -> Result<FrameGeometry> {
    let geometry =
        FrameGeometry::new(width, height).map_err(|error| unsupported_geometry(&error))?;
    if geometry.pixels().checked_mul(3) != Some(samples) {
        return Err(Error::InvalidParameter(
            "MobileBalanced RGB input length does not match geometry".to_string(),
        ));
    }
    Ok(geometry)
}

fn execute_input(
    context: Arc<GpuContext>,
    recipe: BalancedRecipe,
    image: Vec<f32>,
    plan: &ExecutionPlan,
    seed: u64,
) -> Result<BalancedOutput> {
    let geometry = plan.geometry();
    let adapter = VulkanAdapter::new_f32(context, recipe, image, plan, seed)?;
    let mut shell = crate::execution::ExecutionShell::bind(adapter, plan)
        .map_err(|error| Error::Unsupported(format!("MobileBalanced binding failed: {error:?}")))?;
    shell.prepare_stages().map_err(|error| {
        Error::Internal(format!("MobileBalanced preparation failed: {error:?}"))
    })?;
    let report = shell
        .execute_stages()
        .map_err(|error| Error::Internal(format!("MobileBalanced execution failed: {error:?}")))?;
    let adapter_name = shell.adapter().context.info().name.clone();
    let rgb8 = shell.adapter_mut().read_output()?;
    Ok(BalancedOutput {
        rgb8,
        width: geometry.width(),
        height: geometry.height(),
        report,
        adapter_name,
        model_revision: MODEL_REVISION,
    })
}

fn unsupported_geometry(error: &crate::execution::PlanError) -> Error {
    Error::Unsupported(format!("MobileBalanced geometry is invalid: {error:?}"))
}

struct VulkanAdapter {
    // Cached kernel references and per-frame buffers are retired before the retained context.
    kernels: BTreeMap<&'static str, Arc<Kernel>>,
    buffers: Vec<Arc<GpuBuffer>>,
    uniform_arena: Option<UniformArena>,
    batch: Option<ComputeGraph<'static>>,
    actual_bytes: BTreeMap<&'static str, u64>,
    recipe: BalancedRecipe,
    spatial: Arc<SpatialPreparation>,
    calibration: Option<super::calibration::ScannerCalibration>,
    host_tables: HostTables,
    image: Vec<f32>,
    geometry: FrameGeometry,
    tiles: Vec<Tile>,
    tile_origin_buffer: Option<Arc<GpuBuffer>>,
    tile_origin_views: Vec<Arc<GpuBuffer>>,
    full_frame_origin: Option<Arc<GpuBuffer>>,
    midgray_origin: Option<Arc<GpuBuffer>>,
    schedule: crate::execution::ExecutionScheduleKind,
    stripes: Vec<crate::execution::Stripe>,
    downstream_halos: Vec<usize>,
    print_glare_halo: Option<u32>,
    current_stripe: Option<crate::execution::Stripe>,
    stripe_tiles: Vec<Vec<Tile>>,
    stripe_origin_views: Vec<Vec<Arc<GpuBuffer>>>,
    stripe_stage_tiles: Vec<Vec<Vec<Tile>>>,
    stripe_stage_origin_views: Vec<Vec<Vec<Arc<GpuBuffer>>>>,
    stripe_full_origins: Vec<Arc<GpuBuffer>>,
    seed: u64,
    base_frame: Option<Arc<GpuBuffer>>,
    base_develop: Option<Arc<GpuBuffer>>,
    base_setup: Option<Arc<GpuBuffer>>,
    chroma_denoise: Option<Arc<GpuBuffer>>,
    chroma_denoise_estimate: Option<Arc<GpuBuffer>>,
    luma_denoise: Option<Arc<GpuBuffer>>,
    sensor_denoise_state: Option<Arc<GpuBuffer>>,
    halation_fit: Option<Arc<HalationFit>>,
    halation_canonical: Option<super::spatial::CanonicalHalation>,
    halation_canonical_prepared: Option<PreparedCanonicalHalation>,
    halation_taps: Option<Arc<GpuBuffer>>,
    halation_passes: Vec<Arc<GpuBuffer>>,
    boost_reduce_pass1_params: Option<Arc<GpuBuffer>>,
    boost_reduce_pass2_params: Option<Arc<GpuBuffer>>,
    boost_reduce_init_params: Option<Arc<GpuBuffer>>,
    boost_reduce_accum_params: Option<Arc<GpuBuffer>>,
    boost_reduce_groups: usize,
    boost_apply_params: Option<Arc<GpuBuffer>>,
    boost_state: Option<Arc<GpuBuffer>>,
    camera_diffusion: Option<PreparedDiffusion>,
    enlarger_diffusion: Option<PreparedDiffusion>,
    diffusion_scratch: Vec<DiffusionScratchLevel>,
    diffusion_dst_slab: Option<Arc<GpuBuffer>>,
    enlarger_diffusion_dst_slab: Option<Arc<GpuBuffer>>,
    dir: Option<DirPlan>,
    dir_correction_params: Option<Arc<GpuBuffer>>,
    dir_final_params: Option<Arc<GpuBuffer>>,
    dir_pre_curves: Option<Arc<GpuBuffer>>,
    dir_gaussian_filter: Option<PreparedSpatialFilter>,
    dir_tail_filters: Vec<PreparedSpatialFilter>,
    persistent_plane: PersistentPlane,
    persistent_frame: Option<Arc<GpuBuffer>>,
    sweep_storage: crate::execution::OrderedSweepStorage,
    sweep_work: Option<Arc<GpuBuffer>>,
    sweep_dir_result: Option<Arc<GpuBuffer>>,
    shared_input_canvas: bool,
    develop_epoch: Option<usize>,
    grain: Option<Arc<GpuBuffer>>,
    layered_grain: Option<PreparedLayeredGrain>,
    camera_lens_blur: Option<PreparedSpatialFilter>,
    grain_blur: Option<PreparedSpatialFilter>,
    scanner_lens_blur: Option<PreparedSpatialFilter>,
    scanner_unsharp: Option<PreparedSpatialFilter>,
    print_glare_filter: Option<PreparedSpatialFilter>,
    scanner_spatial: bool,
    print_glare_passes: Vec<Arc<GpuBuffer>>,
    print_glare_taps: Option<Arc<GpuBuffer>>,
    output: Option<Arc<GpuBuffer>>,
    output_expose: Option<Arc<GpuBuffer>>,
    output_develop: Option<Arc<GpuBuffer>>,
    scan: Option<Arc<GpuBuffer>>,
    transform: Option<Arc<GpuBuffer>>,
    pack: Option<Arc<GpuBuffer>>,
    scan_pack: Option<Arc<GpuBuffer>>,
    transform_pack: Option<Arc<GpuBuffer>>,
    tail_fusion: TailFusion,
    fused_tail_input: Option<Arc<GpuBuffer>>,
    scan_densities: Option<Arc<GpuBuffer>>,
    scan_base: Option<Arc<GpuBuffer>>,
    scan_illuminant: Option<Arc<GpuBuffer>>,
    scan_response: Option<Arc<GpuBuffer>>,
    cmax: Option<Arc<GpuBuffer>>,
    table: Option<Arc<GpuBuffer>>,
    mid_input: Option<Arc<GpuBuffer>>,
    mid_raw: Option<Arc<GpuBuffer>>,
    mid_density: Option<Arc<GpuBuffer>>,
    input: Option<Arc<GpuBuffer>>,
    canvases: [Option<Arc<GpuBuffer>>; 2],
    readback: Option<Arc<GpuBuffer>>,
    readback_rgb: Option<Arc<GpuBuffer>>,
    readback_status: Option<Arc<GpuBuffer>>,
    host_output: Vec<u8>,
    status_offset: u64,
    base_prepared: bool,
    context: Arc<GpuContext>,
}

impl VulkanAdapter {
    #[cfg(test)]
    fn new(
        context: Arc<GpuContext>,
        recipe: BalancedRecipe,
        image: RgbImage,
        plan: &ExecutionPlan,
        seed: u64,
    ) -> Result<Self> {
        let image = image.data.iter().map(|value| *value as f32).collect();
        Self::new_f32(context, recipe, image, plan, seed)
    }

    fn new_f32(
        context: Arc<GpuContext>,
        recipe: BalancedRecipe,
        image: Vec<f32>,
        plan: &ExecutionPlan,
        seed: u64,
    ) -> Result<Self> {
        let tiles = plan
            .stages()
            .first()
            .map(|stage| stage.tiles.clone())
            .ok_or_else(|| Error::Internal("Balanced plan contains no stages".to_string()))?;
        if plan.stages().iter().any(|stage| stage.tiles != tiles) {
            return Err(Error::Internal(
                "Balanced stages do not share one deterministic tile schedule".to_string(),
            ));
        }
        let geometry = plan.geometry();
        let host_tables = super::layout::tables(&recipe.parameters)?;
        let calibration = super::calibration::compute(&recipe.parameters)?;
        let scanner_spatial =
            super::filters::scanner_lens(&recipe.parameters, geometry.width(), geometry.height())?
                .is_some()
                || super::filters::scanner_unsharp(
                    &recipe.parameters,
                    geometry.width(),
                    geometry.height(),
                )?
                .is_some();
        let spatial = super::spatial::get(
            &recipe.parameters,
            &recipe.sha256,
            geometry.width(),
            geometry.height(),
        )?;
        let camera_diffusion = spatial
            .camera_diffusion
            .as_ref()
            .map(|fit| PreparedDiffusion {
                fit: fit.clone(),
                weights: None,
                passes: Vec::new(),
            });
        let enlarger_diffusion = spatial
            .enlarger_diffusion
            .as_ref()
            .map(|fit| PreparedDiffusion {
                fit: fit.clone(),
                weights: None,
                passes: Vec::new(),
            });
        let halation_fit = spatial.halation.clone();
        let halation_canonical = spatial.halation_canonical.clone();
        let develop_epoch = plan
            .stages()
            .iter()
            .find(|stage| stage.contract.name == "develop")
            .map(|stage| stage.epoch);
        let dir = super::dir::plan(&recipe.parameters, geometry.width(), geometry.height())?;
        let sweep_storage = if plan.stripes().is_empty() {
            crate::execution::OrderedSweepStorage::default()
        } else {
            crate::execution::OrderedSweepStorage::for_stages(
                geometry,
                plan.stages().iter().map(|stage| &stage.contract),
            )
            .map_err(|error| Error::Unsupported(format!("invalid ordered sweep: {error:?}")))?
        };
        let stage_names: Vec<&str> = plan
            .stages()
            .iter()
            .map(|stage| stage.contract.name)
            .collect();
        let tail_fusion = if stage_names.ends_with(&["scan", "transform", "output"]) {
            TailFusion::ScanTransformPack
        } else if stage_names.ends_with(&["transform", "output"]) {
            TailFusion::TransformPack
        } else {
            TailFusion::None
        };
        Ok(Self {
            kernels: BTreeMap::new(),
            buffers: Vec::new(),
            uniform_arena: None,
            batch: None,
            actual_bytes: BTreeMap::new(),
            context,
            recipe,
            spatial,
            calibration,
            host_tables,
            image,
            geometry,
            tiles,
            tile_origin_buffer: None,
            tile_origin_views: Vec::new(),
            full_frame_origin: None,
            midgray_origin: None,
            schedule: plan.schedule(),
            stripes: plan.stripes().to_vec(),
            downstream_halos: plan.downstream_halos().to_vec(),
            print_glare_halo: None,
            current_stripe: None,
            stripe_tiles: Vec::new(),
            stripe_origin_views: Vec::new(),
            stripe_stage_tiles: Vec::new(),
            stripe_stage_origin_views: Vec::new(),
            stripe_full_origins: Vec::new(),
            seed,
            base_frame: None,
            base_develop: None,
            base_setup: None,
            chroma_denoise: None,
            chroma_denoise_estimate: None,
            luma_denoise: None,
            sensor_denoise_state: None,
            halation_fit,
            halation_canonical,
            halation_canonical_prepared: None,
            halation_taps: None,
            halation_passes: Vec::new(),
            boost_reduce_pass1_params: None,
            boost_reduce_pass2_params: None,
            boost_reduce_init_params: None,
            boost_reduce_accum_params: None,
            boost_reduce_groups: 1,
            boost_apply_params: None,
            boost_state: None,
            camera_diffusion,
            enlarger_diffusion,
            diffusion_scratch: Vec::new(),
            diffusion_dst_slab: None,
            enlarger_diffusion_dst_slab: None,
            dir,
            dir_correction_params: None,
            dir_final_params: None,
            dir_pre_curves: None,
            dir_gaussian_filter: None,
            dir_tail_filters: Vec::new(),
            persistent_plane: plan.certificate().persistent_plane,
            persistent_frame: None,
            sweep_storage,
            sweep_work: None,
            sweep_dir_result: None,
            shared_input_canvas: plan.shared_input_canvas(),
            develop_epoch,
            grain: None,
            layered_grain: None,
            camera_lens_blur: None,
            grain_blur: None,
            scanner_lens_blur: None,
            scanner_unsharp: None,
            print_glare_filter: None,
            scanner_spatial,
            print_glare_passes: Vec::new(),
            print_glare_taps: None,
            output: None,
            output_expose: None,
            output_develop: None,
            scan: None,
            transform: None,
            pack: None,
            scan_pack: None,
            transform_pack: None,
            tail_fusion,
            fused_tail_input: None,
            scan_densities: None,
            scan_base: None,
            scan_illuminant: None,
            scan_response: None,
            cmax: None,
            table: None,
            mid_input: None,
            mid_raw: None,
            mid_density: None,
            input: None,
            canvases: [None, None],
            readback: None,
            readback_rgb: None,
            readback_status: None,
            host_output: Vec::new(),
            status_offset: 0,
            base_prepared: false,
        })
    }

    fn own(&mut self, buffer: GpuBuffer) -> std::result::Result<(Arc<GpuBuffer>, u64), ShellError> {
        let actual = buffer.allocated_bytes().map_err(shell_error)?;
        let buffer = Arc::new(buffer);
        self.buffers.push(buffer.clone());
        Ok((buffer, actual))
    }

    fn host_buffer<T: Copy>(
        &mut self,
        values: &[T],
        usage: vk::BufferUsageFlags,
    ) -> std::result::Result<(Arc<GpuBuffer>, u64), ShellError> {
        let buffer = self
            .context
            .buffer(std::mem::size_of_val(values) as u64, usage)
            .map_err(shell_error)?;
        buffer.write_raw(values).map_err(shell_error)?;
        self.own(buffer)
    }

    fn host_buffer_f64(
        &mut self,
        values: &[f64],
    ) -> std::result::Result<(Arc<GpuBuffer>, u64), ShellError> {
        let buffer = self
            .context
            .buffer(
                (values.len() * std::mem::size_of::<f32>()) as u64,
                vk::BufferUsageFlags::STORAGE_BUFFER,
            )
            .map_err(shell_error)?;
        buffer.write_f32_from_f64(values).map_err(shell_error)?;
        self.own(buffer)
    }

    fn ensure_uniform_arena(&mut self) -> std::result::Result<u64, ShellError> {
        if self.uniform_arena.is_some() {
            return Ok(0);
        }
        let arena = UniformArena::new(&self.context, UNIFORM_ARENA_BYTES).map_err(shell_error)?;
        let actual = arena.allocated_bytes().map_err(shell_error)?;
        self.uniform_arena = Some(arena);
        Ok(actual)
    }

    fn uniform<T: Copy>(
        &mut self,
        value: &T,
    ) -> std::result::Result<(Arc<GpuBuffer>, u64), ShellError> {
        let arena_bytes = self.ensure_uniform_arena()?;
        let buffer = self
            .uniform_arena
            .as_mut()
            .expect("uniform arena initialized")
            .push(value)
            .map_err(shell_error)?;
        Ok((buffer, arena_bytes))
    }

    fn batch_graph(
        &mut self,
        additional: usize,
    ) -> std::result::Result<&mut ComputeGraph<'static>, ShellError> {
        if self.batch.is_none() {
            self.batch = Some(
                ComputeGraph::new_owned(Arc::clone(&self.context), additional.max(BATCH_FLUSH_OPS))
                    .map_err(shell_error)?,
            );
        }
        let graph = self.batch.as_mut().expect("active batch graph");
        graph.ensure_capacity(additional).map_err(shell_error)?;
        Ok(graph)
    }

    fn flush_batch(&mut self) -> std::result::Result<(), ShellError> {
        if let Some(graph) = self.batch.take() {
            if graph.operation_count() > 0 {
                graph.finish().map_err(shell_error)?;
            }
        }
        Ok(())
    }

    fn maybe_flush_batch(&mut self, force: bool) -> std::result::Result<(), ShellError> {
        if force
            || self
                .batch
                .as_ref()
                .is_some_and(|graph| graph.operation_count() >= BATCH_FLUSH_OPS)
        {
            self.flush_batch()?;
        }
        Ok(())
    }

    fn reserve_diffusion(&mut self, enlarger: bool) -> std::result::Result<u64, ShellError> {
        let Some(fit) = (if enlarger {
            &self.enlarger_diffusion
        } else {
            &self.camera_diffusion
        })
        .as_ref()
        .map(|prepared| prepared.fit.clone()) else {
            return Ok(0);
        };
        let (camera, print) = self.diffusion_destination_fits(enlarger);
        let (slab_entries, _) = diffusion_slab_layout(self.geometry, camera, print);
        let width = self.geometry.width() as u32;
        let height = self.geometry.height() as u32;
        let scatter = [fit.scatter; 4];
        let mut weights = fit.residual.clone();
        let mut actual = 0u64;
        let mut passes = Vec::new();
        let mut kernel_offset = fit.residual.len() as u32;
        let fused_reconstruct = fit.levels.len() <= 4;
        if !fused_reconstruct {
            let residual = DiffusionPassParams {
                width,
                height,
                source_width: width,
                source_height: height,
                operation: 0,
                factor: 1,
                radius: 2,
                kernel_offset: 0,
                chunk_origin: [0, 0],
                pad: [0, 0],
                scatter,
                ..DiffusionPassParams::default()
            };
            let (params, bytes) = self.uniform(&residual)?;
            actual += bytes;
            passes.push(PreparedDiffusionPass {
                parameters: params,
                operation: 0,
                level_index: None,
                source_level_index: None,
            });
        }
        let mut level_factors = [0u32; 4];
        let mut level_widths = [0u32; 4];
        let mut level_heights = [0u32; 4];
        let mut level_float_offsets = [0u32; 4];
        for (level_index, level) in fit.levels.iter().enumerate() {
            weights.extend_from_slice(&level.weights);
            // When this level's factor is an exact integer multiple of the
            // previous level's factor, build it hierarchically with exact
            // area-weighted averaging (1 tiny pass instead of reading the full
            // frame again or running 16 serial 64x64 chunks for factor 256).
            if let Some(prev_idx) = fit.hierarchical_parent(level_index) {
                let prev = &fit.levels[prev_idx];
                let params = DiffusionPassParams {
                    width: level.width,
                    height: level.height,
                    source_width: prev.width,
                    source_height: prev.height,
                    operation: 6,
                    factor: level.factor,
                    radius: prev.factor,
                    kernel_offset,
                    chunk_origin: [width, height],
                    pad: [level.factor / prev.factor, 0],
                    scatter,
                    ..DiffusionPassParams::default()
                };
                let (params, bytes) = self.uniform(&params)?;
                actual += bytes;
                passes.push(PreparedDiffusionPass {
                    parameters: params,
                    operation: 6,
                    level_index: Some(level_index),
                    source_level_index: Some(prev_idx),
                });
            } else {
                let chunks = level.factor.div_ceil(64);
                for chunk_y in 0..chunks {
                    for chunk_x in 0..chunks {
                        let operation = if chunk_x + 1 == chunks && chunk_y + 1 == chunks {
                            5
                        } else {
                            1
                        };
                        let params = DiffusionPassParams {
                            width: level.width,
                            height: level.height,
                            source_width: width,
                            source_height: height,
                            operation,
                            factor: level.factor,
                            radius: level.radius,
                            kernel_offset,
                            chunk_origin: [chunk_x * 64, chunk_y * 64],
                            pad: [0, u32::from(!self.stripes.is_empty())],
                            scatter,
                            ..DiffusionPassParams::default()
                        };
                        let (params, bytes) = self.uniform(&params)?;
                        actual += bytes;
                        passes.push(PreparedDiffusionPass {
                            parameters: params,
                            operation,
                            level_index: Some(level_index),
                            source_level_index: None,
                        });
                    }
                }
            }
            // Coarse-level 2D convolution.
            let conv_params = DiffusionPassParams {
                width: level.width,
                height: level.height,
                source_width: level.width,
                source_height: level.height,
                operation: 2,
                factor: level.factor,
                radius: level.radius,
                kernel_offset,
                chunk_origin: [0, 0],
                pad: [0, 0],
                scatter,
                ..DiffusionPassParams::default()
            };
            let (params, bytes) = self.uniform(&conv_params)?;
            actual += bytes;
            passes.push(PreparedDiffusionPass {
                parameters: params,
                operation: 2,
                level_index: Some(level_index),
                source_level_index: None,
            });
            if fused_reconstruct {
                let entry = slab_entries
                    .iter()
                    .copied()
                    .find(|entry| entry.factor == level.factor)
                    .ok_or_else(|| {
                        ShellError::Adapter(format!(
                            "missing diffusion slab offset for factor {}",
                            level.factor
                        ))
                    })?;
                level_factors[level_index] = level.factor;
                level_widths[level_index] = level.width;
                level_heights[level_index] = level.height;
                level_float_offsets[level_index] =
                    u32::try_from(entry.offset / 4).map_err(|_| {
                        ShellError::Adapter("diffusion slab offset exceeds u32".to_string())
                    })?;
            } else {
                let reconstruct_params = DiffusionPassParams {
                    width,
                    height,
                    source_width: level.width,
                    source_height: level.height,
                    operation: 3,
                    factor: level.factor,
                    radius: level.radius,
                    kernel_offset,
                    chunk_origin: [0, 0],
                    pad: [0, 0],
                    scatter,
                    ..DiffusionPassParams::default()
                };
                let (params, bytes) = self.uniform(&reconstruct_params)?;
                actual += bytes;
                passes.push(PreparedDiffusionPass {
                    parameters: params,
                    operation: 3,
                    level_index: Some(level_index),
                    source_level_index: None,
                });
            }
            kernel_offset += level.weights.len() as u32;
        }
        if fused_reconstruct {
            // Single fused pass: 5x5 residual + all active coarse bilinear
            // reconstructions + final scatter mix.
            let fused = DiffusionPassParams {
                width,
                height,
                source_width: width,
                source_height: height,
                operation: 7,
                factor: 1,
                radius: 2,
                kernel_offset: 0,
                chunk_origin: [0, 0],
                pad: [fit.levels.len() as u32, 0],
                scatter,
                level_factors,
                level_widths,
                level_heights,
                level_float_offsets,
            };
            let (params, bytes) = self.uniform(&fused)?;
            actual += bytes;
            passes.push(PreparedDiffusionPass {
                parameters: params,
                operation: 7,
                level_index: None,
                source_level_index: None,
            });
        } else {
            let mix = DiffusionPassParams {
                width,
                height,
                source_width: width,
                source_height: height,
                operation: 4,
                factor: 1,
                radius: 0,
                kernel_offset: 0,
                chunk_origin: [0, 0],
                pad: [0, 0],
                scatter,
                ..DiffusionPassParams::default()
            };
            let (params, bytes) = self.uniform(&mix)?;
            actual += bytes;
            passes.push(PreparedDiffusionPass {
                parameters: params,
                operation: 4,
                level_index: None,
                source_level_index: None,
            });
        }
        let (weights, bytes) = self.host_buffer(&weights, vk::BufferUsageFlags::STORAGE_BUFFER)?;
        actual += bytes;
        let prepared = if enlarger {
            self.enlarger_diffusion.as_mut()
        } else {
            self.camera_diffusion.as_mut()
        }
        .expect("fitted diffusion prepared owner");
        prepared.weights = Some(weights);
        prepared.passes = passes;
        Ok(actual)
    }

    fn diffusion_destination_fits(
        &self,
        enlarger: bool,
    ) -> (Option<&PreparedDiffusion>, Option<&PreparedDiffusion>) {
        let camera = self.camera_diffusion.as_ref();
        let print = self.enlarger_diffusion.as_ref();
        if self.stripes.is_empty() || camera.is_none() || print.is_none() {
            (camera, print)
        } else if enlarger {
            (None, print)
        } else {
            (camera, None)
        }
    }

    fn reserve_sweep_buffer(
        &mut self,
        bytes: u64,
    ) -> std::result::Result<(Option<Arc<GpuBuffer>>, u64), ShellError> {
        if bytes == 0 {
            return Ok((None, 0));
        }
        let usage = vk::BufferUsageFlags::STORAGE_BUFFER
            | vk::BufferUsageFlags::TRANSFER_SRC
            | vk::BufferUsageFlags::TRANSFER_DST;
        let certified = crate::execution::checked_align(bytes, 256)
            .map_err(|error| ShellError::Adapter(format!("invalid sweep buffer: {error:?}")))?;
        let buffer = self
            .context
            .bounded_device_buffer(bytes, usage, certified)
            .map_err(shell_error)?;
        let (buffer, actual) = self.own(buffer)?;
        Ok((Some(buffer), actual))
    }

    fn reserve_spatial_scratch(&mut self) -> std::result::Result<u64, ShellError> {
        let (work, work_bytes) = self.reserve_sweep_buffer(self.sweep_storage.work)?;
        let (dir_result, dir_bytes) = self.reserve_sweep_buffer(self.sweep_storage.dir_result)?;
        self.sweep_work = work;
        self.sweep_dir_result = dir_result;
        let mut actual = work_bytes + dir_bytes;
        let mut canonical_alias: Option<(Arc<GpuBuffer>, u64)> = None;
        if let Some(canonical) = self.halation_canonical.clone() {
            let mut taps = Vec::new();
            let full_passes = self.build_halation_passes(
                &canonical.full,
                canonical.width as u32,
                canonical.height as u32,
                0,
                false,
                &mut taps,
                &mut actual,
            )?;
            let residual_offset = taps.len() as u32;
            let residual_passes = self.build_halation_passes(
                &canonical.residual,
                self.geometry.width() as u32,
                self.geometry.height() as u32,
                residual_offset,
                !self.stripes.is_empty(),
                &mut taps,
                &mut actual,
            )?;
            if !taps.is_empty() {
                let (taps, bytes) =
                    self.host_buffer(&taps, vk::BufferUsageFlags::STORAGE_BUFFER)?;
                actual += bytes;
                self.halation_taps = Some(taps);
            }
            let canonical_bytes = (canonical.width * canonical.height * 12) as u64;
            let mut canonical_buffers = Vec::new();
            for _ in 0..3 {
                let buffer = self
                    .context
                    .device_buffer(canonical_bytes, vk::BufferUsageFlags::STORAGE_BUFFER)
                    .map_err(shell_error)?;
                let (buffer, bytes) = self.own(buffer)?;
                actual += bytes;
                canonical_buffers.push(buffer);
            }
            // Striped halation replays camera diffusion while filling its
            // canonical source. Both buffers must survive that replay.
            if self.stripes.is_empty() {
                canonical_alias = Some((canonical_buffers[0].clone(), canonical_bytes));
            }
            let width = self.geometry.width() as u32;
            let height = self.geometry.height() as u32;
            let canonical_width = canonical.width as u32;
            let canonical_height = canonical.height as u32;
            let mut resample_uniform = |params: HalationResampleParams| -> std::result::Result<Arc<GpuBuffer>, ShellError> {
                let (buffer, bytes) = self.uniform(&params)?;
                actual += bytes;
                Ok(buffer)
            };
            let minify = resample_uniform(HalationResampleParams {
                width: canonical_width,
                height: canonical_height,
                source_width: width,
                source_height: height,
                mode: 0,
                ..HalationResampleParams::default()
            })?;
            // Fused mode 4: destination = auxiliary(input) - upsample(source(canonical.source)).
            let highpass = resample_uniform(HalationResampleParams {
                width,
                height,
                source_width: canonical_width,
                source_height: canonical_height,
                mode: 4,
                ..HalationResampleParams::default()
            })?;
            // Fused mode 5: destination = auxiliary(detail) + upsample(source(canonical.result)).
            let add = resample_uniform(HalationResampleParams {
                width,
                height,
                source_width: canonical_width,
                source_height: canonical_height,
                mode: 5,
                ..HalationResampleParams::default()
            })?;
            self.halation_canonical_prepared = Some(PreparedCanonicalHalation {
                full: canonical.full.clone(),
                residual: canonical.residual.clone(),
                width: canonical.width,
                height: canonical.height,
                full_passes,
                residual_passes,
                source: canonical_buffers[0].clone(),
                scratch: canonical_buffers[1].clone(),
                result: canonical_buffers[2].clone(),
                minify,
                highpass,
                add,
            });
        }
        let (source_entries, source_bytes) = diffusion_slab_layout(
            self.geometry,
            self.camera_diffusion.as_ref(),
            self.enlarger_diffusion.as_ref(),
        );
        if source_bytes == 0 {
            return Ok(actual);
        }
        let (camera, print) = self.diffusion_destination_fits(false);
        let (primary_entries, primary_bytes) = diffusion_slab_layout(self.geometry, camera, print);
        let split = !self.stripes.is_empty()
            && self.camera_diffusion.is_some()
            && self.enlarger_diffusion.is_some();
        let (enlarger_entries, enlarger_bytes) = if split {
            diffusion_slab_layout(self.geometry, None, self.enlarger_diffusion.as_ref())
        } else {
            (Vec::new(), 0)
        };
        let mut allocate_slab = |bytes| -> std::result::Result<Arc<GpuBuffer>, ShellError> {
            let buffer = self
                .context
                .device_buffer(bytes, vk::BufferUsageFlags::STORAGE_BUFFER)
                .map_err(shell_error)?;
            let (buffer, reserved) = self.own(buffer)?;
            actual += reserved;
            Ok(buffer)
        };
        // Whole-frame diffusion and canonical halation use these slabs in
        // disjoint stages and can alias canonical buffer 0.
        let (source_slab, primary_slab) = match canonical_alias {
            Some((buffer, bytes)) if bytes >= source_bytes + primary_bytes => (
                buffer.subview(0, source_bytes).map_err(shell_error)?,
                Some(
                    buffer
                        .subview(source_bytes, primary_bytes)
                        .map_err(shell_error)?,
                ),
            ),
            _ => (
                allocate_slab(source_bytes)?,
                (primary_bytes > 0)
                    .then(|| allocate_slab(primary_bytes))
                    .transpose()?,
            ),
        };
        // In striped execution both convolved pyramids can be read in one
        // stripe, while minification builds only one pyramid at a time.
        let enlarger_slab = (enlarger_bytes > 0)
            .then(|| allocate_slab(enlarger_bytes))
            .transpose()?;
        let level_view = |slab: &Option<Arc<GpuBuffer>>, entries: &[DiffusionSlabEntry], factor| {
            slab.as_ref()
                .zip(entries.iter().find(|entry| entry.factor == factor))
                .map(|(slab, entry)| slab.subview(entry.offset, entry.bytes))
                .transpose()
                .map_err(shell_error)
        };
        for entry in source_entries {
            self.diffusion_scratch.push(DiffusionScratchLevel {
                factor: entry.factor,
                source: source_slab
                    .subview(entry.offset, entry.bytes)
                    .map_err(shell_error)?,
                destination: level_view(&primary_slab, &primary_entries, entry.factor)?,
                enlarger_destination: level_view(&enlarger_slab, &enlarger_entries, entry.factor)?,
            });
        }
        self.diffusion_dst_slab = primary_slab;
        self.enlarger_diffusion_dst_slab = enlarger_slab;
        Ok(actual)
    }

    fn build_stripe_filter_passes(
        &mut self,
        params: SpatialFilterParams,
        iir: bool,
        reverse_operation: u32,
    ) -> std::result::Result<(Vec<Arc<GpuBuffer>>, u64), ShellError> {
        let mut passes = Vec::new();
        let mut actual = 0;
        if iir && self.sweep_storage.work != 0 {
            for operation in [
                super::filters::IIR_STRIPE_HORIZONTAL,
                super::filters::IIR_STRIPE_FORWARD,
                reverse_operation,
            ] {
                let (pass, bytes) = self.uniform(&SpatialFilterParams {
                    operation,
                    ..params
                })?;
                passes.push(pass);
                actual += bytes;
            }
        }
        Ok((passes, actual))
    }

    fn build_filter(
        &mut self,
        spec: &super::filters::FilterSpec,
        amount: Option<f32>,
        scalar: bool,
    ) -> std::result::Result<(PreparedSpatialFilter, u64), ShellError> {
        let width = self.geometry.width() as u32;
        let height = self.geometry.height() as u32;
        let mut taps_values = if spec.iir {
            Vec::new()
        } else {
            spec.taps.clone()
        };
        while taps_values.len() < 20 {
            taps_values.push(0.0);
        }
        let (taps, mut actual) =
            self.host_buffer(&taps_values, vk::BufferUsageFlags::STORAGE_BUFFER)?;
        let operations = if spec.iir {
            [super::filters::IIR_HORIZONTAL, super::filters::IIR_VERTICAL]
        } else {
            [super::filters::FIR_VERTICAL, super::filters::FIR_HORIZONTAL]
        };
        let params = SpatialFilterParams {
            width,
            height,
            radius: spec.radius,
            operation: 0,
            sigma: spec.sigma,
            amount: 0.0,
            pad0: 0,
            pad1: u32::from(scalar),
        };
        let (stripe_passes, bytes) =
            self.build_stripe_filter_passes(params, spec.iir, super::filters::IIR_STRIPE_REVERSE)?;
        actual += bytes;
        let mut passes = Vec::with_capacity(operations.len());
        for operation in operations {
            let (view, bytes) = self.uniform(&SpatialFilterParams {
                operation,
                ..params
            })?;
            actual += bytes;
            passes.push(view);
        }
        let combine = match amount {
            Some(amount) => {
                let (view, bytes) = self.uniform(&SpatialFilterParams {
                    width,
                    height,
                    radius: 0,
                    operation: 4,
                    sigma: spec.sigma,
                    amount,
                    pad0: 0,
                    pad1: 0,
                })?;
                actual += bytes;
                Some(view)
            }
            None => None,
        };
        Ok((
            PreparedSpatialFilter {
                passes,
                combine,
                taps,
                iir: spec.iir,
                stripe_passes,
            },
            actual,
        ))
    }

    /// Prepared accumulate variant of the shared filter used by the DIR
    /// exponential tail. The destination keeps its prior mixture value unless
    /// this is the first fitted component (`initial`).
    fn build_accumulate_filter(
        &mut self,
        spec: &super::filters::FilterSpec,
        amount: f32,
        initial: bool,
    ) -> std::result::Result<(PreparedSpatialFilter, u64), ShellError> {
        let width = self.geometry.width() as u32;
        let height = self.geometry.height() as u32;
        let mut taps_values = if spec.iir {
            Vec::new()
        } else {
            spec.taps.clone()
        };
        // A radius of nine still needs nineteen taps; keep one spare.
        while taps_values.len() < 20 {
            taps_values.push(0.0);
        }
        let (taps, mut actual) =
            self.host_buffer(&taps_values, vk::BufferUsageFlags::STORAGE_BUFFER)?;
        let operations = if spec.iir {
            [
                super::filters::IIR_HORIZONTAL,
                super::filters::IIR_VERTICAL_ACCUMULATE,
            ]
        } else {
            [
                super::filters::FIR_VERTICAL,
                super::filters::FIR_HORIZONTAL_ACCUMULATE,
            ]
        };
        let params = SpatialFilterParams {
            width,
            height,
            radius: spec.radius,
            operation: 0,
            sigma: spec.sigma,
            amount: amount,
            pad0: u32::from(initial),
            pad1: 0,
        };
        let (stripe_passes, bytes) = self.build_stripe_filter_passes(
            params,
            spec.iir,
            super::filters::IIR_STRIPE_REVERSE_ACCUMULATE,
        )?;
        actual += bytes;
        let mut passes = Vec::with_capacity(operations.len());
        for operation in operations {
            let (view, bytes) = self.uniform(&SpatialFilterParams {
                operation,
                ..params
            })?;
            actual += bytes;
            passes.push(view);
        }
        Ok((
            PreparedSpatialFilter {
                passes,
                combine: None,
                taps,
                iir: spec.iir,
                stripe_passes,
            },
            actual,
        ))
    }

    fn reserve_layered_grain(&mut self) -> std::result::Result<u64, ShellError> {
        let Some(plan) = layered_grain(
            &self.recipe.parameters,
            self.geometry.width(),
            self.geometry.height(),
            self.seed,
        )
        .map_err(shell_error)?
        else {
            return Ok(0);
        };
        self.prepare_layered_grain(&plan)
    }

    fn prepare_layered_grain(
        &mut self,
        plan: &LayeredGrain,
    ) -> std::result::Result<u64, ShellError> {
        let mut actual = 0u64;
        let (layer_curves, bytes) =
            self.host_buffer(&plan.layer_curves, vk::BufferUsageFlags::STORAGE_BUFFER)?;
        actual += bytes;
        let (axes, bytes) = self.host_buffer(&plan.axes, vk::BufferUsageFlags::STORAGE_BUFFER)?;
        actual += bytes;
        let mut dye_filters = Vec::with_capacity(plan.dye_sigmas.len());
        for sigma in &plan.dye_sigmas {
            let filter = match sigma {
                Some(sigma) => {
                    match super::filters::FilterSpec::new(*sigma).map_err(shell_error)? {
                        Some(spec) => {
                            let (filter, bytes) = self.build_filter(&spec, None, true)?;
                            actual += bytes;
                            Some(filter)
                        }
                        None => None,
                    }
                }
                None => None,
            };
            dye_filters.push(filter);
        }
        let mut generate = Vec::with_capacity(plan.generate.len());
        for (index, params) in plan.generate.iter().enumerate() {
            // When no dye-cloud blur follows this layer, fuse generate +
            // accumulate directly into `accumulated` (operation 4).
            let mut p = *params;
            if dye_filters[index].is_none() {
                p.operation = 4;
            }
            let (buffer, bytes) = self.uniform(&p)?;
            actual += bytes;
            generate.push(buffer);
        }
        let mut accumulate = Vec::with_capacity(plan.accumulate.len());
        for params in &plan.accumulate {
            let (buffer, bytes) = self.uniform(params)?;
            actual += bytes;
            accumulate.push(buffer);
        }
        let (finish, bytes) = self.uniform(&plan.finish)?;
        actual += bytes;
        self.layered_grain = Some(PreparedLayeredGrain {
            layer_curves,
            axes,
            generate,
            accumulate,
            finish,
            dye_filters,
        });
        Ok(actual)
    }

    fn build_halation_passes(
        &mut self,
        fit: &HalationFit,
        width: u32,
        height: u32,
        kernel_offset: u32,
        windowed: bool,
        taps: &mut Vec<[f32; 4]>,
        actual: &mut u64,
    ) -> std::result::Result<Vec<Arc<GpuBuffer>>, ShellError> {
        let mut passes = Vec::new();
        let mut component_index = 0u32;
        for (bounce, components) in [
            (false, &fit.scatter_components),
            (true, &fit.bounce_components),
        ] {
            for (index, component) in components.iter().enumerate() {
                taps.extend_from_slice(&component.taps);
                let axes = if bounce { [0, 1] } else { [1, 0] };
                for axis in axes {
                    let second = if bounce { axis == 1 } else { axis == 0 };
                    let compose = if !second {
                        0
                    } else if !bounce {
                        if index == 0 {
                            2
                        } else {
                            1
                        }
                    } else if index + 1 == components.len() {
                        if index == 0 {
                            3
                        } else {
                            4
                        }
                    } else if index == 0 {
                        0
                    } else {
                        1
                    };
                    let mut params = halation_pass_params(
                        fit,
                        component,
                        component_index,
                        width,
                        height,
                        kernel_offset,
                        axis,
                        compose,
                        second,
                    );
                    params.windowed = u32::from(windowed);
                    let (pass, bytes) = self.uniform(&params)?;
                    *actual += bytes;
                    passes.push(pass);
                }
                component_index += 1;
            }
        }
        Ok(passes)
    }

    fn reserve_prepared(&mut self) -> std::result::Result<u64, ShellError> {
        let mut actual = self.host_tables.frame_bytes() + self.spatial.construction_reserve_bytes();
        let table = self
            .context
            .buffer(
                self.host_tables.frame_bytes(),
                vk::BufferUsageFlags::STORAGE_BUFFER,
            )
            .map_err(shell_error)?;
        table
            .write_raw(self.host_tables.values.as_slice())
            .map_err(shell_error)?;
        let (table, bytes) = self.own(table)?;
        actual += bytes;
        self.table = Some(table);
        let camera_spatial = self.spatial.has_halation()
            || self.spatial.camera_diffusion.is_some()
            || super::filters::camera_lens(
                &self.recipe.parameters,
                self.geometry.width(),
                self.geometry.height(),
            )
            .map_err(shell_error)?
            .is_some();
        // DIR couplers and highlight boost both need the split
        // expose/develop path even without a camera spatial effect, so `expose`
        // must produce film exposure and `develop` must own its operation-3
        // uniform.
        let split_camera_develop = super::split_camera_develop(
            &self.recipe.parameters,
            camera_spatial,
            self.dir.is_some(),
        );
        let (base_frame, bytes) = self.uniform(
            &base_params(
                &self.recipe.parameters,
                self.geometry.width(),
                self.geometry.height(),
                if split_camera_develop { 2 } else { 0 },
                self.host_tables.layout,
                self.calibration.as_ref(),
            )
            .map_err(shell_error)?,
        )?;
        actual += bytes;
        self.base_frame = Some(base_frame);
        if split_camera_develop {
            let (develop, bytes) = self.uniform(
                &base_params(
                    &self.recipe.parameters,
                    self.geometry.width(),
                    self.geometry.height(),
                    3,
                    self.host_tables.layout,
                    self.calibration.as_ref(),
                )
                .map_err(shell_error)?,
            )?;
            actual += bytes;
            self.base_develop = Some(develop);
        }
        let halation = &self.recipe.parameters.film_render.halation;
        if halation.boost_ev != 0.0 {
            let controls = [
                halation.boost_ev as f32,
                halation.boost_range as f32,
                halation.protect_ev as f32,
                0.184,
            ];
            let sample_count = self.geometry.pixels().saturating_mul(3);
            let max_x = self.context.max_compute_workgroup_count()[0] as usize;
            let reduce_groups = sample_count
                .div_ceil(64)
                .clamp(1, BOOST_REDUCE_MAX_GROUPS)
                .min(max_x.max(1));
            self.boost_reduce_groups = reduce_groups;
            let common = BoostParams {
                width: self.geometry.width() as u32,
                height: self.geometry.height() as u32,
                operation: 0,
                partial_count: reduce_groups as u32,
                controls,
            };
            let (pass1, bytes) = self.uniform(&common)?;
            actual += bytes;
            self.boost_reduce_pass1_params = Some(pass1);
            let (pass2, bytes) = self.uniform(&BoostParams {
                operation: 2,
                ..common
            })?;
            actual += bytes;
            self.boost_reduce_pass2_params = Some(pass2);
            let (apply, bytes) = self.uniform(&BoostParams {
                operation: 1,
                ..common
            })?;
            actual += bytes;
            self.boost_apply_params = Some(apply);
            let (init, bytes) = self.uniform(&BoostParams {
                operation: 3,
                ..common
            })?;
            actual += bytes;
            self.boost_reduce_init_params = Some(init);
            let (accum, bytes) = self.uniform(&BoostParams {
                operation: 4,
                ..common
            })?;
            actual += bytes;
            self.boost_reduce_accum_params = Some(accum);
        }
        if let Some(fit) = self.halation_fit.clone() {
            let mut taps = Vec::new();
            let passes = self.build_halation_passes(
                &fit,
                self.geometry.width() as u32,
                self.geometry.height() as u32,
                0,
                !self.stripes.is_empty(),
                &mut taps,
                &mut actual,
            )?;
            if !taps.is_empty() {
                let (taps, bytes) =
                    self.host_buffer(&taps, vk::BufferUsageFlags::STORAGE_BUFFER)?;
                actual += bytes;
                self.halation_taps = Some(taps);
            }
            self.halation_passes = passes;
        }
        let compensation = 2.0f64.powf(self.recipe.parameters.camera.exposure_compensation_ev);
        let mut setup_params = base_params(
            &self.recipe.parameters,
            2,
            1,
            1,
            self.host_tables.layout,
            None,
        )
        .map_err(shell_error)?;
        // The two profile references are linear sRGB samples, not camera JPEGs.
        // Applying the frame's EOTF here would inflate print-exposure correction.
        setup_params.grade = [1.0, 1.0, 1.0, 0.0];
        setup_params.exposure[1] = 0.0;
        setup_params.exposure[2] = 0.0;
        let (base_setup, bytes) = self.uniform(&setup_params)?;
        actual += bytes;
        self.base_setup = Some(base_setup);
        let (grain, bytes) = self.uniform(
            &grain_params(
                &self.recipe.parameters,
                self.geometry.width(),
                self.geometry.height(),
                self.seed,
            )
            .map_err(shell_error)?,
        )?;
        actual += bytes;
        self.grain = Some(grain);
        actual += self.reserve_layered_grain()?;
        if let Some(spec) = super::filters::camera_lens(
            &self.recipe.parameters,
            self.geometry.width(),
            self.geometry.height(),
        )
        .map_err(shell_error)?
        {
            let (filter, bytes) = self.build_filter(&spec, None, false)?;
            actual += bytes;
            self.camera_lens_blur = Some(filter);
        }
        if let Some(spec) = super::filters::grain_blur(
            &self.recipe.parameters,
            self.geometry.width(),
            self.geometry.height(),
        )
        .map_err(shell_error)?
        {
            let (filter, bytes) = self.build_filter(&spec, None, false)?;
            actual += bytes;
            self.grain_blur = Some(filter);
        }
        if let Some(spec) = super::filters::scanner_lens(
            &self.recipe.parameters,
            self.geometry.width(),
            self.geometry.height(),
        )
        .map_err(shell_error)?
        {
            let (filter, bytes) = self.build_filter(&spec, None, false)?;
            actual += bytes;
            self.scanner_lens_blur = Some(filter);
        }
        if let Some((spec, amount)) = super::filters::scanner_unsharp(
            &self.recipe.parameters,
            self.geometry.width(),
            self.geometry.height(),
        )
        .map_err(shell_error)?
        {
            let (filter, bytes) = self.build_filter(&spec, Some(amount as f32), false)?;
            actual += bytes;
            self.scanner_unsharp = Some(filter);
        }
        let glare_active = self.recipe.parameters.print_render.glare.active
            && !self.recipe.parameters.io.scan_film
            && self.recipe.parameters.print_render.glare.percent > 0.0;
        if glare_active {
            let (percent, roughness, blur) = {
                let glare = &self.recipe.parameters.print_render.glare;
                (glare.percent, glare.roughness, glare.blur)
            };
            let iir =
                super::filters::print_glare_iir(&self.recipe.parameters).map_err(shell_error)?;
            let mut glare_filter = None;
            let mut glare_radius = 0u32;
            if let Some(spec) = &iir {
                let (filter, bytes) = self.build_filter(spec, None, true)?;
                actual += bytes;
                glare_filter = Some(filter);
            } else {
                let (taps, radius) = print_glare_kernel(blur as f32);
                self.print_glare_halo = Some(radius);
                glare_radius = radius;
                let (taps, bytes) =
                    self.host_buffer(&taps, vk::BufferUsageFlags::STORAGE_BUFFER)?;
                actual += bytes;
                self.print_glare_taps = Some(taps);
            }
            self.print_glare_filter = glare_filter;
            let (_, illuminant) =
                super::layout::scan_illuminant_xyz(&self.recipe.parameters).map_err(shell_error)?;
            let radius = if iir.is_some() { 0 } else { glare_radius };
            let operations: &[u32] = if iir.is_some() { &[0, 3] } else { &[0, 1, 2] };
            for operation in operations {
                let params = PrintGlareParams {
                    width: self.geometry.width() as u32,
                    height: self.geometry.height() as u32,
                    radius,
                    operation: *operation,
                    seed_lo: self.seed as u32,
                    seed_hi: (self.seed >> 32) as u32,
                    percent: percent as f32,
                    roughness: roughness as f32,
                    illuminant_xyz: [
                        illuminant[0] as f32,
                        illuminant[1] as f32,
                        illuminant[2] as f32,
                        0.0,
                    ],
                };
                let (params, bytes) = self.uniform(&params)?;
                actual += bytes;
                self.print_glare_passes.push(params);
            }
        }
        let scan_coefficients = output_params(
            &self.recipe.parameters,
            self.geometry.width(),
            self.geometry.height(),
            self.host_tables.layout,
            self.calibration.as_ref(),
        )
        .map_err(shell_error)?;
        let (output, bytes) = self.uniform(&scan_coefficients)?;
        actual += bytes;
        self.output = Some(output);
        let (output_expose, bytes) = self.uniform(&OutputParams {
            curve_search_padding: [1, 0, 0],
            ..scan_coefficients
        })?;
        actual += bytes;
        self.output_expose = Some(output_expose);
        let (output_develop, bytes) = self.uniform(&OutputParams {
            curve_search_padding: [2, 0, 0],
            ..scan_coefficients
        })?;
        actual += bytes;
        self.output_develop = Some(output_develop);
        let (scan, bytes) = self.uniform(&SpectrumParams {
            width: self.geometry.width() as u32,
            height: self.geometry.height() as u32,
            bands: 81,
            log_output: 1,
            normalization: scan_coefficients.controls[0],
            correction_m: self
                .calibration
                .as_ref()
                .map(|calibration| calibration.m)
                .unwrap_or(1.0),
            correction_q: self
                .calibration
                .as_ref()
                .map(|calibration| calibration.q)
                .unwrap_or(0.0),
            correction_flags: u32::from(
                self.calibration
                    .as_ref()
                    .is_some_and(super::calibration::ScannerCalibration::xyz_active),
            ),
            pad0: 0,
            pad1: 0,
            pad2: 0,
            pad3: 0,
        })?;
        actual += bytes;
        self.scan = Some(scan);
        let mut transform_data =
            transform_params(&self.recipe.parameters, &scan_coefficients).map_err(shell_error)?;
        if self.scanner_spatial {
            // Scanner blur/unsharp runs on linear RGB before the output CCTF.
            // The pack stage applies the transfer after those spatial stages.
            transform_data.cctf = [0.0; 4];
        }
        let (transform, bytes) = self.uniform(&transform_data)?;
        actual += bytes;
        self.transform = Some(transform);
        let cctf = if self.scanner_spatial {
            scan_coefficients.print_exposure[3]
        } else {
            0.0
        };
        let (pack, bytes) = self.uniform(&PackParams {
            width: self.geometry.width() as u32,
            height: self.geometry.height() as u32,
            cctf: [cctf, 0.0, 0.0, 0.0],
            ..PackParams::default()
        })?;
        actual += bytes;
        self.pack = Some(pack);
        let final_matrix = if (transform_data.flags & 1) != 0 {
            mul_shader_mat3(transform_data.output_matrix, transform_data.cat_matrix)
        } else {
            transform_data.output_matrix
        };
        let cctf_bits = transform_data.cctf[0].to_bits();
        match self.tail_fusion {
            TailFusion::ScanTransformPack => {
                let (scan_pack, bytes) = self.uniform(&ScanPackParams {
                    width: self.geometry.width() as u32,
                    height: self.geometry.height() as u32,
                    bands: 81,
                    correction_flags: u32::from(
                        self.calibration
                            .as_ref()
                            .is_some_and(super::calibration::ScannerCalibration::xyz_active),
                    ),
                    normalization: scan_coefficients.controls[0],
                    correction_m: self
                        .calibration
                        .as_ref()
                        .map(|calibration| calibration.m)
                        .unwrap_or(1.0),
                    correction_q: self
                        .calibration
                        .as_ref()
                        .map(|calibration| calibration.q)
                        .unwrap_or(0.0),
                    cctf_bits,
                    final_matrix,
                })?;
                actual += bytes;
                self.scan_pack = Some(scan_pack);
            }
            TailFusion::TransformPack => {
                let (transform_pack, bytes) = self.uniform(&TransformPackParams {
                    width: self.geometry.width() as u32,
                    height: self.geometry.height() as u32,
                    cctf_bits,
                    pad0: 0,
                    final_matrix,
                })?;
                actual += bytes;
                self.transform_pack = Some(transform_pack);
            }
            TailFusion::None => {}
        }
        let (scan_densities, scan_base, scan_illuminant) = {
            let profile = if self.recipe.parameters.io.scan_film {
                &self.recipe.parameters.film
            } else {
                &self.recipe.parameters.print
            };
            (
                profile.data.channel_density.concat(),
                profile.data.base_density.clone(),
                profile.info.viewing_illuminant.clone(),
            )
        };
        let (densities, bytes) = self.host_buffer_f64(&scan_densities)?;
        actual += bytes;
        self.scan_densities = Some(densities);
        let (base, bytes) = self.host_buffer_f64(&scan_base)?;
        actual += bytes;
        self.scan_base = Some(base);
        let illuminant = spektrafilm::model::illuminants::standard_illuminant(&scan_illuminant)
            .map_err(shell_error)?;
        let (scan_illuminant, bytes) = self.host_buffer_f64(&illuminant)?;
        actual += bytes;
        self.scan_illuminant = Some(scan_illuminant);
        let responses = spektrafilm::generated_data::CMFS.concat();
        let (response, bytes) = self.host_buffer_f64(&responses)?;
        actual += bytes;
        self.scan_response = Some(response);
        let (cmax, bytes) = self.host_buffer(&[0.0f32], vk::BufferUsageFlags::STORAGE_BUFFER)?;
        actual += bytes;
        self.cmax = Some(cmax);
        let (mid_input, bytes) = self.host_buffer(
            &[
                0.184f32,
                0.184,
                0.184,
                (0.184 * compensation) as f32,
                (0.184 * compensation) as f32,
                (0.184 * compensation) as f32,
            ],
            vk::BufferUsageFlags::STORAGE_BUFFER,
        )?;
        actual += bytes;
        self.mid_input = Some(mid_input);
        let (mid_raw, bytes) =
            self.host_buffer(&[0.0f32; 6], vk::BufferUsageFlags::STORAGE_BUFFER)?;
        actual += bytes;
        self.mid_raw = Some(mid_raw);
        let (mid_density, bytes) = self.host_buffer(
            &[0.0f32; MIDGRAY_PREPARED_FLOATS],
            vk::BufferUsageFlags::STORAGE_BUFFER,
        )?;
        actual += bytes;
        self.mid_density = Some(mid_density);
        let positive = self.recipe.parameters.film.is_positive();
        let width = self.geometry.width() as u32;
        let height = self.geometry.height() as u32;
        let point_count = self.recipe.parameters.film.data.log_exposure.len() as u32;
        let dir_reservation = self.dir.as_ref().map(|dir| {
            (
                dir.matrix
                    .map(|row| [row[0] as f32, row[1] as f32, row[2] as f32, 0.0]),
                dir.density_max,
                dir.pre_dir_curves.clone(),
                dir.tail_weight,
                dir.has_diffusion(),
                dir.has_tail(),
                dir.gaussian_spec(),
                dir.tail_fits(),
            )
        });
        if let Some((
            matrix,
            density_max,
            pre_dir_curves,
            tail_weight,
            diffusion,
            has_tail,
            gaussian_spec,
            tail_fits,
        )) = dir_reservation
        {
            let gaussian_spec = gaussian_spec.map_err(shell_error)?;
            let tail_fits = tail_fits.map_err(shell_error)?;
            let (correction_params, bytes) = self.uniform(&DirParams {
                width,
                height,
                point_count,
                operation: 0,
                flags: u32::from(positive),
                matrix_donor: matrix,
                constants: [
                    density_max[0] as f32,
                    density_max[1] as f32,
                    density_max[2] as f32,
                    0.0,
                ],
                ..DirParams::default()
            })?;
            actual += bytes;
            self.dir_correction_params = Some(correction_params);
            let tail_identity = diffusion && (!has_tail || tail_fits.is_empty());
            let (final_params, bytes) = self.uniform(&DirParams {
                width,
                height,
                point_count,
                operation: 1,
                flags: u32::from(positive)
                    | if diffusion { 2 } else { 0 }
                    | if tail_identity { 4 } else { 0 },
                matrix_donor: matrix,
                constants: [0.0, 0.0, 0.0, tail_weight as f32],
                ..DirParams::default()
            })?;
            actual += bytes;
            self.dir_final_params = Some(final_params);
            let (pre_dir, bytes) = self.host_buffer_f64(&pre_dir_curves)?;
            actual += bytes;
            self.dir_pre_curves = Some(pre_dir);
            if diffusion {
                if let Some(spec) = gaussian_spec {
                    // One reusable plane stores the combined correction:
                    //   P = (1 - w) * Gaussian + w * exponential.
                    // The Gaussian component overwrites it first.
                    let (filter, bytes) =
                        self.build_accumulate_filter(&spec, (1.0 - tail_weight) as f32, true)?;
                    actual += bytes;
                    self.dir_gaussian_filter = Some(filter);
                }
                for (spec, amount) in tail_fits.into_iter() {
                    let (filter, bytes) =
                        self.build_accumulate_filter(&spec, (tail_weight * amount) as f32, false)?;
                    actual += bytes;
                    self.dir_tail_filters.push(filter);
                }
            }
        }
        actual += self.reserve_diffusion(false)?;
        actual += self.reserve_diffusion(true)?;
        Ok(actual)
    }

    fn reserve_reduction_scratch(&mut self) -> std::result::Result<u64, ShellError> {
        let mut total = 0u64;
        if self.recipe.parameters.film_render.halation.boost_ev != 0.0 {
            let state = self
                .context
                .device_buffer(
                    ((8 + BOOST_REDUCE_MAX_GROUPS) * 4) as u64,
                    vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_SRC,
                )
                .map_err(shell_error)?;
            let (state, actual) = self.own(state)?;
            total = total.checked_add(actual).ok_or_else(|| {
                ShellError::Adapter("boost state allocation overflow".to_string())
            })?;
            self.boost_state = Some(state);
        }
        if self.recipe.parameters.camera.sensor_denoise
            || self.recipe.parameters.camera.sensor_chroma_denoise > 0.0
        {
            let state = self
                .context
                .device_buffer(
                    (SENSOR_DENOISE_STATE_FLOATS * std::mem::size_of::<f32>()) as u64,
                    vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_SRC,
                )
                .map_err(shell_error)?;
            let (state, actual) = self.own(state)?;
            total = total.checked_add(actual).ok_or_else(|| {
                ShellError::Adapter("sensor denoise state allocation overflow".to_string())
            })?;
            self.sensor_denoise_state = Some(state);
        }
        Ok(total)
    }

    fn stripe_plane_usage(&self) -> vk::BufferUsageFlags {
        let storage = vk::BufferUsageFlags::STORAGE_BUFFER;
        if self.sweep_storage.work == 0 && !cfg!(test) {
            storage
        } else {
            storage | vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST
        }
    }

    fn reserve_plane(
        &mut self,
        plane: PersistentPlane,
    ) -> std::result::Result<(Arc<GpuBuffer>, u64), ShellError> {
        let size_error = |error| ShellError::Adapter(format!("invalid frame plane: {error:?}"));
        let geometry = self
            .schedule
            .frame_plane_geometry(self.geometry)
            .map_err(size_error)?;
        let bytes = plane.buffer_bytes(geometry).map_err(size_error)?;
        let certified = plane.certified_bytes(geometry).map_err(size_error)?;
        let buffer = self
            .context
            .bounded_device_buffer(bytes, self.stripe_plane_usage(), certified)
            .map_err(shell_error)?;
        self.own(buffer)
    }

    fn reserve_frame_device(&mut self) -> std::result::Result<u64, ShellError> {
        let mut total = 0u64;
        if !self.shared_input_canvas {
            for index in 0..2 {
                let (canvas, actual) = self.reserve_plane(PersistentPlane::Rgb)?;
                self.canvases[index] = Some(canvas);
                total = total.checked_add(actual).ok_or_else(|| {
                    ShellError::Adapter("canvas allocation total overflow".to_string())
                })?;
            }
        }
        if self.persistent_plane != PersistentPlane::None {
            let (plane, actual) = self.reserve_plane(self.persistent_plane)?;
            self.persistent_frame = Some(plane);
            total = total.checked_add(actual).ok_or_else(|| {
                ShellError::Adapter("persistent plane total overflow".to_string())
            })?;
        }
        Ok(total)
    }

    fn reserve_input(&mut self) -> std::result::Result<u64, ShellError> {
        let bytes = match self.schedule {
            crate::execution::ExecutionScheduleKind::FullFrame => {
                (self.image.len() * std::mem::size_of::<f32>()) as u64
            }
            crate::execution::ExecutionScheduleKind::StripedPointwise { stripe_height } => {
                let rows = stripe_height.min(self.geometry.height());
                (rows * self.geometry.width() * 3 * std::mem::size_of::<f32>()) as u64
            }
            crate::execution::ExecutionScheduleKind::StripedFiniteSupport { .. } => {
                let size_error =
                    |error| ShellError::Adapter(format!("invalid stripe input: {error:?}"));
                let geometry = self
                    .schedule
                    .frame_plane_geometry(self.geometry)
                    .map_err(size_error)?;
                PersistentPlane::Rgb
                    .buffer_bytes(geometry)
                    .map_err(size_error)?
            }
        };
        let buffer = self
            .context
            .upload_buffer(bytes, self.stripe_plane_usage())
            .map_err(shell_error)?;
        if matches!(
            self.schedule,
            crate::execution::ExecutionScheduleKind::FullFrame
        ) {
            buffer
                .write_raw(self.image.as_slice())
                .map_err(shell_error)?;
            // The decoded host image is dead after the upload. Release it before the
            // remaining full-frame buffers are allocated; the shared case promotes
            // the upload buffer to the second ping-pong canvas.
            self.image = Vec::new();
        }
        let (buffer, actual) = self.own(buffer)?;
        if self.shared_input_canvas {
            // Every admitted stage is pointwise when the upload is shared, so
            // the same buffer is both ping-pong canvases and the pipeline works
            // in place. For full-frame, the upload is the only full-frame buffer;
            // for striped pointwise, it is the bounded stripe window.
            self.canvases[0] = Some(buffer.clone());
            self.canvases[1] = Some(buffer.clone());
        }
        self.input = Some(buffer);
        Ok(actual)
    }

    fn reserve_readback(&mut self) -> std::result::Result<u64, ShellError> {
        let rgb_bytes = self
            .geometry
            .pixels()
            .checked_mul(std::mem::size_of::<u32>())
            .ok_or_else(|| ShellError::Adapter("output byte count overflow".to_string()))?;
        self.status_offset = (rgb_bytes as u64).div_ceil(256) * 256;
        let allocation = self
            .status_offset
            .checked_add(16)
            .ok_or_else(|| ShellError::Adapter("output allocation overflow".to_string()))?;
        let buffer = self
            .context
            .readback_buffer(
                allocation,
                vk::BufferUsageFlags::STORAGE_BUFFER
                    | vk::BufferUsageFlags::TRANSFER_SRC
                    | vk::BufferUsageFlags::TRANSFER_DST,
            )
            .map_err(shell_error)?;
        let (buffer, actual) = self.own(buffer)?;
        let rgb_size = (rgb_bytes as u64).div_ceil(4) * 4;
        let rgb = buffer.subview(0, rgb_size).map_err(shell_error)?;
        let status = buffer
            .subview(self.status_offset, 16)
            .map_err(shell_error)?;
        status.write_raw(&[0u32; 4]).map_err(shell_error)?;
        self.readback = Some(buffer);
        self.readback_rgb = Some(rgb);
        self.readback_status = Some(status);
        let host_bytes = self
            .geometry
            .pixels()
            .checked_mul(3)
            .ok_or_else(|| ShellError::Adapter("host RGB8 byte count overflow".to_string()))?;
        self.host_output
            .try_reserve_exact(host_bytes)
            .map_err(|error| {
                ShellError::Adapter(format!("host RGB8 reservation failed: {error}"))
            })?;
        self.host_output.resize(host_bytes, 0);
        actual
            .checked_add(host_bytes as u64)
            .ok_or_else(|| ShellError::Adapter("readback allocation total overflow".to_string()))
    }

    fn reserve_schedule_metadata(&mut self) -> std::result::Result<u64, ShellError> {
        const TILE_ORIGIN_STRIDE: u64 = 256;
        let encode_origin =
            |tile: &Tile, storage_y0: usize| -> std::result::Result<[u32; 6], ShellError> {
                Ok([
                    u32::try_from(tile.x0).map_err(|_| {
                        ShellError::Adapter("tile X origin exceeds u32 indexing".to_string())
                    })?,
                    u32::try_from(tile.y0).map_err(|_| {
                        ShellError::Adapter("tile Y origin exceeds u32 indexing".to_string())
                    })?,
                    0,
                    u32::try_from(storage_y0).map_err(|_| {
                        ShellError::Adapter("stripe Y origin exceeds u32 indexing".to_string())
                    })?,
                    u32::try_from(tile.x1).map_err(|_| {
                        ShellError::Adapter("tile X extent exceeds u32 indexing".to_string())
                    })?,
                    u32::try_from(tile.y1).map_err(|_| {
                        ShellError::Adapter("tile Y extent exceeds u32 indexing".to_string())
                    })?,
                ])
            };

        if self.stripes.is_empty() {
            let bytes = (self.tiles.len() as u64)
                .checked_mul(TILE_ORIGIN_STRIDE)
                .ok_or_else(|| {
                    ShellError::Adapter("tile-origin allocation overflow".to_string())
                })?;
            let buffer = self
                .context
                .buffer(bytes, vk::BufferUsageFlags::STORAGE_BUFFER)
                .map_err(shell_error)?;
            let mut views = Vec::with_capacity(self.tiles.len());
            for (index, tile) in self.tiles.iter().enumerate() {
                let mut origin = encode_origin(tile, 0)?;
                // `0` in extent_x1/extent_y1 means full frame width/height so
                // `origins[0]` works for both single-dispatch and tile fallback.
                if index == 0 {
                    origin[4] = 0;
                    origin[5] = 0;
                }
                let view = buffer
                    .subview(index as u64 * TILE_ORIGIN_STRIDE, 24)
                    .map_err(shell_error)?;
                view.write_raw(&origin).map_err(shell_error)?;
                views.push(view);
            }
            let (buffer, actual) = self.own(buffer)?;
            self.tile_origin_buffer = Some(buffer);
            self.tile_origin_views = views;
            self.full_frame_origin = None;
            self.stripe_tiles.clear();
            self.stripe_origin_views.clear();
            self.stripe_stage_tiles.clear();
            self.stripe_stage_origin_views.clear();
            self.stripe_full_origins.clear();
            if self.geometry.width() < 2 {
                let mid = self
                    .context
                    .buffer(24, vk::BufferUsageFlags::STORAGE_BUFFER)
                    .map_err(shell_error)?;
                mid.write_raw(&[0u32, 0, 0, 0, 2, 1]).map_err(shell_error)?;
                let (mid, _) = self.own(mid)?;
                self.midgray_origin = Some(mid);
            }
            return Ok(actual);
        }

        if matches!(
            self.schedule,
            crate::execution::ExecutionScheduleKind::StripedFiniteSupport { .. }
        ) {
            let x_tiles_per_stripe = self.geometry.width().div_ceil(crate::execution::TILE_WIDTH);
            let slots_per_stripe = self.downstream_halos.len() + 1;
            let tile_slots = self
                .stripes
                .len()
                .checked_mul(x_tiles_per_stripe)
                .and_then(|n| n.checked_mul(slots_per_stripe))
                .ok_or_else(|| ShellError::Adapter("stripe tile count overflow".to_string()))?;
            let bytes = (tile_slots as u64)
                .checked_mul(TILE_ORIGIN_STRIDE)
                .ok_or_else(|| {
                    ShellError::Adapter("stripe-origin allocation overflow".to_string())
                })?;
            let buffer = self
                .context
                .buffer(bytes, vk::BufferUsageFlags::STORAGE_BUFFER)
                .map_err(shell_error)?;
            let mut stripe_stage_tiles = Vec::with_capacity(self.stripes.len());
            let mut stripe_stage_views = Vec::with_capacity(self.stripes.len());
            let mut slot_index = 0usize;
            for stripe in &self.stripes {
                let mut stage_tiles = Vec::with_capacity(slots_per_stripe);
                let mut stage_views = Vec::with_capacity(slots_per_stripe);
                for slot in 0..slots_per_stripe {
                    let (y0, y1) = if slot < self.downstream_halos.len() {
                        let halo = self.downstream_halos[slot];
                        (
                            stripe.y0.saturating_sub(halo),
                            (stripe.y1 + halo).min(self.geometry.height()),
                        )
                    } else {
                        (stripe.input_y0, stripe.input_y1)
                    };
                    let mut tiles = Vec::with_capacity(x_tiles_per_stripe);
                    let mut views = Vec::with_capacity(x_tiles_per_stripe);
                    for (x_index, x0) in (0..self.geometry.width())
                        .step_by(crate::execution::TILE_WIDTH)
                        .enumerate()
                    {
                        let tile = Tile {
                            x0,
                            y0,
                            x1: (x0 + crate::execution::TILE_WIDTH).min(self.geometry.width()),
                            y1,
                        };
                        let mut origin = encode_origin(&tile, stripe.input_y0)?;
                        if x_index == 0 {
                            origin[4] = 0;
                        }
                        let view = buffer
                            .subview(slot_index as u64 * TILE_ORIGIN_STRIDE, 24)
                            .map_err(shell_error)?;
                        view.write_raw(&origin).map_err(shell_error)?;
                        tiles.push(tile);
                        views.push(view);
                        slot_index += 1;
                    }
                    stage_tiles.push(tiles);
                    stage_views.push(views);
                }
                stripe_stage_tiles.push(stage_tiles);
                stripe_stage_views.push(stage_views);
            }
            let (buffer, actual) = self.own(buffer)?;
            self.tile_origin_buffer = Some(buffer);
            self.tile_origin_views = stripe_stage_views
                .first()
                .and_then(|stages| stages.first())
                .cloned()
                .unwrap_or_default();
            self.full_frame_origin = None;
            self.stripe_tiles.clear();
            self.stripe_origin_views.clear();
            self.stripe_stage_tiles = stripe_stage_tiles;
            self.stripe_stage_origin_views = stripe_stage_views;
            self.stripe_full_origins.clear();
            return Ok(actual);
        }

        let x_tiles_per_stripe = self.geometry.width().div_ceil(crate::execution::TILE_WIDTH);
        let tile_slots = self
            .stripes
            .len()
            .checked_mul(x_tiles_per_stripe)
            .ok_or_else(|| ShellError::Adapter("stripe tile count overflow".to_string()))?;
        let bytes = (tile_slots as u64)
            .checked_mul(TILE_ORIGIN_STRIDE)
            .ok_or_else(|| ShellError::Adapter("stripe-origin allocation overflow".to_string()))?;
        let buffer = self
            .context
            .buffer(bytes, vk::BufferUsageFlags::STORAGE_BUFFER)
            .map_err(shell_error)?;
        let mut stripe_tiles = Vec::with_capacity(self.stripes.len());
        let mut stripe_views = Vec::with_capacity(self.stripes.len());
        let mut slot = 0usize;
        for stripe in &self.stripes {
            let mut tiles = Vec::with_capacity(x_tiles_per_stripe);
            let mut views = Vec::with_capacity(x_tiles_per_stripe);
            for (x_index, x0) in (0..self.geometry.width())
                .step_by(crate::execution::TILE_WIDTH)
                .enumerate()
            {
                let tile = Tile {
                    x0,
                    y0: stripe.y0,
                    x1: (x0 + crate::execution::TILE_WIDTH).min(self.geometry.width()),
                    y1: stripe.y1,
                };
                let mut origin = encode_origin(&tile, stripe.y0)?;
                if x_index == 0 {
                    // `0` in extent_x1 means full frame width so `views[0]`
                    // covers the entire stripe width in single-dispatch mode.
                    origin[4] = 0;
                }
                let view = buffer
                    .subview(slot as u64 * TILE_ORIGIN_STRIDE, 24)
                    .map_err(shell_error)?;
                view.write_raw(&origin).map_err(shell_error)?;
                tiles.push(tile);
                views.push(view);
                slot += 1;
            }
            stripe_tiles.push(tiles);
            stripe_views.push(views);
        }
        let (buffer, actual) = self.own(buffer)?;
        self.tile_origin_buffer = Some(buffer);
        self.tile_origin_views = stripe_views.first().cloned().unwrap_or_default();
        self.full_frame_origin = None;
        self.stripe_tiles = stripe_tiles;
        self.stripe_origin_views = stripe_views;
        self.stripe_stage_tiles.clear();
        self.stripe_stage_origin_views.clear();
        self.stripe_full_origins.clear();
        if self.geometry.width() < 2 {
            let mid = self
                .context
                .buffer(24, vk::BufferUsageFlags::STORAGE_BUFFER)
                .map_err(shell_error)?;
            mid.write_raw(&[0u32, 0, 0, 0, 2, 1]).map_err(shell_error)?;
            let (mid, _) = self.own(mid)?;
            self.midgray_origin = Some(mid);
        }
        Ok(actual)
    }

    fn canvas(&self, producer_epoch: usize) -> std::result::Result<Arc<GpuBuffer>, ShellError> {
        // Completed epochs alternate ownership of the two planned RGB canvases.
        required(
            self.canvases[producer_epoch % 2].clone(),
            "epoch result canvas",
        )
    }

    fn input_canvas(
        &self,
        consumer_epoch: usize,
    ) -> std::result::Result<Arc<GpuBuffer>, ShellError> {
        let producer = consumer_epoch.checked_sub(1).ok_or_else(|| {
            ShellError::Adapter(
                "the first stage consumes the uploaded frame, not a canvas".to_string(),
            )
        })?;
        self.canvas(producer)
    }

    fn prepare_base(&mut self, name: &'static str) -> std::result::Result<(), ShellError> {
        let base_kernel = self
            .context
            .balanced_kernel("balanced-base", balanced_spirv::BASE_SPV, 5, [8, 8])
            .map_err(shell_error)?;
        self.kernels.insert(name, base_kernel.clone());
        if self.recipe.parameters.io.scan_film {
            // Positive film scan consumes film density directly. Midgray
            // normalization belongs exclusively to negative-paper printing.
            return Ok(());
        }
        let midgray_kernel = self
            .context
            .balanced_kernel("balanced-midgray", balanced_spirv::MIDGRAY_SPV, 4, [8, 8])
            .map_err(shell_error)?;
        self.kernels.insert("midgrain", midgray_kernel.clone());
        let base = required(self.base_setup.clone(), "base setup")?;
        let output_uniform = required(self.output.clone(), "midgray output params")?;
        let input = required(self.mid_input.clone(), "midgray input")?;
        let raw = required(self.mid_raw.clone(), "midgray raw")?;
        let table = required(self.table.clone(), "profile table")?;
        let density = required(self.mid_density.clone(), "midgray density")?;
        let origin = if let Some(mid) = self.midgray_origin.clone() {
            mid
        } else {
            required(self.tile_origin_views.first().cloned(), "first tile origin")?
        };
        let graph = self.batch_graph(2)?;
        graph
            .dispatch(&base_kernel, &[&base, &input, &table, &raw, &origin], 2, 1)
            .map_err(shell_error)?;
        graph
            .dispatch(
                &midgray_kernel,
                &[&output_uniform, &raw, &table, &density],
                1,
                1,
            )
            .map_err(shell_error)?;
        self.base_prepared = true;
        Ok(())
    }

    fn dispatch_halation_sequence(
        kernel: &Kernel,
        graph: &mut ComputeGraph,
        fit: &HalationFit,
        passes: &[Arc<GpuBuffer>],
        taps: &Arc<GpuBuffer>,
        source_buffer: &Arc<GpuBuffer>,
        scratch_buffer: &Arc<GpuBuffer>,
        output_buffer: &Arc<GpuBuffer>,
        width: usize,
        height: usize,
        origin: &Arc<GpuBuffer>,
    ) -> std::result::Result<(), ShellError> {
        let scatter_passes = fit.scatter_components.len() * 2;
        for (index, pass) in passes.iter().enumerate() {
            let second = index % 2 == 1;
            let (source, target, compose_source, accumulation_source) = if index < scatter_passes {
                let source = if second {
                    scratch_buffer
                } else {
                    source_buffer
                };
                let target = if second {
                    output_buffer
                } else {
                    scratch_buffer
                };
                (source, target, source_buffer, output_buffer)
            } else {
                let bounce_index = (index - scatter_passes) / 2;
                let e1 = if fit.scatter_active {
                    output_buffer
                } else {
                    source_buffer
                };
                let accumulated = if fit.scatter_active {
                    source_buffer
                } else {
                    output_buffer
                };
                let final_pass = second && bounce_index + 1 == fit.bounce_components.len();
                let source = if second { scratch_buffer } else { e1 };
                let target = if final_pass {
                    output_buffer
                } else if second {
                    accumulated
                } else {
                    scratch_buffer
                };
                (source, target, e1, accumulated)
            };
            graph
                .dispatch(
                    kernel,
                    &[
                        pass,
                        source,
                        target,
                        taps,
                        compose_source,
                        accumulation_source,
                        origin,
                    ],
                    width,
                    height,
                )
                .map_err(shell_error)?;
        }
        Ok(())
    }

    fn copy_halation_input(
        &mut self,
        input: &Arc<GpuBuffer>,
        destination: &Arc<GpuBuffer>,
    ) -> std::result::Result<(), ShellError> {
        let rows = self
            .current_stripe
            .map_or(self.geometry.height(), |stripe| {
                stripe.input_y1 - stripe.input_y0
            });
        let bytes = (self.geometry.width() * rows * 12) as u64;
        self.batch_graph(1)?
            .copy(input, destination, bytes)
            .map_err(shell_error)
    }

    fn run_striped_canonical_halation(
        &mut self,
        plan: &ExecutionPlan,
    ) -> std::result::Result<(), ShellError> {
        let Some(canonical) = self.halation_canonical_prepared.clone() else {
            return Ok(());
        };
        if canonical.full_passes.is_empty() && canonical.residual_passes.is_empty() {
            return Ok(());
        }
        let halation = plan
            .stages()
            .iter()
            .find(|stage| stage.contract.name == "halation")
            .expect("canonical halation stage");
        let prefix = plan
            .stages()
            .iter()
            .zip(plan.cross_epoch_results())
            .take(halation.epoch);
        let input = self.input_canvas(halation.epoch)?;
        let width = self.geometry.width();
        let height = self.geometry.height();
        let resample = self.kernels["halation_resample"].clone();
        let origin = required(self.tile_origin_views.first().cloned(), "first tile origin")?;
        for &stripe in plan.stripes() {
            // The row's leading edge assigns the whole area integral to one stripe.
            // Each invocation keeps the original order of all its source samples.
            let y0 = (stripe.y0 * canonical.height).div_ceil(height);
            let y1 = (stripe.y1 * canonical.height).div_ceil(height);
            if y0 == y1 {
                continue;
            }
            self.begin_stripe(stripe)?;
            for (stage, result) in prefix.clone() {
                self.execute(stage, result)?;
            }
            // begin_stripe waited for the previous use of this uniform.
            canonical
                .minify
                .write_raw(&[HalationResampleParams {
                    width: canonical.width as u32,
                    height: canonical.height as u32,
                    source_width: width as u32,
                    source_height: height as u32,
                    destination_y0: y0 as u32,
                    destination_y1: y1 as u32,
                    source_y0: stripe.input_y0 as u32,
                    ..HalationResampleParams::default()
                }])
                .map_err(shell_error)?;
            self.batch_graph(1)?
                .dispatch(
                    &resample,
                    &[
                        &canonical.minify,
                        &input,
                        &canonical.source,
                        &input,
                        &origin,
                    ],
                    canonical.width,
                    y1 - y0,
                )
                .map_err(shell_error)?;
        }
        let kernel = self.kernels["halation"].clone();
        let taps = required(self.halation_taps.clone(), "halation taps")?;
        let graph = self.batch_graph(canonical.full_passes.len())?;
        Self::dispatch_halation_sequence(
            &kernel,
            graph,
            &canonical.full,
            &canonical.full_passes,
            &taps,
            &canonical.source,
            &canonical.scratch,
            &canonical.result,
            canonical.width,
            canonical.height,
            &origin,
        )?;
        self.flush_batch()?;
        self.current_stripe = None;
        Ok(())
    }

    fn execute_canonical_halation(
        &mut self,
        stage: &PlannedStage,
        destination: Arc<GpuBuffer>,
    ) -> std::result::Result<(), ShellError> {
        let canonical = required(
            self.halation_canonical_prepared.clone(),
            "canonical halation preparation",
        )?;
        let input = self.input_canvas(stage.epoch)?;
        if canonical.full_passes.is_empty() && canonical.residual_passes.is_empty() {
            return self.copy_halation_input(&input, &destination);
        }
        let upload = required(self.input.clone(), "halation upload scratch")?;
        let taps = required(self.halation_taps.clone(), "halation taps")?;
        let origin = if let Some(mid) = self.midgray_origin.clone() {
            mid
        } else {
            required(self.tile_origin_views.first().cloned(), "first tile origin")?
        };
        let halation_kernel = self.kernels["halation"].clone();
        let resample_kernel = self.kernels["halation_resample"].clone();
        let width = self.geometry.width();
        let (_, source_rows, _, _, source_origin, striped) =
            self.active_dispatch_window_for_slot(stage.epoch - 1)?;
        let (_, output_rows, _, _, output_origin, _) =
            self.active_dispatch_window_for_slot(stage.epoch)?;
        let source_origin = source_origin.unwrap_or_else(|| origin.clone());
        let output_origin = output_origin.unwrap_or_else(|| origin.clone());
        let needed = canonical.residual_passes.len()
            + 2
            + if striped {
                0
            } else {
                canonical.full_passes.len() + 1
            };
        let graph = self.batch_graph(needed)?;
        if !striped {
            // Minify the native input and complete the response on the canonical grid.
            graph
                .dispatch(
                    &resample_kernel,
                    &[
                        &canonical.minify,
                        &input,
                        &canonical.source,
                        &input,
                        &origin,
                    ],
                    canonical.width,
                    canonical.height,
                )
                .map_err(shell_error)?;
            Self::dispatch_halation_sequence(
                &halation_kernel,
                graph,
                &canonical.full,
                &canonical.full_passes,
                &taps,
                &canonical.source,
                &canonical.scratch,
                &canonical.result,
                canonical.width,
                canonical.height,
                &origin,
            )?;
        }
        // 3. Fused native high-pass residual: upload = input - upsample(canonical.source).
        graph
            .dispatch(
                &resample_kernel,
                &[
                    &canonical.highpass,
                    &canonical.source,
                    &upload,
                    &input,
                    &source_origin,
                ],
                width,
                source_rows,
            )
            .map_err(shell_error)?;
        // 4. Bounded native residual on the high-pass.
        Self::dispatch_halation_sequence(
            &halation_kernel,
            graph,
            &canonical.residual,
            &canonical.residual_passes,
            &taps,
            &upload,
            &input,
            &destination,
            width,
            source_rows,
            &source_origin,
        )?;
        // 5. Fused base + native detail: destination = destination + upsample(canonical.result).
        graph
            .dispatch(
                &resample_kernel,
                &[
                    &canonical.add,
                    &canonical.result,
                    &destination,
                    &destination,
                    &output_origin,
                ],
                width,
                output_rows,
            )
            .map_err(shell_error)?;
        Ok(())
    }

    fn execute_diffusion(
        &mut self,
        name: &'static str,
        stage: &PlannedStage,
        destination: Arc<GpuBuffer>,
    ) -> std::result::Result<(), ShellError> {
        if self.current_stripe.is_none() {
            return self.dispatch_diffusion(stage, destination, DiffusionPasses::FullFrame);
        }
        let (prepared, slab) = self.diffusion_resources(name)?;
        let pass = required(
            prepared.passes.last().filter(|pass| pass.operation == 7),
            "fused diffusion reconstruction",
        )?;
        let input = self.input_canvas(stage.epoch)?;
        let weights = required(prepared.weights.clone(), "diffusion fitted weights")?;
        let slab = slab.unwrap_or_else(|| input.clone());
        let kernel = self.kernels[name].clone();
        let context = self.context.clone();
        let (width, height, tiles, origins, full_origin, striped) =
            self.active_dispatch_window_for_slot(stage.epoch)?;
        let graph = self.batch_graph(1)?;
        dispatch_window_tiles(
            graph,
            &context,
            &kernel,
            &[&pass.parameters, &input, &destination, &weights, &slab],
            width,
            height,
            stage,
            &tiles,
            &origins,
            full_origin.as_ref(),
            striped,
        )
    }

    fn diffusion_resources(
        &self,
        name: &str,
    ) -> std::result::Result<(PreparedDiffusion, Option<Arc<GpuBuffer>>), ShellError> {
        let primary_slab = self.diffusion_dst_slab.clone();
        if name == "camera_diffusion" {
            Ok((
                required(self.camera_diffusion.clone(), "camera diffusion fit")?,
                primary_slab,
            ))
        } else {
            Ok((
                required(self.enlarger_diffusion.clone(), "enlarger diffusion fit")?,
                self.enlarger_diffusion_dst_slab.clone().or(primary_slab),
            ))
        }
    }

    fn dispatch_diffusion(
        &mut self,
        stage: &PlannedStage,
        destination: Arc<GpuBuffer>,
        passes: DiffusionPasses,
    ) -> std::result::Result<(), ShellError> {
        let name = stage.contract.name;
        let (prepared, diffusion_dst_slab) = self.diffusion_resources(name)?;
        let input = self.input_canvas(stage.epoch)?;
        let weights = required(prepared.weights.clone(), "diffusion fitted weights")?;
        let origin = if let DiffusionPasses::MinifyStripe(stripe) = passes {
            // The final output slot has exactly the unexpanded core rows.
            required(
                self.stripe_stage_origin_views[stripe.index][self.downstream_halos.len() - 1]
                    .first()
                    .cloned(),
                "diffusion minification stripe origin",
            )?
        } else {
            required(self.tile_origin_views.first().cloned(), "first tile origin")?
        };
        let use_enlarger_slab =
            name == "enlarger_diffusion" && self.enlarger_diffusion_dst_slab.is_some();
        let kernel = self.kernels[name].clone();
        let diffusion_scratch = self.diffusion_scratch.clone();
        let frame_width = self.geometry.width();
        let frame_height = self.geometry.height();
        for pass in &prepared.passes {
            let selected = match passes {
                DiffusionPasses::FullFrame => true,
                DiffusionPasses::MinifyStripe(_) => matches!(pass.operation, 1 | 5),
                DiffusionPasses::FinishPyramid => matches!(pass.operation, 2 | 6),
            };
            if !selected {
                continue;
            }
            let (source, target, auxiliary, width, height) = match pass.operation {
                0 => (&input, &destination, &input, frame_width, frame_height),
                7 => (
                    &input,
                    &destination,
                    diffusion_dst_slab.as_ref().unwrap_or(&input),
                    frame_width,
                    frame_height,
                ),
                4 => (
                    &destination,
                    &destination,
                    &input,
                    frame_width,
                    frame_height,
                ),
                _ => {
                    let level_index = required(pass.level_index, "diffusion pass level")?;
                    let level = &prepared.fit.levels[level_index];
                    let scratch = diffusion_scratch
                        .iter()
                        .find(|scratch| scratch.factor == level.factor)
                        .ok_or_else(|| {
                            ShellError::Adapter(format!(
                                "missing diffusion level {} scratch",
                                level.factor
                            ))
                        })?;
                    let convolved = if use_enlarger_slab {
                        &scratch.enlarger_destination
                    } else {
                        &scratch.destination
                    };
                    match pass.operation {
                        1 | 5 => (
                            &input,
                            &scratch.source,
                            &input,
                            level.width as usize,
                            match passes {
                                DiffusionPasses::MinifyStripe(stripe) => {
                                    let clipped_tail = usize::from(stripe.y1 == frame_height);
                                    (stripe.height().div_ceil(level.factor as usize) + clipped_tail)
                                        .min(level.height as usize)
                                }
                                _ => level.height as usize,
                            },
                        ),
                        6 => {
                            let parent_idx =
                                required(pass.source_level_index, "hierarchical parent level")?;
                            let parent_level = &prepared.fit.levels[parent_idx];
                            let parent_scratch = diffusion_scratch
                                .iter()
                                .find(|item| item.factor == parent_level.factor)
                                .ok_or_else(|| {
                                    ShellError::Adapter(format!(
                                        "missing diffusion parent level {} scratch",
                                        parent_level.factor
                                    ))
                                })?;
                            (
                                &parent_scratch.source,
                                &scratch.source,
                                &parent_scratch.source,
                                level.width as usize,
                                level.height as usize,
                            )
                        }
                        2 => (
                            &scratch.source,
                            required(convolved.as_ref(), "convolved diffusion level")?,
                            &scratch.source,
                            level.width as usize,
                            level.height as usize,
                        ),
                        3 => (
                            required(convolved.as_ref(), "convolved diffusion level")?,
                            &destination,
                            required(convolved.as_ref(), "convolved diffusion level")?,
                            frame_width,
                            frame_height,
                        ),
                        other => {
                            return Err(ShellError::Adapter(format!(
                                "unknown diffusion operation {other}"
                            )))
                        }
                    }
                }
            };
            self.batch_graph(1)?
                .dispatch(
                    &kernel,
                    &[
                        &pass.parameters,
                        source,
                        target,
                        &weights,
                        auxiliary,
                        &origin,
                    ],
                    width,
                    height,
                )
                .map_err(shell_error)?;
            self.maybe_flush_batch(false)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn dispatch_filter_into(
        geometry: FrameGeometry,
        kernel: &Kernel,
        prepared: &PreparedSpatialFilter,
        source: &Arc<GpuBuffer>,
        scratch: &Arc<GpuBuffer>,
        destination: &Arc<GpuBuffer>,
        origin: &Arc<GpuBuffer>,
        graph: &mut ComputeGraph<'_>,
    ) -> std::result::Result<(), ShellError> {
        let width = geometry.width();
        let height = geometry.height();
        for (index, params) in prepared.passes.iter().enumerate() {
            let (dispatch_width, dispatch_height) = if prepared.iir {
                // Pack 64 lines per 8x8 workgroup: width = ceil(lines / 8) ->
                // groups_x = ceil(lines / 64), groups_y = 1 (0% wasted groups).
                if index == 0 {
                    (height.div_ceil(8), 1)
                } else {
                    (width.div_ceil(8), 1)
                }
            } else {
                (width, height)
            };
            graph
                .dispatch(
                    kernel,
                    &[params, source, scratch, destination, &prepared.taps, origin],
                    dispatch_width,
                    dispatch_height,
                )
                .map_err(shell_error)?;
        }
        if let Some(combine) = &prepared.combine {
            graph
                .dispatch(
                    kernel,
                    &[
                        combine,
                        source,
                        scratch,
                        destination,
                        &prepared.taps,
                        origin,
                    ],
                    width,
                    height,
                )
                .map_err(shell_error)?;
        }
        Ok(())
    }

    fn execute_spatial_filter(
        &mut self,
        name: &'static str,
        stage: &PlannedStage,
        destination: Arc<GpuBuffer>,
        unsharp: bool,
    ) -> std::result::Result<(), ShellError> {
        let prepared = match name {
            "camera_lens_blur" => self.camera_lens_blur.clone(),
            "grain_blur" => self.grain_blur.clone(),
            "scanner_lens_blur" => self.scanner_lens_blur.clone(),
            "scanner_unsharp" => self.scanner_unsharp.clone(),
            other => {
                return Err(ShellError::Adapter(format!(
                    "unknown Balanced spatial filter stage {other}"
                )))
            }
        }
        .ok_or_else(|| ShellError::Adapter(format!("missing prepared {name} filter")))?;
        if unsharp != prepared.combine.is_some() {
            return Err(ShellError::Adapter(format!(
                "Balanced {name} filter combine preparation mismatch"
            )));
        }
        let source = self.input_canvas(stage.epoch)?;
        self.execute_prepared_filters(stage, &[prepared], source, destination)
    }

    fn execute_prepared_filters(
        &mut self,
        stage: &PlannedStage,
        filters: &[PreparedSpatialFilter],
        source: Arc<GpuBuffer>,
        destination: Arc<GpuBuffer>,
    ) -> std::result::Result<(), ShellError> {
        let scratch = required(self.input.clone(), "spatial filter scratch")?;
        let name = stage.contract.name;
        let kernel = self
            .kernels
            .get(name)
            .cloned()
            .ok_or_else(|| ShellError::Adapter(format!("missing {name} kernel")))?;
        let passes = filters
            .iter()
            .map(|filter| filter.passes.len() + usize::from(filter.combine.is_some()))
            .sum();
        if self.current_stripe.is_some() {
            if filters.iter().any(|filter| filter.iir) {
                return Err(ShellError::Adapter(format!(
                    "recursive {name} filter requires full lines"
                )));
            }
            let context = self.context.clone();
            let (dispatch_width, dispatch_height, tiles, origins, full_origin, striped) =
                self.active_dispatch_window_for_slot(stage.epoch)?;
            let graph = self.batch_graph(passes)?;
            for filter in filters {
                for params in filter.passes.iter().chain(filter.combine.iter()) {
                    dispatch_window_tiles(
                        graph,
                        &context,
                        &kernel,
                        &[params, &source, &scratch, &destination, &filter.taps],
                        dispatch_width,
                        dispatch_height,
                        stage,
                        &tiles,
                        &origins,
                        full_origin.as_ref(),
                        striped,
                    )?;
                }
            }
        } else {
            let origin = if let Some(mid) = self.midgray_origin.clone() {
                mid
            } else {
                required(self.tile_origin_views.first().cloned(), "first tile origin")?
            };
            let geometry = self.geometry;
            let graph = self.batch_graph(passes)?;
            for filter in filters {
                Self::dispatch_filter_into(
                    geometry,
                    &kernel,
                    filter,
                    &source,
                    &scratch,
                    &destination,
                    &origin,
                    graph,
                )?;
            }
        }
        Ok(())
    }

    fn execute_layered_grain(
        &mut self,
        stage: &PlannedStage,
        destination: Arc<GpuBuffer>,
    ) -> std::result::Result<(), ShellError> {
        let layered = required(self.layered_grain.clone(), "layered grain plan")?;
        let source = self.input_canvas(stage.epoch)?;
        let work_a = required(self.persistent_frame.clone(), "layered grain plane")?;
        // The uploaded frame is free after exposure/development; use it as the
        // summed layer accumulation plane instead of a second full-frame plane.
        let accumulated = required(self.input.clone(), "layered grain accumulation plane")?;
        let grain_kernel = self
            .kernels
            .get("grain")
            .cloned()
            .ok_or_else(|| ShellError::Adapter("missing layered grain kernel".to_string()))?;
        let filter_kernel = self.kernels.get("grain_layers_filter").cloned();
        let context = self.context.clone();
        let output_window = self.active_dispatch_window_for_slot(stage.epoch)?;
        // The preceding stage produced the complete dye-cloud support. Both
        // FIR passes then write the output window, since vertical runs first.
        let input_slot = stage
            .epoch
            .checked_sub(1)
            .unwrap_or(self.downstream_halos.len());
        let input_window = if stage.contract.finite_support_halo.unwrap_or(0) > 0 {
            Some(self.active_dispatch_window_for_slot(input_slot)?)
        } else {
            None
        };
        let dispatch =
            |graph: &mut ComputeGraph<'_>,
             kernel: &Kernel,
             bindings: &[&Arc<GpuBuffer>],
             (width, height, tiles, origins, origin, striped): &DispatchWindow| {
                dispatch_window_tiles(
                    graph,
                    &context,
                    kernel,
                    bindings,
                    *width,
                    *height,
                    stage,
                    tiles,
                    origins,
                    origin.as_ref(),
                    *striped,
                )
            };
        let grain_dispatch = |graph: &mut ComputeGraph<'_>, params, window| {
            dispatch(
                graph,
                &grain_kernel,
                &[
                    params,
                    &source,
                    &work_a,
                    &accumulated,
                    &destination,
                    &layered.layer_curves,
                    &layered.axes,
                ],
                window,
            )
        };
        for channel in 0..3 {
            let mut channel_ops = 3 + usize::from(channel == 2);
            for layer in 0..3 {
                if let Some(filter) = &layered.dye_filters[channel * 3 + layer] {
                    channel_ops += filter.passes.len() + 1;
                }
            }
            let graph = self.batch_graph(channel_ops)?;
            for layer in 0..3 {
                let index = channel * 3 + layer;
                let filter = layered.dye_filters[index].as_ref();
                let generate_window = filter.and(input_window.as_ref()).unwrap_or(&output_window);
                grain_dispatch(graph, &layered.generate[index], generate_window)?;
                if let Some(filter) = filter {
                    let filter_kernel = filter_kernel.as_ref().ok_or_else(|| {
                        ShellError::Adapter(
                            "layered grain dye filter has no prepared kernel".to_string(),
                        )
                    })?;
                    // Scalar 1-channel blur: A -> destination (scratch) -> A.
                    for params in &filter.passes {
                        dispatch(
                            graph,
                            filter_kernel,
                            &[params, &work_a, &destination, &work_a, &filter.taps],
                            &output_window,
                        )?;
                    }
                    grain_dispatch(graph, &layered.accumulate[index], &output_window)?;
                }
            }
            if channel == 2 {
                // OP_LAYER_FINISH evaluates microstructure inline when `micro_active != 0`.
                grain_dispatch(graph, &layered.finish, &output_window)?;
            }
            // Keep each submission bounded for mobile GPU watchdogs.
            self.maybe_flush_batch(false)?;
        }
        Ok(())
    }

    fn read_output(&mut self) -> Result<Vec<u8>> {
        let result = (|| {
            if let Some(graph) = self.batch.take() {
                if graph.operation_count() > 0 {
                    graph.finish()?;
                }
            }
            let output = self
                .readback
                .clone()
                .ok_or_else(|| Error::Internal("Balanced readback was not reserved".to_string()))?;
            let status = self.readback_status.clone().ok_or_else(|| {
                Error::Internal("Balanced status storage was not reserved".to_string())
            })?;
            output.invalidate_host_cache()?;
            let mut counters = [0u32; 4];
            status.read_raw(&mut counters)?;
            let expected = u32::try_from(self.geometry.pixels()).map_err(|_| {
                Error::Internal("Balanced output pixel count exceeds status width".to_string())
            })?;
            if counters[..3] != [expected; 3] || counters[3] != 0 {
                return Err(Error::Internal(format!(
                    "MobileBalanced invalid output status: coverage={}/{}/{}, expected {}, flags={}",
                    counters[0], counters[1], counters[2], expected, counters[3]
                )));
            }
            let mut rgb8 = std::mem::take(&mut self.host_output);
            if rgb8.len() != self.geometry.pixels() * 3 {
                return Err(Error::Internal(
                    "Balanced host RGB8 reservation has the wrong size".to_string(),
                ));
            }
            const CHUNK_WORDS: usize = 4096;
            let mut packed = [0u32; CHUNK_WORDS];
            for (chunk_index, destination) in rgb8.chunks_mut(CHUNK_WORDS * 3).enumerate() {
                let word_count = destination.len() / 3;
                let source = output.subview(
                    (chunk_index * CHUNK_WORDS * 4) as u64,
                    (word_count * 4) as u64,
                )?;
                source.read_raw(&mut packed[..word_count])?;
                for (pixel, bytes) in packed[..word_count]
                    .iter()
                    .zip(destination.as_chunks_mut::<3>().0)
                {
                    if pixel >> 24 != 0xff {
                        return Err(Error::Internal(
                            "MobileBalanced output contains an unwritten pixel sentinel"
                                .to_string(),
                        ));
                    }
                    let little_endian = pixel.to_le_bytes();
                    bytes.copy_from_slice(&little_endian[..3]);
                }
            }
            if self.context.generation().validity_epoch != 0 {
                return Err(Error::Internal(
                    "MobileBalanced device epoch was lost before output validation".to_string(),
                ));
            }
            Ok(rgb8)
        })();
        if result.is_err() {
            // Failed coverage, non-finite status, sentinel, or unreadable final
            // evidence all abandon trust in this device generation.
            self.context.invalidate_device();
        }
        result
    }
    fn active_dispatch_window_for_slot(
        &self,
        slot: usize,
    ) -> std::result::Result<DispatchWindow, ShellError> {
        if let Some(stripe) = self.current_stripe {
            if !self.stripe_stage_tiles.is_empty() {
                let stage_tiles = self
                    .stripe_stage_tiles
                    .get(stripe.index)
                    .and_then(|slots| slots.get(slot))
                    .cloned()
                    .ok_or_else(|| ShellError::Adapter("missing stripe stage tiles".to_string()))?;
                let stage_origins = self
                    .stripe_stage_origin_views
                    .get(stripe.index)
                    .and_then(|slots| slots.get(slot))
                    .cloned()
                    .ok_or_else(|| {
                        ShellError::Adapter("missing stripe stage origin views".to_string())
                    })?;
                let dispatch_height = stage_tiles
                    .first()
                    .map(|tile| tile.y1 - tile.y0)
                    .unwrap_or(0);
                let full_origin = stage_origins.first().cloned();
                return Ok((
                    self.geometry.width(),
                    dispatch_height,
                    stage_tiles,
                    stage_origins,
                    full_origin,
                    true,
                ));
            }
            let tiles = self
                .stripe_tiles
                .get(stripe.index)
                .cloned()
                .ok_or_else(|| ShellError::Adapter("missing stripe tiles".to_string()))?;
            let origins = self
                .stripe_origin_views
                .get(stripe.index)
                .cloned()
                .ok_or_else(|| ShellError::Adapter("missing stripe origin views".to_string()))?;
            let full_origin = origins.first().cloned();
            Ok((
                self.geometry.width(),
                stripe.height(),
                tiles,
                origins,
                full_origin,
                true,
            ))
        } else {
            let full_origin = self.tile_origin_views.first().cloned();
            Ok((
                self.geometry.width(),
                self.geometry.height(),
                self.tiles.clone(),
                self.tile_origin_views.clone(),
                full_origin,
                false,
            ))
        }
    }

    fn copy_sweep_rows(
        &mut self,
        source: (&Arc<GpuBuffer>, usize),
        destination: (&Arc<GpuBuffer>, usize),
        rows: usize,
        bytes_per_pixel: u64,
    ) -> std::result::Result<(), ShellError> {
        let row_bytes = self.geometry.width() as u64 * bytes_per_pixel;
        let bytes = rows as u64 * row_bytes;
        // These offset views are used only for VkBufferCopy (4-byte
        // alignment). Descriptor bindings always use the parent buffers.
        let source = source
            .0
            .subview(source.1 as u64 * row_bytes, bytes)
            .map_err(shell_error)?;
        let destination = destination
            .0
            .subview(destination.1 as u64 * row_bytes, bytes)
            .map_err(shell_error)?;
        self.batch_graph(1)?
            .copy(&source, &destination, bytes)
            .map_err(shell_error)
    }

    fn sweep_origin(&self, stripe: crate::execution::Stripe) -> Arc<GpuBuffer> {
        // The output slot is the disjoint core range, including the partial
        // last stripe. Its origin also records the local upload's first row.
        self.stripe_stage_origin_views[stripe.index][self.downstream_halos.len() - 1][0].clone()
    }

    #[allow(clippy::too_many_arguments)]
    fn sweep_forward(
        &mut self,
        stripe: crate::execution::Stripe,
        kernel: &Kernel,
        filter: &PreparedSpatialFilter,
        source: &Arc<GpuBuffer>,
        horizontal: &Arc<GpuBuffer>,
        destination: &Arc<GpuBuffer>,
        bytes_per_pixel: u64,
    ) -> std::result::Result<(), ShellError> {
        let work = required(self.sweep_work.clone(), "ordered sweep work")?;
        let origin = self.sweep_origin(stripe);
        self.batch_graph(1)?
            .dispatch(
                kernel,
                &[
                    &filter.stripe_passes[0],
                    source,
                    horizontal,
                    destination,
                    &filter.taps,
                    &origin,
                ],
                stripe.height().div_ceil(8),
                1,
            )
            .map_err(shell_error)?;
        self.copy_sweep_rows(
            (horizontal, stripe.y0 - stripe.input_y0),
            (&work, stripe.y0),
            stripe.height(),
            bytes_per_pixel,
        )?;
        let columns = self.geometry.width().div_ceil(8);
        self.batch_graph(1)?
            .dispatch(
                kernel,
                &[
                    &filter.stripe_passes[1],
                    source,
                    &work,
                    destination,
                    &filter.taps,
                    &origin,
                ],
                columns,
                1,
            )
            .map_err(shell_error)
    }

    fn sweep_reverse(
        &mut self,
        plan: &ExecutionPlan,
        kernel: &Kernel,
        filter: &PreparedSpatialFilter,
        destination: &Arc<GpuBuffer>,
    ) -> std::result::Result<(), ShellError> {
        let work = required(self.sweep_work.clone(), "ordered sweep work")?;
        let placeholder = required(self.input.clone(), "ordered sweep input")?;
        let columns = self.geometry.width().div_ceil(8);
        for &stripe in plan.stripes().iter().rev() {
            let origin = self.sweep_origin(stripe);
            self.batch_graph(1)?
                .dispatch(
                    kernel,
                    &[
                        &filter.stripe_passes[2],
                        &placeholder,
                        &work,
                        destination,
                        &filter.taps,
                        &origin,
                    ],
                    columns,
                    1,
                )
                .map_err(shell_error)?;
            self.maybe_flush_batch(false)?;
        }
        self.current_stripe = None;
        self.flush_batch()
    }

    fn build_striped_glare(&mut self, plan: &ExecutionPlan) -> std::result::Result<(), ShellError> {
        let filter = required(
            self.print_glare_filter.clone(),
            "recursive print glare filter",
        )?;
        let field = required(self.input.clone(), "print glare field")?;
        let horizontal = self.canvas(0)?;
        let placeholder = self.canvas(1)?;
        let field_params = self.print_glare_passes[0].clone();
        let glare_kernel = self.kernels["print_glare"].clone();
        let kernel = self.kernels["print_glare_filter"].clone();
        let stage = plan
            .stages()
            .iter()
            .find(|stage| stage.contract.name == "print_glare")
            .expect("planned print glare");
        let core_slot = plan.stages().len() - 1;
        let context = self.context.clone();
        for &stripe in plan.stripes() {
            // The stochastic field uses only the absolute pixel and the recipe
            // seed. It does not need a replay of the photographic prefix.
            self.current_stripe = Some(stripe);
            let (width, height, tiles, origins, origin, striped) =
                self.active_dispatch_window_for_slot(core_slot)?;
            let graph = self.batch_graph(1)?;
            dispatch_window_tiles(
                graph,
                &context,
                &glare_kernel,
                &[
                    &field_params,
                    &placeholder,
                    &field,
                    &horizontal,
                    &filter.taps,
                ],
                width,
                height,
                stage,
                &tiles,
                &origins,
                origin.as_ref(),
                striped,
            )?;
            self.sweep_forward(
                stripe,
                &kernel,
                &filter,
                &field,
                &horizontal,
                &placeholder,
                4,
            )?;
            self.maybe_flush_batch(false)?;
        }
        self.sweep_reverse(plan, &kernel, &filter, &placeholder)
    }

    fn build_striped_dir(
        &mut self,
        plan: &ExecutionPlan,
        gaussian: &PlannedStage,
    ) -> std::result::Result<(), ShellError> {
        let destination = required(self.sweep_dir_result.clone(), "ordered DIR result")?;
        let local = required(self.persistent_frame.clone(), "DIR stripe correction")?;
        let scratch = required(self.input.clone(), "DIR filter scratch")?;
        let source = self.canvas(required(self.develop_epoch, "develop epoch")?)?;
        let kernel = self.kernels["dir_gaussian"].clone();
        let context = self.context.clone();
        let core_slot = plan.stages().len() - 1;
        let first = required(self.dir_gaussian_filter.clone(), "DIR Gaussian filter")?;
        let filters = std::iter::once(first).chain(self.dir_tail_filters.clone());
        // Finish each fitted component before the next one accumulates. Both
        // FIR and IIR read the same raw correction, replayed with its halos.
        for (index, filter) in filters.enumerate() {
            for &stripe in plan.stripes() {
                self.begin_stripe(stripe)?;
                for (stage, result) in plan.stages()[..gaussian.epoch]
                    .iter()
                    .zip(plan.cross_epoch_results())
                {
                    self.execute(stage, result)?;
                }
                if filter.iir {
                    self.sweep_forward(
                        stripe,
                        &kernel,
                        &filter,
                        &source,
                        &scratch,
                        &destination,
                        12,
                    )?;
                } else {
                    let local_y = stripe.y0 - stripe.input_y0;
                    if index != 0 {
                        self.copy_sweep_rows(
                            (&destination, stripe.y0),
                            (&local, local_y),
                            stripe.height(),
                            12,
                        )?;
                    }
                    let (width, height, tiles, origins, origin, striped) =
                        self.active_dispatch_window_for_slot(core_slot)?;
                    let graph = self.batch_graph(2)?;
                    for pass in &filter.passes {
                        dispatch_window_tiles(
                            graph,
                            &context,
                            &kernel,
                            &[pass, &source, &scratch, &local, &filter.taps],
                            width,
                            height,
                            gaussian,
                            &tiles,
                            &origins,
                            origin.as_ref(),
                            striped,
                        )?;
                    }
                    self.copy_sweep_rows(
                        (&local, local_y),
                        (&destination, stripe.y0),
                        stripe.height(),
                        12,
                    )?;
                }
            }
            if filter.iir {
                self.sweep_reverse(plan, &kernel, &filter, &destination)?;
            }
        }
        self.current_stripe = None;
        self.flush_batch()
    }

    fn build_striped_diffusion_pyramid(
        &mut self,
        plan: &ExecutionPlan,
        stage: &crate::execution::PlannedStage,
    ) -> std::result::Result<(), ShellError> {
        let destination = self.canvas(stage.epoch)?;
        // Replay the photographic prefix at the original exposure
        // boundary. During the enlarger build any earlier diffusion pyramids
        // and canonical halation field are already complete and use the same
        // shaders and halos as the final stripe sweep.
        for stripe in plan.stripes() {
            self.begin_stripe(*stripe)?;
            for (prefix, result) in plan.stages()[..stage.epoch]
                .iter()
                .zip(plan.cross_epoch_results())
            {
                self.execute(prefix, result)?;
            }
            self.dispatch_diffusion(
                stage,
                destination.clone(),
                DiffusionPasses::MinifyStripe(*stripe),
            )?;
        }
        self.current_stripe = None;
        self.dispatch_diffusion(stage, destination, DiffusionPasses::FinishPyramid)?;
        self.flush_batch()?;
        Ok(())
    }

    fn run_striped_global_stats(&mut self) -> std::result::Result<(), ShellError> {
        if self.boost_state.is_none() {
            return Ok(());
        }
        let boost_init = required(
            self.boost_reduce_init_params.clone(),
            "boost reduce init params",
        )?;
        let boost_accum = required(
            self.boost_reduce_accum_params.clone(),
            "boost reduce accum params",
        )?;
        let boost_pass2 = required(
            self.boost_reduce_pass2_params.clone(),
            "boost pass-2 reduce params",
        )?;
        let boost_state = required(self.boost_state.clone(), "boost state")?;
        let boost_kernel = self.kernels["boost"].clone();
        let reduce_groups = self.boost_reduce_groups;
        let expose_params = required(self.base_frame.clone(), "base params")?;
        let expose_table = required(self.table.clone(), "profile table")?;
        let expose_kernel = self.kernels["expose"].clone();
        let input = required(self.input.clone(), "frame input")?;
        let init_origin = required(self.tile_origin_views.first().cloned(), "first tile origin")?;
        {
            let graph = self.batch_graph(1)?;
            graph
                .dispatch(
                    &boost_kernel,
                    &[&boost_init, &input, &input, &boost_state, &init_origin],
                    1,
                    1,
                )
                .map_err(shell_error)?;
        }
        let stripes = self.stripes.clone();
        for stripe in stripes {
            self.begin_stripe(stripe)?;
            let (dispatch_width, dispatch_height, tiles, origins, full_origin, striped) =
                self.active_dispatch_window_for_slot(0)?;
            let expose_stage = PlannedStage {
                epoch: 0,
                contract: StageContract::spectral("expose"),
                tiles: tiles.clone(),
            };
            let stripe_origin = required(full_origin.clone(), "stripe full origin")?;
            let context = self.context.clone();
            let graph = self.batch_graph(2)?;
            dispatch_window_tiles(
                graph,
                &context,
                &expose_kernel,
                &[&expose_params, &input, &expose_table, &input],
                dispatch_width,
                dispatch_height,
                &expose_stage,
                &tiles,
                &origins,
                full_origin.as_ref(),
                striped,
            )?;
            graph
                .dispatch(
                    &boost_kernel,
                    &[&boost_accum, &input, &input, &boost_state, &stripe_origin],
                    reduce_groups * 8,
                    1,
                )
                .map_err(shell_error)?;
            self.flush_batch()?;
        }
        {
            let graph = self.batch_graph(1)?;
            graph
                .dispatch(
                    &boost_kernel,
                    &[&boost_pass2, &input, &input, &boost_state, &init_origin],
                    1,
                    1,
                )
                .map_err(shell_error)?;
        }
        self.flush_batch()?;
        self.current_stripe = None;
        Ok(())
    }
}

impl ExecutionAdapter for VulkanAdapter {
    fn generation(&self) -> DeviceGeneration {
        self.context.generation()
    }

    fn facts(&self) -> DeviceFacts {
        DeviceFacts::from_context(&self.context)
    }

    fn reserve(
        &mut self,
        owner: &'static str,
        _bytes: u64,
    ) -> std::result::Result<u64, ShellError> {
        if self.actual_bytes.contains_key(owner) {
            return Err(ShellError::Adapter(format!(
                "duplicate Balanced resource reservation for {owner}"
            )));
        }
        let actual = match owner {
            "decoded_input" => (self.image.capacity() * std::mem::size_of::<f32>()) as u64,
            "prepared_recipe" => self.reserve_prepared()?,
            "frame_local_device" => self.reserve_frame_device()?,
            "host_conversion_scratch" => HOST_CONVERSION_SCRATCH_BYTES,
            "host_staging" => self.reserve_input()?,
            "final_readback" => self.reserve_readback()?,
            "finite_support_scratch" => self.reserve_spatial_scratch()?,
            "reduction_scratch" => self.reserve_reduction_scratch()?,
            "runtime_native_reserve" => 0,
            "schedule_metadata" => self.reserve_schedule_metadata()?,
            other => {
                return Err(ShellError::Adapter(format!(
                    "unknown Balanced resource owner {other}"
                )))
            }
        };
        self.actual_bytes.insert(owner, actual);
        Ok(actual)
    }

    fn prepare(&mut self, stage: &StageContract) -> std::result::Result<(), ShellError> {
        match stage.name {
            "sensor_chroma_denoise" => {
                let parameters = &self.recipe.parameters;
                let transfer_id =
                    super::layout::input_transfer_id(parameters).map_err(shell_error)?;
                let auto_mode = parameters.camera.sensor_denoise;
                let needs_estimate =
                    auto_mode && parameters.camera.sensor_denoise_noise_profile.is_none();
                let (noise_profile_a, noise_profile_b) = sensor_noise_profile_uniform(parameters);
                let common = SensorDenoiseParams {
                    width: self.geometry.width() as u32,
                    height: self.geometry.height() as u32,
                    operation: 0,
                    auto_mode: u32::from(auto_mode),
                    strength: parameters.camera.sensor_chroma_denoise as f32,
                    iso: if auto_mode {
                        parameters.camera.sensor_denoise_iso as f32
                    } else {
                        0.0
                    },
                    decode_input: u32::from(parameters.io.input_cctf_decoding),
                    transfer_id,
                    luma_weights: [0.2126, 0.7152, 0.0722, 0.0],
                    filters: [1.5, 0.03, 0.0, 0.0],
                    noise_profile_a,
                    noise_profile_b,
                };
                let (params, _bytes) = self.uniform(&common)?;
                self.chroma_denoise = Some(params);
                if needs_estimate {
                    let (estimate, _bytes) = self.uniform(&SensorDenoiseParams {
                        operation: 1,
                        ..common
                    })?;
                    self.chroma_denoise_estimate = Some(estimate);
                }
                self.kernels.insert(
                    "sensor_chroma_denoise",
                    self.context
                        .balanced_kernel(
                            "balanced-chroma-denoise",
                            balanced_spirv::CHROMA_DENOISE_SPV,
                            5,
                            [8, 8],
                        )
                        .map_err(shell_error)?,
                );
                if needs_estimate {
                    self.kernels.insert(
                        "sensor_denoise_estimate",
                        self.context
                            .balanced_kernel(
                                "balanced-sensor-denoise-estimate",
                                balanced_spirv::SENSOR_DENOISE_ESTIMATE_SPV,
                                5,
                                [8, 8],
                            )
                            .map_err(shell_error)?,
                    );
                }
                Ok(())
            }
            "sensor_luma_denoise" => {
                let parameters = &self.recipe.parameters;
                let transfer_id =
                    super::layout::input_transfer_id(parameters).map_err(shell_error)?;
                let (noise_profile_a, noise_profile_b) = sensor_noise_profile_uniform(parameters);
                let (params, _bytes) = self.uniform(&SensorDenoiseParams {
                    width: self.geometry.width() as u32,
                    height: self.geometry.height() as u32,
                    operation: 0,
                    auto_mode: 1,
                    strength: 0.0,
                    iso: parameters.camera.sensor_denoise_iso as f32,
                    decode_input: u32::from(parameters.io.input_cctf_decoding),
                    transfer_id,
                    luma_weights: [0.2126, 0.7152, 0.0722, 0.0],
                    filters: [0.0, 0.0, super::LUMA_DENOISE_RADIUS as f32, 0.0],
                    noise_profile_a,
                    noise_profile_b,
                })?;
                self.luma_denoise = Some(params);
                self.kernels.insert(
                    "sensor_luma_denoise",
                    self.context
                        .balanced_kernel(
                            "balanced-luma-denoise",
                            balanced_spirv::LUMA_DENOISE_SPV,
                            5,
                            [8, 8],
                        )
                        .map_err(shell_error)?,
                );
                Ok(())
            }
            "base" => self.prepare_base("base"),
            "expose" => self.prepare_base("expose"),
            "develop" => {
                self.kernels.insert(
                    "develop",
                    self.context
                        .balanced_kernel("balanced-base", balanced_spirv::BASE_SPV, 5, [8, 8])
                        .map_err(shell_error)?,
                );
                Ok(())
            }
            "dir_correction" | "develop_final" => {
                self.kernels.insert(
                    stage.name,
                    self.context
                        .balanced_kernel("balanced-dir", balanced_spirv::DIR_SPV, 8, [8, 8])
                        .map_err(shell_error)?,
                );
                Ok(())
            }
            "dir_gaussian" | "dir_tail" => {
                self.kernels.insert(
                    stage.name,
                    self.context
                        .balanced_kernel(
                            "balanced-spatial-filter",
                            balanced_spirv::SPATIAL_FILTER_SPV,
                            6,
                            [8, 8],
                        )
                        .map_err(shell_error)?,
                );
                Ok(())
            }
            "halation" => {
                self.kernels.insert(
                    "halation",
                    self.context
                        .balanced_kernel(
                            "balanced-halation",
                            balanced_spirv::HALATION_SPV,
                            7,
                            [8, 8],
                        )
                        .map_err(shell_error)?,
                );
                if self.halation_canonical.is_some() {
                    self.kernels.insert(
                        "halation_resample",
                        self.context
                            .balanced_kernel(
                                "balanced-halation-resample",
                                balanced_spirv::HALATION_RESAMPLE_SPV,
                                5,
                                [8, 8],
                            )
                            .map_err(shell_error)?,
                    );
                }
                Ok(())
            }
            "boost" => {
                self.kernels.insert(
                    "boost",
                    self.context
                        .balanced_kernel("balanced-boost", balanced_spirv::BOOST_SPV, 5, [8, 8])
                        .map_err(shell_error)?,
                );
                Ok(())
            }
            "camera_diffusion" | "enlarger_diffusion" => {
                self.kernels.insert(
                    stage.name,
                    self.context
                        .balanced_kernel(
                            "balanced-diffusion",
                            balanced_spirv::DIFFUSION_SPV,
                            6,
                            [8, 8],
                        )
                        .map_err(shell_error)?,
                );
                Ok(())
            }
            "grain" => {
                if self.recipe.parameters.film_render.grain.sublayers_active {
                    self.kernels.insert(
                        "grain",
                        self.context
                            .balanced_kernel(
                                "balanced-grain-layers",
                                balanced_spirv::GRAIN_LAYERS_SPV,
                                8,
                                [8, 8],
                            )
                            .map_err(shell_error)?,
                    );
                    self.kernels.insert(
                        "grain_layers_filter",
                        self.context
                            .balanced_kernel(
                                "balanced-spatial-filter",
                                balanced_spirv::SPATIAL_FILTER_SPV,
                                6,
                                [8, 8],
                            )
                            .map_err(shell_error)?,
                    );
                } else {
                    self.kernels.insert(
                        "grain",
                        self.context
                            .balanced_kernel("balanced-grain", balanced_spirv::GRAIN_SPV, 4, [8, 8])
                            .map_err(shell_error)?,
                    );
                }
                Ok(())
            }
            "camera_lens_blur" | "grain_blur" | "scanner_lens_blur" | "scanner_unsharp" => {
                self.kernels.insert(
                    stage.name,
                    self.context
                        .balanced_kernel(
                            "balanced-spatial-filter",
                            balanced_spirv::SPATIAL_FILTER_SPV,
                            6,
                            [8, 8],
                        )
                        .map_err(shell_error)?,
                );
                Ok(())
            }
            "print_glare" => {
                self.kernels.insert(
                    "print_glare",
                    self.context
                        .balanced_kernel(
                            "balanced-print-glare",
                            balanced_spirv::PRINT_GLARE_SPV,
                            6,
                            [8, 8],
                        )
                        .map_err(shell_error)?,
                );
                if self.print_glare_filter.is_some() {
                    self.kernels.insert(
                        "print_glare_filter",
                        self.context
                            .balanced_kernel(
                                "balanced-spatial-filter",
                                balanced_spirv::SPATIAL_FILTER_SPV,
                                6,
                                [8, 8],
                            )
                            .map_err(shell_error)?,
                    );
                }
                Ok(())
            }
            "print" | "print_expose" | "print_develop" => {
                self.kernels.insert(
                    stage.name,
                    self.context
                        .balanced_kernel("balanced-print", balanced_spirv::PRINT_SPV, 7, [8, 8])
                        .map_err(shell_error)?,
                );
                Ok(())
            }
            "scan" => {
                if self.tail_fusion != TailFusion::ScanTransformPack {
                    self.kernels.insert(
                        "scan",
                        self.context
                            .balanced_kernel("balanced-scan", balanced_spirv::SCAN_SPV, 8, [8, 8])
                            .map_err(shell_error)?,
                    );
                }
                Ok(())
            }
            "transform" => {
                if self.tail_fusion == TailFusion::None {
                    self.kernels.insert(
                        "transform",
                        self.context
                            .balanced_kernel(
                                "balanced-transform",
                                balanced_spirv::TRANSFORM_SPV,
                                5,
                                [8, 8],
                            )
                            .map_err(shell_error)?,
                    );
                }
                Ok(())
            }
            "output" => {
                match self.tail_fusion {
                    TailFusion::ScanTransformPack => {
                        self.kernels.insert(
                            "output",
                            self.context
                                .balanced_kernel(
                                    "balanced-scan-pack",
                                    balanced_spirv::SCAN_PACK_SPV,
                                    9,
                                    [8, 8],
                                )
                                .map_err(shell_error)?,
                        );
                    }
                    TailFusion::TransformPack => {
                        self.kernels.insert(
                            "output",
                            self.context
                                .balanced_kernel(
                                    "balanced-transform-pack",
                                    balanced_spirv::TRANSFORM_PACK_SPV,
                                    5,
                                    [8, 8],
                                )
                                .map_err(shell_error)?,
                        );
                    }
                    TailFusion::None => {
                        self.kernels.insert(
                            "output",
                            self.context
                                .balanced_kernel(
                                    "balanced-pack",
                                    balanced_spirv::PACK_SPV,
                                    5,
                                    [8, 8],
                                )
                                .map_err(shell_error)?,
                        );
                    }
                }
                Ok(())
            }
            other => Err(ShellError::Adapter(format!(
                "unsupported Balanced stage {other}"
            ))),
        }
    }

    fn prepare_striped_passes(
        &mut self,
        plan: &ExecutionPlan,
    ) -> std::result::Result<(), ShellError> {
        for stage in plan.stages() {
            match stage.contract.name {
                "camera_diffusion" | "enlarger_diffusion" => {
                    self.build_striped_diffusion_pyramid(plan, stage)?;
                }
                "halation" => {
                    self.run_striped_canonical_halation(plan)?;
                }
                "dir_gaussian" if self.sweep_dir_result.is_some() => {
                    self.build_striped_dir(plan, stage)?;
                }
                "print_glare" if self.print_glare_filter.is_some() => {
                    self.build_striped_glare(plan)?;
                }
                _ => {}
            }
        }
        Ok(())
    }

    fn begin_striped_execution(&mut self) -> std::result::Result<(), ShellError> {
        self.run_striped_global_stats()?;
        let dest = required(self.readback_rgb.clone(), "packed RGB output")?;
        let status = required(self.readback_status.clone(), "output status")?;
        status.write_raw(&[0u32; 4]).map_err(shell_error)?;
        let graph = self.batch_graph(1)?;
        graph.fill_nan(&dest).map_err(shell_error)?;
        Ok(())
    }

    fn begin_stripe(
        &mut self,
        stripe: crate::execution::Stripe,
    ) -> std::result::Result<(), ShellError> {
        self.flush_batch()?;
        self.current_stripe = Some(stripe);
        let input = required(self.input.clone(), "frame input")?;
        let row_floats = self.geometry.width() * 3;
        let start = stripe.input_y0 * row_floats;
        let end = stripe.input_y1 * row_floats;
        let slice = self
            .image
            .get(start..end)
            .ok_or_else(|| ShellError::Adapter("stripe input slice out of bounds".to_string()))?;
        let view = input
            .subview(0, (slice.len() * std::mem::size_of::<f32>()) as u64)
            .map_err(shell_error)?;
        view.write_raw(slice).map_err(shell_error)?;
        Ok(())
    }

    fn execute(
        &mut self,
        stage: &PlannedStage,
        result: &EpochImageResult,
    ) -> std::result::Result<(), ShellError> {
        let name = stage.contract.name;
        if result.producer_epoch != stage.epoch || result.domain != stage.contract.output_domain {
            return Err(ShellError::InvalidPlanResult(format!(
                "Balanced {name} received a mismatched epoch result"
            )));
        }
        let destination = if name == "output" {
            if result.consumer != ResultConsumer::FinalReadback {
                return Err(ShellError::InvalidPlanResult(
                    "packed output must be consumed by final readback".to_string(),
                ));
            }
            required(self.readback_rgb.clone(), "packed RGB output")?
        } else {
            if result.consumer != ResultConsumer::Stage(stage.epoch + 1) {
                return Err(ShellError::InvalidPlanResult(format!(
                    "Balanced {name} canvas has no planned following-stage consumer"
                )));
            }
            self.canvas(stage.epoch)?
        };
        let execution = match name {
            "sensor_chroma_denoise" => {
                let params = required(self.chroma_denoise.clone(), "chroma denoise params")?;
                let input = required(self.input.clone(), "frame input")?;
                let state = required(self.sensor_denoise_state.clone(), "sensor denoise state")?;
                let estimate = self.chroma_denoise_estimate.clone();
                let chroma_kernel = self.kernels["sensor_chroma_denoise"].clone();
                let estimate_kernel = self.kernels.get("sensor_denoise_estimate").cloned();
                let context = self.context.clone();
                let (dispatch_width, dispatch_height, tiles, origins, full_origin, striped) =
                    self.active_dispatch_window_for_slot(stage.epoch)?;
                let is_full_frame = !striped;
                let graph =
                    self.batch_graph(1 + usize::from(is_full_frame && estimate.is_some()))?;
                if is_full_frame {
                    if let Some(estimate) = estimate {
                        let origin = required(origins.first().cloned(), "first tile origin")?;
                        let kernel = estimate_kernel.ok_or_else(|| {
                            ShellError::Adapter(
                                "missing sensor_denoise_estimate kernel".to_string(),
                            )
                        })?;
                        graph
                            .dispatch(
                                &kernel,
                                &[&estimate, &input, &destination, &state, &origin],
                                1,
                                1,
                            )
                            .map_err(shell_error)?;
                    }
                }
                dispatch_window_tiles(
                    graph,
                    &context,
                    &chroma_kernel,
                    &[&params, &input, &destination, &state],
                    dispatch_width,
                    dispatch_height,
                    stage,
                    &tiles,
                    &origins,
                    full_origin.as_ref(),
                    striped,
                )
            }
            "sensor_luma_denoise" => {
                let params = required(self.luma_denoise.clone(), "luma denoise params")?;
                let input = self.input_canvas(stage.epoch)?;
                let state = required(self.sensor_denoise_state.clone(), "sensor denoise state")?;
                let kernel = self.kernels["sensor_luma_denoise"].clone();
                let context = self.context.clone();
                let (dispatch_width, dispatch_height, tiles, origins, full_origin, striped) =
                    self.active_dispatch_window_for_slot(stage.epoch)?;
                let graph = self.batch_graph(1)?;
                dispatch_window_tiles(
                    graph,
                    &context,
                    &kernel,
                    &[&params, &input, &destination, &state],
                    dispatch_width,
                    dispatch_height,
                    stage,
                    &tiles,
                    &origins,
                    full_origin.as_ref(),
                    striped,
                )
            }
            "base" | "expose" => {
                let params = required(self.base_frame.clone(), "base params")?;
                let input = if stage.epoch == 0 {
                    required(self.input.clone(), "frame input")?
                } else {
                    self.input_canvas(stage.epoch)?
                };
                let table = required(self.table.clone(), "profile table")?;
                let kernel = self.kernels[name].clone();
                let context = self.context.clone();
                let (dispatch_width, dispatch_height, tiles, origins, full_origin, striped) =
                    self.active_dispatch_window_for_slot(stage.epoch)?;
                let graph = self.batch_graph(1)?;
                dispatch_window_tiles(
                    graph,
                    &context,
                    &kernel,
                    &[&params, &input, &table, &destination],
                    dispatch_width,
                    dispatch_height,
                    stage,
                    &tiles,
                    &origins,
                    full_origin.as_ref(),
                    striped,
                )
            }
            "boost" => {
                let apply = required(self.boost_apply_params.clone(), "boost apply params")?;
                let state = required(self.boost_state.clone(), "boost state")?;
                let input = self.input_canvas(stage.epoch)?;
                let kernel = self.kernels["boost"].clone();
                let context = self.context.clone();
                let (dispatch_width, dispatch_height, tiles, origins, full_origin, striped) =
                    self.active_dispatch_window_for_slot(stage.epoch)?;
                if striped {
                    let graph = self.batch_graph(1)?;
                    dispatch_window_tiles(
                        graph,
                        &context,
                        &kernel,
                        &[&apply, &input, &destination, &state],
                        dispatch_width,
                        dispatch_height,
                        stage,
                        &tiles,
                        &origins,
                        full_origin.as_ref(),
                        striped,
                    )
                } else {
                    let pass1 = required(
                        self.boost_reduce_pass1_params.clone(),
                        "boost pass-1 reduce params",
                    )?;
                    let pass2 = required(
                        self.boost_reduce_pass2_params.clone(),
                        "boost pass-2 reduce params",
                    )?;
                    let reduce_groups = self.boost_reduce_groups;
                    let origin = required(full_origin.clone(), "full-frame origin")?;
                    let graph = self.batch_graph(3)?;
                    graph
                        .dispatch(
                            &kernel,
                            &[&pass1, &input, &destination, &state, &origin],
                            reduce_groups * 8,
                            1,
                        )
                        .map_err(shell_error)?;
                    graph
                        .dispatch(
                            &kernel,
                            &[&pass2, &input, &destination, &state, &origin],
                            1,
                            1,
                        )
                        .map_err(shell_error)?;
                    dispatch_window_tiles(
                        graph,
                        &context,
                        &kernel,
                        &[&apply, &input, &destination, &state],
                        dispatch_width,
                        dispatch_height,
                        stage,
                        &tiles,
                        &origins,
                        full_origin.as_ref(),
                        striped,
                    )
                }
            }
            "develop" => {
                let params = required(self.base_develop.clone(), "develop params")?;
                let input = self.input_canvas(stage.epoch)?;
                let table = required(self.table.clone(), "profile table")?;
                let kernel = self.kernels["develop"].clone();
                let context = self.context.clone();
                let (dispatch_width, dispatch_height, tiles, origins, full_origin, striped) =
                    self.active_dispatch_window_for_slot(stage.epoch)?;
                let graph = self.batch_graph(1)?;
                dispatch_window_tiles(
                    graph,
                    &context,
                    &kernel,
                    &[&params, &input, &table, &destination],
                    dispatch_width,
                    dispatch_height,
                    stage,
                    &tiles,
                    &origins,
                    full_origin.as_ref(),
                    striped,
                )
            }
            "dir_correction" => {
                let params = required(self.dir_correction_params.clone(), "DIR correction params")?;
                let correction = self.input_canvas(stage.epoch)?;
                let table = required(self.table.clone(), "profile table")?;
                let pre_dir = required(self.dir_pre_curves.clone(), "DIR pre-DIR curves")?;
                let kernel = self.kernels["dir_correction"].clone();
                let context = self.context.clone();
                let (dispatch_width, dispatch_height, tiles, origins, full_origin, striped) =
                    self.active_dispatch_window_for_slot(stage.epoch)?;
                let graph = self.batch_graph(1)?;
                dispatch_window_tiles(
                    graph,
                    &context,
                    &kernel,
                    &[
                        &params,
                        &correction,
                        &table,
                        &pre_dir,
                        &correction,
                        &correction,
                        &correction,
                    ],
                    dispatch_width,
                    dispatch_height,
                    stage,
                    &tiles,
                    &origins,
                    full_origin.as_ref(),
                    striped,
                )
            }
            "dir_gaussian" | "dir_tail" if self.sweep_dir_result.is_some() => Ok(()),
            "dir_gaussian" | "dir_tail" => {
                // Correction replaces the initial density in place. Both
                // filters read those rows without touching the exposure canvas.
                let develop_epoch = required(self.develop_epoch, "develop epoch")?;
                let source = self.canvas(develop_epoch)?;
                let destination = required(self.persistent_frame.clone(), "DIR correction plane")?;
                let filters = if name == "dir_gaussian" {
                    vec![required(
                        self.dir_gaussian_filter.clone(),
                        "DIR Gaussian filter",
                    )?]
                } else {
                    self.dir_tail_filters.clone()
                };
                if filters.is_empty() {
                    return Err(ShellError::Adapter(
                        "DIR tail stage has no fitted filters".to_string(),
                    ));
                }
                self.execute_prepared_filters(stage, &filters, source, destination)
            }
            "develop_final" => {
                let params = required(self.dir_final_params.clone(), "DIR final params")?;
                let develop_epoch = required(self.develop_epoch, "develop epoch")?;
                let exposure_epoch = develop_epoch.checked_sub(1).ok_or_else(|| {
                    ShellError::Adapter("DIR develop has no exposure producer".to_string())
                })?;
                // Final development can write in place over either source:
                // each invocation reads its own exposure and correction first.
                let exposure = self.canvas(exposure_epoch)?;
                let raw = self.canvas(develop_epoch)?;
                let table = required(self.table.clone(), "profile table")?;
                let pre_dir = required(self.dir_pre_curves.clone(), "DIR pre-DIR curves")?;
                let diffusion = self.dir.as_ref().is_some_and(DirPlan::has_diffusion);
                let correction = if diffusion {
                    required(self.persistent_frame.clone(), "DIR correction plane")?
                } else {
                    raw.clone()
                };
                if let (Some(stripe), Some(result)) =
                    (self.current_stripe, self.sweep_dir_result.clone())
                {
                    let halo = self.downstream_halos[stage.epoch];
                    let y0 = stripe.y0.saturating_sub(halo);
                    let y1 = (stripe.y1 + halo).min(self.geometry.height());
                    self.copy_sweep_rows(
                        (&result, y0),
                        (&correction, y0 - stripe.input_y0),
                        y1 - y0,
                        12,
                    )?;
                }
                let kernel = self.kernels["develop_final"].clone();
                let context = self.context.clone();
                let (dispatch_width, dispatch_height, tiles, origins, full_origin, striped) =
                    self.active_dispatch_window_for_slot(stage.epoch)?;
                let graph = self.batch_graph(1)?;
                dispatch_window_tiles(
                    graph,
                    &context,
                    &kernel,
                    &[
                        &params,
                        &exposure,
                        &table,
                        &pre_dir,
                        &correction,
                        &destination,
                        &raw,
                    ],
                    dispatch_width,
                    dispatch_height,
                    stage,
                    &tiles,
                    &origins,
                    full_origin.as_ref(),
                    striped,
                )
            }
            "halation" => {
                if self.halation_canonical_prepared.is_some() {
                    self.execute_canonical_halation(stage, destination)
                } else {
                    let fit = required(self.halation_fit.clone(), "halation fit")?;
                    let input = self.input_canvas(stage.epoch)?;
                    if self.halation_passes.is_empty() {
                        self.copy_halation_input(&input, &destination)
                    } else {
                        let scratch = required(self.input.clone(), "halation axis scratch")?;
                        let taps = required(self.halation_taps.clone(), "halation taps")?;
                        let (width, height, _, _, origin, _) =
                            self.active_dispatch_window_for_slot(stage.epoch - 1)?;
                        let origin = required(origin, "halation source origin")?;
                        let kernel = self.kernels["halation"].clone();
                        let passes = self.halation_passes.clone();
                        let graph = self.batch_graph(passes.len())?;
                        Self::dispatch_halation_sequence(
                            &kernel,
                            graph,
                            &fit,
                            &passes,
                            &taps,
                            &input,
                            &scratch,
                            &destination,
                            width,
                            height,
                            &origin,
                        )
                    }
                }
            }
            "camera_diffusion" | "enlarger_diffusion" => {
                self.execute_diffusion(name, stage, destination)
            }
            "camera_lens_blur" | "grain_blur" | "scanner_lens_blur" => {
                self.execute_spatial_filter(name, stage, destination, false)
            }
            "scanner_unsharp" => self.execute_spatial_filter(name, stage, destination, true),
            "grain" => {
                if self.layered_grain.is_some() {
                    self.execute_layered_grain(stage, destination)
                } else {
                    let params = required(self.grain.clone(), "grain params")?;
                    let input = self.input_canvas(stage.epoch)?;
                    let kernel = self.kernels["grain"].clone();
                    let context = self.context.clone();
                    let (dispatch_width, dispatch_height, tiles, origins, full_origin, striped) =
                        self.active_dispatch_window_for_slot(stage.epoch)?;
                    let graph = self.batch_graph(1)?;
                    dispatch_window_tiles(
                        graph,
                        &context,
                        &kernel,
                        &[&params, &input, &destination],
                        dispatch_width,
                        dispatch_height,
                        stage,
                        &tiles,
                        &origins,
                        full_origin.as_ref(),
                        striped,
                    )
                }
            }
            "print_glare" => {
                let source = self.input_canvas(stage.epoch)?;
                let scratch = required(self.input.clone(), "print glare scratch")?;
                let origin =
                    required(self.tile_origin_views.first().cloned(), "first tile origin")?;
                let width = self.geometry.width();
                let height = self.geometry.height();
                let glare_kernel = self.kernels["print_glare"].clone();
                let passes = self.print_glare_passes.clone();
                if let Some(filter) = self.print_glare_filter.clone() {
                    if let Some(stripe) = self.current_stripe {
                        let work = required(self.sweep_work.clone(), "ordered print glare field")?;
                        let halo = self.downstream_halos[stage.epoch];
                        let y0 = stripe.y0.saturating_sub(halo);
                        let y1 = (stripe.y1 + halo).min(height);
                        self.copy_sweep_rows(
                            (&work, y0),
                            (&scratch, y0 - stripe.input_y0),
                            y1 - y0,
                            4,
                        )?;
                        let context = self.context.clone();
                        let (width, height, tiles, origins, origin, striped) =
                            self.active_dispatch_window_for_slot(stage.epoch)?;
                        return dispatch_window_tiles(
                            self.batch_graph(1)?,
                            &context,
                            &glare_kernel,
                            &[&passes[1], &source, &destination, &scratch, &filter.taps],
                            width,
                            height,
                            stage,
                            &tiles,
                            &origins,
                            origin.as_ref(),
                            striped,
                        );
                    }
                    if passes.len() != 2 {
                        return Err(ShellError::Adapter(
                            "Balanced IIR print glare requires field and add passes".to_string(),
                        ));
                    }
                    let filter_kernel = self.kernels["print_glare_filter"].clone();
                    let graph = self.batch_graph(4)?;
                    // 1. Scalar glare field -> `scratch`
                    graph
                        .dispatch(
                            &glare_kernel,
                            &[
                                &passes[0],
                                &source,
                                &scratch,
                                &scratch,
                                &filter.taps,
                                &origin,
                            ],
                            width,
                            height,
                        )
                        .map_err(shell_error)?;
                    // 2. Scalar horizontal IIR: `scratch` -> `destination`
                    graph
                        .dispatch(
                            &filter_kernel,
                            &[
                                &filter.passes[0],
                                &scratch,
                                &destination,
                                &scratch,
                                &filter.taps,
                                &origin,
                            ],
                            height.div_ceil(8),
                            1,
                        )
                        .map_err(shell_error)?;
                    // 3. Scalar vertical IIR: `destination` -> `scratch`
                    graph
                        .dispatch(
                            &filter_kernel,
                            &[
                                &filter.passes[1],
                                &destination,
                                &destination,
                                &scratch,
                                &filter.taps,
                                &origin,
                            ],
                            width.div_ceil(8),
                            1,
                        )
                        .map_err(shell_error)?;
                    // 4. Add scalar `scratch` to RGB `source` -> RGB `destination`
                    graph
                        .dispatch(
                            &glare_kernel,
                            &[
                                &passes[1],
                                &source,
                                &destination,
                                &scratch,
                                &filter.taps,
                                &origin,
                            ],
                            width,
                            height,
                        )
                        .map_err(shell_error)?;
                    Ok(())
                } else {
                    if passes.len() != 3 {
                        return Err(ShellError::Adapter(
                            "Balanced print glare requires three prepared passes".to_string(),
                        ));
                    }
                    let taps = required(self.print_glare_taps.clone(), "print glare taps")?;
                    if self.current_stripe.is_some() {
                        let context = self.context.clone();
                        let (
                            field_w,
                            field_h,
                            field_tiles,
                            field_origins,
                            field_full_origin,
                            striped,
                        ) = self.active_dispatch_window_for_slot(self.downstream_halos.len())?;
                        let (out_w, out_h, out_tiles, out_origins, out_full_origin, _) =
                            self.active_dispatch_window_for_slot(stage.epoch)?;
                        let graph = self.batch_graph(3)?;
                        dispatch_window_tiles(
                            graph,
                            &context,
                            &glare_kernel,
                            &[&passes[0], &source, &destination, &scratch, &taps],
                            field_w,
                            field_h,
                            stage,
                            &field_tiles,
                            &field_origins,
                            field_full_origin.as_ref(),
                            striped,
                        )?;
                        dispatch_window_tiles(
                            graph,
                            &context,
                            &glare_kernel,
                            &[&passes[1], &destination, &scratch, &scratch, &taps],
                            out_w,
                            out_h,
                            stage,
                            &out_tiles,
                            &out_origins,
                            out_full_origin.as_ref(),
                            striped,
                        )?;
                        dispatch_window_tiles(
                            graph,
                            &context,
                            &glare_kernel,
                            &[&passes[2], &source, &destination, &scratch, &taps],
                            out_w,
                            out_h,
                            stage,
                            &out_tiles,
                            &out_origins,
                            out_full_origin.as_ref(),
                            striped,
                        )
                    } else {
                        let graph = self.batch_graph(3)?;
                        graph
                            .dispatch(
                                &glare_kernel,
                                &[&passes[0], &source, &destination, &scratch, &taps, &origin],
                                width,
                                height,
                            )
                            .map_err(shell_error)?;
                        graph
                            .dispatch(
                                &glare_kernel,
                                &[&passes[1], &destination, &scratch, &scratch, &taps, &origin],
                                width,
                                height,
                            )
                            .map_err(shell_error)?;
                        graph
                            .dispatch(
                                &glare_kernel,
                                &[&passes[2], &source, &destination, &scratch, &taps, &origin],
                                width,
                                height,
                            )
                            .map_err(shell_error)?;
                        Ok(())
                    }
                }
            }
            "print" | "print_expose" | "print_develop" => {
                let params = match name {
                    "print" => required(self.output.clone(), "print params")?,
                    "print_expose" => required(self.output_expose.clone(), "print expose params")?,
                    _ => required(self.output_develop.clone(), "print develop params")?,
                };
                let input = self.input_canvas(stage.epoch)?;
                let table = required(self.table.clone(), "profile table")?;
                let midgray = required(self.mid_density.clone(), "midgray result")?;
                let status = required(self.readback_status.clone(), "print status")?;
                let kernel = self.kernels[name].clone();
                let context = self.context.clone();
                let (dispatch_width, dispatch_height, tiles, origins, full_origin, striped) =
                    self.active_dispatch_window_for_slot(stage.epoch)?;
                let graph = self.batch_graph(1)?;
                dispatch_window_tiles(
                    graph,
                    &context,
                    &kernel,
                    &[&params, &input, &table, &midgray, &destination, &status],
                    dispatch_width,
                    dispatch_height,
                    stage,
                    &tiles,
                    &origins,
                    full_origin.as_ref(),
                    striped,
                )
            }
            "scan" => {
                if self.tail_fusion == TailFusion::ScanTransformPack {
                    self.fused_tail_input = Some(self.input_canvas(stage.epoch)?);
                    Ok(())
                } else {
                    let params = required(self.scan.clone(), "spectrum params")?;
                    let input = self.input_canvas(stage.epoch)?;
                    let densities = required(self.scan_densities.clone(), "scanner densities")?;
                    let base = required(self.scan_base.clone(), "scanner base")?;
                    let illuminant = required(self.scan_illuminant.clone(), "scanner illuminant")?;
                    let response = required(self.scan_response.clone(), "scanner responses")?;
                    let kernel = self.kernels["scan"].clone();
                    let context = self.context.clone();
                    let (dispatch_width, dispatch_height, tiles, origins, full_origin, striped) =
                        self.active_dispatch_window_for_slot(stage.epoch)?;
                    let graph = self.batch_graph(1)?;
                    dispatch_window_tiles(
                        graph,
                        &context,
                        &kernel,
                        &[
                            &params,
                            &input,
                            &densities,
                            &base,
                            &illuminant,
                            &response,
                            &destination,
                        ],
                        dispatch_width,
                        dispatch_height,
                        stage,
                        &tiles,
                        &origins,
                        full_origin.as_ref(),
                        striped,
                    )
                }
            }
            "transform" => match self.tail_fusion {
                TailFusion::ScanTransformPack => Ok(()),
                TailFusion::TransformPack => {
                    self.fused_tail_input = Some(self.input_canvas(stage.epoch)?);
                    Ok(())
                }
                TailFusion::None => {
                    let params = required(self.transform.clone(), "output transform params")?;
                    let input = self.input_canvas(stage.epoch)?;
                    let cmax = required(self.cmax.clone(), "output transform placeholder")?;
                    let kernel = self.kernels["transform"].clone();
                    let context = self.context.clone();
                    let (dispatch_width, dispatch_height, tiles, origins, full_origin, striped) =
                        self.active_dispatch_window_for_slot(stage.epoch)?;
                    let graph = self.batch_graph(1)?;
                    dispatch_window_tiles(
                        graph,
                        &context,
                        &kernel,
                        &[&params, &input, &destination, &cmax],
                        dispatch_width,
                        dispatch_height,
                        stage,
                        &tiles,
                        &origins,
                        full_origin.as_ref(),
                        striped,
                    )
                }
            },
            "output" => {
                let status = required(self.readback_status.clone(), "output status")?;
                let kernel = self.kernels["output"].clone();
                let context = self.context.clone();
                let (dispatch_width, dispatch_height, tiles, origins, full_origin, striped) =
                    self.active_dispatch_window_for_slot(stage.epoch)?;
                let sentinel_fill = !striped;
                match self.tail_fusion {
                    TailFusion::ScanTransformPack => {
                        let params = required(self.scan_pack.clone(), "fused scan-pack params")?;
                        let input = required(self.fused_tail_input.take(), "fused scan input")?;
                        let densities = required(self.scan_densities.clone(), "scanner densities")?;
                        let base = required(self.scan_base.clone(), "scanner base")?;
                        let illuminant =
                            required(self.scan_illuminant.clone(), "scanner illuminant")?;
                        let response = required(self.scan_response.clone(), "scanner responses")?;
                        let graph = self.batch_graph(1 + usize::from(sentinel_fill))?;
                        if sentinel_fill {
                            graph.fill_nan(&destination).map_err(shell_error)?;
                        }
                        dispatch_window_tiles(
                            graph,
                            &context,
                            &kernel,
                            &[
                                &params,
                                &input,
                                &densities,
                                &base,
                                &illuminant,
                                &response,
                                &destination,
                                &status,
                            ],
                            dispatch_width,
                            dispatch_height,
                            stage,
                            &tiles,
                            &origins,
                            full_origin.as_ref(),
                            striped,
                        )
                    }
                    TailFusion::TransformPack => {
                        let params =
                            required(self.transform_pack.clone(), "fused transform-pack params")?;
                        let input =
                            required(self.fused_tail_input.take(), "fused transform input")?;
                        let graph = self.batch_graph(1 + usize::from(sentinel_fill))?;
                        if sentinel_fill {
                            graph.fill_nan(&destination).map_err(shell_error)?;
                        }
                        dispatch_window_tiles(
                            graph,
                            &context,
                            &kernel,
                            &[&params, &input, &destination, &status],
                            dispatch_width,
                            dispatch_height,
                            stage,
                            &tiles,
                            &origins,
                            full_origin.as_ref(),
                            striped,
                        )
                    }
                    TailFusion::None => {
                        let params = required(self.pack.clone(), "pack params")?;
                        let input = self.input_canvas(stage.epoch)?;
                        let graph = self.batch_graph(1 + usize::from(sentinel_fill))?;
                        if sentinel_fill {
                            graph.fill_nan(&destination).map_err(shell_error)?;
                        }
                        dispatch_window_tiles(
                            graph,
                            &context,
                            &kernel,
                            &[&params, &input, &destination, &status],
                            dispatch_width,
                            dispatch_height,
                            stage,
                            &tiles,
                            &origins,
                            full_origin.as_ref(),
                            striped,
                        )
                    }
                }
            }
            other => Err(ShellError::Adapter(format!(
                "unsupported Balanced stage execution {other}"
            ))),
        };
        execution?;
        let heavy_boundary = matches!(
            name,
            "camera_diffusion" | "halation" | "dir_tail" | "enlarger_diffusion" | "output"
        ) || (name == "grain" && self.layered_grain.is_some());
        self.maybe_flush_batch(heavy_boundary)
    }

    fn reserved_bytes(&self, owner: &'static str) -> Option<u64> {
        self.actual_bytes.get(owner).copied()
    }

    fn rollback(&mut self) {
        self.batch = None;
        self.uniform_arena = None;
        self.kernels.clear();
        self.buffers.clear();
        self.actual_bytes.clear();
        self.base_frame = None;
        self.base_develop = None;
        self.base_setup = None;
        self.chroma_denoise = None;
        self.chroma_denoise_estimate = None;
        self.luma_denoise = None;
        self.sensor_denoise_state = None;
        self.halation_fit = None;
        self.halation_canonical_prepared = None;
        self.halation_taps = None;
        self.halation_passes = Vec::new();
        self.boost_reduce_pass1_params = None;
        self.boost_reduce_pass2_params = None;
        self.boost_reduce_init_params = None;
        self.boost_reduce_accum_params = None;
        self.boost_apply_params = None;
        self.boost_state = None;
        self.camera_diffusion = None;
        self.enlarger_diffusion = None;
        self.diffusion_scratch.clear();
        self.diffusion_dst_slab = None;
        self.enlarger_diffusion_dst_slab = None;
        self.dir = None;
        self.dir_correction_params = None;
        self.dir_final_params = None;
        self.dir_pre_curves = None;
        self.dir_gaussian_filter = None;
        self.dir_tail_filters.clear();
        self.persistent_frame = None;
        self.sweep_work = None;
        self.sweep_dir_result = None;
        self.grain = None;
        self.layered_grain = None;
        self.camera_lens_blur = None;
        self.grain_blur = None;
        self.scanner_lens_blur = None;
        self.scanner_unsharp = None;
        self.print_glare_filter = None;
        self.print_glare_passes.clear();
        self.print_glare_taps = None;
        self.output = None;
        self.output_expose = None;
        self.output_develop = None;
        self.scan = None;
        self.transform = None;
        self.pack = None;
        self.scan_pack = None;
        self.transform_pack = None;
        self.fused_tail_input = None;
        self.scan_densities = None;
        self.scan_base = None;
        self.scan_illuminant = None;
        self.scan_response = None;
        self.cmax = None;
        self.table = None;
        self.mid_input = None;
        self.mid_raw = None;
        self.mid_density = None;
        self.input = None;
        self.canvases = [None, None];
        self.tile_origin_buffer = None;
        self.tile_origin_views = Vec::new();
        self.full_frame_origin = None;
        self.midgray_origin = None;
        self.current_stripe = None;
        self.stripe_tiles.clear();
        self.stripe_origin_views.clear();
        self.stripe_stage_tiles.clear();
        self.stripe_stage_origin_views.clear();
        self.stripe_full_origins.clear();
        self.image = Vec::new();
        self.readback = None;
        self.readback_rgb = None;
        self.readback_status = None;
        self.host_output = Vec::new();
        self.base_prepared = false;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[allow(clippy::too_many_arguments)]
    fn spatial_differential(
        label: &str,
        context: Arc<GpuContext>,
        parameters: &spektrafilm::RuntimePhotoParams,
        input: &RgbImage,
        seed: u64,
        mean_limit: f64,
        p99_limit: u8,
        maximum_limit: u8,
    ) -> BalancedOutput {
        let expected = crate::reference::unified::simulate(
            &context,
            input,
            spektrafilm::runtime::params_builder::digest_params(parameters),
        )
        .unwrap();
        let first = simulate(context.clone(), input.clone(), parameters, seed).unwrap();
        let second = simulate(context, input.clone(), parameters, seed).unwrap();
        assert_eq!(first.rgb8, second.rgb8, "{label}: cache/repetition drift");
        let reference: Vec<u8> = expected
            .data
            .iter()
            .map(|value| (value.clamp(0.0, 1.0) * 255.0).round() as u8)
            .collect();
        for channel in 0..3 {
            let mut differences = first
                .rgb8
                .iter()
                .zip(&reference)
                .skip(channel)
                .step_by(3)
                .map(|(actual, expected)| actual.abs_diff(*expected))
                .collect::<Vec<_>>();
            let mean = differences
                .iter()
                .map(|value| f64::from(*value))
                .sum::<f64>()
                / differences.len() as f64;
            let maximum = differences.iter().copied().max().unwrap_or(0);
            differences.sort_unstable();
            let p99 = differences[(differences.len() - 1) * 99 / 100];
            eprintln!("{label} channel {channel}: mean={mean}, p99={p99}, max={maximum}");
            assert!(mean <= mean_limit, "{label} channel {channel} mean {mean}");
            assert!(p99 <= p99_limit, "{label} channel {channel} p99 {p99}");
            assert!(
                maximum <= maximum_limit,
                "{label} channel {channel} maximum {maximum}"
            );
        }
        first
    }

    #[test]
    fn fitted_halation_precedes_development_for_negative_and_positive_film() {
        let Some(context) = GpuContext::new().map(Arc::new) else {
            return;
        };
        let input = RgbImage::from_fn(257, 129, |x, y| {
            let edge: f64 = if ((x / 7) + (y / 11)) % 2 == 0 {
                0.025
            } else {
                0.72
            };
            let highlight: f64 = if (24..36).contains(&x) && (37..49).contains(&y) {
                5.0
            } else {
                0.0
            };
            [
                (0.12 + edge + highlight).min(8.0),
                (0.10 + 0.8 * edge + 0.7 * highlight).min(8.0),
                (0.08 + 0.55 * edge + 0.4 * highlight).min(8.0),
            ]
        });
        for (label, mut parameters, stages) in [
            ("negative halation", super::super::halation_fixture(), 7),
            (
                "positive halation",
                super::super::positive_halation_fixture(),
                6,
            ),
        ] {
            parameters.film_render.grain.active = false;
            parameters.camera.film_format_mm = 3.5;
            let mut control = parameters.clone();
            control.film_render.halation.scatter_amount = 0.0;
            control.film_render.halation.halation_amount = 0.0;
            spatial_differential(
                "zero-effect split control",
                context.clone(),
                &control,
                &input,
                19,
                0.01,
                0,
                1,
            );
            let mut scatter_only = parameters.clone();
            scatter_only.film_render.halation.halation_amount = 0.0;
            spatial_differential(
                "scatter-only diagnostic",
                context.clone(),
                &scatter_only,
                &input,
                19,
                100.0,
                255,
                255,
            );
            let mut bounce_only = parameters.clone();
            bounce_only.film_render.halation.scatter_amount = 0.0;
            spatial_differential(
                "bounce-only diagnostic",
                context.clone(),
                &bounce_only,
                &input,
                19,
                100.0,
                255,
                255,
            );
            let output =
                spatial_differential(label, context.clone(), &parameters, &input, 19, 0.5, 4, 32);
            assert_eq!(output.report.executed_stages, stages);
        }
    }

    #[test]
    fn print_glare_field_blur_and_xyz_add_match_the_reference_path() {
        let Some(context) = GpuContext::new().map(Arc::new) else {
            return;
        };
        let input = RgbImage::from_fn(97, 65, |x, y| {
            let checker = if ((x / 5) + (y / 7)) % 2 == 0 {
                0.08
            } else {
                0.55
            };
            let ramp = (x as f64) / 96.0 * 0.3;
            [
                (0.02 + checker + ramp).min(1.2),
                (0.03 + 0.8 * checker + ramp).min(1.2),
                (0.01 + 0.6 * checker + 0.5 * ramp).min(1.2),
            ]
        });
        let mut parameters = super::super::glare_fixture();
        // Clear the digest switch that would zero the stored blur, then keep
        // every other spatial stage off so the comparison isolates glare.
        parameters.debug.deactivate_spatial_effects = false;
        parameters.film_render.halation.active = false;
        parameters.film_render.grain.active = false;
        parameters.camera.diffusion_filter.active = false;
        parameters.enlarger.diffusion_filter.active = false;
        parameters.camera.lens_blur_um = 0.0;
        parameters.enlarger.lens_blur = 0.0;
        parameters.scanner.lens_blur = 0.0;
        parameters.scanner.unsharp_mask = [0.0, 0.0];
        {
            let mut probe = parameters.clone();
            probe.print_render.glare.active = false;
            simulate(context.clone(), input.clone(), &probe, 0).expect("no-glare control");
        }
        for (blur, roughness) in [
            (0.0, 0.7),
            (0.5, 0.7),
            (2.0, 0.7),
            (3.0, 0.7),
            (4.5, 0.7),
            (0.5, 0.0),
        ] {
            parameters.print_render.glare.blur = blur;
            parameters.print_render.glare.roughness = roughness;
            let output = spatial_differential(
                &format!("print glare blur {blur} roughness {roughness}"),
                context.clone(),
                &parameters,
                &input,
                0,
                0.01,
                0,
                2,
            );
            assert_eq!(output.report.executed_stages, 6);
            assert_eq!(
                output.report.stage_names,
                vec![
                    "base",
                    "print",
                    "scan",
                    "print_glare",
                    "transform",
                    "output"
                ]
            );
        }

        // Print glare only adds light; the exact percent-zero control must not
        // even plan the stage.
        parameters.print_render.glare.blur = 0.5;
        parameters.print_render.glare.roughness = 0.7;
        let with_glare = simulate(context.clone(), input.clone(), &parameters, 0).unwrap();
        parameters.print_render.glare.percent = 0.0;
        let control = simulate(context, input.clone(), &parameters, 0).unwrap();
        assert!(!control.report.stage_names.contains(&"print_glare"));
        let luma = |rgb: &[u8]| {
            rgb.chunks(3)
                .map(|pixel| {
                    0.2126 * f64::from(pixel[0])
                        + 0.7152 * f64::from(pixel[1])
                        + 0.0722 * f64::from(pixel[2])
                })
                .sum::<f64>()
                / (rgb.len() / 3) as f64
        };
        assert!(luma(&with_glare.rgb8) > luma(&control.rgb8));
    }

    #[test]
    fn print_curve_morph_scanner_calibration_and_uv_ir_match_reference() {
        let Some(context) = GpuContext::new().map(Arc::new) else {
            return;
        };
        let input = RgbImage::from_fn(97, 65, |x, y| {
            let checker = if ((x / 5) + (y / 7)) % 2 == 0 {
                0.06
            } else {
                0.48
            };
            let ramp = (x as f64) / 96.0 * 0.35;
            [
                (0.02 + checker + ramp).min(1.2),
                (0.03 + 0.8 * checker + ramp).min(1.2),
                (0.01 + 0.6 * checker + 0.5 * ramp).min(1.2),
            ]
        });
        let mut morph = super::super::vertical_fixture();
        morph.film_render.grain.active = false;
        morph.print_render.density_curves_morph.active = true;
        morph.print_render.density_curves_morph.gamma_factor = 1.12;
        morph.print_render.density_curves_morph.gamma_factor_fast = 1.05;
        morph.print_render.density_curves_morph.gamma_factor_slow = 0.92;
        morph.print_render.density_curves_morph.gamma_factor_red = 1.04;
        morph.print_render.density_curves_morph.gamma_factor_green = 0.98;
        morph.print_render.density_curves_morph.gamma_factor_blue = 1.07;
        morph.print_render.density_curves_morph.developer_exhaustion = 0.35;
        spatial_differential(
            "print curve morph",
            context.clone(),
            &morph,
            &input,
            3,
            0.5,
            3,
            24,
        );

        let mut calibration = super::super::vertical_fixture();
        calibration.film_render.grain.active = false;
        calibration.scanner.black_correction = true;
        calibration.scanner.white_correction = true;
        calibration.scanner.black_level = 0.02;
        calibration.scanner.white_level = 0.97;
        spatial_differential(
            "negative scanner calibration",
            context.clone(),
            &calibration,
            &input,
            3,
            0.6,
            3,
            24,
        );

        let mut positive = super::super::positive_fixture();
        positive.film_render.grain.active = false;
        positive.scanner.white_correction = true;
        positive.scanner.black_correction = true;
        positive.scanner.black_level = 0.015;
        positive.scanner.white_level = 0.96;
        spatial_differential(
            "positive scanner calibration",
            context.clone(),
            &positive,
            &input,
            3,
            0.6,
            3,
            24,
        );

        for (label, uv, ir) in [
            ("ir filter", [0.0, 410.0, 8.0], [0.5, 675.0, 15.0]),
            ("uv filter", [0.35, 420.0, 10.0], [0.0, 675.0, 15.0]),
        ] {
            let mut filtered = super::super::vertical_fixture();
            filtered.film_render.grain.active = false;
            filtered.camera.filter_uv = uv;
            filtered.camera.filter_ir = ir;
            spatial_differential(label, context.clone(), &filtered, &input, 3, 0.5, 3, 24);
        }
    }

    #[test]
    fn lens_blur_and_scanner_sharpening_match_reference_across_sigma() {
        let Some(context) = GpuContext::new().map(Arc::new) else {
            return;
        };
        let input = RgbImage::from_fn(97, 65, |x, y| {
            let checker = if ((x / 4) + (y / 6)) % 2 == 0 {
                0.04
            } else {
                0.62
            };
            [
                checker + (x as f64) / 96.0 * 0.25,
                0.8 * checker + (y as f64) / 64.0 * 0.2,
                0.6 * checker + 0.15,
            ]
        });
        let isolate = |parameters: &mut spektrafilm::RuntimePhotoParams| {
            parameters.debug.deactivate_spatial_effects = false;
            parameters.film_render.halation.active = false;
            parameters.camera.diffusion_filter.active = false;
            parameters.enlarger.diffusion_filter.active = false;
            parameters.film_render.grain.active = false;
            parameters.print_render.glare.active = false;
        };

        let mut camera = super::super::vertical_fixture();
        isolate(&mut camera);
        camera.camera.film_format_mm = 3.5;
        for (label, blur_um) in [
            ("camera lens blur small sigma", 12.0),
            ("camera lens blur across the old 3 px boundary", 130.0),
        ] {
            camera.camera.lens_blur_um = blur_um;
            spatial_differential(label, context.clone(), &camera, &input, 5, 0.5, 3, 24);
        }

        let mut scanner = super::super::vertical_fixture();
        isolate(&mut scanner);
        for (label, blur, unsharp) in [
            ("scanner lens blur small sigma", 20.0, [0.0, 0.0]),
            (
                "scanner lens blur across the old 3 px boundary",
                85.0,
                [0.0, 0.0],
            ),
            ("scanner unsharp", 0.0, [10.0, 0.4]),
            ("scanner blur and unsharp", 20.0, [10.0, 0.4]),
        ] {
            scanner.scanner.lens_blur = blur;
            scanner.scanner.unsharp_mask = unsharp;
            spatial_differential(label, context.clone(), &scanner, &input, 5, 0.5, 3, 24);
        }

        let mut positive = super::super::positive_fixture();
        isolate(&mut positive);
        positive.scanner.lens_blur = 20.0;
        positive.scanner.unsharp_mask = [10.0, 0.35];
        spatial_differential(
            "positive scanner blur and unsharp",
            context.clone(),
            &positive,
            &input,
            5,
            0.5,
            3,
            24,
        );
    }

    #[test]
    fn print_glare_shader_applies_a_constant_field_to_log_xyz() {
        let Some(context) = GpuContext::new().map(Arc::new) else {
            return;
        };
        const WIDTH: usize = 9;
        const HEIGHT: usize = 7;
        let pixels = WIDTH * HEIGHT;
        let source_log = (0..pixels)
            .flat_map(|index| {
                let value = 0.2 + 0.6 * (index as f32 / pixels as f32);
                [value.log10(), (value * 0.5).log10(), (value * 0.25).log10()]
            })
            .collect::<Vec<f32>>();
        let storage = |bytes: u64| {
            Arc::new(
                context
                    .buffer(bytes, vk::BufferUsageFlags::STORAGE_BUFFER)
                    .unwrap(),
            )
        };
        let source = storage((pixels * 12) as u64);
        source.write_raw(&source_log).unwrap();
        let destination = storage((pixels * 12) as u64);
        destination.write_raw(&vec![f32::NAN; pixels * 3]).unwrap();
        let scratch = storage((pixels * 12) as u64);
        scratch.write_raw(&vec![f32::NAN; pixels * 3]).unwrap();
        let taps = storage(80);
        let mut kernel_taps = [0.0f32; 20];
        kernel_taps[0] = 1.0;
        taps.write_raw(&kernel_taps).unwrap();
        let origin = storage(256);
        origin.write_raw(&[0u32, 0u32]).unwrap();
        let illuminant = [0.95047f32, 1.0, 1.08883];
        let mut uniforms = Vec::new();
        for operation in 0..3u32 {
            let params = PrintGlareParams {
                width: WIDTH as u32,
                height: HEIGHT as u32,
                radius: 0,
                operation,
                seed_lo: 0,
                seed_hi: 0,
                percent: 0.5,
                roughness: 0.0,
                illuminant_xyz: [illuminant[0], illuminant[1], illuminant[2], 0.0],
            };
            let uniform = Arc::new(
                context
                    .buffer(48, vk::BufferUsageFlags::UNIFORM_BUFFER)
                    .unwrap(),
            );
            uniform.write_raw(std::slice::from_ref(&params)).unwrap();
            uniforms.push(uniform);
        }
        let kernel =
            Kernel::new(&context, "balanced-print-glare-test", PRINT_GLARE_SHADER, 6).unwrap();
        let mut graph = ComputeGraph::new(&context, 3).unwrap();
        graph
            .dispatch(
                &kernel,
                &[
                    &uniforms[0],
                    &source,
                    &destination,
                    &scratch,
                    &taps,
                    &origin,
                ],
                WIDTH,
                HEIGHT,
            )
            .unwrap();
        graph
            .dispatch(
                &kernel,
                &[
                    &uniforms[1],
                    &destination,
                    &scratch,
                    &scratch,
                    &taps,
                    &origin,
                ],
                WIDTH,
                HEIGHT,
            )
            .unwrap();
        graph
            .dispatch(
                &kernel,
                &[
                    &uniforms[2],
                    &source,
                    &destination,
                    &scratch,
                    &taps,
                    &origin,
                ],
                WIDTH,
                HEIGHT,
            )
            .unwrap();
        graph.finish().unwrap();
        let mut actual = vec![0.0f64; pixels * 3];
        destination.read_f32_as_f64(&mut actual).unwrap();
        for pixel in 0..pixels {
            for channel in 0..3 {
                let linear = 10f64.powf(f64::from(source_log[pixel * 3 + channel]));
                let expected = (linear + 0.5 / 100.0 * f64::from(illuminant[channel])).log10();
                let difference = (actual[pixel * 3 + channel] - expected).abs();
                assert!(
                    difference < 1.0e-5,
                    "pixel {pixel} channel {channel}: {} vs {expected}",
                    actual[pixel * 3 + channel]
                );
            }
        }
    }

    #[test]
    fn print_table_matches_the_reference_curve_builder() {
        let Some(context) = GpuContext::new() else {
            return;
        };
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
        let parameters = super::super::vertical_fixture();
        let model = &parameters.print.data.density_curves_model;
        let host = super::super::layout::tables(&parameters).unwrap();
        let uniform = Arc::new(
            context
                .buffer(48, vk::BufferUsageFlags::UNIFORM_BUFFER)
                .unwrap(),
        );
        uniform
            .write(&PrintCurveParams {
                point_count: 256,
                layer_count: 3,
                ..Default::default()
            })
            .unwrap();
        let upload = |values: &[f64]| {
            let buffer = Arc::new(
                context
                    .buffer(
                        (values.len() * 4) as u64,
                        vk::BufferUsageFlags::STORAGE_BUFFER,
                    )
                    .unwrap(),
            );
            buffer.write_f32_from_f64(values).unwrap();
            buffer
        };
        let centers = upload(&model.centers.concat());
        let amplitudes = upload(&model.amplitudes.concat());
        let sigmas = upload(&model.sigmas.concat());
        let exposures = upload(&parameters.print.data.log_exposure);
        let axes = Arc::new(
            context
                .buffer(256 * 3 * 4, vk::BufferUsageFlags::STORAGE_BUFFER)
                .unwrap(),
        );
        let curves = Arc::new(
            context
                .buffer(256 * 3 * 4, vk::BufferUsageFlags::STORAGE_BUFFER)
                .unwrap(),
        );
        let source = concat!(
            include_str!("../../reference/numeric.wgsl"),
            "\n",
            include_str!("../../reference/printing_curves.wgsl")
        );
        let kernel =
            Kernel::new_conforming(&context, "reference-print-curves-test", source, 7).unwrap();
        let mut graph = ComputeGraph::new(&context, 1).unwrap();
        graph
            .dispatch(
                &kernel,
                &[
                    &uniform,
                    &centers,
                    &amplitudes,
                    &sigmas,
                    &exposures,
                    &axes,
                    &curves,
                ],
                256,
                3,
            )
            .unwrap();
        graph.finish().unwrap();
        let actual = &host.values[host.layout.offsets[9] as usize..];
        let mut reference = vec![0.0f32; 256 * 3];
        curves.read_f32(&mut reference).unwrap();
        for channel in 0..3 {
            for point in 0..256 {
                let index = channel * 256 + point;
                let table_value = actual[index];
                let difference = (table_value - reference[index]).abs();
                if difference > 0.005 {
                    eprintln!(
                        "curve table channel {channel} point {point}: host={table_value} reference={}",
                        reference[index]
                    );
                }
                assert!(difference < 0.005, "channel {channel} point {point}");
            }
        }
    }

    #[test]
    fn persistent_plane_reservations_at_certified_budget() {
        use sha2::{Digest, Sha256};

        let Some(context) = GpuContext::new().map(Arc::new) else {
            return;
        };
        let device = DeviceFacts::from_context(&context);
        let geometry = FrameGeometry::new(131, 65).unwrap();
        let input = RgbImage::from_fn(geometry.width(), geometry.height(), |x, y| {
            [0.04 + x as f64 / 250.0, 0.03 + y as f64 / 150.0, 0.25]
        });
        let seed = 42;
        let grain = super::super::layered_grain_fixture();
        let spatial = super::super::dir_fixture(false, true);
        let pointwise = super::super::dir_fixture(false, false);
        let inactive = {
            let mut params = super::super::dir_fixture(false, false);
            params.film_render.dir_couplers.active = false;
            params
        };
        let combine = |mut params: spektrafilm::RuntimePhotoParams| {
            params.film_render.grain = grain.film_render.grain.clone();
            params
        };
        let cases = [
            ("grain", grain.clone(), 238_420, 239_104),
            ("spatial DIR", spatial.clone(), 306_540, 307_200),
            ("spatial DIR and grain", combine(spatial), 306_540, 307_200),
            ("nonspatial DIR", pointwise.clone(), 204_360, 204_800),
            (
                "nonspatial DIR and grain",
                combine(pointwise),
                238_420,
                239_104,
            ),
            ("inactive DIR", inactive.clone(), 0, 0),
            (
                "inactive DIR and grain",
                combine(inactive),
                238_420,
                239_104,
            ),
        ];
        for (label, params, logical_frame, certified_frame) in cases {
            let recipe = BalancedRecipe::new(&params).unwrap();
            let plan_at = |budget| {
                recipe.plan_for_input_with_override(
                    geometry,
                    device,
                    crate::execution::ResourceBudget::native_working_set(budget),
                    seed,
                    crate::execution::FrameInputMemory::UnspecifiedSource,
                    crate::execution::ScheduleOverride::ForceFullFrame,
                )
            };
            let roomy = plan_at(512 * 1024 * 1024).unwrap();
            let required = roomy.certificate().total_predicted_bytes;
            let before = GpuContext::completed_submissions();
            let rejected = plan_at(required - 1).unwrap_err().to_string();
            assert!(
                rejected.contains(&format!("needs {required} bytes")),
                "{label}: {rejected}"
            );
            assert_eq!(GpuContext::completed_submissions(), before, "{label}");
            let plan = plan_at(required).unwrap();
            assert_eq!(
                plan.certificate().owner_bytes["frame_local_device"],
                certified_frame,
                "{label}"
            );
            let adapter =
                VulkanAdapter::new(context.clone(), recipe, input.clone(), &plan, seed).unwrap();
            let mut shell = crate::execution::ExecutionShell::bind(adapter, &plan).unwrap();
            let preparation = shell.prepare_stages().unwrap();
            let actual_frame = preparation.resources.actual_bytes["frame_local_device"];
            assert!(
                (logical_frame..=certified_frame).contains(&actual_frame),
                "{label}: {actual_frame}"
            );
            let report = shell.execute_stages().unwrap();
            let output = shell.adapter_mut().read_output().unwrap();
            assert_eq!(output.len(), geometry.pixels() * 3);
            for channel in 0..3 {
                assert!(
                    output
                        .iter()
                        .skip(channel)
                        .step_by(3)
                        .any(|value| *value > 0),
                    "{label}"
                );
            }
            eprintln!(
                "{label} {}x{}: seed {seed}, stages {:?}, plan {}, total {required}, frame predicted {}, observed {}, RGB8 {:x}",
                geometry.width(),
                geometry.height(),
                report.stage_names,
                report.plan_id,
                report.resources.predicted_bytes["frame_local_device"],
                actual_frame,
                Sha256::digest(&output),
            );
        }
    }

    #[test]
    fn persistent_plane_3072_evidence() {
        use sha2::{Digest, Sha256};

        let Some(context) = GpuContext::new().map(Arc::new) else {
            return;
        };
        let device = DeviceFacts::from_context(&context);
        let geometry = FrameGeometry::new(3072, 2304).unwrap();
        let input = RgbImage::from_fn(geometry.width(), geometry.height(), |x, y| {
            [0.04 + x as f64 / 6_000.0, 0.03 + y as f64 / 5_000.0, 0.25]
        });
        let seed = 42;
        let grain = super::super::layered_grain_fixture();
        let spatial = super::super::dir_fixture(false, true);
        let pointwise = super::super::dir_fixture(false, false);
        let inactive = {
            let mut params = super::super::dir_fixture(false, false);
            params.film_render.dir_couplers.active = false;
            params
        };
        let combine = |mut params: spektrafilm::RuntimePhotoParams| {
            params.film_render.grain = grain.film_render.grain.clone();
            params
        };
        let cases = [
            ("grain", grain.clone(), 198_180_864u64, 198_180_864u64),
            ("spatial DIR", spatial.clone(), 254_803_968, 254_803_968),
            (
                "spatial DIR and grain",
                combine(spatial),
                254_803_968,
                254_803_968,
            ),
            (
                "nonspatial DIR",
                pointwise.clone(),
                169_869_312,
                169_869_312,
            ),
            (
                "nonspatial DIR and grain",
                combine(pointwise),
                198_180_864,
                198_180_864,
            ),
            ("inactive DIR", inactive.clone(), 0, 0),
            (
                "inactive DIR and grain",
                combine(inactive),
                198_180_864,
                198_180_864,
            ),
        ];
        for (label, params, logical_frame, certified_frame) in cases {
            let recipe = BalancedRecipe::new(&params).unwrap();
            let plan_at = |budget| {
                recipe.plan_for_input_with_override(
                    geometry,
                    device,
                    crate::execution::ResourceBudget::native_working_set(budget),
                    seed,
                    crate::execution::FrameInputMemory::UnspecifiedSource,
                    crate::execution::ScheduleOverride::ForceFullFrame,
                )
            };
            let roomy = plan_at(512 * 1024 * 1024).unwrap();
            let required = roomy.certificate().total_predicted_bytes;
            let before = GpuContext::completed_submissions();
            let rejected = plan_at(required - 1).unwrap_err().to_string();
            assert!(
                rejected.contains(&format!("needs {required} bytes")),
                "{label}: {rejected}"
            );
            assert_eq!(GpuContext::completed_submissions(), before, "{label}");
            let plan = plan_at(required).unwrap();
            assert_eq!(
                plan.certificate().owner_bytes["frame_local_device"],
                certified_frame,
                "{label}"
            );
            let adapter =
                VulkanAdapter::new(context.clone(), recipe, input.clone(), &plan, seed).unwrap();
            let mut shell = crate::execution::ExecutionShell::bind(adapter, &plan).unwrap();
            let preparation = shell.prepare_stages().unwrap();
            let actual_frame = preparation.resources.actual_bytes["frame_local_device"];
            assert!(
                (logical_frame..=certified_frame).contains(&actual_frame),
                "{label}: {actual_frame}"
            );
            let report = shell.execute_stages().unwrap();
            let output = shell.adapter_mut().read_output().unwrap();
            assert_eq!(output.len(), geometry.pixels() * 3);
            for channel in 0..3 {
                assert!(
                    output
                        .iter()
                        .skip(channel)
                        .step_by(3)
                        .any(|value| *value > 0),
                    "{label}"
                );
            }
            eprintln!(
                "{label} {}x{}: seed {seed}, stages {:?}, plan {}, total {required}, frame predicted {}, observed {}, RGB8 {:x}",
                geometry.width(),
                geometry.height(),
                report.stage_names,
                report.plan_id,
                report.resources.predicted_bytes["frame_local_device"],
                actual_frame,
                Sha256::digest(&output),
            );
        }
    }

    #[test]
    fn bounded_device_buffer_rejects_under_certified_alignment() {
        let Some(context) = GpuContext::new().map(Arc::new) else {
            return;
        };
        let before = GpuContext::completed_submissions();
        let error = context
            .bounded_device_buffer(1024, vk::BufferUsageFlags::STORAGE_BUFFER, 1)
            .err()
            .expect("buffer needing more than certified alignment must reject");
        assert!(
            error.to_string().contains("certified for 1"),
            "unexpected error: {error}"
        );
        assert_eq!(GpuContext::completed_submissions(), before);
    }

    #[test]
    fn odd_fixed_rgb_input_produces_checked_output_and_real_allocations() {
        let Some(context) = GpuContext::new().map(Arc::new) else {
            return;
        };
        let mut parameters = super::super::vertical_fixture();
        parameters.film_render.grain.active = false;
        parameters.enlarger.normalize_print_exposure = false;
        parameters.enlarger.print_exposure_compensation = false;
        let input = RgbImage::from_fn(19, 13, |x, y| {
            let u = x as f64 / 18.0;
            let v = y as f64 / 12.0;
            [0.04 + 0.7 * u, 0.03 + 0.65 * v, 0.02 + 0.55 * (u + v) / 2.0]
        });
        let expected = crate::reference::unified::simulate(
            &context,
            &input,
            spektrafilm::runtime::params_builder::digest_params(&parameters),
        )
        .unwrap();
        let first = simulate(context.clone(), input.clone(), &parameters, 0).unwrap();
        let direct = input.data.iter().map(|value| *value as f32).collect();
        let second = simulate_f32(context, 19, 13, direct, &parameters, 0).unwrap();
        assert_eq!(
            second.report.resources.predicted_bytes["decoded_input"],
            19 * 13 * 12
        );
        assert_eq!(first.rgb8, second.rgb8);
        assert_eq!((first.width, first.height), (19, 13));
        assert_eq!(first.report.executed_stages, 5);
        assert_eq!(first.report.resources.actual_bytes["frame_local_device"], 0);
        assert!(
            first.report.resources.actual_bytes["host_staging"] >= 19 * 13 * 3 * 4,
            "the shared upload must be a real full-frame buffer"
        );
        assert_eq!(
            first.report.resources.actual_bytes["decoded_input"],
            19 * 13 * 3 * 4
        );
        assert!(first.report.resources.actual_bytes["host_staging"] >= 19 * 13 * 3 * 4);
        assert!(
            first.report.resources.actual_bytes["final_readback"] >= 19 * 13 * 4 + 16 + 19 * 13 * 3
        );
        assert!(first.report.resources.actual_bytes["schedule_metadata"] > 0);
        assert_eq!(
            first.report.resources.actual_bytes["host_conversion_scratch"],
            HOST_CONVERSION_SCRATCH_BYTES
        );
        for channel in 0..3 {
            assert!(first
                .rgb8
                .iter()
                .skip(channel)
                .step_by(3)
                .any(|value| *value > 0));
        }
        for (index, (actual, expected)) in first.rgb8.iter().zip(&expected.data).enumerate() {
            let expected_byte = (expected.clamp(0.0, 1.0) * 255.0).round() as u8;
            assert_eq!(
                *actual, expected_byte,
                "packed RGB8 mismatch at component {index}"
            );
        }
    }

    #[test]
    fn positive_fixed_rgb_input_scans_film_directly_without_print_preparation() {
        let Some(context) = GpuContext::new().map(Arc::new) else {
            return;
        };
        let mut parameters = super::super::positive_fixture();
        parameters.film_render.grain.active = false;
        let input = RgbImage::from_fn(19, 13, |x, y| {
            let u = x as f64 / 18.0;
            let v = y as f64 / 12.0;
            [0.04 + 0.7 * u, 0.03 + 0.65 * v, 0.02 + 0.55 * (u + v) / 2.0]
        });
        let expected = crate::reference::unified::simulate(
            &context,
            &input,
            spektrafilm::runtime::params_builder::digest_params(&parameters),
        )
        .unwrap();
        let first = simulate(context.clone(), input.clone(), &parameters, 0).unwrap();
        let second = simulate(context, input, &parameters, 0).unwrap();
        assert_eq!(first.rgb8, second.rgb8);
        assert_eq!((first.width, first.height), (19, 13));
        assert_eq!(first.report.executed_stages, 4);
        for channel in 0..3 {
            assert!(first
                .rgb8
                .iter()
                .skip(channel)
                .step_by(3)
                .any(|value| *value > 0));
        }
        for (index, (actual, expected)) in first.rgb8.iter().zip(&expected.data).enumerate() {
            let expected_byte = (expected.clamp(0.0, 1.0) * 255.0).round() as i16;
            assert!(
                (i16::from(*actual) - expected_byte).abs() <= 1,
                "positive film-scan RGB8 mismatch at component {index}: {} versus {expected_byte}",
                *actual
            );
        }
    }

    #[test]
    fn monochrome_negative_and_reversal_match_the_reference_on_2302() {
        let Some(context) = GpuContext::new().map(Arc::new) else {
            return;
        };
        let input = RgbImage::from_fn(37, 25, |x, y| {
            let u = x as f64 / 36.0;
            let v = y as f64 / 24.0;
            [0.06 + 0.72 * u, 0.05 + 0.68 * v, 0.04 + 0.6 * (u + v) / 2.0]
        });
        for (film, positive) in [
            ("ilford_hp5_plus", false),
            ("kodak_doublex", false),
            ("kodak_trix", true),
        ] {
            let parameters = super::super::monochrome_fixture(film);
            assert_eq!(parameters.io.scan_film, positive, "{film}");
            let expected = crate::reference::unified::simulate(
                &context,
                &input,
                spektrafilm::runtime::params_builder::digest_params(&parameters),
            )
            .unwrap();
            let first = simulate(context.clone(), input.clone(), &parameters, 3).unwrap();
            let second = simulate(context.clone(), input.clone(), &parameters, 3).unwrap();
            assert_eq!(first.rgb8, second.rgb8, "{film} determinism");
            for (index, (actual, expected)) in first.rgb8.iter().zip(&expected.data).enumerate() {
                let expected_byte = (expected.clamp(0.0, 1.0) * 255.0).round() as i16;
                assert!(
                    (i16::from(*actual) - expected_byte).abs() <= 3,
                    "{film} RGB8 mismatch at component {index}: {} versus {expected_byte}",
                    *actual
                );
            }
            for (pixel, bytes) in first.rgb8.chunks_exact(3).enumerate() {
                let min = bytes.iter().copied().min().unwrap();
                let max = bytes.iter().copied().max().unwrap();
                assert!(
                    max - min <= 1,
                    "{film} pixel {pixel} is not neutral: {bytes:?}"
                );
            }
        }
    }

    #[test]
    fn monochrome_print_lattice_uses_the_exact_axis_search() {
        let color =
            super::super::bounded_test_parameters("kodak_portra_400", "kodak_portra_endura");
        assert!(super::super::layout::print_lattice_is_uniform(
            &color.print.data.log_exposure
        ));
        let monochrome = super::super::monochrome_fixture("kodak_doublex");
        assert!(!super::super::layout::print_lattice_is_uniform(
            &monochrome.print.data.log_exposure
        ));
        let tables = super::super::layout::tables(&color).unwrap();
        assert_eq!(
            super::super::layout::output_params(&color, 4, 3, tables.layout, None)
                .unwrap()
                .curve_search,
            0
        );
        let tables = super::super::layout::tables(&monochrome).unwrap();
        assert_eq!(
            super::super::layout::output_params(&monochrome, 4, 3, tables.layout, None)
                .unwrap()
                .curve_search,
            1
        );
        // Every bundled printing profile selects the branch its model implies:
        // exactly uniform axes for `cdfs`, the exact search for `norm_cdfs`.
        for entry in spektrafilm::profiles_catalog().prints {
            let profile = spektrafilm::load_profile(&entry.slug).unwrap();
            let uniform =
                super::super::layout::print_lattice_is_uniform(&profile.data.log_exposure);
            if profile.data.density_curves_model.model_type == "cdfs" {
                assert!(uniform, "{} cdfs axes are not exactly uniform", entry.slug);
            } else {
                assert!(
                    !uniform,
                    "{} {} axes unexpectedly uniform",
                    entry.slug, profile.data.density_curves_model.model_type
                );
            }
        }
    }

    #[test]
    fn highlight_boost_matches_reference_across_controls() {
        let Some(context) = GpuContext::new().map(Arc::new) else {
            return;
        };
        let inputs = [
            (
                "gradient",
                RgbImage::from_fn(37, 25, |x, y| {
                    let u = x as f64 / 36.0;
                    let v = y as f64 / 24.0;
                    let spot = if x == 30 && y == 5 { 0.9 } else { 0.0 };
                    [
                        (0.02 + 0.7 * u + spot).min(1.0),
                        (0.02 + 0.6 * v + 0.5 * spot).min(1.0),
                        (0.02 + 0.5 * (u + v) / 2.0).min(1.0),
                    ]
                }),
            ),
            (
                "bright-sky",
                RgbImage::from_fn(37, 25, |x, y| {
                    let u = x as f64 / 36.0;
                    let v = y as f64 / 24.0;
                    [
                        (0.55 + 0.4 * u).min(1.0),
                        (0.5 + 0.45 * v).min(1.0),
                        (0.45 + 0.4 * (u + v) / 2.0).min(1.0),
                    ]
                }),
            ),
            (
                "dark",
                RgbImage::from_fn(37, 25, |x, y| {
                    let u = x as f64 / 36.0;
                    let v = y as f64 / 24.0;
                    [
                        0.01 + 0.06 * u,
                        0.01 + 0.05 * v,
                        0.01 + 0.04 * (u + v) / 2.0,
                    ]
                }),
            ),
        ];
        for (label, input) in inputs {
            for (ev, range, protect) in [(1.0, 0.3, 0.0), (2.0, 0.6, 1.0), (0.5, 0.2, 0.0)] {
                let mut parameters = super::super::vertical_fixture();
                parameters.debug.deactivate_spatial_effects = false;
                parameters.film_render.halation.active = false;
                parameters.film_render.halation.boost_ev = ev;
                parameters.film_render.halation.boost_range = range;
                parameters.film_render.halation.protect_ev = protect;
                parameters.camera.diffusion_filter.active = false;
                parameters.enlarger.diffusion_filter.active = false;
                parameters.print_render.glare.active = false;
                parameters.camera.lens_blur_um = 0.0;
                parameters.enlarger.lens_blur = 0.0;
                parameters.scanner.lens_blur = 0.0;
                parameters.scanner.unsharp_mask = [0.0, 0.0];
                parameters.film_render.grain.active = false;
                let expected = crate::reference::unified::simulate(
                    &context,
                    &input,
                    spektrafilm::runtime::params_builder::digest_params(&parameters),
                )
                .unwrap();
                let first = simulate(context.clone(), input.clone(), &parameters, 0).unwrap();
                let second = simulate(context.clone(), input.clone(), &parameters, 0).unwrap();
                assert_eq!(
                    first.rgb8, second.rgb8,
                    "{label} boost {ev}/{range}/{protect}"
                );
                for (index, (actual, expected)) in first.rgb8.iter().zip(&expected.data).enumerate()
                {
                    let expected_byte = (expected.clamp(0.0, 1.0) * 255.0).round() as i16;
                    assert!(
                        (i16::from(*actual) - expected_byte).abs() <= 2,
                        "{label} boost {ev}/{range}/{protect} component {index}: {} versus {expected_byte}",
                        *actual
                    );
                }
            }
        }
    }

    #[test]
    fn bounded_grain_is_deterministic_and_matches_reference_moments() {
        fn moments(values: impl Iterator<Item = u8>) -> (f64, f64) {
            let values: Vec<f64> = values.map(f64::from).collect();
            let mean = values.iter().sum::<f64>() / values.len() as f64;
            let variance = values
                .iter()
                .map(|value| (value - mean).powi(2))
                .sum::<f64>()
                / values.len() as f64;
            (mean, variance)
        }

        let Some(context) = GpuContext::new().map(Arc::new) else {
            return;
        };
        let mut parameters = super::super::vertical_fixture();
        parameters.film_render.grain.active = true;
        parameters.enlarger.normalize_print_exposure = false;
        parameters.enlarger.print_exposure_compensation = false;
        let input = RgbImage::filled(131, 65, [0.5; 3]);
        let expected = crate::reference::unified::simulate(
            &context,
            &input,
            spektrafilm::runtime::params_builder::digest_params(&parameters),
        )
        .unwrap();
        let reference: Vec<u8> = expected
            .data
            .iter()
            .map(|value| (value.clamp(0.0, 1.0) * 255.0).round() as u8)
            .collect();
        let first = simulate(context.clone(), input.clone(), &parameters, 7).unwrap();
        let second = simulate(context.clone(), input.clone(), &parameters, 7).unwrap();
        let other_seed = simulate(context.clone(), input.clone(), &parameters, 8).unwrap();
        assert_eq!(first.rgb8, second.rgb8);
        assert_ne!(first.rgb8, other_seed.rgb8);
        for channel in 0..3 {
            let (actual_mean, actual_variance) =
                moments(first.rgb8.iter().skip(channel).step_by(3).copied());
            let (reference_mean, reference_variance) =
                moments(reference.iter().skip(channel).step_by(3).copied());
            assert!(
                (actual_mean - reference_mean).abs() <= 2.0,
                "channel {channel} mean {actual_mean} differs from Reference {reference_mean}"
            );
            assert!(
                (actual_variance - reference_variance).abs()
                    <= 0.25 * reference_variance.max(1.0),
                "channel {channel} variance {actual_variance} differs from Reference {reference_variance}"
            );
        }

        // Grain blur is the non-layered 0.4-pixel gate from the scalar model.
        // The stochastic stream is not bit-comparable, so the same moment
        // comparison covers the added post-grain filter.
        parameters.film_render.grain.blur = 1.2;
        parameters.scanner.unsharp_mask = [0.0, 0.0];
        parameters.debug.deactivate_spatial_effects = false;
        parameters.film_render.halation.active = false;
        parameters.camera.diffusion_filter.active = false;
        parameters.enlarger.diffusion_filter.active = false;
        parameters.print_render.glare.active = false;
        let expected = crate::reference::unified::simulate(
            &context,
            &input,
            spektrafilm::runtime::params_builder::digest_params(&parameters),
        )
        .unwrap();
        let reference: Vec<u8> = expected
            .data
            .iter()
            .map(|value| (value.clamp(0.0, 1.0) * 255.0).round() as u8)
            .collect();
        let first = simulate(context.clone(), input.clone(), &parameters, 11).unwrap();
        let second = simulate(context, input, &parameters, 11).unwrap();
        assert_eq!(first.rgb8, second.rgb8);
        assert!(first.report.stage_names.contains(&"grain_blur"));
        for channel in 0..3 {
            let (actual_mean, actual_variance) =
                moments(first.rgb8.iter().skip(channel).step_by(3).copied());
            let (reference_mean, reference_variance) =
                moments(reference.iter().skip(channel).step_by(3).copied());
            assert!(
                (actual_mean - reference_mean).abs() <= 2.0,
                "blurred channel {channel} mean {actual_mean} differs from Reference {reference_mean}"
            );
            assert!(
                (actual_variance - reference_variance).abs()
                    <= 0.25 * reference_variance.max(1.0),
                "blurred channel {channel} variance {actual_variance} differs from Reference {reference_variance}"
            );
        }
    }

    #[test]
    fn layered_grain_is_deterministic_and_matches_reference_moments() {
        fn moments(values: impl Iterator<Item = u8>) -> (f64, f64) {
            let values: Vec<f64> = values.map(f64::from).collect();
            let mean = values.iter().sum::<f64>() / values.len() as f64;
            let variance = values
                .iter()
                .map(|value| (value - mean).powi(2))
                .sum::<f64>()
                / values.len() as f64;
            (mean, variance)
        }

        let Some(context) = GpuContext::new().map(Arc::new) else {
            return;
        };
        let mut parameters = super::super::layered_grain_fixture();
        parameters.enlarger.normalize_print_exposure = false;
        parameters.enlarger.print_exposure_compensation = false;
        let input = RgbImage::filled(131, 65, [0.5; 3]);
        let expected = crate::reference::unified::simulate(
            &context,
            &input,
            spektrafilm::runtime::params_builder::digest_params(&parameters),
        )
        .unwrap();
        let reference: Vec<u8> = expected
            .data
            .iter()
            .map(|value| (value.clamp(0.0, 1.0) * 255.0).round() as u8)
            .collect();
        let first = simulate(context.clone(), input.clone(), &parameters, 7).unwrap();
        let second = simulate(context.clone(), input.clone(), &parameters, 7).unwrap();
        let other_seed = simulate(context, input, &parameters, 8).unwrap();
        assert_eq!(first.rgb8, second.rgb8);
        assert_ne!(first.rgb8, other_seed.rgb8);
        assert!(first.report.stage_names.contains(&"grain"));
        for channel in 0..3 {
            let (actual_mean, actual_variance) =
                moments(first.rgb8.iter().skip(channel).step_by(3).copied());
            let (reference_mean, reference_variance) =
                moments(reference.iter().skip(channel).step_by(3).copied());
            assert!(
                (actual_mean - reference_mean).abs() <= 2.0,
                "layered channel {channel} mean {actual_mean} differs from Reference {reference_mean}"
            );
            assert!(
                (actual_variance - reference_variance).abs()
                    <= 0.25 * reference_variance.max(1.0),
                "layered channel {channel} variance {actual_variance} differs from Reference {reference_variance}"
            );
        }
    }

    #[test]
    fn layered_grain_dye_cloud_blur_reduces_high_frequency_energy() {
        fn high_frequency(rgb: &[u8], width: usize, height: usize) -> f64 {
            let value =
                |x: usize, y: usize, channel: usize| f64::from(rgb[(y * width + x) * 3 + channel]);
            let mut sum = 0.0;
            let mut count = 0usize;
            for y in 0..height {
                for x in 0..width {
                    for channel in 0..3 {
                        if x + 1 < width {
                            let difference = value(x, y, channel) - value(x + 1, y, channel);
                            sum += difference * difference;
                            count += 1;
                        }
                        if y + 1 < height {
                            let difference = value(x, y, channel) - value(x, y + 1, channel);
                            sum += difference * difference;
                            count += 1;
                        }
                    }
                }
            }
            sum / count as f64
        }

        let Some(context) = GpuContext::new().map(Arc::new) else {
            return;
        };
        let mut parameters = super::super::layered_grain_fixture();
        // A small format makes the dye-cloud pixels meaningful at this resolution.
        parameters.camera.film_format_mm = 0.35;
        parameters.enlarger.normalize_print_exposure = false;
        parameters.enlarger.print_exposure_compensation = false;
        let width = 97;
        let height = 65;
        let input = RgbImage::filled(width, height, [0.5; 3]);
        let control = simulate(context.clone(), input.clone(), &parameters, 5).unwrap();
        parameters.film_render.grain.blur_dye_clouds_um = 8.0;
        let dyed = simulate(context.clone(), input.clone(), &parameters, 5).unwrap();
        let repeated = simulate(context, input, &parameters, 5).unwrap();
        assert_eq!(dyed.rgb8, repeated.rgb8);
        assert_ne!(dyed.rgb8, control.rgb8);
        assert!(
            high_frequency(&dyed.rgb8, width, height)
                < high_frequency(&control.rgb8, width, height),
            "dye-cloud blur did not reduce high-frequency energy"
        );
    }

    #[test]
    fn layered_grain_microstructure_changes_variance_and_preserves_the_mean() {
        fn moments(values: impl Iterator<Item = u8>) -> (f64, f64) {
            let values: Vec<f64> = values.map(f64::from).collect();
            let mean = values.iter().sum::<f64>() / values.len() as f64;
            let variance = values
                .iter()
                .map(|value| (value - mean).powi(2))
                .sum::<f64>()
                / values.len() as f64;
            (mean, variance)
        }

        let Some(context) = GpuContext::new().map(Arc::new) else {
            return;
        };
        let mut parameters = super::super::layered_grain_fixture();
        // 1 mm across 65 pixels -> ~15.4 um pixels; sigma ~= 0.52 > 0.05.
        parameters.camera.film_format_mm = 1.0;
        parameters.enlarger.normalize_print_exposure = false;
        parameters.enlarger.print_exposure_compensation = false;
        let input = RgbImage::filled(65, 33, [0.4; 3]);
        let control = simulate(context.clone(), input.clone(), &parameters, 9).unwrap();
        parameters.film_render.grain.micro_structure = [4.0, 8000.0];
        let first = simulate(context.clone(), input.clone(), &parameters, 9).unwrap();
        let second = simulate(context.clone(), input.clone(), &parameters, 9).unwrap();
        let reference = crate::reference::unified::simulate(
            &context,
            &input,
            spektrafilm::runtime::params_builder::digest_params(&parameters),
        )
        .unwrap();
        let reference: Vec<u8> = reference
            .data
            .iter()
            .map(|value| (value.clamp(0.0, 1.0) * 255.0).round() as u8)
            .collect();
        assert_eq!(first.rgb8, second.rgb8);
        assert_ne!(first.rgb8, control.rgb8);
        for channel in 0..3 {
            let (_control_mean, control_variance) =
                moments(control.rgb8.iter().skip(channel).step_by(3).copied());
            let (active_mean, active_variance) =
                moments(first.rgb8.iter().skip(channel).step_by(3).copied());
            let (reference_mean, reference_variance) =
                moments(reference.iter().skip(channel).step_by(3).copied());
            // Clumping is mean-one in density, but the nonlinear print curve
            // moves the encoded mean; compare against the Reference rather than
            // against the no-micro control.
            assert!(
                (active_mean - reference_mean).abs() <= 4.0,
                "microstructure channel {channel} mean {active_mean} differs from Reference {reference_mean}"
            );
            assert!(
                (active_variance - reference_variance).abs()
                    <= 0.25 * reference_variance.max(1.0),
                "microstructure channel {channel} variance {active_variance} differs from Reference {reference_variance}"
            );
            assert!(
                active_variance > control_variance + 1.0,
                "microstructure channel {channel} variance {active_variance} did not increase from {control_variance}"
            );
        }
    }

    #[test]
    fn layered_grain_ignores_n_sub_layers() {
        let Some(context) = GpuContext::new().map(Arc::new) else {
            return;
        };
        let mut parameters = super::super::layered_grain_fixture();
        parameters.enlarger.normalize_print_exposure = false;
        parameters.enlarger.print_exposure_compensation = false;
        parameters.film_render.grain.n_sub_layers = 1;
        let input = RgbImage::filled(65, 33, [0.5; 3]);
        let one = simulate(context.clone(), input.clone(), &parameters, 3).unwrap();
        parameters.film_render.grain.n_sub_layers = 4;
        let four = simulate(context, input, &parameters, 3).unwrap();
        assert_eq!(one.rgb8, four.rgb8);
    }

    #[test]
    fn fitted_diffusion_preserves_camera_and_print_exposure_domains() {
        use spektrafilm::params::DiffusionFilterParams;

        let Some(context) = GpuContext::new().map(Arc::new) else {
            return;
        };
        let input = RgbImage::from_fn(257, 129, |x, y| {
            let edge = if x < 91 { 0.015 } else { 0.82 };
            let highlight = if (139..149).contains(&x) && (39..49).contains(&y) {
                4.0
            } else {
                0.0
            };
            [
                edge + highlight,
                0.8 * edge + highlight,
                0.6 * edge + 0.5 * highlight,
            ]
        });
        let configure = |parameters: &mut spektrafilm::RuntimePhotoParams| {
            super::super::enable_halation(parameters);
            parameters.film_render.grain.active = false;
        };
        let filter = |family: &str| DiffusionFilterParams {
            active: true,
            filter_family: family.to_string(),
            strength: 0.5,
            ..DiffusionFilterParams::default()
        };

        let mut camera = super::super::vertical_fixture();
        configure(&mut camera);
        camera.film_render.halation.active = false;
        camera.camera.diffusion_filter = filter("black_pro_mist");
        let output = spatial_differential(
            "camera black Pro-Mist",
            context.clone(),
            &camera,
            &input,
            19,
            0.75,
            8,
            48,
        );
        assert_eq!(output.report.executed_stages, 7);
        let flat = RgbImage::filled(65, 33, [0.184, 0.37, 0.82]);
        spatial_differential(
            "colored flat camera black Pro-Mist",
            context.clone(),
            &camera,
            &flat,
            19,
            0.75,
            8,
            48,
        );

        let mut enlarger = super::super::vertical_fixture();
        configure(&mut enlarger);
        enlarger.film_render.halation.active = false;
        enlarger.enlarger.diffusion_filter = filter("glimmerglass");
        let output = spatial_differential(
            "enlarger Glimmerglass",
            context.clone(),
            &enlarger,
            &input,
            19,
            0.75,
            8,
            48,
        );
        assert_eq!(output.report.executed_stages, 7);

        let mut positive = super::super::positive_fixture();
        configure(&mut positive);
        positive.film_render.halation.active = false;
        positive.camera.diffusion_filter = filter("cinebloom");
        let output = spatial_differential(
            "positive camera CineBloom",
            context.clone(),
            &positive,
            &input,
            19,
            0.75,
            8,
            48,
        );
        assert_eq!(output.report.executed_stages, 6);

        let mut combined = super::super::halation_fixture();
        configure(&mut combined);
        combined.camera.diffusion_filter = DiffusionFilterParams {
            halo_warmth: 0.35,
            core_size: 1.1,
            halo_size: 0.9,
            bloom_intensity: 0.8,
            ..filter("pro_mist")
        };
        combined.enlarger.diffusion_filter = filter("black_pro_mist");
        let output = spatial_differential(
            "combined diffusion and halation",
            context,
            &combined,
            &input,
            19,
            0.75,
            8,
            48,
        );
        assert_eq!(output.report.executed_stages, 10);
    }

    #[test]
    fn fitted_diffusion_preserves_impulse_energy_and_raw_response() {
        use spektrafilm::model::diffusion::apply_diffusion_filter_um;
        use spektrafilm::params::DiffusionFilterParams;

        let Some(context) = GpuContext::new().map(Arc::new) else {
            return;
        };
        const WIDTH: usize = 257;
        const HEIGHT: usize = 259;
        const CENTER_X: usize = WIDTH / 2;
        const CENTER_Y: usize = HEIGHT / 2;
        let input = RgbImage::from_fn(WIDTH, HEIGHT, |x, y| {
            if x == CENTER_X && y == CENTER_Y {
                [1.0, 0.8, 0.6]
            } else {
                [0.0, 0.0, 0.0]
            }
        });
        let mut parameters = super::super::vertical_fixture();
        super::super::enable_halation(&mut parameters);
        parameters.film_render.grain.active = false;
        parameters.film_render.halation.active = false;
        parameters.camera.diffusion_filter = DiffusionFilterParams {
            active: true,
            filter_family: "pro_mist".to_string(),
            strength: 0.5,
            halo_warmth: 0.35,
            core_size: 1.1,
            halo_size: 0.9,
            bloom_intensity: 0.8,
            ..DiffusionFilterParams::default()
        };
        let recipe = super::super::BalancedRecipe::new(&parameters).unwrap();
        let geometry = super::FrameGeometry::new(input.width, input.height).unwrap();
        let plan = recipe
            .plan(geometry, DeviceFacts::from_context(&context), 0)
            .unwrap();
        let mut adapter =
            VulkanAdapter::new(context.clone(), recipe, input.clone(), &plan, 0).unwrap();
        adapter.reserve_prepared().unwrap();
        adapter.reserve_spatial_scratch().unwrap();
        adapter.reserve_schedule_metadata().unwrap();
        let bytes = (input.data.len() * 4) as u64;
        let source = Arc::new(
            context
                .buffer(bytes, vk::BufferUsageFlags::STORAGE_BUFFER)
                .unwrap(),
        );
        source.write_f32_from_f64(&input.data).unwrap();
        let destination = Arc::new(
            context
                .buffer(bytes, vk::BufferUsageFlags::STORAGE_BUFFER)
                .unwrap(),
        );
        adapter.canvases[0] = Some(source);
        adapter.canvases[1] = Some(destination.clone());
        let stage = plan
            .stages()
            .iter()
            .find(|stage| stage.contract.name == "camera_diffusion")
            .unwrap()
            .clone();
        ExecutionAdapter::prepare(&mut adapter, &stage.contract).unwrap();
        adapter
            .execute_diffusion("camera_diffusion", &stage, destination.clone())
            .unwrap();
        adapter.flush_batch().unwrap();
        let mut actual = vec![0.0f64; input.data.len()];
        destination.read_f32_as_f64(&mut actual).unwrap();
        let expected = apply_diffusion_filter_um(
            &input,
            &parameters.camera.diffusion_filter,
            parameters.camera.film_format_mm * 1000.0 / input.width.max(input.height) as f64,
        );
        let mean = actual
            .iter()
            .zip(&expected.data)
            .map(|(actual, expected)| (actual - expected).abs())
            .sum::<f64>()
            / actual.len() as f64;
        for channel in 0..3 {
            let (actual_energy, expected_energy) = actual
                .iter()
                .zip(&expected.data)
                .skip(channel)
                .step_by(3)
                .fold((0.0f64, 0.0f64), |mut totals, (actual, expected)| {
                    totals.0 += actual;
                    totals.1 += expected;
                    totals
                });
            let relative = (actual_energy - expected_energy).abs() / expected_energy.abs();
            assert!(
                relative < 0.005,
                "channel {channel} impulse energy ratio {relative}"
            );
        }
        assert!(mean < 0.001, "raw diffusion mean error {mean}");
    }

    // Frozen canonical-vs-native common-grid budgets for ticket 54. The
    // measured values are far below these bounds and are recorded in
    // docs/spatial-resolution-baseline.md; the bounds are not widened silently.
    const CANONICAL_MEAN_BUDGET: f64 = 0.005;
    const CANONICAL_MAX_BUDGET: f64 = 0.05;
    const CANONICAL_LARGE_MEAN_BUDGET: f64 = 0.01;
    const CANONICAL_LARGE_MAX_BUDGET: f64 = 0.08;

    fn diffusion_scene(width: usize, height: usize) -> RgbImage {
        RgbImage::from_fn(width, height, |x, y| {
            let u = (x as f64 + 0.5) / width as f64;
            let v = (y as f64 + 0.5) / height as f64;
            let distance = ((u - 0.5).powi(2) + (v - 0.5).powi(2)).sqrt();
            let edge = ((0.16 - distance) / 0.006).clamp(0.0, 1.0);
            [0.85 * edge + 0.03, 0.45 * edge + 0.02, 0.18 * edge + 0.01]
        })
    }

    fn impulse_scene(width: usize, height: usize, block: usize) -> RgbImage {
        RgbImage::from_fn(width, height, |x, y| {
            let center_x = width / 2;
            let center_y = height / 2;
            if x >= center_x && x < center_x + block && y >= center_y && y < center_y + block {
                [1.0, 0.8, 0.6]
            } else {
                [0.0, 0.0, 0.0]
            }
        })
    }

    #[derive(Clone, Copy, PartialEq, Eq, Debug)]
    enum DiffusionPlacement {
        Camera,
        Enlarger,
    }

    /// Run one diffusion placement's stage on `input` and read the full-frame
    /// result.
    fn run_diffusion_stage(
        context: &Arc<GpuContext>,
        placement: DiffusionPlacement,
        diffusion: &spektrafilm::params::DiffusionFilterParams,
        input: &RgbImage,
    ) -> Vec<f64> {
        let mut parameters = super::super::grain_only_fixture();
        parameters.film_render.grain.active = false;
        parameters.film_render.dir_couplers.active = false;
        let stage_name = match placement {
            DiffusionPlacement::Camera => {
                parameters.camera.diffusion_filter = diffusion.clone();
                "camera_diffusion"
            }
            DiffusionPlacement::Enlarger => {
                parameters.enlarger.diffusion_filter = diffusion.clone();
                "enlarger_diffusion"
            }
        };
        let recipe = super::super::BalancedRecipe::new(&parameters).unwrap();
        let geometry = super::FrameGeometry::new(input.width, input.height).unwrap();
        let plan = recipe
            .plan_with_budget(
                geometry,
                DeviceFacts::from_context(context),
                crate::execution::ResourceBudget::native_working_set(2 * 1024 * 1024 * 1024),
                0,
            )
            .unwrap();
        let mut adapter =
            VulkanAdapter::new(context.clone(), recipe, input.clone(), &plan, 0).unwrap();
        adapter.reserve_prepared().unwrap();
        adapter.reserve_spatial_scratch().unwrap();
        adapter.reserve_schedule_metadata().unwrap();
        let stage = plan
            .stages()
            .iter()
            .find(|stage| stage.contract.name == stage_name)
            .unwrap()
            .clone();
        // Bind the input and output canvases by the stage's planned epoch so a
        // later placement (enlarger) reads the producer canvas, not the
        // destination.
        let input_index = stage.epoch.saturating_sub(1) % 2;
        let output_index = stage.epoch % 2;
        assert_ne!(input_index, output_index, "{stage_name}: same canvas");
        let bytes = (input.data.len() * 4) as u64;
        let source = Arc::new(
            context
                .buffer(bytes, vk::BufferUsageFlags::STORAGE_BUFFER)
                .unwrap(),
        );
        source.write_f32_from_f64(&input.data).unwrap();
        let destination = Arc::new(
            context
                .buffer(bytes, vk::BufferUsageFlags::STORAGE_BUFFER)
                .unwrap(),
        );
        adapter.canvases[input_index] = Some(source);
        adapter.canvases[output_index] = Some(destination.clone());
        ExecutionAdapter::prepare(&mut adapter, &stage.contract).unwrap();
        adapter
            .execute_diffusion(stage_name, &stage, destination.clone())
            .unwrap();
        adapter.flush_batch().unwrap();
        let mut actual = vec![0.0f64; input.data.len()];
        destination.read_f32_as_f64(&mut actual).unwrap();
        actual
    }

    /// Run the camera-diffusion stage on `input` and read the full-frame result.
    fn run_camera_diffusion(
        context: &Arc<GpuContext>,
        diffusion: &spektrafilm::params::DiffusionFilterParams,
        input: &RgbImage,
    ) -> Vec<f64> {
        run_diffusion_stage(context, DiffusionPlacement::Camera, diffusion, input)
    }

    /// 2x2 area reduction of a canonical 2x result onto the native grid.
    fn reduce_2x(values: &[f64], width: usize, height: usize) -> Vec<f64> {
        let mut reduced = vec![0.0; width * height * 3];
        for y in 0..height {
            for x in 0..width {
                for channel in 0..3 {
                    let mut total = 0.0;
                    for dy in 0..2 {
                        for dx in 0..2 {
                            total += values[((2 * y + dy) * 2 * width + 2 * x + dx) * 3 + channel];
                        }
                    }
                    reduced[(y * width + x) * 3 + channel] = total / 4.0;
                }
            }
        }
        reduced
    }

    fn common_grid_delta(
        native: &[f64],
        canonical: &[f64],
        width: usize,
        height: usize,
    ) -> (f64, f64) {
        let mut sum = 0.0;
        let mut maximum = 0.0f64;
        for (a, b) in canonical.iter().zip(native) {
            let difference = (a - b).abs();
            sum += difference;
            maximum = maximum.max(difference);
        }
        (sum / (width * height * 3) as f64, maximum)
    }

    #[test]
    fn canonical_diffusion_matches_native_2048_on_a_common_grid() {
        use spektrafilm::params::DiffusionFilterParams;

        let Some(context) = GpuContext::new().map(Arc::new) else {
            return;
        };
        let diffusion = DiffusionFilterParams {
            active: true,
            filter_family: "pro_mist".to_string(),
            strength: 0.7,
            ..DiffusionFilterParams::default()
        };
        let native = run_camera_diffusion(&context, &diffusion, &diffusion_scene(2048, 1536));
        let canonical = reduce_2x(
            &run_camera_diffusion(&context, &diffusion, &diffusion_scene(4096, 3072)),
            2048,
            1536,
        );
        let (mean, maximum) = common_grid_delta(&native, &canonical, 2048, 1536);
        eprintln!("canonical vs native diffusion: mean {mean:.6}, max {maximum:.6}");
        assert!(mean < CANONICAL_MEAN_BUDGET, "canonical/native mean {mean}");
        assert!(
            maximum < CANONICAL_MAX_BUDGET,
            "canonical/native max {maximum}"
        );
    }

    #[test]
    fn canonical_large_radius_diffusion_matches_native_on_a_common_grid() {
        use spektrafilm::params::DiffusionFilterParams;

        let Some(context) = GpuContext::new().map(Arc::new) else {
            return;
        };
        // Intrinsic Pro-Mist radius scaled 2x: the native fit is clamped by the
        // frame half-size while the canonical fit sits at the 1024 envelope.
        let diffusion = DiffusionFilterParams {
            active: true,
            filter_family: "pro_mist".to_string(),
            strength: 2.0,
            spatial_scale: 2.0,
            halo_warmth: 0.4,
            ..DiffusionFilterParams::default()
        };
        let native = run_camera_diffusion(&context, &diffusion, &diffusion_scene(2048, 2048));
        let canonical = reduce_2x(
            &run_camera_diffusion(&context, &diffusion, &diffusion_scene(4096, 4096)),
            2048,
            2048,
        );
        let (mean, maximum) = common_grid_delta(&native, &canonical, 2048, 2048);
        eprintln!("large-radius canonical vs native: mean {mean:.6}, max {maximum:.6}");
        assert!(
            mean < CANONICAL_LARGE_MEAN_BUDGET,
            "large-radius canonical/native mean {mean}"
        );
        assert!(
            maximum < CANONICAL_LARGE_MAX_BUDGET,
            "large-radius canonical/native max {maximum}"
        );
    }

    #[test]
    fn canonical_diffusion_geometry_matrix_matches_native_on_a_common_grid() {
        use spektrafilm::params::DiffusionFilterParams;

        let Some(context) = GpuContext::new().map(Arc::new) else {
            return;
        };
        let diffusion = DiffusionFilterParams {
            active: true,
            filter_family: "pro_mist".to_string(),
            strength: 1.0,
            ..DiffusionFilterParams::default()
        };
        // (native width, native height, canonical width, canonical height, label)
        let cases = [
            (1536usize, 1024usize, 3072usize, 2048usize, "3:2"),
            (1536, 1536, 3072, 3072, "1:1"),
            (1536, 512, 3072, 1024, "3:1"),
            (1536, 642, 3072, 1284, "2.39:1"),
            (1024, 1536, 2048, 3072, "2:3 transposed"),
            (1537, 1025, 3074, 2050, "odd 3:2"),
        ];
        for (native_width, native_height, canonical_width, canonical_height, label) in cases {
            let native = run_camera_diffusion(
                &context,
                &diffusion,
                &diffusion_scene(native_width, native_height),
            );
            assert_eq!(
                native.len(),
                native_width * native_height * 3,
                "{label}: native shape"
            );
            let canonical = reduce_2x(
                &run_camera_diffusion(
                    &context,
                    &diffusion,
                    &diffusion_scene(canonical_width, canonical_height),
                ),
                native_width,
                native_height,
            );
            assert_eq!(
                canonical.len(),
                native_width * native_height * 3,
                "{label}: canonical reduced shape"
            );
            let (mean, maximum) =
                common_grid_delta(&native, &canonical, native_width, native_height);
            // The outer ring is background in this fixture; a seam or black
            // border would move it.
            let mut border_delta = 0.0;
            let mut border_count = 0.0;
            for y in 0..native_height {
                for x in 0..native_width {
                    if x == 0 || y == 0 || x + 1 == native_width || y + 1 == native_height {
                        for channel in 0..3 {
                            let index = (y * native_width + x) * 3 + channel;
                            border_delta += (native[index] - canonical[index]).abs();
                            border_count += 1.0;
                        }
                    }
                }
            }
            let border_delta = border_delta / border_count;
            eprintln!("{label}: mean {mean:.6}, max {maximum:.6}, border {border_delta:.6}");
            assert!(mean < CANONICAL_MEAN_BUDGET, "{label}: mean {mean}");
            assert!(maximum < CANONICAL_MAX_BUDGET, "{label}: max {maximum}");
            assert!(
                border_delta < CANONICAL_MEAN_BUDGET,
                "{label}: border {border_delta}"
            );
            assert!(
                canonical.iter().all(|value| value.is_finite()),
                "{label}: non-finite output"
            );
        }
    }

    fn canonical_common_grid(
        context: &Arc<GpuContext>,
        placement: DiffusionPlacement,
        diffusion: &spektrafilm::params::DiffusionFilterParams,
        native_width: usize,
        native_height: usize,
    ) -> (f64, f64) {
        let native = run_diffusion_stage(
            context,
            placement,
            diffusion,
            &diffusion_scene(native_width, native_height),
        );
        assert!(
            native.iter().all(|value| value.is_finite())
                && native.iter().any(|value| *value > 0.01),
            "{placement:?}: diffusion stage produced no usable output"
        );
        let canonical = reduce_2x(
            &run_diffusion_stage(
                context,
                placement,
                diffusion,
                &diffusion_scene(2 * native_width, 2 * native_height),
            ),
            native_width,
            native_height,
        );
        common_grid_delta(&native, &canonical, native_width, native_height)
    }

    fn family_parameters(
        family: &str,
        strength: f64,
    ) -> spektrafilm::params::DiffusionFilterParams {
        spektrafilm::params::DiffusionFilterParams {
            active: true,
            filter_family: family.to_string(),
            strength,
            spatial_scale: 1.0,
            ..spektrafilm::params::DiffusionFilterParams::default()
        }
    }

    #[test]
    fn canonical_halation_matches_native_on_a_common_grid() {
        let Some(context) = GpuContext::new().map(Arc::new) else {
            return;
        };
        let mut parameters = super::super::halation_fixture();
        parameters.film_render.grain.active = false;
        parameters.debug.deactivate_stochastic_effects = true;
        parameters.film_render.dir_couplers.active = false;
        parameters.print_render.glare.active = false;
        let native =
            simulate(context.clone(), diffusion_scene(1536, 1024), &parameters, 0).unwrap();
        let canonical =
            simulate(context.clone(), diffusion_scene(3072, 2048), &parameters, 0).unwrap();
        assert!(native.report.stage_names.contains(&"halation"));
        let repeat =
            simulate(context.clone(), diffusion_scene(3072, 2048), &parameters, 0).unwrap();
        assert_eq!(
            canonical.rgb8, repeat.rgb8,
            "canonical halation repetition drift"
        );
        let reduced = reduce_2x_u8(&canonical.rgb8, 1536, 1024);
        let (mean, maximum) = u8_delta(&native.rgb8, &reduced);
        eprintln!("canonical halation common grid: mean {mean:.4}, max {maximum}");
        // Frozen common-grid budget; measured 0.0019 mean / 2 max.
        assert!(mean < 0.01, "canonical halation mean {mean}");
        assert!(maximum <= 4, "canonical halation max {maximum}");
    }

    #[test]
    fn canonical_halation_admits_strong_scale_above_the_native_envelope() {
        let Some(context) = GpuContext::new().map(Arc::new) else {
            return;
        };
        let mut parameters = super::super::halation_fixture();
        parameters.film_render.grain.active = false;
        parameters.debug.deactivate_stochastic_effects = true;
        parameters.film_render.dir_couplers.active = false;
        parameters.print_render.glare.active = false;
        parameters.film_render.halation.halation_spatial_scale = 2.0;
        // The native 4.5-sigma support at this geometry exceeds 128 px; the
        // canonical long-range path must execute instead of rejecting.
        assert!(super::super::halation::HalationFit::new(&parameters, 4608, 3072).is_err());
        let output = simulate(context, diffusion_scene(4608, 3072), &parameters, 0).unwrap();
        assert_eq!((output.width, output.height), (4608, 3072));
        assert!(output.report.stage_names.contains(&"halation"));
        assert!(output.rgb8.iter().any(|value| *value > 0));
    }

    #[test]
    fn combined_canonical_diffusion_and_halation_execute_at_3072() {
        let Some(context) = GpuContext::new().map(Arc::new) else {
            return;
        };
        let mut parameters = super::super::spatial_envelope_fixture();
        parameters.film_render.grain.active = false;
        parameters.debug.deactivate_stochastic_effects = true;
        parameters.film_render.dir_couplers.active = false;
        parameters.print_render.glare.active = false;
        let output = simulate(context, diffusion_scene(3072, 2304), &parameters, 0).unwrap();
        assert_eq!((output.width, output.height), (3072, 2304));
        for stage in ["camera_diffusion", "halation", "enlarger_diffusion"] {
            assert!(
                output.report.stage_names.contains(&stage),
                "missing {stage} in {:?}",
                output.report.stage_names
            );
        }
        assert!(output.rgb8.iter().any(|value| *value > 0));
    }

    #[test]
    fn canonical_halation_runs_on_positive_film_without_print_stages() {
        let Some(context) = GpuContext::new().map(Arc::new) else {
            return;
        };
        let mut parameters = super::super::positive_halation_fixture();
        parameters.film_render.grain.active = false;
        parameters.debug.deactivate_stochastic_effects = true;
        parameters.film_render.dir_couplers.active = false;
        parameters.print_render.glare.active = false;
        let output = simulate(context, diffusion_scene(3072, 2048), &parameters, 0).unwrap();
        assert!(output.report.stage_names.contains(&"halation"));
        assert!(!output.report.stage_names.contains(&"print"));
        assert!(!output.report.stage_names.contains(&"enlarger_diffusion"));
        assert!(output.rgb8.iter().any(|value| *value > 0));
    }

    #[test]
    fn canonical_halation_bounce_only_matches_native_on_a_common_grid() {
        let Some(context) = GpuContext::new().map(Arc::new) else {
            return;
        };
        let mut parameters = super::super::halation_fixture();
        parameters.film_render.grain.active = false;
        parameters.debug.deactivate_stochastic_effects = true;
        parameters.film_render.dir_couplers.active = false;
        parameters.print_render.glare.active = false;
        parameters.film_render.halation.scatter_amount = 0.0;
        let native =
            simulate(context.clone(), diffusion_scene(1536, 1024), &parameters, 0).unwrap();
        let canonical =
            simulate(context.clone(), diffusion_scene(3072, 2048), &parameters, 0).unwrap();
        let reduced = reduce_2x_u8(&canonical.rgb8, 1536, 1024);
        let (mean, maximum) = u8_delta(&native.rgb8, &reduced);
        eprintln!("canonical bounce-only halation: mean {mean:.4}, max {maximum}");
        assert!(mean < 0.01, "bounce-only halation mean {mean}");
        assert!(maximum <= 4, "bounce-only halation max {maximum}");
    }

    #[test]
    fn canonical_halation_highlight_impulse_matches_native() {
        let Some(context) = GpuContext::new().map(Arc::new) else {
            return;
        };
        let scene = |width: usize, height: usize| {
            RgbImage::from_fn(width, height, |x, y| {
                let u = (x as f64 + 0.5) / width as f64;
                let v = (y as f64 + 0.5) / height as f64;
                let distance = ((u - 0.5).powi(2) + (v - 0.5).powi(2)).sqrt();
                let spot = 6.0 * (-(distance / 0.02).powi(2)).exp();
                [0.05 + spot, 0.04 + 0.8 * spot, 0.03 + 0.6 * spot]
            })
        };
        let mut parameters = super::super::halation_fixture();
        parameters.film_render.grain.active = false;
        parameters.debug.deactivate_stochastic_effects = true;
        parameters.film_render.dir_couplers.active = false;
        parameters.print_render.glare.active = false;
        let native = simulate(context.clone(), scene(1536, 1024), &parameters, 0).unwrap();
        let canonical = simulate(context.clone(), scene(3072, 2048), &parameters, 0).unwrap();
        let reduced = reduce_2x_u8(&canonical.rgb8, 1536, 1024);
        let (mean, maximum) = u8_delta(&native.rgb8, &reduced);
        eprintln!("canonical halation highlight: mean {mean:.4}, max {maximum}");
        assert!(mean < 0.05, "highlight halation mean {mean}");
        assert!(maximum <= 8, "highlight halation max {maximum}");
    }

    #[test]
    fn canonical_halation_geometry_matrix_matches_native() {
        let Some(context) = GpuContext::new().map(Arc::new) else {
            return;
        };
        let mut parameters = super::super::halation_fixture();
        parameters.film_render.grain.active = false;
        parameters.debug.deactivate_stochastic_effects = true;
        parameters.film_render.dir_couplers.active = false;
        parameters.print_render.glare.active = false;
        for (native_width, native_height, label) in [
            (1536usize, 1536usize, "1:1"),
            (1024, 1536, "2:3 portrait"),
            (1536, 512, "3:1 panorama"),
            (1537, 1025, "odd 3:2"),
        ] {
            let native = simulate(
                context.clone(),
                diffusion_scene(native_width, native_height),
                &parameters,
                0,
            )
            .unwrap();
            let canonical = simulate(
                context.clone(),
                diffusion_scene(2 * native_width, 2 * native_height),
                &parameters,
                0,
            )
            .unwrap();
            assert_eq!(
                (canonical.width, canonical.height),
                (2 * native_width, 2 * native_height),
                "{label}"
            );
            let reduced = reduce_2x_u8(&canonical.rgb8, native_width, native_height);
            let (mean, maximum) = u8_delta(&native.rgb8, &reduced);
            eprintln!("{label}: halation mean {mean:.4}, max {maximum}");
            assert!(mean < 0.01, "{label}: mean {mean}");
            assert!(maximum <= 4, "{label}: max {maximum}");
        }
    }

    const COMPLETE_NEGATIVE_STAGES: &[&str] = &[
        "expose",
        "camera_diffusion",
        "camera_lens_blur",
        "halation",
        "develop",
        "dir_correction",
        "dir_gaussian",
        "dir_tail",
        "develop_final",
        "grain",
        "grain_blur",
        "print_expose",
        "enlarger_diffusion",
        "print_develop",
        "scan",
        "print_glare",
        "transform",
        "scanner_lens_blur",
        "scanner_unsharp",
        "output",
    ];

    const COMPLETE_POSITIVE_STAGES: &[&str] = &[
        "expose",
        "camera_diffusion",
        "camera_lens_blur",
        "halation",
        "develop",
        "dir_correction",
        "dir_gaussian",
        "dir_tail",
        "develop_final",
        "grain",
        "grain_blur",
        "scan",
        "transform",
        "scanner_lens_blur",
        "scanner_unsharp",
        "output",
    ];

    /// Complete-Recipe scene with a smooth field, a diagonal edge, physical
    /// (fraction-of-frame) detail, and a bright highlight. Content is defined in
    /// normalized coordinates so matched-aspect densities contain the same
    /// physical scene.
    fn complete_matrix_scene(width: usize, height: usize) -> RgbImage {
        RgbImage::from_fn(width, height, |x, y| {
            let u = (x as f64 + 0.5) / width as f64;
            let v = (y as f64 + 0.5) / height as f64;
            let base = 0.04 + 0.18 * u + 0.12 * v;
            let edge = 0.32 / (1.0 + (-(0.8 * u + 0.6 * v - 0.55) * 18.0).exp());
            let detail = 0.05
                * ((u * 180.0 * std::f64::consts::TAU).sin()
                    * (v * 150.0 * std::f64::consts::TAU).sin());
            let distance = ((u - 0.28).powi(2) + (v - 0.34).powi(2)).sqrt();
            let highlight = 3.5 * (-(distance / 0.025).powi(2)).exp();
            [
                base + edge + detail + highlight,
                0.8 * base + 0.75 * edge + detail + 0.6 * highlight,
                0.55 * base + 0.5 * edge + detail + 0.25 * highlight,
            ]
        })
    }

    fn heavy_striped_recipe() -> spektrafilm::RuntimePhotoParams {
        let mut parameters = super::super::complete_recipe_fixture();
        parameters.camera.sensor_denoise = true;
        parameters.camera.sensor_denoise_noise_profile =
            Some([2.0e-4, 1.0e-5, 1.8e-4, 9.0e-6, 2.5e-4, 1.2e-5]);
        let dir = &mut parameters.film_render.dir_couplers;
        dir.diffusion_size_um = 48.0;
        dir.diffusion_tail_um = 17.0;
        dir.diffusion_tail_weight = 0.4;
        parameters.print_render.glare.blur = 4.0;
        parameters
    }

    #[test]
    #[ignore = "RTX capacity evidence for Phase 4.19; run with --ignored --nocapture"]
    fn streaming_io_capacity_evidence() {
        use crate::execution::{FrameInputMemory, ResourceBudget, ScheduleOverride};

        let context = Arc::new(GpuContext::new().expect("Vulkan compute adapter required"));
        let device = DeviceFacts::from_context(&context);
        let fixed = ResourceBudget::native_working_set(super::super::WORKING_SET_BUDGET);
        let adaptive = super::super::adaptive_budget(&context);
        let control = ResourceBudget::native_working_set(3 * 1024 * 1024 * 1024);
        let seed = 42;
        eprintln!(
            "adapter {}, {device:?}, adaptive {adaptive:?}",
            context.info().name
        );

        for (label, parameters) in [
            ("pointwise", super::super::vertical_fixture()),
            ("complete", heavy_striped_recipe()),
        ] {
            let recipe = BalancedRecipe::new(&parameters).unwrap();
            for (width, height) in [(3072, 2304), (4096, 3072), (6144, 4608)] {
                let geometry = FrameGeometry::new(width, height).unwrap();
                let pixels = geometry.pixels() as u64;
                let direct = FrameInputMemory::DirectF32 { bytes: 12 * pixels };
                let decoded = FrameInputMemory::DecodedF64 {
                    bytes: 24 * pixels,
                    preparation_peak_bytes: 24 * pixels,
                };
                let case = format!("{label} {width}x{height}");
                for (name, budget) in [("fixed", fixed), ("adaptive", adaptive)] {
                    for input in [direct, decoded] {
                        match recipe.plan_for_input(geometry, device, budget, seed, input) {
                            Ok(plan) => eprintln!(
                                "{case} {name} {input:?}: {:?}, {} bytes",
                                plan.schedule(),
                                plan.certificate().total_predicted_bytes
                            ),
                            Err(error) => eprintln!("{case} {name} {input:?}: {error}"),
                        }
                    }
                }
                for schedule in [
                    ScheduleOverride::ForceFullFrame,
                    ScheduleOverride::ForceStriped { stripe_height: 96 },
                ] {
                    let plan = recipe
                        .plan_for_input_with_override(
                            geometry, device, control, seed, direct, schedule,
                        )
                        .unwrap();
                    let certificate = plan.certificate();
                    let owners = &certificate.owner_bytes;
                    let phases = &certificate.phases;
                    eprintln!(
                        "{case} {schedule:?}: owners {owners:?}, phases {phases:?}, peak {}",
                        certificate.total_predicted_bytes
                    );
                    let decoded_control = recipe
                        .plan_for_input_with_override(
                            geometry, device, control, seed, decoded, schedule,
                        )
                        .unwrap();
                    eprintln!(
                        "{case} {schedule:?} f64: phases {:?}, peak {}",
                        decoded_control.certificate().phases,
                        decoded_control.certificate().total_predicted_bytes
                    );

                    // Counterfactual ledger arithmetic only. JPEG rows can directly
                    // fill the upload or feed sequential pointwise stripes. The
                    // complete striped recipe still needs replayable input.
                    let full_frame = schedule == ScheduleOverride::ForceFullFrame;
                    let mut row_upload = phases.upload_bytes;
                    let mut row_execution = phases.execution_bytes;
                    if full_frame || label == "pointwise" {
                        let row_scratch = 16 * width as u64 * (3 + 12);
                        row_upload = row_upload - owners["decoded_input"] + row_scratch;
                        if !full_frame {
                            row_execution = row_execution - owners["decoded_input"] + row_scratch;
                        }
                    }
                    let peak = |upload, execution| {
                        phases.source_preparation_bytes.max(upload).max(execution)
                    };
                    let rgb8 = pixels * 3;
                    assert_eq!(owners["final_readback"], pixels * 4 + 256 + rgb8);
                    eprintln!(
                        "{case} {schedule:?} projected peaks: rows {}, RGBX {}, combined {}",
                        peak(row_upload, row_execution),
                        peak(phases.upload_bytes, phases.execution_bytes - rgb8),
                        peak(row_upload, row_execution - rgb8)
                    );
                    if label == "complete" && !full_frame {
                        let sweep = super::super::super::OrderedSweepStorage::for_stages(
                            geometry,
                            plan.stages().iter().map(|stage| &stage.contract),
                        )
                        .unwrap();
                        eprintln!(
                            "{case} ordered sweep bytes: {}",
                            sweep.work + sweep.dir_result
                        );
                    }

                    if full_frame {
                        let output = execute_input(
                            context.clone(),
                            recipe.clone(),
                            vec![0.184; geometry.pixels() * 3],
                            &plan,
                            seed,
                        )
                        .unwrap();
                        let report = output.report;
                        assert_eq!(output.model_revision, 1);
                        assert_eq!(output.rgb8.len(), geometry.pixels() * 3);
                        assert!(output.rgb8.iter().any(|&value| value != 0));
                        assert_eq!(report.plan_id, certificate.plan_id);
                        assert_eq!(report.conversion_payload_bytes, 0);
                        assert!(report.upload_reserved_bytes <= phases.upload_bytes);
                        assert!(report.execution_reserved_bytes <= phases.execution_bytes);
                        eprintln!(
                            "{case} observed full-frame: upload {}, execution {}, owners {:?}",
                            report.upload_reserved_bytes,
                            report.execution_reserved_bytes,
                            report.resources.actual_bytes
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn complete_striped_recipe_3072_capacity_and_pixel_parity() {
        use crate::execution::{
            ExecutionScheduleKind, ExecutionShell, FrameInputMemory, ResourceBudget,
            ScheduleOverride,
        };

        let Some(context) = GpuContext::new().map(Arc::new) else {
            eprintln!("no Vulkan compute adapter; skipping complete Recipe GPU validation");
            return;
        };
        let geometry = FrameGeometry::new(3072, 2304).unwrap();
        let device = DeviceFacts::from_context(&context);
        let parameters = heavy_striped_recipe();
        let recipe = BalancedRecipe::new(&parameters).unwrap();
        let seed = 42;
        let f32_bytes = geometry.pixels() as u64 * 12;
        let fixed = ResourceBudget::native_working_set(super::super::WORKING_SET_BUDGET);
        let adaptive = super::super::adaptive_budget(&context);
        let headroom = ResourceBudget::native_working_set(1024 * 1024 * 1024);
        let direct = FrameInputMemory::DirectF32 { bytes: f32_bytes };
        let decoded = FrameInputMemory::DecodedF64 {
            bytes: f32_bytes * 2,
            // This fixture starts with an already cropped RGB image.
            preparation_peak_bytes: f32_bytes * 2,
        };
        eprintln!(
            "complete Recipe on {}, device {device:?}, adaptive {adaptive:?}",
            context.info().name
        );
        let plan = |budget, input, schedule| {
            recipe.plan_for_input_with_override(geometry, device, budget, seed, input, schedule)
        };
        let before = GpuContext::completed_submissions();
        let allocations_before = GpuContext::allocation_stats().total_allocated_bytes;
        let direct_error = simulate_f32_with_budget(
            context.clone(),
            geometry.width(),
            geometry.height(),
            vec![0.184; geometry.pixels() * 3],
            &parameters,
            seed,
            fixed,
        )
        .unwrap_err();
        let decoded_error = simulate_decoded_with_budget(
            context.clone(),
            RgbImage::filled(geometry.width(), geometry.height(), [0.184; 3]),
            &parameters,
            seed,
            f32_bytes * 2,
            fixed,
        )
        .unwrap_err();
        for error in [direct_error, decoded_error] {
            assert!(matches!(error, Error::Unsupported(_)));
            assert!(error.to_string().contains("256 MiB"), "{error}");
            eprintln!("fixed: {error}");
        }
        assert_eq!(GpuContext::completed_submissions(), before);
        assert_eq!(
            GpuContext::allocation_stats().total_allocated_bytes,
            allocations_before
        );

        let full = plan(headroom, decoded, ScheduleOverride::ForceFullFrame).unwrap();
        let stripe_schedule = ScheduleOverride::ForceStriped { stripe_height: 96 };
        let striped = plan(headroom, decoded, stripe_schedule).unwrap();
        let stripe_owners = &striped.certificate().owner_bytes;
        // These three charges are independent of stripe height. Even without
        // canvases, staging or metadata they exceed the fixed budget.
        let fixed_stripe_floor = stripe_owners["decoded_input"]
            + stripe_owners["final_readback"]
            + super::super::super::OrderedSweepStorage::for_stages(
                geometry,
                striped.stages().iter().map(|stage| &stage.contract),
            )
            .map(|sweep| sweep.work + sweep.dir_result)
            .unwrap();
        assert!(fixed_stripe_floor > fixed.native_working_set_bytes);
        eprintln!("fixed stripe floor: {fixed_stripe_floor} bytes");
        assert_eq!(full.schedule(), ExecutionScheduleKind::FullFrame);
        assert_eq!(striped.stripes().len(), 24);
        let render = |plan: &ExecutionPlan| {
            let image = complete_matrix_scene(geometry.width(), geometry.height());
            let (data, conversion) = convert_decoded_input(image).unwrap();
            let adapter =
                VulkanAdapter::new_f32(context.clone(), recipe.clone(), data, plan, seed).unwrap();
            let mut shell = ExecutionShell::bind(adapter, plan).unwrap();
            shell.prepare_stages().unwrap();
            let mut report = shell.execute_stages().unwrap();
            report.conversion_payload_bytes = conversion;
            assert_eq!(conversion, f32_bytes * 3);
            assert!(conversion <= report.predicted_phases.conversion_bytes);
            assert!(report.upload_reserved_bytes <= report.predicted_phases.upload_bytes);
            assert!(report.execution_reserved_bytes <= report.predicted_phases.execution_bytes);
            let rgb8 = shell.adapter_mut().read_output().unwrap();
            let mut status = [0u32; 4];
            shell
                .adapter()
                .readback_status
                .as_ref()
                .unwrap()
                .read_raw(&mut status)
                .unwrap();
            assert_eq!(
                status,
                [
                    geometry.pixels() as u32,
                    geometry.pixels() as u32,
                    geometry.pixels() as u32,
                    0
                ]
            );
            eprintln!(
                "{:?}: certificate {:?}; report {report:?}",
                plan.schedule(),
                plan.certificate()
            );
            (rgb8, status, report.stage_names)
        };
        let (full_rgb, full_status, full_stages) = render(&full);
        let (striped_rgb, striped_status, striped_stages) = render(&striped);
        assert_eq!(full_stages, striped_stages);
        for stage in [
            "sensor_chroma_denoise",
            "sensor_luma_denoise",
            "camera_lens_blur",
            "camera_diffusion",
            "halation",
            "dir_correction",
            "dir_gaussian",
            "dir_tail",
            "grain",
            "grain_blur",
            "enlarger_diffusion",
            "print_glare",
            "scanner_lens_blur",
            "scanner_unsharp",
        ] {
            assert!(
                full_stages.contains(&stage),
                "missing {stage} in {full_stages:?}"
            );
        }
        assert_eq!(striped_status, full_status);
        assert!(
            striped_rgb == full_rgb,
            "pre-encoding RGB8 differs: {:?}",
            full_rgb
                .iter()
                .zip(&striped_rgb)
                .enumerate()
                .filter(|(_, (a, b))| a != b)
                .take(12)
                .collect::<Vec<_>>()
        );
        for input in [direct, decoded] {
            let admission = recipe.plan_for_input(geometry, device, adaptive, seed, input);
            eprintln!(
                "adaptive {input:?}: {:?}",
                admission
                    .as_ref()
                    .map(|plan| (plan.schedule(), plan.certificate()))
            );
            if let Ok(admitted) = admission {
                let scene = complete_matrix_scene(geometry.width(), geometry.height());
                let output = match input {
                    FrameInputMemory::DecodedF64 {
                        preparation_peak_bytes,
                        ..
                    } => simulate_decoded_with_budget(
                        context.clone(),
                        scene,
                        &parameters,
                        seed,
                        preparation_peak_bytes,
                        adaptive,
                    ),
                    _ => simulate_f32_with_budget(
                        context.clone(),
                        geometry.width(),
                        geometry.height(),
                        convert_decoded_input(scene).unwrap().0,
                        &parameters,
                        seed,
                        adaptive,
                    ),
                }
                .unwrap();
                assert_eq!(output.model_revision, 1);
                assert_eq!(output.report.plan_id, admitted.certificate().plan_id);
                assert!(output.rgb8 == full_rgb);
                eprintln!("adaptive {input:?}: {:?}", output.report);
            }
        }
    }

    fn execute_first_complete_stripe(
        shell: &mut crate::execution::ExecutionShell<VulkanAdapter>,
        plan: &ExecutionPlan,
    ) {
        shell.prepare_stages().unwrap();
        let adapter = shell.adapter_mut();
        adapter.begin_striped_execution().unwrap();
        adapter.prepare_striped_passes(plan).unwrap();
        adapter.begin_stripe(plan.stripes()[0]).unwrap();
        for (stage, result) in plan.stages().iter().zip(plan.cross_epoch_results()) {
            adapter.execute(stage, result).unwrap();
        }
        adapter.flush_batch().unwrap();
        let mut status = [0u32; 4];
        adapter
            .readback_status
            .as_ref()
            .unwrap()
            .read_raw(&mut status)
            .unwrap();
        let covered = (plan.geometry().width() * plan.stripes()[0].height()) as u32;
        assert_eq!(status, [covered, covered, covered, 0]);
    }

    #[test]
    fn complete_striped_recipe_failures_release_reservations_and_retry_from_source() {
        use crate::execution::{
            ExecutionShell, FrameInputMemory, ResourceBudget, ScheduleOverride,
        };
        use std::sync::mpsc::sync_channel;
        use std::time::Duration;

        let Some(context) = GpuContext::new().map(Arc::new) else {
            eprintln!("no Vulkan compute adapter; skipping complete Recipe failure validation");
            return;
        };
        let geometry = FrameGeometry::new(257, 193).unwrap();
        let mut parameters = heavy_striped_recipe();
        let pitch = parameters.camera.film_format_mm * 1000.0 / 257.0;
        parameters.film_render.dir_couplers.diffusion_size_um = 4.0 * pitch;
        parameters.film_render.dir_couplers.diffusion_tail_um = 1.5 * pitch;
        let recipe = BalancedRecipe::new(&parameters).unwrap();
        let original = complete_matrix_scene(geometry.width(), geometry.height());
        let data = || {
            original
                .data
                .iter()
                .map(|&value| value as f32)
                .collect::<Vec<_>>()
        };
        let seed = 42;
        let plan_for = |context: &GpuContext, schedule| {
            recipe
                .plan_for_input_with_override(
                    geometry,
                    DeviceFacts::from_context(context),
                    ResourceBudget::native_working_set(super::super::WORKING_SET_BUDGET),
                    seed,
                    FrameInputMemory::DirectF32 {
                        bytes: geometry.pixels() as u64 * 12,
                    },
                    schedule,
                )
                .unwrap()
        };
        let full = plan_for(&context, ScheduleOverride::ForceFullFrame);
        let expected = execute_input(context.clone(), recipe.clone(), data(), &full, seed).unwrap();
        let schedule = ScheduleOverride::ForceStriped { stripe_height: 47 };
        let plan = plan_for(&context, schedule);
        let bind = |context: Arc<GpuContext>, plan: &ExecutionPlan| {
            let adapter =
                VulkanAdapter::new_f32(context, recipe.clone(), data(), plan, seed).unwrap();
            ExecutionShell::bind(adapter, plan).unwrap()
        };
        let baseline = GpuContext::allocation_stats().live_bytes;

        let limited = Arc::new(
            GpuContext::with_options(&crate::GpuContextOptions {
                max_live_bytes: baseline + 2 * 1024 * 1024,
                ..Default::default()
            })
            .unwrap(),
        );
        let mut failed = bind(limited.clone(), &plan_for(&limited, schedule));
        let before = GpuContext::allocation_stats();
        let submissions = GpuContext::completed_submissions();
        let error = failed.prepare_stages().unwrap_err();
        assert!(
            matches!(error, ShellError::Adapter(ref message) if message.contains("mapped-buffer guard")),
            "{error:?}"
        );
        assert!(
            GpuContext::allocation_stats().total_allocated_bytes > before.total_allocated_bytes
        );
        assert_eq!(GpuContext::allocation_stats().live_bytes, baseline);
        assert_eq!(GpuContext::completed_submissions(), submissions);
        assert!(failed.execute_stages().is_err());
        assert!(failed.adapter().readback.is_none());

        let mut cancelled = bind(context.clone(), &plan);
        execute_first_complete_stripe(&mut cancelled, &plan);
        cancelled
            .adapter_mut()
            .begin_stripe(plan.stripes()[1])
            .unwrap();
        cancelled
            .adapter_mut()
            .execute(&plan.stages()[0], &plan.cross_epoch_results()[0])
            .unwrap();
        let submissions = GpuContext::completed_submissions();
        drop(cancelled);
        assert_eq!(GpuContext::completed_submissions(), submissions);
        assert_eq!(GpuContext::allocation_stats().live_bytes, baseline);

        // Simulate device loss after a fully written frame and before readback.
        let mut lost = bind(context.clone(), &plan);
        lost.prepare_stages().unwrap();
        lost.execute_stages().unwrap();
        context.invalidate_device();
        let error = lost.adapter_mut().read_output().unwrap_err();
        assert!(
            error.to_string().contains("device epoch was lost"),
            "{error}"
        );
        assert!(matches!(
            lost.execute_stages(),
            Err(ShellError::DeviceGenerationChanged { .. })
        ));
        assert!(lost.adapter().readback.is_none());
        assert_eq!(GpuContext::allocation_stats().live_bytes, baseline);
        assert!(matches!(
            ExecutionShell::bind(
                VulkanAdapter::new_f32(context.clone(), recipe.clone(), data(), &plan, seed)
                    .unwrap(),
                &plan
            ),
            Err(ShellError::DeviceEpochAlreadyLost(_))
        ));

        let timeout_context = Arc::new(GpuContext::new().unwrap());
        let timeout_plan = plan_for(&timeout_context, schedule);
        let mut timed = bind(timeout_context.clone(), &timeout_plan);
        execute_first_complete_stripe(&mut timed, &timeout_plan);
        let readback = Arc::downgrade(timed.adapter().readback.as_ref().unwrap());
        let input = Arc::downgrade(timed.adapter().input.as_ref().unwrap());
        let (submitted, submitted_rx) = sync_channel(0);
        let (resume, resume_rx) = sync_channel(0);
        let (output, output_rx) = sync_channel(1);
        let worker = std::thread::spawn(move || {
            timed
                .adapter_mut()
                .begin_stripe(timeout_plan.stripes()[1])
                .unwrap();
            timed
                .adapter_mut()
                .execute(
                    &timeout_plan.stages()[0],
                    &timeout_plan.cross_epoch_results()[0],
                )
                .unwrap();
            crate::context::AFTER_TEST_QUEUE_SUBMIT.with(|slot| {
                slot.replace(Some(Box::new(move || {
                    // A dropped test channel also releases the submission.
                    if submitted.send(()).is_ok() {
                        let _ = resume_rx.recv();
                    }
                })));
            });
            timed.adapter_mut().flush_batch().unwrap();
            let error = timed.adapter_mut().read_output().unwrap_err();
            assert!(
                error.to_string().contains("invalid output status"),
                "{error}"
            );
            assert!(matches!(
                timed.execute_stages(),
                Err(ShellError::DeviceGenerationChanged { .. })
            ));
            output.send(Err(error)).unwrap_err();
        });
        submitted_rx.recv_timeout(Duration::from_secs(15)).unwrap();
        let error =
            crate::backend::wait_for_balanced_output(&timeout_context, output_rx, Duration::ZERO)
                .unwrap_err();
        assert!(error.to_string().contains("finite wait bound"), "{error}");
        assert_eq!(timeout_context.generation().validity_epoch, 1);
        assert!(readback.upgrade().is_some() && input.upgrade().is_some());
        resume.send(()).unwrap();
        worker.join().unwrap();
        assert!(readback.upgrade().is_none() && input.upgrade().is_none());
        assert_eq!(GpuContext::allocation_stats().live_bytes, baseline);

        let retry_context = Arc::new(GpuContext::new().unwrap());
        assert_ne!(
            retry_context.generation().context,
            context.generation().context
        );
        assert_ne!(
            retry_context.generation().context,
            timeout_context.generation().context
        );
        assert_eq!(retry_context.generation().validity_epoch, 0);
        let retry_plan = plan_for(&retry_context, schedule);
        let retry = execute_input(retry_context, recipe, data(), &retry_plan, seed).unwrap();
        assert_eq!(
            (retry.width, retry.height),
            (expected.width, expected.height)
        );
        assert_eq!(retry.model_revision, expected.model_revision);
        assert_eq!(retry.rgb8, expected.rgb8);
        assert_eq!(GpuContext::allocation_stats().live_bytes, baseline);
    }

    fn nonblack_fraction(rgb8: &[u8]) -> f64 {
        let bright = rgb8
            .chunks_exact(3)
            .filter(|pixel| pixel.iter().any(|value| *value > 8))
            .count();
        bright as f64 / (rgb8.len() / 3) as f64
    }

    fn border_means(rgb8: &[u8], width: usize, height: usize) -> [f64; 4] {
        let mut sums = [0.0f64; 4];
        for x in 0..width {
            for channel in 0..3 {
                sums[0] += f64::from(rgb8[(x * 3) + channel]) / 3.0;
                sums[1] += f64::from(rgb8[((height - 1) * width + x) * 3 + channel]) / 3.0;
            }
        }
        for y in 0..height {
            for channel in 0..3 {
                sums[2] += f64::from(rgb8[(y * width) * 3 + channel]) / 3.0;
                sums[3] += f64::from(rgb8[(y * width + width - 1) * 3 + channel]) / 3.0;
            }
        }
        [
            sums[0] / width as f64,
            sums[1] / width as f64,
            sums[2] / height as f64,
            sums[3] / height as f64,
        ]
    }

    #[test]
    fn complete_recipe_spatial_operators_are_shift_invariant_at_borders() {
        let Some(context) = GpuContext::new().map(Arc::new) else {
            return;
        };
        let mut parameters = super::super::complete_recipe_fixture();
        parameters.debug.deactivate_stochastic_effects = true;
        let width = 1024;
        let height = 720;
        let flat = simulate(
            context.clone(),
            RgbImage::filled(width, height, [0.35, 0.3, 0.25]),
            &parameters,
            3,
        )
        .unwrap();
        let mean_at = |x: usize, y: usize, channel: usize| {
            f64::from(flat.rgb8[(y * width + x) * 3 + channel])
        };
        for channel in 0..3 {
            let interior = (2..height - 2)
                .flat_map(|y| (2..width - 2).map(move |x| (x, y)))
                .map(|(x, y)| mean_at(x, y, channel))
                .collect::<Vec<_>>();
            let mean = interior.iter().sum::<f64>() / interior.len() as f64;
            let variance = interior
                .iter()
                .map(|value| (value - mean).powi(2))
                .sum::<f64>()
                / interior.len() as f64;
            assert!(variance.sqrt() < 1.0, "channel {channel} interior std");
            for x in 0..width {
                for y in [0, height - 1] {
                    assert!(
                        (mean_at(x, y, channel) - mean).abs() <= 2.0,
                        "channel {channel} horizontal border y={y}"
                    );
                }
            }
            for y in 0..height {
                for x in [0, width - 1] {
                    assert!(
                        (mean_at(x, y, channel) - mean).abs() <= 2.0,
                        "channel {channel} vertical border x={x}"
                    );
                }
            }
        }
        // A scene mirrored about the vertical axis must stay mirrored: the
        // spatial operators are isotropic and tile traversal is not a
        // directional control.
        let mirror = RgbImage::from_fn(width, height, |x, y| {
            let u = (x.min(width - 1 - x) as f64 + 0.5) / width as f64 * 2.0;
            let v = (y as f64 + 0.5) / height as f64;
            let spot = 2.5 * (-((u - 0.3).powi(2) + (v - 0.4).powi(2)) / 0.0009).exp();
            [
                0.1 + 0.4 * u + spot,
                0.08 + 0.3 * u + 0.6 * spot,
                0.06 + 0.2 * u + 0.3 * spot,
            ]
        });
        let output = simulate(context, mirror, &parameters, 5).unwrap();
        let mut total = 0.0f64;
        let mut maximum = 0u8;
        for y in 0..height {
            for x in 0..width / 2 {
                let left = (y * width + x) * 3;
                let right = (y * width + (width - 1 - x)) * 3;
                for channel in 0..3 {
                    let delta = output.rgb8[left + channel].abs_diff(output.rgb8[right + channel]);
                    total += f64::from(delta);
                    maximum = maximum.max(delta);
                }
            }
        }
        let count = (height * width / 2 * 3) as f64;
        let mean = total / count;
        eprintln!("mirror symmetry: mean {mean:.4}, max {maximum}");
        assert!(mean < 1.0, "mirror mean {mean}");
        assert!(maximum <= 4, "mirror max {maximum}");
        assert!(output.rgb8.iter().any(|value| *value > 8));
    }

    #[test]
    fn complete_recipe_spatial_operators_are_orientation_invariant() {
        let Some(context) = GpuContext::new().map(Arc::new) else {
            return;
        };
        let mut parameters = super::super::complete_recipe_fixture();
        parameters.debug.deactivate_stochastic_effects = true;
        let width = 1024;
        let height = 768;
        let scene = complete_matrix_scene(width, height);
        let rotated = RgbImage::from_fn(height, width, |x, y| {
            let source_x = y;
            let source_y = height - 1 - x;
            let base = (source_y * width + source_x) * 3;
            [scene.data[base], scene.data[base + 1], scene.data[base + 2]]
        });
        let landscape = simulate(context.clone(), scene, &parameters, 9).unwrap();
        let portrait = simulate(context, rotated, &parameters, 9).unwrap();
        assert_eq!((portrait.width, portrait.height), (height, width));
        assert!(portrait.rgb8.iter().any(|value| *value > 8));
        let mut total = 0.0f64;
        let mut maximum = 0u8;
        for x in 0..height {
            for y in 0..width {
                let rotated_index = (y * height + x) * 3;
                let source_index = ((height - 1 - x) * width + y) * 3;
                for channel in 0..3 {
                    let delta = portrait.rgb8[rotated_index + channel]
                        .abs_diff(landscape.rgb8[source_index + channel]);
                    total += f64::from(delta);
                    maximum = maximum.max(delta);
                }
            }
        }
        let mean = total / (width * height * 3) as f64;
        eprintln!("orientation invariance: mean {mean:.4}, max {maximum}");
        assert!(mean < 1.0, "orientation mean {mean}");
        assert!(maximum <= 4, "orientation max {maximum}");
    }

    #[test]
    fn complete_recipe_revised_operators_match_on_a_common_grid() {
        let Some(context) = GpuContext::new().map(Arc::new) else {
            return;
        };
        let mut parameters = super::super::complete_recipe_fixture();
        // DIR and Print glare are explicitly out of the resolution-independence
        // claim (tickets #57/#62 deferred); isolate the revised operators.
        parameters.film_render.dir_couplers.active = false;
        parameters.film_render.grain.active = false;
        parameters.print_render.glare.active = false;
        parameters.debug.deactivate_stochastic_effects = true;
        let native = simulate(
            context.clone(),
            complete_matrix_scene(1536, 1152),
            &parameters,
            0,
        )
        .unwrap();
        let canonical = simulate(
            context.clone(),
            complete_matrix_scene(3072, 2304),
            &parameters,
            0,
        )
        .unwrap();
        for stage in [
            "camera_diffusion",
            "camera_lens_blur",
            "halation",
            "enlarger_diffusion",
            "scanner_lens_blur",
            "scanner_unsharp",
        ] {
            assert!(
                native.report.stage_names.contains(&stage),
                "missing {stage} in {:?}",
                native.report.stage_names
            );
        }
        let reduced = reduce_2x_u8(&canonical.rgb8, 1536, 1152);
        let (mean, maximum) = u8_delta(&native.rgb8, &reduced);
        eprintln!("complete revised common grid: mean {mean:.4}, max {maximum}");
        // Frozen budget for the intentional arithmetic revision; measured
        // 0.0377 mean / 6 max.
        assert!(mean < 0.25, "complete common-grid mean {mean}");
        assert!(maximum <= 12, "complete common-grid max {maximum}");
        for channel in 0..3 {
            let native_energy = native
                .rgb8
                .iter()
                .skip(channel)
                .step_by(3)
                .map(|value| f64::from(*value))
                .sum::<f64>();
            let canonical_energy = reduced
                .iter()
                .skip(channel)
                .step_by(3)
                .map(|value| f64::from(*value))
                .sum::<f64>();
            let relative = (native_energy - canonical_energy).abs() / native_energy.max(1.0);
            eprintln!("complete revised channel {channel} relative energy {relative:.4}");
            assert!(relative < 0.02, "channel {channel} energy {relative}");
        }
    }

    #[test]
    fn complete_recipe_alternating_geometries_and_recipes_are_output_neutral() {
        let Some(context) = GpuContext::new().map(Arc::new) else {
            return;
        };
        let complete = super::super::complete_recipe_fixture();
        let mut other = super::super::halation_fixture();
        other.film_render.grain.active = false;
        other.camera.diffusion_filter.active = false;
        other.enlarger.diffusion_filter.active = false;
        other.print_render.glare.active = false;
        let scene = complete_matrix_scene(2048, 1536);
        let first = simulate(context.clone(), scene.clone(), &complete, 4).unwrap();
        // Prepare unrelated recipe/geometry state between the two runs.
        let _ = simulate(
            context.clone(),
            complete_matrix_scene(1536, 1152),
            &other,
            4,
        )
        .unwrap();
        let second = simulate(context, scene, &complete, 4).unwrap();
        assert_eq!(
            first.rgb8, second.rgb8,
            "alternating recipe/geometry changed a repeated request"
        );
    }

    #[test]
    fn complete_recipe_cropped_subwindow_keeps_exact_geometry() {
        let Some(context) = GpuContext::new().map(Arc::new) else {
            return;
        };
        let parameters = super::super::complete_recipe_fixture();
        // A crop is uploaded as its own frame: the engine must keep the exact
        // requested geometry and full coverage. Pre-crop pitch provenance is a
        // request/app contract, not an engine-side rescale.
        let full = complete_matrix_scene(3072, 2048);
        let width = 2048;
        let height = 1365;
        let (origin_x, origin_y) = (512, 341);
        let cropped = RgbImage::from_fn(width, height, |x, y| {
            let base = ((origin_y + y) * 3072 + origin_x + x) * 3;
            [full.data[base], full.data[base + 1], full.data[base + 2]]
        });
        let output = simulate(context, cropped, &parameters, 13).unwrap();
        assert_eq!((output.width, output.height), (width, height));
        assert_eq!(output.report.stage_names, COMPLETE_NEGATIVE_STAGES);
        assert!(nonblack_fraction(&output.rgb8) > 0.5);
        for mean in border_means(&output.rgb8, width, height) {
            assert!(mean > 2.0, "cropped border mean {mean}");
        }
    }

    #[test]
    fn complete_recipe_grain_moments_hold_over_equal_physical_areas() {
        let Some(context) = GpuContext::new().map(Arc::new) else {
            return;
        };
        let mut parameters = super::super::complete_recipe_fixture();
        parameters.debug.deactivate_spatial_effects = true;
        parameters.film_render.dir_couplers.active = false;
        parameters.film_render.grain.active = true;
        parameters.film_render.grain.sublayers_active = true;
        parameters.film_render.grain.blur = 0.65;
        parameters.film_render.grain.blur_dye_clouds_um = 1.0;
        parameters.film_render.grain.micro_structure = [0.2, 30.0];
        let base = 512;
        let factor = 4;
        let coarse = simulate(
            context.clone(),
            RgbImage::filled(base, base, [0.45, 0.4, 0.35]),
            &parameters,
            21,
        )
        .unwrap();
        let fine = simulate(
            context.clone(),
            RgbImage::filled(base * factor, base * factor, [0.45, 0.4, 0.35]),
            &parameters,
            21,
        )
        .unwrap();
        let block_mean = |rgb: &[u8], width: usize, bx: usize, by: usize, channel: usize| {
            let mut total = 0.0;
            for y in 0..factor {
                for x in 0..factor {
                    total +=
                        f64::from(rgb[((by * factor + y) * width + bx * factor + x) * 3 + channel]);
                }
            }
            total / (factor * factor) as f64
        };
        let fine_width = base * factor;
        for channel in 0..3 {
            let coarse_values = (4..base - 4)
                .flat_map(|y| (4..base - 4).map(move |x| (x, y)))
                .map(|(x, y)| f64::from(coarse.rgb8[(y * base + x) * 3 + channel]))
                .collect::<Vec<_>>();
            let fine_values = (4..base - 4)
                .flat_map(|y| (4..base - 4).map(move |x| (x, y)))
                .map(|(x, y)| block_mean(&fine.rgb8, fine_width, x, y, channel))
                .collect::<Vec<_>>();
            let moments = |values: &[f64]| {
                let mean = values.iter().sum::<f64>() / values.len() as f64;
                let variance =
                    values.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / values.len() as f64;
                (mean, variance)
            };
            let (coarse_mean, coarse_variance) = moments(&coarse_values);
            let (fine_mean, fine_variance) = moments(&fine_values);
            eprintln!(
                "grain channel {channel}: mean {coarse_mean:.3}/{fine_mean:.3}, variance {coarse_variance:.3}/{fine_variance:.3}"
            );
            assert!(
                (coarse_mean - fine_mean).abs() <= 0.08 * coarse_mean.max(1.0),
                "channel {channel} equal-area mean {coarse_mean} vs {fine_mean}"
            );
            assert!(
                (coarse_variance - fine_variance).abs() <= 0.5 * coarse_variance.max(0.5),
                "channel {channel} equal-area variance {coarse_variance} vs {fine_variance}"
            );
        }
    }

    #[test]
    fn complete_recipe_geometry_matrix_preserves_stage_order_and_coverage() {
        let Some(context) = GpuContext::new().map(Arc::new) else {
            return;
        };
        let parameters = super::super::complete_recipe_fixture();
        let cases = [
            (2048usize, 2048usize, "1:1 2048"),
            (2048, 1536, "4:3 2048"),
            (3072, 2048, "3:2 3072"),
            (2048, 1152, "16:9 2048"),
            (2445, 1024, "2.39:1 2445"),
            (3072, 1024, "3:1 3072"),
            (1536, 2048, "4:3 portrait"),
            (1152, 2048, "16:9 portrait"),
            (1024, 2445, "2.39:1 tall"),
            (2049, 1366, "odd 3:2 2049"),
            (3073, 2049, "odd 3:2 3073"),
            (4096, 1024, "4:1 4096"),
            (6144, 512, "12:1 6144"),
        ];
        for (width, height, label) in cases {
            let output = simulate(
                context.clone(),
                complete_matrix_scene(width, height),
                &parameters,
                7,
            )
            .unwrap_or_else(|error| panic!("{label}: {error:?}"));
            assert_eq!((output.width, output.height), (width, height), "{label}");
            assert_eq!(
                output.report.stage_names, COMPLETE_NEGATIVE_STAGES,
                "{label}: stage order"
            );
            assert_eq!(
                output.report.executed_stages,
                COMPLETE_NEGATIVE_STAGES.len(),
                "{label}: all stages executed"
            );
            let nonblack = nonblack_fraction(&output.rgb8);
            assert!(nonblack > 0.5, "{label}: non-black fraction {nonblack}");
            for (index, mean) in border_means(&output.rgb8, width, height)
                .into_iter()
                .enumerate()
            {
                assert!(mean > 2.0, "{label}: border {index} mean {mean}");
            }
        }
    }

    #[test]
    fn complete_positive_recipe_omits_print_stages_and_keeps_direct_scan() {
        let Some(context) = GpuContext::new().map(Arc::new) else {
            return;
        };
        let parameters = super::super::complete_positive_recipe_fixture();
        let output = simulate(context, complete_matrix_scene(3072, 2048), &parameters, 7).unwrap();
        assert_eq!((output.width, output.height), (3072, 2048));
        assert_eq!(output.report.stage_names, COMPLETE_POSITIVE_STAGES);
        assert_eq!(
            output.report.executed_stages,
            COMPLETE_POSITIVE_STAGES.len()
        );
        assert!(output.rgb8.iter().any(|value| *value > 8));
    }

    #[test]
    fn complete_recipe_repeats_identically_for_the_same_request() {
        let Some(context) = GpuContext::new().map(Arc::new) else {
            return;
        };
        let parameters = super::super::complete_recipe_fixture();
        for (width, height) in [(2048, 1536), (3073, 2049)] {
            let first = simulate(
                context.clone(),
                complete_matrix_scene(width, height),
                &parameters,
                11,
            )
            .unwrap();
            let second = simulate(
                context.clone(),
                complete_matrix_scene(width, height),
                &parameters,
                11,
            )
            .unwrap();
            assert_eq!(
                first.rgb8, second.rgb8,
                "{width}x{height}: cold/warm repetition drift"
            );
            let other_seed = simulate(
                context.clone(),
                complete_matrix_scene(width, height),
                &parameters,
                12,
            )
            .unwrap();
            assert_ne!(
                first.rgb8, other_seed.rgb8,
                "{width}x{height}: seed ignored"
            );
        }
    }

    #[test]
    fn canonical_diffusion_family_aspect_matrix_matches_native() {
        let Some(context) = GpuContext::new().map(Arc::new) else {
            return;
        };
        for family in spektrafilm::model::diffusion::DIFFUSION_FAMILIES {
            let diffusion = family_parameters(family, 1.0);
            for (native_width, native_height, label) in [
                (1536usize, 1024usize, "3:2"),
                (1024, 1536, "2:3 transposed"),
            ] {
                let (mean, maximum) = canonical_common_grid(
                    &context,
                    DiffusionPlacement::Camera,
                    &diffusion,
                    native_width,
                    native_height,
                );
                eprintln!("{family} {label}: mean {mean:.6}, max {maximum:.6}");
                assert!(
                    mean < CANONICAL_MEAN_BUDGET,
                    "{family} {label}: mean {mean}"
                );
                assert!(
                    maximum < CANONICAL_MAX_BUDGET,
                    "{family} {label}: max {maximum}"
                );
            }
        }
    }

    #[test]
    fn canonical_diffusion_all_families_and_placements_match_native_on_a_common_grid() {
        let Some(context) = GpuContext::new().map(Arc::new) else {
            return;
        };
        let custom_cases = [
            (
                DiffusionPlacement::Camera,
                spektrafilm::params::DiffusionFilterParams {
                    active: true,
                    filter_family: "pro_mist".to_string(),
                    strength: 1.4,
                    spatial_scale: 1.0,
                    halo_warmth: 0.8,
                    core_intensity: 0.4,
                    core_size: 1.2,
                    halo_intensity: 0.7,
                    halo_size: 0.9,
                    bloom_intensity: 1.3,
                    bloom_size: 0.8,
                },
            ),
            (
                DiffusionPlacement::Enlarger,
                spektrafilm::params::DiffusionFilterParams {
                    active: true,
                    filter_family: "cinebloom".to_string(),
                    strength: 0.75,
                    spatial_scale: 1.0,
                    halo_warmth: -0.6,
                    core_intensity: 1.3,
                    core_size: 0.7,
                    halo_intensity: 0.5,
                    halo_size: 1.4,
                    bloom_intensity: 0.9,
                    bloom_size: 1.1,
                },
            ),
        ];
        for placement in [DiffusionPlacement::Camera, DiffusionPlacement::Enlarger] {
            for family in spektrafilm::model::diffusion::DIFFUSION_FAMILIES {
                let diffusion = family_parameters(family, 0.5);
                let (mean, maximum) =
                    canonical_common_grid(&context, placement, &diffusion, 1536, 512);
                eprintln!("{placement:?} {family}: mean {mean:.6}, max {maximum:.6}");
                assert!(
                    mean < CANONICAL_MEAN_BUDGET,
                    "{placement:?} {family}: mean {mean}"
                );
                assert!(
                    maximum < CANONICAL_MAX_BUDGET,
                    "{placement:?} {family}: max {maximum}"
                );
            }
            let custom = custom_cases
                .iter()
                .find(|(case, _)| *case == placement)
                .map(|(_, params)| params.clone())
                .unwrap();
            let (mean, maximum) = canonical_common_grid(&context, placement, &custom, 1536, 512);
            eprintln!("{placement:?} custom: mean {mean:.6}, max {maximum:.6}");
            assert!(
                mean < CANONICAL_MEAN_BUDGET,
                "{placement:?} custom mean {mean}"
            );
            assert!(
                maximum < CANONICAL_MAX_BUDGET,
                "{placement:?} custom max {maximum}"
            );
        }
    }

    fn reduce_2x_u8(values: &[u8], width: usize, height: usize) -> Vec<u8> {
        let mut reduced = vec![0u8; width * height * 3];
        for y in 0..height {
            for x in 0..width {
                for channel in 0..3 {
                    let mut total = 0u32;
                    for dy in 0..2 {
                        for dx in 0..2 {
                            total += u32::from(
                                values[((2 * y + dy) * 2 * width + 2 * x + dx) * 3 + channel],
                            );
                        }
                    }
                    reduced[(y * width + x) * 3 + channel] = ((total + 2) / 4) as u8;
                }
            }
        }
        reduced
    }

    fn u8_delta(first: &[u8], second: &[u8]) -> (f64, u8) {
        let mut sum = 0u64;
        let mut maximum = 0u8;
        for (a, b) in first.iter().zip(second) {
            let difference = a.abs_diff(*b);
            sum += u64::from(difference);
            maximum = maximum.max(difference);
        }
        (sum as f64 / first.len() as f64, maximum)
    }

    #[test]
    fn canonical_combined_camera_enlarger_preserves_common_grid_and_both_contributions() {
        let Some(context) = GpuContext::new().map(Arc::new) else {
            return;
        };
        let mut parameters = super::super::grain_only_fixture();
        parameters.film_render.grain.active = false;
        parameters.film_render.dir_couplers.active = false;
        parameters.camera.diffusion_filter = family_parameters("black_pro_mist", 0.5);
        parameters.enlarger.diffusion_filter = family_parameters("black_pro_mist", 0.5);
        let native =
            simulate(context.clone(), diffusion_scene(1536, 1024), &parameters, 0).unwrap();
        let canonical =
            simulate(context.clone(), diffusion_scene(3072, 2048), &parameters, 0).unwrap();
        assert!(native.report.stage_names.contains(&"camera_diffusion"));
        assert!(native.report.stage_names.contains(&"enlarger_diffusion"));
        let reduced = reduce_2x_u8(&canonical.rgb8, 1536, 1024);
        let (mean, maximum) = u8_delta(&native.rgb8, &reduced);
        eprintln!("combined camera+enlarger common grid: mean {mean:.4}, max {maximum}");
        // Frozen combined code-value budget for this intentional arithmetic
        // revision; measured 0.0146 mean / 4 max.
        assert!(mean < 0.5, "combined mean {mean}");
        assert!(maximum <= 16, "combined max {maximum}");

        // Both placements must change the image; neither is a silent no-op or
        // a double application of one fit.
        let mut camera_only = parameters.clone();
        camera_only.enlarger.diffusion_filter.active = false;
        let mut enlarger_only = parameters.clone();
        enlarger_only.camera.diffusion_filter.active = false;
        let camera = simulate(
            context.clone(),
            diffusion_scene(1536, 1024),
            &camera_only,
            0,
        )
        .unwrap();
        let enlarger = simulate(
            context.clone(),
            diffusion_scene(1536, 1024),
            &enlarger_only,
            0,
        )
        .unwrap();
        assert!(!camera.report.stage_names.contains(&"enlarger_diffusion"));
        assert!(!enlarger.report.stage_names.contains(&"camera_diffusion"));
        let (camera_delta, _) = u8_delta(&native.rgb8, &camera.rgb8);
        let (enlarger_delta, _) = u8_delta(&native.rgb8, &enlarger.rgb8);
        assert!(camera_delta > 0.05, "camera-only did not change the image");
        assert!(
            enlarger_delta > 0.05,
            "enlarger-only did not change the image"
        );
    }

    #[test]
    fn every_family_stage_matches_the_scalar_scientific_operator() {
        use spektrafilm::model::diffusion::apply_diffusion_filter_um;

        let Some(context) = GpuContext::new().map(Arc::new) else {
            return;
        };
        const WIDTH: usize = 257;
        const HEIGHT: usize = 259;
        let input = RgbImage::from_fn(WIDTH, HEIGHT, |x, y| {
            if x == WIDTH / 2 && y == HEIGHT / 2 {
                [1.0, 0.8, 0.6]
            } else {
                [0.0, 0.0, 0.0]
            }
        });
        let pitch = 35_000.0 / WIDTH.max(HEIGHT) as f64;
        for family in spektrafilm::model::diffusion::DIFFUSION_FAMILIES {
            let mut diffusion = family_parameters(family, 0.5);
            diffusion.halo_warmth = 0.2;
            let actual = run_camera_diffusion(&context, &diffusion, &input);
            let expected = apply_diffusion_filter_um(&input, &diffusion, pitch);
            let mean = actual
                .iter()
                .zip(&expected.data)
                .map(|(actual, expected)| (actual - expected).abs())
                .sum::<f64>()
                / actual.len() as f64;
            eprintln!("{family} scalar operator mean abs {mean:.3e}");
            assert!(mean < 1.0e-5, "{family} scalar operator mean {mean}");
            for channel in 0..3 {
                let actual_energy = actual.iter().skip(channel).step_by(3).sum::<f64>();
                let expected_energy = expected.data.iter().skip(channel).step_by(3).sum::<f64>();
                let relative =
                    (actual_energy - expected_energy).abs() / expected_energy.abs().max(1e-9);
                assert!(
                    relative < 0.005,
                    "{family} channel {channel} energy {relative}"
                );
            }
        }
    }

    #[test]
    fn canonical_enlarger_only_pipeline_matches_native_on_a_common_grid() {
        let Some(context) = GpuContext::new().map(Arc::new) else {
            return;
        };
        let mut parameters = super::super::grain_only_fixture();
        parameters.film_render.grain.active = false;
        parameters.film_render.dir_couplers.active = false;
        parameters.camera.diffusion_filter.active = false;
        parameters.enlarger.diffusion_filter = family_parameters("black_pro_mist", 0.5);
        let native =
            simulate(context.clone(), diffusion_scene(1536, 1024), &parameters, 0).unwrap();
        let canonical =
            simulate(context.clone(), diffusion_scene(3072, 2048), &parameters, 0).unwrap();
        assert!(native.report.stage_names.contains(&"enlarger_diffusion"));
        assert!(!native.report.stage_names.contains(&"camera_diffusion"));
        let reduced = reduce_2x_u8(&canonical.rgb8, 1536, 1024);
        let (mean, maximum) = u8_delta(&native.rgb8, &reduced);
        eprintln!("enlarger-only common grid: mean {mean:.4}, max {maximum}");
        assert!(mean < 0.5, "enlarger-only mean {mean}");
        assert!(maximum <= 16, "enlarger-only max {maximum}");
    }

    #[test]
    fn positive_scan_with_camera_diffusion_skips_print_and_matches_common_grid() {
        let Some(context) = GpuContext::new().map(Arc::new) else {
            return;
        };
        let mut parameters = super::super::positive_fixture();
        parameters.debug.deactivate_spatial_effects = false;
        parameters.film_render.halation.active = false;
        parameters.film_render.grain.active = false;
        parameters.film_render.dir_couplers.active = false;
        parameters.print_render.glare.active = false;
        parameters.camera.lens_blur_um = 0.0;
        parameters.enlarger.lens_blur = 0.0;
        parameters.scanner.lens_blur = 0.0;
        parameters.scanner.unsharp_mask = [0.0, 0.0];
        parameters.camera.diffusion_filter = family_parameters("pro_mist", 0.5);
        parameters.enlarger.diffusion_filter = family_parameters("cinebloom", 0.5);
        let native =
            simulate(context.clone(), diffusion_scene(1536, 1024), &parameters, 0).unwrap();
        let canonical =
            simulate(context.clone(), diffusion_scene(3072, 2048), &parameters, 0).unwrap();
        assert!(native.report.stage_names.contains(&"camera_diffusion"));
        assert!(!native.report.stage_names.contains(&"enlarger_diffusion"));
        assert!(!native.report.stage_names.contains(&"print"));
        assert!(native.rgb8.iter().any(|value| *value > 0));
        let reduced = reduce_2x_u8(&canonical.rgb8, 1536, 1024);
        let (mean, maximum) = u8_delta(&native.rgb8, &reduced);
        eprintln!("positive scan common grid: mean {mean:.4}, max {maximum}");
        assert!(mean < 0.5, "positive scan mean {mean}");
        assert!(maximum <= 16, "positive scan max {maximum}");
    }

    #[test]
    fn narrow_diffusion_families_match_the_unified_reference() {
        let Some(context) = GpuContext::new().map(Arc::new) else {
            return;
        };
        let input = diffusion_scene(257, 193);
        // The wide Pro-Mist/CineBloom Reference discrepancy is a separate
        // recorded Reference investigation; these are the families where the
        // unified Reference is established for this comparison.
        for family in ["glimmerglass", "black_pro_mist"] {
            let mut parameters = super::super::grain_only_fixture();
            parameters.film_render.grain.active = false;
            parameters.film_render.dir_couplers.active = false;
            parameters.film_render.halation.active = false;
            parameters.print_render.glare.active = false;
            parameters.debug.deactivate_stochastic_effects = true;
            parameters.camera.diffusion_filter = family_parameters(family, 0.5);
            let (mean_limit, p99_limit, max_limit) = match family {
                "glimmerglass" => (0.01, 0, 1),
                _ => (0.05, 1, 2),
            };
            spatial_differential(
                &format!("{family} diffusion"),
                context.clone(),
                &parameters,
                &input,
                0,
                mean_limit,
                p99_limit,
                max_limit,
            );
        }
    }

    #[test]
    fn canonical_diffusion_impulse_preserves_energy_warmth_and_isotropy() {
        use spektrafilm::params::DiffusionFilterParams;

        let Some(context) = GpuContext::new().map(Arc::new) else {
            return;
        };
        let parameters = |strength: f64, warmth: f64| DiffusionFilterParams {
            active: true,
            filter_family: "pro_mist".to_string(),
            strength,
            halo_warmth: warmth,
            ..DiffusionFilterParams::default()
        };
        let channel_sums = |values: &[f64]| -> [f64; 3] {
            let mut sums = [0.0; 3];
            for pixel in values.chunks_exact(3) {
                for channel in 0..3 {
                    sums[channel] += pixel[channel];
                }
            }
            sums
        };

        let native = run_camera_diffusion(
            &context,
            &parameters(1.0, 0.0),
            &impulse_scene(1536, 768, 1),
        );
        let reduced = reduce_2x(
            &run_camera_diffusion(
                &context,
                &parameters(1.0, 0.0),
                &impulse_scene(3072, 1536, 2),
            ),
            1536,
            768,
        );
        let native_sums = channel_sums(&native);
        let reduced_sums = channel_sums(&reduced);
        for channel in 0..3 {
            let relative = (native_sums[channel] - reduced_sums[channel]).abs()
                / native_sums[channel].abs().max(1e-9);
            assert!(
                relative < 0.001,
                "channel {channel} common-grid energy {relative}"
            );
        }
        // Radial symmetry: the first channel's second moments about the
        // centroid must agree along x and y.
        let (mut sx, mut sy, mut sxx, mut syy, mut total) = (0.0, 0.0, 0.0, 0.0, 0.0);
        for y in 0..768 {
            for x in 0..1536 {
                let value = reduced[(y * 1536 + x) * 3];
                sx += x as f64 * value;
                sy += y as f64 * value;
                total += value;
            }
        }
        let cx = sx / total;
        let cy = sy / total;
        for y in 0..768 {
            for x in 0..1536 {
                let value = reduced[(y * 1536 + x) * 3];
                sxx += (x as f64 - cx).powi(2) * value;
                syy += (y as f64 - cy).powi(2) * value;
            }
        }
        let ratio = (sxx / syy).sqrt();
        assert!((ratio - 1.0).abs() < 0.05, "impulse isotropy ratio {ratio}");
        // Warmth must move channel energy in the same direction on the
        // canonical grid as on the native grid.
        let warm = reduce_2x(
            &run_camera_diffusion(
                &context,
                &parameters(1.0, 0.8),
                &impulse_scene(3072, 1536, 2),
            ),
            1536,
            768,
        );
        let warm_sums = channel_sums(&warm);
        let cool_ratio = reduced_sums[0] / reduced_sums[2];
        let warm_ratio = warm_sums[0] / warm_sums[2];
        assert!(
            warm_ratio > cool_ratio,
            "warmth did not raise R/B: cool {cool_ratio}, warm {warm_ratio}"
        );
        // Strength only changes the scatter mix, not the normalized PSF
        // energy.
        for strength in [0.25, 2.0] {
            let sums = channel_sums(&run_camera_diffusion(
                &context,
                &parameters(strength, 0.0),
                &impulse_scene(1536, 768, 1),
            ));
            for channel in 0..3 {
                let relative =
                    (sums[channel] - native_sums[channel]).abs() / native_sums[channel].abs();
                assert!(
                    relative < 0.001,
                    "strength {strength} channel {channel} energy {relative}"
                );
            }
        }
        // Stronger diffusion deflects more energy out of the exact 5x5 core.
        let core = |values: &[f64]| -> f64 {
            let mut total = 0.0;
            for y in 381..387 {
                for x in 765..771 {
                    total += values[(y * 1536 + x) * 3];
                }
            }
            total
        };
        let low = run_camera_diffusion(
            &context,
            &parameters(0.25, 0.0),
            &impulse_scene(1536, 768, 1),
        );
        let high = run_camera_diffusion(
            &context,
            &parameters(2.0, 0.0),
            &impulse_scene(1536, 768, 1),
        );
        let low_deflected = 1.0 - core(&low) / channel_sums(&low)[0];
        let high_deflected = 1.0 - core(&high) / channel_sums(&high)[0];
        assert!(
            high_deflected > low_deflected,
            "strength did not raise the deflected fraction: {low_deflected} -> {high_deflected}"
        );
    }

    #[test]
    fn canonical_diffusion_edge_width_matches_native() {
        use spektrafilm::params::DiffusionFilterParams;

        let Some(context) = GpuContext::new().map(Arc::new) else {
            return;
        };
        // A narrow vertical step keeps the physical edge frequency above the
        // diffusion cutoff while avoiding a hard-pixel alias.
        let scene = |width: usize, height: usize| {
            RgbImage::from_fn(width, height, |x, _| {
                let u = (x as f64 + 0.5) / width as f64;
                let t = ((u - 0.5) * width as f64).clamp(-1.0, 1.0);
                let s = 0.5 + 0.5 * t;
                let s = s * s * (3.0 - 2.0 * s);
                [0.05 + 0.8 * s, 0.03 + 0.6 * s, 0.02 + 0.4 * s]
            })
        };
        let diffusion = DiffusionFilterParams {
            active: true,
            filter_family: "pro_mist".to_string(),
            strength: 1.0,
            ..DiffusionFilterParams::default()
        };
        let edge_width = |profile: &[f64]| -> f64 {
            let low = profile.iter().copied().fold(f64::INFINITY, f64::min);
            let high = profile.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let level = |fraction: f64| -> f64 {
                let target = low + (high - low) * fraction;
                for index in 1..profile.len() {
                    let a = profile[index - 1];
                    let b = profile[index];
                    if (a - target) * (b - target) <= 0.0 && a != b {
                        return index as f64 - 1.0 + (target - a) / (b - a);
                    }
                }
                f64::NAN
            };
            level(0.9) - level(0.1)
        };
        let row_profile = |values: &[f64], width: usize, height: usize| -> Vec<f64> {
            (0..width)
                .map(|x| values[((height / 2) * width + x) * 3])
                .collect()
        };

        let native = run_camera_diffusion(&context, &diffusion, &scene(1536, 768));
        let canonical = reduce_2x(
            &run_camera_diffusion(&context, &diffusion, &scene(3072, 1536)),
            1536,
            768,
        );
        let native_width = edge_width(&row_profile(&native, 1536, 768));
        let canonical_width = edge_width(&row_profile(&canonical, 1536, 768));
        let relative = (native_width - canonical_width).abs() / native_width;
        eprintln!(
            "edge 10-90 width: native {native_width:.3} px, canonical {canonical_width:.3} px, relative {relative:.4}"
        );
        assert!(relative < 0.05, "edge width relative difference {relative}");
        // The positive PSF must not introduce edge ringing.
        let profile = row_profile(&canonical, 1536, 768);
        for window in profile.windows(2) {
            assert!(
                window[1] >= window[0] - 1.0e-4,
                "edge response is not monotonic: {} -> {}",
                window[0],
                window[1]
            );
        }
    }

    #[test]
    fn canonical_diffusion_preserves_a_flat_field_channel_energy() {
        use spektrafilm::params::DiffusionFilterParams;

        let Some(context) = GpuContext::new().map(Arc::new) else {
            return;
        };
        let diffusion = DiffusionFilterParams {
            active: true,
            filter_family: "black_pro_mist".to_string(),
            strength: 1.4,
            ..DiffusionFilterParams::default()
        };
        const WIDTH: usize = 3072;
        const HEIGHT: usize = 2048;
        let input = RgbImage::filled(WIDTH, HEIGHT, [0.31, 0.47, 0.63]);
        let actual = run_camera_diffusion(&context, &diffusion, &input);
        for (index, value) in actual.iter().enumerate() {
            let expected = input.data[index];
            assert!(
                (value - expected).abs() < 2.0e-5,
                "flat-field channel {} at {index}: {value} versus {expected}",
                index % 3
            );
        }
    }

    #[test]
    fn nonfinite_values_cannot_become_valid_development_pixels() {
        let configured = super::super::halation_fixture();
        let tables = super::super::layout::tables(&configured).unwrap();
        let source = [
            f32::NAN,
            f32::NAN,
            f32::NAN,
            f32::INFINITY,
            f32::INFINITY,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NEG_INFINITY,
            f32::NEG_INFINITY,
            0.184,
            0.184,
            0.184,
        ];
        let Some(context) = GpuContext::new().map(Arc::new) else {
            return;
        };
        let input = Arc::new(
            context
                .buffer(48, vk::BufferUsageFlags::STORAGE_BUFFER)
                .unwrap(),
        );
        input.write_raw(&source).unwrap();
        let table_values = Arc::new(
            context
                .buffer(tables.frame_bytes(), vk::BufferUsageFlags::STORAGE_BUFFER)
                .unwrap(),
        );
        table_values.write_raw(&tables.values).unwrap();
        let output = Arc::new(
            context
                .buffer(48, vk::BufferUsageFlags::STORAGE_BUFFER)
                .unwrap(),
        );
        let origin = Arc::new(
            context
                .buffer(256, vk::BufferUsageFlags::STORAGE_BUFFER)
                .unwrap(),
        );
        origin.write_raw(&[0u32, 0]).unwrap();
        let params = Arc::new(
            context
                .buffer(
                    std::mem::size_of::<super::super::layout::BaseParams>() as u64,
                    vk::BufferUsageFlags::UNIFORM_BUFFER,
                )
                .unwrap(),
        );
        params
            .write(&base_params(&configured, 4, 1, 3, tables.layout, None).unwrap())
            .unwrap();
        let kernel = Kernel::new(&context, "balanced-develop-nonfinite", BASE_SHADER, 5).unwrap();
        let mut graph = ComputeGraph::new(&context, 1).unwrap();
        graph
            .dispatch(
                &kernel,
                &[&params, &input, &table_values, &output, &origin],
                4,
                1,
            )
            .unwrap();
        graph.finish().unwrap();
        let mut actual = [0.0f32; 12];
        output.read_f32(&mut actual).unwrap();
        assert!(actual[..9].iter().all(|value| value.is_nan()));
        assert!(actual[9..].iter().all(|value| value.is_finite()));

        let params = Arc::new(
            context
                .buffer(
                    std::mem::size_of::<OutputParams>() as u64,
                    vk::BufferUsageFlags::UNIFORM_BUFFER,
                )
                .unwrap(),
        );
        let mut dev_params = output_params(&configured, 4, 1, tables.layout, None).unwrap();
        dev_params.curve_search_padding = [2, 0, 0];
        params.write(&dev_params).unwrap();
        let midgray = Arc::new(
            context
                .buffer(
                    (MIDGRAY_PREPARED_FLOATS * 4) as u64,
                    vk::BufferUsageFlags::STORAGE_BUFFER,
                )
                .unwrap(),
        );
        let status = Arc::new(
            context
                .buffer(16, vk::BufferUsageFlags::STORAGE_BUFFER)
                .unwrap(),
        );
        status.write_raw(&[0u32; 4]).unwrap();
        let kernel = Kernel::new(
            &context,
            "balanced-print-develop-nonfinite",
            PRINT_SHADER,
            7,
        )
        .unwrap();
        let mut graph = ComputeGraph::new(&context, 1).unwrap();
        graph
            .dispatch(
                &kernel,
                &[
                    &params,
                    &input,
                    &table_values,
                    &midgray,
                    &output,
                    &status,
                    &origin,
                ],
                4,
                1,
            )
            .unwrap();
        graph.finish().unwrap();
        output.read_f32(&mut actual).unwrap();
        let mut counters = [0u32; 4];
        status.read_raw(&mut counters).unwrap();
        assert!(counters[3] != 0);
        assert!(actual[..9].iter().all(|value| value.is_nan()));
        assert!(actual[9..].iter().all(|value| value.is_finite()));
    }

    #[test]
    fn factor_256_reduction_covers_all_chunks_and_odd_edges() {
        let Some(context) = GpuContext::new().map(Arc::new) else {
            return;
        };
        const WIDTH: usize = 513;
        const HEIGHT: usize = 517;
        const LEVEL_WIDTH: usize = 3;
        const LEVEL_HEIGHT: usize = 3;
        let input = RgbImage::from_fn(WIDTH, HEIGHT, |x, y| {
            let base = ((x * 13 + y * 7) % 251) as f64 / 10.0;
            let edge = if x == WIDTH - 1 || y == HEIGHT - 1 {
                100.0
            } else {
                0.0
            };
            [base + edge, 0.5 * base + edge, 0.25 * base + edge]
        });
        let source = Arc::new(
            context
                .buffer(
                    (input.data.len() * 4) as u64,
                    vk::BufferUsageFlags::STORAGE_BUFFER,
                )
                .unwrap(),
        );
        source.write_f32_from_f64(&input.data).unwrap();
        let destination = Arc::new(
            context
                .buffer(
                    (LEVEL_WIDTH * LEVEL_HEIGHT * 3 * 4) as u64,
                    vk::BufferUsageFlags::STORAGE_BUFFER,
                )
                .unwrap(),
        );
        let dummy = Arc::new(
            context
                .buffer(16, vk::BufferUsageFlags::STORAGE_BUFFER)
                .unwrap(),
        );
        let origin = Arc::new(
            context
                .buffer(256, vk::BufferUsageFlags::STORAGE_BUFFER)
                .unwrap(),
        );
        origin.write_raw(&[0u32, 0]).unwrap();
        let kernel = Kernel::new(
            &context,
            "balanced-diffusion-reduction-test",
            DIFFUSION_SHADER,
            6,
        )
        .unwrap();
        let mut graph = ComputeGraph::new(&context, 16).unwrap();
        for chunk_y in 0..4u32 {
            for chunk_x in 0..4u32 {
                let operation = if chunk_x == 3 && chunk_y == 3 { 5 } else { 1 };
                let params = Arc::new(
                    context
                        .buffer(
                            std::mem::size_of::<DiffusionPassParams>() as u64,
                            vk::BufferUsageFlags::UNIFORM_BUFFER,
                        )
                        .unwrap(),
                );
                params
                    .write(&DiffusionPassParams {
                        width: LEVEL_WIDTH as u32,
                        height: LEVEL_HEIGHT as u32,
                        source_width: WIDTH as u32,
                        source_height: HEIGHT as u32,
                        operation,
                        factor: 256,
                        radius: 0,
                        kernel_offset: 0,
                        chunk_origin: [chunk_x * 64, chunk_y * 64],
                        pad: [0, 0],
                        scatter: [0.0; 4],
                        ..DiffusionPassParams::default()
                    })
                    .unwrap();
                graph
                    .dispatch(
                        &kernel,
                        &[&params, &source, &destination, &dummy, &source, &origin],
                        LEVEL_WIDTH,
                        LEVEL_HEIGHT,
                    )
                    .unwrap();
            }
        }
        graph.finish().unwrap();
        let mut actual = vec![0.0f32; LEVEL_WIDTH * LEVEL_HEIGHT * 3];
        destination.read_f32(&mut actual).unwrap();
        for level_y in 0..LEVEL_HEIGHT {
            for level_x in 0..LEVEL_WIDTH {
                let x0 = level_x * 256;
                let y0 = level_y * 256;
                for channel in 0..3 {
                    let expected = (y0..(y0 + 256).min(HEIGHT))
                        .flat_map(|y| (x0..(x0 + 256).min(WIDTH)).map(move |x| (x, y)))
                        .map(|(x, y)| input.data[(y * WIDTH + x) * 3 + channel] as f32)
                        .sum::<f32>()
                        / (((x0 + 256).min(WIDTH) - x0) * ((y0 + 256).min(HEIGHT) - y0)) as f32;
                    let index = (level_y * LEVEL_WIDTH + level_x) * 3 + channel;
                    assert!(
                        (actual[index] - expected).abs() < 2.0e-3,
                        "chunk/edge mismatch at level {level_x},{level_y}, channel {channel}: {} versus {expected}",
                        actual[index]
                    );
                }
            }
        }
    }

    #[test]
    fn invalid_output_status_rejects_output_and_poisons_the_epoch() {
        let Some(context) = GpuContext::new().map(Arc::new) else {
            return;
        };
        let recipe = super::super::BalancedRecipe::new(&super::super::vertical_fixture()).unwrap();
        let geometry = super::FrameGeometry::new(1, 1).unwrap();
        let plan = recipe
            .plan(geometry, DeviceFacts::from_context(&context), 0)
            .unwrap();
        let mut adapter = VulkanAdapter::new(
            context.clone(),
            recipe,
            RgbImage::filled(1, 1, [0.184; 3]),
            &plan,
            0,
        )
        .unwrap();
        adapter.reserve_readback().unwrap();
        adapter
            .readback_status
            .as_ref()
            .unwrap()
            .write_raw(&[9u32, 0, 0, 0])
            .unwrap();
        let error = adapter.read_output().unwrap_err();
        assert!(error.to_string().contains("invalid output status"));
        assert_eq!(context.generation().validity_epoch, 1);
    }

    #[test]
    fn nonfinite_stochastic_domain_is_not_converted_into_publishable_pixels() {
        let Some(context) = GpuContext::new().map(Arc::new) else {
            return;
        };
        let mut parameters = super::super::vertical_fixture();
        parameters.film_render.grain.active = true;
        let error = simulate(
            context.clone(),
            RgbImage::filled(17, 9, [f64::NAN; 3]),
            &parameters,
            0,
        )
        .expect_err("a non-finite stochastic input must reject the complete output");
        assert!(
            error.to_string().contains("invalid output status"),
            "{error}"
        );
        assert_eq!(context.generation().validity_epoch, 1);
    }

    #[test]
    fn oversized_finite_poisson_counts_are_rejected_before_u32_conversion() {
        let Some(context) = GpuContext::new().map(Arc::new) else {
            return;
        };
        let mut parameters = super::super::vertical_fixture();
        parameters.film_render.grain.active = true;
        parameters.film_render.grain.particle_area_um2 = 1.0e-6;
        let error = simulate(
            context.clone(),
            RgbImage::filled(17, 9, [1.0; 3]),
            &parameters,
            0,
        )
        .expect_err("an oversized finite Poisson count must not wrap into valid pixels");
        assert!(
            error.to_string().contains("invalid output status"),
            "{error}"
        );
        assert_eq!(context.generation().validity_epoch, 1);
    }

    #[test]
    fn dir_couplers_match_reference_for_negative_and_positive_film() {
        let Some(context) = GpuContext::new().map(Arc::new) else {
            return;
        };
        let input = RgbImage::from_fn(257, 129, |x, y| {
            let ramp = x as f64 / 256.0;
            let vertical = y as f64 / 128.0;
            let highlight = if (150..170).contains(&x) && (44..58).contains(&y) {
                2.5
            } else {
                0.0
            };
            [
                (0.05 + 0.55 * ramp + 0.1 * vertical + highlight).min(4.0),
                (0.04 + 0.45 * ramp + 0.15 * vertical + 0.8 * highlight).min(4.0),
                (0.03 + 0.35 * ramp + 0.2 * vertical + 0.6 * highlight).min(4.0),
            ]
        });

        let negative = super::super::dir_fixture(false, true);
        let output = spatial_differential(
            "DIR negative",
            context.clone(),
            &negative,
            &input,
            0,
            0.01,
            0,
            1,
        );
        assert_eq!(
            output.report.stage_names,
            vec![
                "expose",
                "develop",
                "dir_correction",
                "dir_gaussian",
                "dir_tail",
                "develop_final",
                "print",
                "scan",
                "transform",
                "output"
            ]
        );

        // A zero diffusion size is the pointwise correction only.
        let pointwise = super::super::dir_fixture(false, false);
        let output = spatial_differential(
            "DIR negative pointwise",
            context.clone(),
            &pointwise,
            &input,
            0,
            0.01,
            0,
            1,
        );
        assert_eq!(
            output.report.stage_names,
            vec![
                "expose",
                "develop",
                "dir_correction",
                "develop_final",
                "print",
                "scan",
                "transform",
                "output"
            ]
        );

        // Non-default coupler amount and layer inhibitions.
        let mut variation = super::super::dir_fixture(false, true);
        variation.film_render.dir_couplers.amount = 0.7;
        variation.film_render.dir_couplers.inhibition_samelayer = 0.8;
        variation.film_render.dir_couplers.inhibition_interlayer = 1.3;
        spatial_differential(
            "DIR amount and inhibition",
            context.clone(),
            &variation,
            &input,
            0,
            0.01,
            0,
            1,
        );

        // Non-default exponential-tail mixture weight.
        let mut tail = super::super::dir_fixture(false, true);
        tail.film_render.dir_couplers.diffusion_tail_weight = 0.25;
        spatial_differential(
            "DIR tail weight",
            context.clone(),
            &tail,
            &input,
            0,
            0.01,
            0,
            1,
        );

        let positive = super::super::dir_fixture(true, true);
        let output = spatial_differential(
            "DIR positive",
            context.clone(),
            &positive,
            &input,
            0,
            0.01,
            0,
            1,
        );
        assert_eq!(
            output.report.stage_names,
            vec![
                "expose",
                "develop",
                "dir_correction",
                "dir_gaussian",
                "dir_tail",
                "develop_final",
                "scan",
                "transform",
                "output"
            ]
        );

        // Inactive DIR is an unchanged control: same stages, same output.
        let mut control = super::super::vertical_fixture();
        control.debug.deactivate_spatial_effects = true;
        control.film_render.dir_couplers.active = false;
        let first = simulate(context.clone(), input.clone(), &control, 0).unwrap();
        let second = simulate(context, input.clone(), &control, 0).unwrap();
        assert_eq!(first.rgb8, second.rgb8);
        assert_eq!(first.report.stage_names, second.report.stage_names);
        assert!(!first.report.stage_names.contains(&"dir_correction"));
    }

    #[test]
    fn shaders_compile_as_vulkan_11_spirv_13() {
        for (name, source) in [
            ("base", BASE_SHADER),
            ("midgrain", MIDGRAY_SHADER),
            ("halation", HALATION_SHADER),
            ("halation_resample", HALATION_RESAMPLE_SHADER),
            ("boost", BOOST_SHADER),
            ("diffusion", DIFFUSION_SHADER),
            ("sensor_denoise_estimate", SENSOR_DENOISE_ESTIMATE_SHADER),
            ("chroma_denoise", CHROMA_DENOISE_SHADER),
            ("luma_denoise", LUMA_DENOISE_SHADER),
            ("grain", GRAIN_SHADER),
            ("grain_layers", GRAIN_LAYERS_SHADER),
            ("print_glare", PRINT_GLARE_SHADER),
            ("print", PRINT_SHADER),
            ("scan", SPECTRUM_SHADER),
            ("transform", TRANSFORM_SHADER),
            ("output", PACK_SHADER),
            ("scan_pack", SCAN_PACK_SHADER),
            ("transform_pack", TRANSFORM_PACK_SHADER),
            ("spatial_filter", SPATIAL_FILTER_SHADER),
            ("dir", DIR_SHADER),
        ] {
            let words = crate::context::compile_vulkan_11(source, name).unwrap();
            assert_eq!(words[0], 0x0723_0203);
            assert_eq!((words[1] >> 8) & 0xff, 3);
        }
        // Also verify every build-time precompiled SPIR-V blob is valid SPIR-V 1.3.
        for (name, bytes) in [
            ("BASE", balanced_spirv::BASE_SPV),
            ("MIDGRAY", balanced_spirv::MIDGRAY_SPV),
            ("PRINT", balanced_spirv::PRINT_SPV),
            ("SCAN", balanced_spirv::SCAN_SPV),
            ("TRANSFORM", balanced_spirv::TRANSFORM_SPV),
            ("PACK", balanced_spirv::PACK_SPV),
            ("SCAN_PACK", balanced_spirv::SCAN_PACK_SPV),
            ("TRANSFORM_PACK", balanced_spirv::TRANSFORM_PACK_SPV),
            ("GRAIN", balanced_spirv::GRAIN_SPV),
            ("GRAIN_LAYERS", balanced_spirv::GRAIN_LAYERS_SPV),
            ("HALATION", balanced_spirv::HALATION_SPV),
            ("HALATION_RESAMPLE", balanced_spirv::HALATION_RESAMPLE_SPV),
            ("DIFFUSION", balanced_spirv::DIFFUSION_SPV),
            ("DIR", balanced_spirv::DIR_SPV),
            ("SPATIAL_FILTER", balanced_spirv::SPATIAL_FILTER_SPV),
            ("PRINT_GLARE", balanced_spirv::PRINT_GLARE_SPV),
            ("BOOST", balanced_spirv::BOOST_SPV),
            (
                "SENSOR_DENOISE_ESTIMATE",
                balanced_spirv::SENSOR_DENOISE_ESTIMATE_SPV,
            ),
            ("CHROMA_DENOISE", balanced_spirv::CHROMA_DENOISE_SPV),
            ("LUMA_DENOISE", balanced_spirv::LUMA_DENOISE_SPV),
        ] {
            assert_eq!(bytes.len() % 4, 0, "{name} SPIR-V length not word-aligned");
            let magic = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
            let version = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
            assert_eq!(magic, 0x0723_0203, "{name} SPIR-V magic");
            assert_eq!((version >> 8) & 0xff, 3, "{name} SPIR-V 1.3 minor version");
        }
    }

    #[test]
    fn hierarchical_diffusion_reduction_matches_direct_chunked_on_odd_edges() {
        let Some(context) = GpuContext::new().map(Arc::new) else {
            return;
        };
        const WIDTH: usize = 513;
        const HEIGHT: usize = 517;
        let input = RgbImage::from_fn(WIDTH, HEIGHT, |x, y| {
            let base = ((x * 13 + y * 7) % 251) as f64 / 10.0;
            let edge = if x == WIDTH - 1 || y == HEIGHT - 1 {
                100.0
            } else {
                0.0
            };
            [base + edge, 0.5 * base + edge, 0.25 * base + edge]
        });
        let source = Arc::new(
            context
                .buffer(
                    (input.data.len() * 4) as u64,
                    vk::BufferUsageFlags::STORAGE_BUFFER,
                )
                .unwrap(),
        );
        source.write_f32_from_f64(&input.data).unwrap();
        let dummy = Arc::new(
            context
                .buffer(16, vk::BufferUsageFlags::STORAGE_BUFFER)
                .unwrap(),
        );
        let origin = Arc::new(
            context
                .buffer(256, vk::BufferUsageFlags::STORAGE_BUFFER)
                .unwrap(),
        );
        origin.write_raw(&[0u32, 0]).unwrap();
        let kernel = context
            .balanced_kernel(
                "balanced-diffusion",
                balanced_spirv::DIFFUSION_SPV,
                6,
                [8, 8],
            )
            .unwrap();
        let factors = [4u32, 16, 64, 256];
        let mut levels = Vec::new();
        for factor in factors {
            let lw = WIDTH.div_ceil(factor as usize);
            let lh = HEIGHT.div_ceil(factor as usize);
            let buf = Arc::new(
                context
                    .buffer((lw * lh * 12) as u64, vk::BufferUsageFlags::STORAGE_BUFFER)
                    .unwrap(),
            );
            levels.push((factor, lw, lh, buf));
        }
        let mut arena = UniformArena::new(&context, 8192).unwrap();
        let mut graph = ComputeGraph::new(&context, 4).unwrap();
        // Level 0 (factor 4): direct minification from full resolution.
        let p0 = arena
            .push(&DiffusionPassParams {
                width: levels[0].1 as u32,
                height: levels[0].2 as u32,
                source_width: WIDTH as u32,
                source_height: HEIGHT as u32,
                operation: 5,
                factor: 4,
                radius: 0,
                kernel_offset: 0,
                chunk_origin: [0, 0],
                pad: [0, 0],
                scatter: [0.0; 4],
                ..DiffusionPassParams::default()
            })
            .unwrap();
        graph
            .dispatch(
                &kernel,
                &[&p0, &source, &levels[0].3, &dummy, &source, &origin],
                levels[0].1,
                levels[0].2,
            )
            .unwrap();
        // Levels 1..3 (16, 64, 256): hierarchical area-weighted reduction.
        for idx in 1..levels.len() {
            let (prev_factor, prev_w, prev_h, ref prev_buf) = levels[idx - 1];
            let (factor, lw, lh, ref dst_buf) = levels[idx];
            let params = arena
                .push(&DiffusionPassParams {
                    width: lw as u32,
                    height: lh as u32,
                    source_width: prev_w as u32,
                    source_height: prev_h as u32,
                    operation: 6,
                    factor,
                    radius: prev_factor,
                    kernel_offset: 0,
                    chunk_origin: [WIDTH as u32, HEIGHT as u32],
                    pad: [factor / prev_factor, 0],
                    scatter: [0.0; 4],
                    ..DiffusionPassParams::default()
                })
                .unwrap();
            graph
                .dispatch(
                    &kernel,
                    &[&params, prev_buf, dst_buf, &dummy, prev_buf, &origin],
                    lw,
                    lh,
                )
                .unwrap();
        }
        graph.finish().unwrap();

        let (_, lw, lh, ref dst_256) = levels[3];
        let mut actual = vec![0.0f32; lw * lh * 3];
        dst_256.read_f32(&mut actual).unwrap();
        for level_y in 0..lh {
            for level_x in 0..lw {
                let x0 = level_x * 256;
                let y0 = level_y * 256;
                for channel in 0..3 {
                    let expected = (y0..(y0 + 256).min(HEIGHT))
                        .flat_map(|y| (x0..(x0 + 256).min(WIDTH)).map(move |x| (x, y)))
                        .map(|(x, y)| input.data[(y * WIDTH + x) * 3 + channel])
                        .sum::<f64>()
                        / (((x0 + 256).min(WIDTH) - x0) * ((y0 + 256).min(HEIGHT) - y0)) as f64;
                    let index = (level_y * lw + level_x) * 3 + channel;
                    assert!(
                        (f64::from(actual[index]) - expected).abs() < 1.0e-3,
                        "hierarchical 256 mismatch at {level_x},{level_y} ch {channel}: {} vs {expected}",
                        actual[index]
                    );
                }
            }
        }
    }

    #[test]
    fn balanced_batching_and_cached_kernels_run_default_frame_in_one_submission() {
        let Some(context) = GpuContext::new().map(Arc::new) else {
            return;
        };
        let mut parameters = super::super::vertical_fixture();
        parameters.debug.deactivate_spatial_effects = true;
        parameters.film_render.grain.active = true;
        let input = RgbImage::from_fn(257, 193, |x, y| {
            [
                (x as f64 / 256.0) * 0.6 + 0.05,
                (y as f64 / 192.0) * 0.6 + 0.05,
                0.25,
            ]
        });
        let first = simulate(context.clone(), input.clone(), &parameters, 42).unwrap();
        let before = GpuContext::completed_submissions();
        let second = simulate(context, input, &parameters, 42).unwrap();
        let submissions = GpuContext::completed_submissions() - before;
        assert_eq!(first.rgb8, second.rgb8);
        assert_eq!(
            submissions, 1,
            "default 5-stage Balanced frame should batch into one submission, got {submissions}"
        );
    }

    #[test]
    fn sensor_denoise_parallel_estimator_and_stages_are_deterministic() {
        let Some(context) = GpuContext::new().map(Arc::new) else {
            return;
        };
        let mut base = super::super::vertical_fixture();
        base.debug.deactivate_spatial_effects = false;
        base.film_render.halation.active = false;
        base.film_render.grain.active = false;
        base.film_render.dir_couplers.active = false;
        base.print_render.glare.active = false;
        base.camera.lens_blur_um = 0.0;
        base.enlarger.lens_blur = 0.0;
        base.scanner.lens_blur = 0.0;
        base.scanner.unsharp_mask = [0.0, 0.0];

        let input = RgbImage::from_fn(257, 193, |x, y| {
            let hash = ((x as u64).wrapping_mul(0x9e37_79b1)
                ^ (y as u64).wrapping_mul(0x85eb_ca77))
            .wrapping_mul(0xc2b2_ae3d);
            let n0 = (((hash >> 16) & 0xff) as f64 / 255.0 - 0.5) * 0.03;
            let n1 = (((hash >> 24) & 0xff) as f64 / 255.0 - 0.5) * 0.03;
            let n2 = (((hash >> 32) & 0xff) as f64 / 255.0 - 0.5) * 0.03;
            let base_val = 0.12 + 0.25 * (x as f64 / 256.0) + 0.15 * (y as f64 / 192.0);
            [
                (base_val + n0).max(0.01),
                (base_val + n1).max(0.01),
                (base_val + n2).max(0.01),
            ]
        });

        let undenoised = simulate(context.clone(), input.clone(), &base, 9).unwrap();

        let mut auto = base.clone();
        auto.camera.sensor_denoise = true;
        auto.camera.sensor_denoise_noise_profile = None;
        let first = simulate(context.clone(), input.clone(), &auto, 9).unwrap();
        let second = simulate(context.clone(), input.clone(), &auto, 9).unwrap();
        assert_eq!(
            &first.report.stage_names[..2],
            &["sensor_chroma_denoise", "sensor_luma_denoise"]
        );
        assert_eq!(
            first.rgb8, second.rgb8,
            "auto sensor denoise must repeat identically"
        );
        assert_ne!(
            first.rgb8, undenoised.rgb8,
            "auto sensor denoise should change noisy input"
        );

        let mut profiled = auto;
        profiled.camera.sensor_denoise_noise_profile =
            Some([1.2e-4, 2.0e-5, 1.0e-4, 1.5e-5, 1.5e-4, 2.5e-5]);
        let profiled_a = simulate(context.clone(), input.clone(), &profiled, 9).unwrap();
        let profiled_b = simulate(context, input, &profiled, 9).unwrap();
        assert_eq!(
            &profiled_a.report.stage_names[..2],
            &["sensor_chroma_denoise", "sensor_luma_denoise"]
        );
        assert_eq!(
            profiled_a.rgb8, profiled_b.rgb8,
            "profiled sensor denoise must repeat identically"
        );
    }

    #[test]
    fn fused_tail_matches_unfused_output_across_negative_positive_and_glare() {
        let Some(context) = GpuContext::new().map(Arc::new) else {
            return;
        };
        let input = RgbImage::from_fn(129, 97, |x, y| {
            [
                0.02 + 0.85 * (x as f64 / 128.0),
                0.03 + 0.75 * (y as f64 / 96.0),
                0.04 + 0.65 * ((x + y) as f64 / 224.0),
            ]
        });
        let mut neg = super::super::vertical_fixture();
        neg.debug.deactivate_spatial_effects = true;
        neg.debug.deactivate_stochastic_effects = true;
        let mut pos = super::super::positive_fixture();
        pos.debug.deactivate_spatial_effects = true;
        pos.debug.deactivate_stochastic_effects = true;
        let mut glare = super::super::vertical_fixture();
        glare.debug.deactivate_spatial_effects = false;
        glare.debug.deactivate_stochastic_effects = false;
        glare.film_render.grain.active = false;
        glare.film_render.halation.active = false;
        glare.film_render.dir_couplers.active = false;
        glare.camera.lens_blur_um = 0.0;
        glare.enlarger.lens_blur = 0.0;
        glare.scanner.lens_blur = 0.0;
        glare.scanner.unsharp_mask = [0.0, 0.0];
        glare.print_render.glare.active = true;
        glare.print_render.glare.percent = 0.25;
        glare.print_render.glare.blur = 1.5;

        for (label, params, expected_fusion) in [
            ("negative", neg, TailFusion::ScanTransformPack),
            ("positive", pos, TailFusion::ScanTransformPack),
            ("print_glare", glare, TailFusion::TransformPack),
        ] {
            let recipe = super::super::BalancedRecipe::new(&params).unwrap();
            let geometry = super::FrameGeometry::new(input.width, input.height).unwrap();
            let plan = recipe
                .plan(geometry, DeviceFacts::from_context(&context), 17)
                .unwrap();
            let fused_adapter =
                VulkanAdapter::new(context.clone(), recipe.clone(), input.clone(), &plan, 17)
                    .unwrap();
            assert_eq!(fused_adapter.tail_fusion, expected_fusion, "{label}");
            let mut fused_shell =
                crate::execution::ExecutionShell::bind(fused_adapter, &plan).unwrap();
            fused_shell.prepare_stages().unwrap();
            fused_shell.execute_stages().unwrap();
            let fused_rgb = fused_shell.adapter_mut().read_output().unwrap();

            let mut unfused_adapter =
                VulkanAdapter::new(context.clone(), recipe, input.clone(), &plan, 17).unwrap();
            unfused_adapter.tail_fusion = TailFusion::None;
            let mut unfused_shell =
                crate::execution::ExecutionShell::bind(unfused_adapter, &plan).unwrap();
            unfused_shell.prepare_stages().unwrap();
            unfused_shell.execute_stages().unwrap();
            let unfused_rgb = unfused_shell.adapter_mut().read_output().unwrap();

            let max_diff = fused_rgb
                .iter()
                .zip(&unfused_rgb)
                .map(|(&a, &b)| a.abs_diff(b))
                .max()
                .unwrap_or(0);
            assert!(
                max_diff <= 1,
                "{label}: fused vs unfused max code-value diff {max_diff} > 1"
            );
        }
    }

    #[test]
    fn fixed_256_mib_and_adaptive_verdicts_and_pixels_are_consistent() {
        let Some(context) = GpuContext::new().map(Arc::new) else {
            return;
        };
        let fixed_budget =
            crate::execution::ResourceBudget::native_working_set(super::super::WORKING_SET_BUDGET);
        let adaptive = super::super::adaptive_budget(&context);

        for (label, params, expected_shared) in [
            ("pointwise", super::super::vertical_fixture(), true),
            ("spatial", super::super::spatial_envelope_fixture(), false),
        ] {
            let input = RgbImage::filled(128, 96, [0.184; 3]);
            let direct_vec: Vec<f32> = input.data.iter().map(|v| *v as f32).collect();
            let direct = simulate_f32_with_budget(
                context.clone(),
                128,
                96,
                direct_vec,
                &params,
                3,
                fixed_budget,
            )
            .unwrap_or_else(|e| panic!("{label} direct f32: {e}"));
            let decoded_fixed = simulate_decoded_with_budget(
                context.clone(),
                input.clone(),
                &params,
                3,
                0,
                fixed_budget,
            )
            .unwrap_or_else(|e| panic!("{label} decoded fixed: {e}"));
            let decoded_adaptive =
                simulate_decoded_with_budget(context.clone(), input, &params, 3, 0, adaptive)
                    .unwrap_or_else(|e| panic!("{label} decoded adaptive: {e}"));

            assert_eq!(
                direct.rgb8, decoded_fixed.rgb8,
                "{label}: fixed f32 vs f64 pixels"
            );
            assert_eq!(
                decoded_fixed.rgb8, decoded_adaptive.rgb8,
                "{label}: fixed vs adaptive pixels"
            );
            assert_eq!(
                direct.report.shared_input_canvas, expected_shared,
                "{label}"
            );
            assert_eq!(direct.report.conversion_payload_bytes, 0, "{label}");
            assert_eq!(
                decoded_fixed.report.conversion_payload_bytes,
                (128 * 96 * 3 * (8 + 4)) as u64,
                "{label}"
            );
            for report in [
                &direct.report,
                &decoded_fixed.report,
                &decoded_adaptive.report,
            ] {
                assert!(
                    report.upload_reserved_bytes <= report.predicted_phases.upload_bytes,
                    "{label}: upload {} > {}",
                    report.upload_reserved_bytes,
                    report.predicted_phases.upload_bytes
                );
                assert!(
                    report.execution_reserved_bytes <= report.predicted_phases.execution_bytes,
                    "{label}: execution {} > {}",
                    report.execution_reserved_bytes,
                    report.predicted_phases.execution_bytes
                );
                assert!(
                    report.resources.actual_bytes["final_readback"]
                        >= (128 * 96 * 4 + 16 + 128 * 96 * 3) as u64,
                    "{label}: final_readback must cover packed output, status and host RGB8"
                );
            }
        }

        // At 3072x2304 pointwise, DirectF32 fits 256 MiB while DecodedF64 exceeds
        // 256 MiB and is rejected before any GPU buffer allocation, yet succeeds
        // under adaptive admission with identical pixels.
        let pointwise = super::super::vertical_fixture();
        let f32_3072 = vec![0.184f32; 3072 * 2304 * 3];
        let direct_3072 = simulate_f32_with_budget(
            context.clone(),
            3072,
            2304,
            f32_3072,
            &pointwise,
            5,
            fixed_budget,
        )
        .expect("direct f32 3072 fits 256 MiB");
        assert!(direct_3072.report.shared_input_canvas);
        assert_eq!(
            direct_3072.report.resources.actual_bytes["frame_local_device"],
            0
        );

        let before_live = GpuContext::allocation_stats().live_bytes;
        let f64_3072 = RgbImage::filled(3072, 2304, [0.184; 3]);
        let rejected = simulate_decoded_with_budget(
            context.clone(),
            f64_3072.clone(),
            &pointwise,
            5,
            0,
            fixed_budget,
        )
        .expect_err("decoded f64 3072 must reject under fixed 256 MiB");
        assert!(rejected.to_string().contains("256 MiB"), "{rejected}");
        assert_eq!(GpuContext::allocation_stats().live_bytes, before_live);

        if adaptive.native_working_set_bytes >= 300 * 1024 * 1024 {
            let adaptive_3072 =
                simulate_decoded_with_budget(context, f64_3072, &pointwise, 5, 0, adaptive)
                    .expect("decoded f64 3072 fits adaptive budget");
            assert_eq!(adaptive_3072.rgb8, direct_3072.rgb8);
        }
    }

    #[test]
    fn device_limit_and_budget_rejections_precede_unsafe_submission() {
        let Some(context) = GpuContext::new().map(Arc::new) else {
            return;
        };
        let params = super::super::vertical_fixture();
        let before = GpuContext::allocation_stats().live_bytes;
        let err = simulate_decoded(
            context.clone(),
            RgbImage::filled(32, 24, [0.184; 3]),
            &params,
            0,
            4 * 1024 * 1024 * 1024,
        )
        .expect_err("excessive preparation peak must reject before GPU allocation");
        assert!(err.to_string().contains("accepted envelope"), "{err}");
        assert_eq!(GpuContext::allocation_stats().live_bytes, before);

        let recipe = super::super::BalancedRecipe::new(&params).unwrap();
        let mut facts = DeviceFacts::from_context(&context);
        facts.max_storage_buffer_range = 1024;
        let err = recipe
            .plan_for_input(
                super::FrameGeometry::new(128, 96).unwrap(),
                facts,
                super::super::adaptive_budget(&context),
                0,
                crate::execution::FrameInputMemory::DirectF32 {
                    bytes: 128 * 96 * 12,
                },
            )
            .expect_err("undersized maxStorageBufferRange must reject before submission");
        assert!(err.to_string().contains("maxStorageBufferRange"), "{err}");
        assert_eq!(GpuContext::allocation_stats().live_bytes, before);
    }

    fn simulate_with_schedule_override(
        context: Arc<GpuContext>,
        image: &RgbImage,
        parameters: &spektrafilm::RuntimePhotoParams,
        seed: u64,
        schedule_override: crate::execution::ScheduleOverride,
        unfused_tail: bool,
    ) -> Result<BalancedOutput> {
        simulate_with_schedule_and_status(
            context,
            image,
            parameters,
            seed,
            schedule_override,
            unfused_tail,
        )
        .map(|(output, _)| output)
    }

    fn simulate_with_schedule_and_status(
        context: Arc<GpuContext>,
        image: &RgbImage,
        parameters: &spektrafilm::RuntimePhotoParams,
        seed: u64,
        schedule_override: crate::execution::ScheduleOverride,
        unfused_tail: bool,
    ) -> Result<(BalancedOutput, [u32; 4])> {
        let recipe = super::super::BalancedRecipe::new(parameters)?;
        let geometry = input_geometry(image.width, image.height, image.data.len())?;
        let facts = DeviceFacts::from_context(&context);
        let budget = super::super::adaptive_budget(&context);
        let f32_data: Vec<f32> = image.data.iter().map(|v| *v as f32).collect();
        let plan = recipe.plan_for_input_with_override(
            geometry,
            facts,
            budget,
            seed,
            crate::execution::FrameInputMemory::DirectF32 {
                bytes: (f32_data.capacity() * std::mem::size_of::<f32>()) as u64,
            },
            schedule_override,
        )?;
        let mut adapter = VulkanAdapter::new_f32(context, recipe, f32_data, &plan, seed)?;
        if unfused_tail {
            adapter.tail_fusion = TailFusion::None;
        }
        let mut shell = crate::execution::ExecutionShell::bind(adapter, &plan)
            .map_err(|error| Error::Unsupported(format!("bind failed: {error:?}")))?;
        shell
            .prepare_stages()
            .map_err(|error| Error::Internal(format!("prepare failed: {error:?}")))?;
        let report = shell
            .execute_stages()
            .map_err(|error| Error::Internal(format!("execute failed: {error:?}")))?;
        let adapter_name = shell.adapter().context.info().name.clone();
        let rgb8 = shell.adapter_mut().read_output()?;
        let mut status = [0; 4];
        shell
            .adapter()
            .readback_status
            .as_ref()
            .unwrap()
            .read_raw(&mut status)?;
        Ok((
            BalancedOutput {
                rgb8,
                width: geometry.width(),
                height: geometry.height(),
                report,
                adapter_name,
                model_revision: MODEL_REVISION,
            },
            status,
        ))
    }

    #[test]
    fn striped_pointwise_matches_full_frame_across_stripe_heights_odd_crops_positive_grain_and_tails(
    ) {
        let Some(context) = GpuContext::new().map(Arc::new) else {
            return;
        };
        let negative_grain = super::super::vertical_fixture();
        let mut negative_no_grain = negative_grain.clone();
        negative_no_grain.film_render.grain.active = false;
        let mut positive_grain = super::super::positive_halation_fixture();
        positive_grain.film_render.halation.active = false;
        positive_grain.film_render.halation.boost_ev = 0.0;

        let geometries = [(19usize, 13usize), (13, 17), (257, 129)];
        let stripe_heights = [1usize, 4, 7, 8, 16];

        for (label, params) in [
            ("negative_grain", &negative_grain),
            ("negative_no_grain", &negative_no_grain),
            ("positive_grain", &positive_grain),
        ] {
            for &(w, h) in &geometries {
                let image = RgbImage::from_fn(w, h, |x, y| {
                    [
                        0.04 + 0.6 * ((x * 7 + y * 3) % 29) as f64 / 29.0,
                        0.05 + 0.5 * ((x * 5 + y * 11) % 31) as f64 / 31.0,
                        0.03 + 0.4 * ((x * 3 + y * 13) % 23) as f64 / 23.0,
                    ]
                });
                let full_fused = simulate_with_schedule_override(
                    context.clone(),
                    &image,
                    params,
                    42,
                    crate::execution::ScheduleOverride::ForceFullFrame,
                    false,
                )
                .unwrap_or_else(|e| panic!("{label} {w}x{h} full fused failed: {e}"));
                let full_unfused = simulate_with_schedule_override(
                    context.clone(),
                    &image,
                    params,
                    42,
                    crate::execution::ScheduleOverride::ForceFullFrame,
                    true,
                )
                .unwrap_or_else(|e| panic!("{label} {w}x{h} full unfused failed: {e}"));
                assert_eq!(
                    full_fused.report.schedule,
                    crate::execution::ExecutionScheduleKind::FullFrame
                );

                for &stripe_height in &stripe_heights {
                    for &unfused_tail in &[false, true] {
                        let expected_full = if unfused_tail {
                            &full_unfused
                        } else {
                            &full_fused
                        };
                        let striped = simulate_with_schedule_override(
                            context.clone(),
                            &image,
                            params,
                            42,
                            crate::execution::ScheduleOverride::ForceStriped { stripe_height },
                            unfused_tail,
                        )
                        .unwrap_or_else(|e| {
                            panic!("{label} {w}x{h} sh={stripe_height} unfused={unfused_tail} failed: {e}")
                        });
                        assert_eq!(
                            striped.rgb8, expected_full.rgb8,
                            "{label} {w}x{h} sh={stripe_height} unfused={unfused_tail} pixel mismatch"
                        );
                        let expected_sh = stripe_height.min(h);
                        assert_eq!(
                            striped.report.schedule,
                            crate::execution::ExecutionScheduleKind::StripedPointwise {
                                stripe_height: expected_sh
                            }
                        );
                        assert_eq!(striped.report.stripe_count, h.div_ceil(expected_sh));
                        let expected_staging = ((expected_sh * w * 12) as u64).div_ceil(256) * 256;
                        assert!(
                            striped.report.resources.actual_bytes["host_staging"]
                                <= expected_staging,
                            "host_staging {} > {expected_staging}",
                            striped.report.resources.actual_bytes["host_staging"]
                        );
                    }
                }
                // Warm repeat determinism check.
                let warm = simulate_with_schedule_override(
                    context.clone(),
                    &image,
                    params,
                    42,
                    crate::execution::ScheduleOverride::ForceStriped { stripe_height: 7 },
                    false,
                )
                .unwrap();
                assert_eq!(warm.rgb8, full_fused.rgb8);
            }
        }
    }

    #[test]
    fn striped_pointwise_auto_selects_under_storage_limit_and_rolls_back_on_cancellation() {
        let Some(context) = GpuContext::new().map(Arc::new) else {
            return;
        };
        let params = super::super::vertical_fixture();
        let recipe = super::super::BalancedRecipe::new(&params).unwrap();
        let w = 256usize;
        let h = 193usize;
        let image = RgbImage::from_fn(w, h, |x, y| {
            [
                0.08 + 0.5 * (x as f64 / w as f64),
                0.06 + 0.4 * (y as f64 / h as f64),
                0.05 + 0.3 * (((x + y) % 17) as f64 / 17.0),
            ]
        });
        let full = simulate(context.clone(), image.clone(), &params, 9).unwrap();

        let geometry = FrameGeometry::new(w, h).unwrap();
        let mut facts = DeviceFacts::from_context(&context);
        // Full frame f32 RGB = 256 * 193 * 12 = 592_896 bytes.
        // Packed readback = 256 * 193 * 4 + 256 = 197_888 bytes.
        // Limit storage buffer range to 300_000 bytes so full-frame fails and
        // StripedPointwise is deterministically selected.
        facts.max_storage_buffer_range = 300_000;
        let f32_data: Vec<f32> = image.data.iter().map(|v| *v as f32).collect();
        let auto_plan = recipe
            .plan_for_input(
                geometry,
                facts,
                super::super::adaptive_budget(&context),
                9,
                crate::execution::FrameInputMemory::DirectF32 {
                    bytes: (f32_data.capacity() * std::mem::size_of::<f32>()) as u64,
                },
            )
            .expect("auto schedule should select StripedPointwise");
        let crate::execution::ExecutionScheduleKind::StripedPointwise { stripe_height } =
            auto_plan.schedule()
        else {
            panic!("expected StripedPointwise, got {:?}", auto_plan.schedule());
        };

        let plan = recipe
            .plan_for_input_with_override(
                geometry,
                DeviceFacts::from_context(&context),
                super::super::adaptive_budget(&context),
                9,
                crate::execution::FrameInputMemory::DirectF32 {
                    bytes: (f32_data.capacity() * std::mem::size_of::<f32>()) as u64,
                },
                crate::execution::ScheduleOverride::ForceStriped { stripe_height },
            )
            .unwrap();

        let before_live = GpuContext::allocation_stats().live_bytes;
        let adapter =
            VulkanAdapter::new_f32(context.clone(), recipe.clone(), f32_data.clone(), &plan, 9)
                .unwrap();
        let mut shell = crate::execution::ExecutionShell::bind(adapter, &plan).unwrap();
        shell.prepare_stages().unwrap();
        let report = shell.execute_stages().unwrap();
        assert_eq!(report.schedule, plan.schedule());
        assert!(report.execution_reserved_bytes <= report.predicted_phases.execution_bytes);
        let rgb8 = shell.adapter_mut().read_output().unwrap();
        assert_eq!(rgb8, full.rgb8);
        drop(shell);
        assert_eq!(GpuContext::allocation_stats().live_bytes, before_live);

        // Cancellation / mid-stripe drop before read_output leaves no leaked GPU buffers.
        let adapter = VulkanAdapter::new_f32(context, recipe, f32_data, &plan, 9).unwrap();
        let mut shell = crate::execution::ExecutionShell::bind(adapter, &plan).unwrap();
        shell.prepare_stages().unwrap();
        let stripe0 = plan.stripes()[0];
        shell.adapter_mut().begin_striped_execution().unwrap();
        shell.adapter_mut().prepare_striped_passes(&plan).unwrap();
        shell.adapter_mut().begin_stripe(stripe0).unwrap();
        drop(shell);
        assert_eq!(GpuContext::allocation_stats().live_bytes, before_live);
    }

    #[test]
    fn striped_layered_grain_matches_full_frame_across_effects_and_seeds() {
        let Some(context) = GpuContext::new().map(Arc::new) else {
            return;
        };
        use crate::execution::{ExecutionScheduleKind, ScheduleOverride};

        for (width, height) in [(31, 53), (137, 39)] {
            let image = RgbImage::from_fn(width, height, |x, y| {
                [0.08 + x as f64 / 200.0, 0.10 + y as f64 / 200.0, 0.22]
            });
            for (dye, micro, post_blur) in [
                (false, false, false),
                (false, true, true),
                (true, false, false),
                (true, true, true),
            ] {
                let mut params = super::super::layered_grain_fixture();
                params.film_render.dir_couplers.active = false;
                let grain = &mut params.film_render.grain;
                grain.blur_dye_clouds_um = if dye { 1600.0 } else { 0.0 };
                grain.micro_structure = if micro { [4.0, 8000.0] } else { [0.0, 0.0] };
                grain.blur = if post_blur { 40.0 } else { 0.0 };

                let mut previous = None;
                for seed in [42, 0x1234_5678_90ab_cdef] {
                    let render = |schedule| {
                        simulate_with_schedule_and_status(
                            context.clone(), &image, &params, seed, schedule, false,
                        )
                        .unwrap_or_else(|e| panic!("{width}x{height}, dye={dye}, micro={micro}, post={post_blur}, seed={seed}, {schedule:?}: {e}"))
                    };
                    let (full, full_status) = render(ScheduleOverride::ForceFullFrame);
                    for stripe_height in [3, 16, 19] {
                        let (striped, striped_status) =
                            render(ScheduleOverride::ForceStriped { stripe_height });
                        let ExecutionScheduleKind::StripedFiniteSupport {
                            cumulative_halo, ..
                        } = striped.report.schedule
                        else {
                            panic!("expected finite-support stripes");
                        };
                        assert_eq!(cumulative_halo > 0, dye || post_blur);
                        assert_eq!(striped.report.stripe_count, height.div_ceil(stripe_height));
                        assert_eq!(striped_status, full_status);
                        assert!(
                            striped.rgb8 == full.rgb8,
                            "{width}x{height}, dye={dye}, micro={micro}, post={post_blur}, seed={seed}, stripe={stripe_height}"
                        );
                    }
                    if let Some(previous) = previous {
                        assert_ne!(full.rgb8, previous, "seed must change the rendered grain");
                    }
                    previous = Some(full.rgb8);
                }
            }
        }
    }

    #[test]
    fn striped_dir_matches_full_frame_at_edges_and_seams() {
        use crate::execution::{ExecutionScheduleKind, ExecutionShell, ScheduleOverride};

        let Some(context) = GpuContext::new().map(Arc::new) else {
            return;
        };
        for (w, h, positive) in [(31, 53, true), (61, 47, false)] {
            let geometry = FrameGeometry::new(w, h).unwrap();
            for (gaussian_sigma, tail_decay, dir_halo) in
                [(0.0, 0.0, 0), (1.5, 0.0, 5), (1.5, 0.8, 7)]
            {
                let mut params = super::super::dir_fixture(positive, true);
                let pixel_um = params.camera.film_format_mm * 1000.0 / w.max(h) as f64;
                let scanner_halo = if positive {
                    0
                } else {
                    params.scanner.lens_blur = 0.95 * 2048.0 / w.max(h) as f64;
                    4
                };
                let halo = dir_halo + scanner_halo;
                let dir = &mut params.film_render.dir_couplers;
                dir.diffusion_size_um = gaussian_sigma * pixel_um;
                dir.diffusion_tail_um = tail_decay * pixel_um;
                dir.diffusion_tail_weight = 0.4;
                let recipe = BalancedRecipe::new(&params).unwrap();
                let image = RgbImage::from_fn(w, h, |x, y| {
                    if (x == 0 || x == w / 2 || x + 1 == w)
                        && (y <= 3 || (15..=16).contains(&y) || y + 2 >= h)
                    {
                        [1.4, 0.6, 0.9]
                    } else {
                        [0.08 + (x * 7 % 19) as f64 / 70.0, 0.12, 0.18]
                    }
                });
                let run = |schedule| {
                    let plan = recipe
                        .plan_for_input_with_override(
                            geometry,
                            DeviceFacts::from_context(&context),
                            super::super::adaptive_budget(&context),
                            42,
                            crate::execution::FrameInputMemory::UnspecifiedSource,
                            schedule,
                        )
                        .unwrap();
                    let adapter = VulkanAdapter::new(
                        context.clone(),
                        recipe.clone(),
                        image.clone(),
                        &plan,
                        42,
                    )
                    .unwrap();
                    let mut shell = ExecutionShell::bind(adapter, &plan).unwrap();
                    shell.prepare_stages().unwrap();
                    let report = shell.execute_stages().unwrap();
                    let rgb8 = shell.adapter_mut().read_output().unwrap();
                    let mut status = [0; 4];
                    shell
                        .adapter()
                        .readback_status
                        .as_ref()
                        .unwrap()
                        .read_raw(&mut status)
                        .unwrap();
                    (plan, report, rgb8, status)
                };
                let (_, full, full_rgb8, full_status) = run(ScheduleOverride::ForceFullFrame);
                let dir_stages = &full.stage_names[..full
                    .stage_names
                    .iter()
                    .position(|name| *name == "develop_final")
                    .unwrap()
                    + 1];
                let mut expected = vec!["expose", "develop", "dir_correction"];
                if gaussian_sigma > 0.0 {
                    expected.push("dir_gaussian");
                }
                if tail_decay > 0.0 {
                    expected.push("dir_tail");
                }
                expected.push("develop_final");
                assert_eq!(dir_stages, expected);
                for stripe_height in [3, 16] {
                    let (plan, striped, rgb8, status) =
                        run(ScheduleOverride::ForceStriped { stripe_height });
                    assert_eq!(striped.stage_names, full.stage_names);
                    assert_eq!(
                        striped.schedule,
                        ExecutionScheduleKind::StripedFiniteSupport {
                            stripe_height,
                            cumulative_halo: halo,
                        }
                    );
                    let interior = plan.stripes()[1];
                    for (epoch, name) in dir_stages.iter().enumerate() {
                        let stage_halo = match *name {
                            "expose" | "develop" | "dir_correction" => halo,
                            _ => scanner_halo,
                        };
                        assert_eq!(
                            plan.stage_output_rows(interior, epoch),
                            (
                                interior.y0.saturating_sub(stage_halo),
                                (interior.y1 + stage_halo).min(h),
                            ),
                            "{name}"
                        );
                    }
                    assert_eq!(status, full_status);
                    assert_eq!(
                        rgb8, full_rgb8,
                        "{w}x{h}, halo={halo}, stripe={stripe_height}"
                    );
                }
            }
        }
    }

    #[test]
    fn striped_halation_matches_full_frame_at_native_and_canonical_resolutions() {
        use crate::execution::{FrameInputMemory, ResourceBudget, ScheduleOverride};

        let Some(context) = GpuContext::new().map(Arc::new) else {
            return;
        };
        let stripe_height = 127;
        for (width, height) in [(2048, 1536), (2303, 3072), (1535, 2048), (3072, 2304)] {
            let geometry = FrameGeometry::new(width, height).unwrap();
            let mut params = super::super::grain_only_fixture();
            params.film_render.grain.active = false;
            params.film_render.dir_couplers.active = false;
            if width == 2303 {
                // Exercise preceding and following native filter support as well.
                params.camera.lens_blur_um = 12.0;
                params.scanner.lens_blur = 0.85;
            }
            let halation = &mut params.film_render.halation;
            halation.active = true;
            halation.scatter_amount = 0.35;
            halation.scatter_core_um = [0.0, 26.0, 13.0];
            halation.scatter_tail_um = [0.0, 8.0, 9.0];
            halation.scatter_tail_weight = [0.25; 3];
            halation.halation_first_sigma_um = [90.0, 0.0, 36.0];
            halation.halation_amount = 1.0;
            halation.halation_strength = [1.0, 0.25, 0.5];
            halation.halation_n_bounces = 2;
            let recipe = BalancedRecipe::new(&params).unwrap();
            let mut input = [0.12f32, 0.09, 0.08].repeat(geometry.pixels());
            for (x, y) in [
                (0, 0),
                (width - 1, height - 1),
                (width / 3, stripe_height - 1),
                (2 * width / 3, stripe_height),
                (0, 2 * stripe_height),
                (width - 1, height / 2),
            ] {
                input[(y * width + x) * 3..][..3].copy_from_slice(&[3.0, 2.0, 1.0]);
            }
            let render = |schedule_override| {
                let budget_mib =
                    if matches!(schedule_override, ScheduleOverride::ForceStriped { .. }) {
                        320
                    } else {
                        512
                    };
                let plan = recipe
                    .plan_for_input_with_override(
                        geometry,
                        DeviceFacts::from_context(&context),
                        ResourceBudget::native_working_set(budget_mib * 1024 * 1024),
                        42,
                        FrameInputMemory::DirectF32 {
                            bytes: (input.len() * 4) as u64,
                        },
                        schedule_override,
                    )
                    .unwrap();
                let before = GpuContext::allocation_stats();
                let adapter = VulkanAdapter::new_f32(
                    context.clone(),
                    recipe.clone(),
                    input.clone(),
                    &plan,
                    42,
                )
                .unwrap();
                let mut shell = crate::execution::ExecutionShell::bind(adapter, &plan).unwrap();
                shell.prepare_stages().unwrap();
                let prepared = GpuContext::allocation_stats();
                let buffers = prepared.live_bytes - before.live_bytes;
                assert_eq!(
                    prepared.total_allocated_bytes - before.total_allocated_bytes,
                    buffers
                );
                let report = shell.execute_stages().unwrap();
                let rgb8 = shell.adapter_mut().read_output().unwrap();
                let mut status = [0u32; 4];
                shell
                    .adapter()
                    .readback_status
                    .as_ref()
                    .unwrap()
                    .read_raw(&mut status)
                    .unwrap();
                assert!(report.stage_names.contains(&"halation"));
                let finished = GpuContext::allocation_stats();
                assert_eq!(finished.live_bytes, prepared.live_bytes);
                assert_eq!(
                    finished.total_allocated_bytes,
                    prepared.total_allocated_bytes
                );
                let scratch = report.resources.actual_bytes["finite_support_scratch"];
                let certified_scratch = report.resources.predicted_bytes["finite_support_scratch"];
                eprintln!(
                    "{} {width}x{height} {:?}: certified peak {} B, execution reservation {} B, Vulkan buffer peak {buffers} B, scratch {scratch}/{certified_scratch} B",
                    context.info().name, plan.schedule(), plan.certificate().total_predicted_bytes,
                    report.execution_reserved_bytes,
                );
                (rgb8, status, buffers)
            };
            let (striped, striped_status, stripe_buffers) =
                render(ScheduleOverride::ForceStriped { stripe_height });
            let (full, full_status, full_buffers) = render(ScheduleOverride::ForceFullFrame);
            assert_eq!(striped_status, full_status, "{width}x{height}");
            assert!(striped == full, "{width}x{height} RGB8 mismatch");
            assert!(stripe_buffers < full_buffers, "{width}x{height}");
        }
    }

    #[test]
    fn striped_layered_grain_3072_memory_evidence() {
        let Some(context) = GpuContext::new().map(Arc::new) else {
            return;
        };
        use crate::execution::{
            ExecutionScheduleKind, FrameInputMemory, ResourceBudget, ScheduleOverride,
        };

        let geometry = FrameGeometry::new(3072, 2304).unwrap();
        let mut params = super::super::layered_grain_fixture();
        params.film_render.grain.blur_dye_clouds_um = 24.0;
        params.film_render.grain.micro_structure = [0.2, 30.0];
        params.film_render.grain.blur = 1.2;
        let recipe = BalancedRecipe::new(&params).unwrap();
        let seed = 42;
        let input = [0.2f32, 0.16, 0.28].repeat(geometry.pixels());

        let render = |schedule_override| {
            let before = GpuContext::allocation_stats().live_bytes;
            let plan = recipe
                .plan_for_input_with_override(
                    geometry,
                    DeviceFacts::from_context(&context),
                    ResourceBudget::native_working_set(512 * 1024 * 1024),
                    seed,
                    FrameInputMemory::DirectF32 {
                        bytes: (input.len() * 4) as u64,
                    },
                    schedule_override,
                )
                .unwrap();
            let adapter =
                VulkanAdapter::new_f32(context.clone(), recipe.clone(), input.clone(), &plan, seed)
                    .unwrap();
            let mut shell = crate::execution::ExecutionShell::bind(adapter, &plan).unwrap();
            let report = shell.prepare_stages().unwrap();
            let device_peak = GpuContext::allocation_stats().live_bytes - before;
            let rows = match plan.schedule() {
                ExecutionScheduleKind::FullFrame => geometry.height(),
                ExecutionScheduleKind::StripedFiniteSupport {
                    stripe_height,
                    cumulative_halo,
                } => {
                    assert!(cumulative_halo > 0);
                    stripe_height + 2 * cumulative_halo
                }
                other => panic!("unexpected grain schedule {other:?}"),
            };
            let pixels = (geometry.width() * rows) as u64;
            let frame_local = report.resources.actual_bytes["frame_local_device"];
            let upload = report.resources.actual_bytes["host_staging"];
            assert_eq!(frame_local, pixels * (2 * 12 + 4));
            assert_eq!(
                frame_local,
                report.resources.predicted_bytes["frame_local_device"]
            );
            assert_eq!(upload, pixels * 12);
            assert_eq!(upload, report.resources.predicted_bytes["host_staging"]);
            shell.execute_stages().unwrap();
            let rgb8 = shell.adapter_mut().read_output().unwrap();
            assert_eq!(
                GpuContext::allocation_stats().live_bytes - before,
                device_peak
            );
            eprintln!(
                "{} {:?}: {rows} allocated rows, frame-local {frame_local} B, upload {upload} B, total Vulkan buffers {device_peak} B",
                context.info().name, plan.schedule()
            );
            (rgb8, frame_local, device_peak)
        };
        let (full, full_frame, full_device) = render(ScheduleOverride::ForceFullFrame);
        let (striped, striped_frame, striped_device) =
            render(ScheduleOverride::ForceStriped { stripe_height: 128 });
        assert!(striped == full, "3072x2304 RGB8 mismatch");
        assert!(striped_frame < full_frame / 4);
        assert!(striped_device < full_device / 4);
    }

    #[test]
    fn dir_striping_certifies_correction_memory_and_rejects_infeasible_plans() {
        use crate::execution::{
            ExecutionScheduleKind, ExecutionShell, FrameInputMemory, ResourceBudget,
            ScheduleOverride,
        };

        let Some(context) = GpuContext::new().map(Arc::new) else {
            return;
        };
        let geometry = FrameGeometry::new(131, 193).unwrap();
        let mut params = super::super::dir_fixture(false, true);
        let pixel_um = params.camera.film_format_mm * 1000.0 / 193.0;
        params.film_render.dir_couplers.diffusion_size_um = 1.5 * pixel_um;
        params.film_render.dir_couplers.diffusion_tail_um = 0.8 * pixel_um;
        let recipe = BalancedRecipe::new(&params).unwrap();
        let device = DeviceFacts::from_context(&context);
        let mut constrained = device;
        constrained.max_storage_buffer_range = 128 * 1024;
        let budget = super::super::adaptive_budget(&context);
        let full = recipe
            .plan_with_budget(geometry, device, budget, 42)
            .unwrap();
        let striped = recipe
            .plan_with_budget(geometry, constrained, budget, 42)
            .unwrap();
        assert_eq!(full.schedule(), ExecutionScheduleKind::FullFrame);
        let ExecutionScheduleKind::StripedFiniteSupport {
            stripe_height,
            cumulative_halo: 7,
        } = striped.schedule()
        else {
            panic!("unexpected schedule {:?}", striped.schedule());
        };
        assert_eq!(stripe_height, 64);
        assert_eq!(striped.certificate().persistent_plane, PersistentPlane::Rgb);

        let before = GpuContext::completed_submissions();
        let too_small = ResourceBudget::native_working_set(1);
        assert!(recipe
            .plan_with_budget(geometry, constrained, too_small, 42)
            .is_err());
        for (sigma, decay, recursive_stage) in [(3.01, 0.8, "dir_gaussian"), (1.5, 1.2, "dir_tail")]
        {
            params.film_render.dir_couplers.diffusion_size_um = sigma * pixel_um;
            params.film_render.dir_couplers.diffusion_tail_um = decay * pixel_um;
            let recursive = BalancedRecipe::new(&params).unwrap();
            let plan = recursive
                .plan_with_budget(geometry, device, budget, 42)
                .unwrap();
            assert_eq!(plan.schedule(), ExecutionScheduleKind::FullFrame);
            assert_eq!(
                plan.stages()
                    .iter()
                    .find(|stage| stage.contract.name == recursive_stage)
                    .unwrap()
                    .contract
                    .dependency,
                crate::execution::DependencyKind::AxisRecurrence
            );
            assert!(recursive
                .plan_with_budget(geometry, constrained, budget, 42)
                .is_err());
            assert!(recursive
                .plan_for_input_with_override(
                    geometry,
                    constrained,
                    budget,
                    42,
                    FrameInputMemory::UnspecifiedSource,
                    ScheduleOverride::ForceStriped { stripe_height: 3 },
                )
                .is_err());
        }
        assert_eq!(GpuContext::completed_submissions(), before);

        // Bind using the adapter's real facts and the stripe height selected
        // by the constrained planner above.
        let striped_on_device = recipe
            .plan_for_input_with_override(
                geometry,
                device,
                budget,
                42,
                FrameInputMemory::UnspecifiedSource,
                ScheduleOverride::ForceStriped { stripe_height },
            )
            .unwrap();
        assert_eq!(
            striped_on_device.certificate().owner_bytes,
            striped.certificate().owner_bytes
        );
        let mut outputs = Vec::new();
        for (plan, rows) in [(&full, 193), (&striped_on_device, 78)] {
            let adapter = VulkanAdapter::new(
                context.clone(),
                recipe.clone(),
                RgbImage::filled(131, 193, [0.16, 0.18, 0.21]),
                plan,
                42,
            )
            .unwrap();
            let mut shell = ExecutionShell::bind(adapter, plan).unwrap();
            let prepared = shell.prepare_stages().unwrap();
            let logical_plane: u64 = 131 * rows * 12;
            let certified_plane = logical_plane.div_ceil(256) * 256;
            let observed_plane = shell
                .adapter()
                .persistent_frame
                .as_ref()
                .unwrap()
                .allocated_bytes()
                .unwrap();
            let certified_frame = plan.certificate().owner_bytes["frame_local_device"];
            let observed_frame = prepared.resources.actual_bytes["frame_local_device"];
            assert_eq!(certified_frame, 3 * certified_plane);
            assert!((logical_plane..=certified_plane).contains(&observed_plane));
            assert!((3 * logical_plane..=certified_frame).contains(&observed_frame));
            eprintln!(
                "{} {:?}: frame_local_device certified {certified_frame}, observed {observed_frame}; RGB correction certified {certified_plane}, observed {observed_plane}",
                context.info().name, plan.schedule(),
            );
            shell.execute_stages().unwrap();
            outputs.push(shell.adapter_mut().read_output().unwrap());
        }
        assert_eq!(outputs[0], outputs[1]);
    }

    #[test]
    fn diffusion_stripes_are_admitted_under_a_full_frame_budget_shortfall() {
        use crate::execution::{
            ExecutionScheduleKind, FrameInputMemory, ResourceBudget, ScheduleOverride,
        };
        let mut params = super::super::vertical_fixture();
        params.debug.deactivate_spatial_effects = false;
        params.film_render.grain.active = false;
        params.film_render.halation.active = false;
        params.camera.diffusion_filter = family_parameters("black_pro_mist", 0.5);
        let recipe = BalancedRecipe::new(&params).unwrap();
        let geometry = FrameGeometry::new(513, 385).unwrap();
        let facts = DeviceFacts {
            max_shared_memory_bytes: 16 * 1024,
            max_workgroup_invocations: 64,
            max_workgroup_count: [65535, 65535, 1],
            max_workgroup_size: [8, 8, 1],
            max_storage_buffer_range: 128 * 1024 * 1024,
        };
        let input = FrameInputMemory::DirectF32 {
            bytes: geometry.pixels() as u64 * 12,
        };
        let full = recipe
            .plan_for_input_with_override(
                geometry,
                facts,
                ResourceBudget::native_working_set(128 * 1024 * 1024),
                42,
                input,
                ScheduleOverride::ForceFullFrame,
            )
            .unwrap();
        let budget =
            ResourceBudget::native_working_set(full.certificate().total_predicted_bytes - 1);
        let plan = recipe
            .plan_for_input(geometry, facts, budget, 42, input)
            .unwrap();
        assert!(matches!(
            plan.schedule(),
            ExecutionScheduleKind::StripedFiniteSupport { .. }
        ));
        assert!(plan.stripes().len() > 1);
        assert!(plan.certificate().total_predicted_bytes <= budget.native_working_set_bytes);
    }

    #[test]
    fn striped_diffusion_matches_full_frame_at_both_exposure_boundaries() {
        let Some(context) = GpuContext::new().map(Arc::new) else {
            return;
        };
        use crate::execution::ScheduleOverride::{ForceFullFrame, ForceStriped};
        let stripe_height = 19;
        for (case, family) in spektrafilm::model::diffusion::DIFFUSION_FAMILIES
            .into_iter()
            .enumerate()
        {
            for positive in [false, true] {
                let mut params = if positive {
                    super::super::positive_fixture()
                } else {
                    super::super::vertical_fixture()
                };
                params.debug.deactivate_spatial_effects = false;
                params.film_render.grain.active = false;
                params.film_render.halation.active = false;
                params.film_render.dir_couplers.active = false;
                params.print_render.glare.active = false;
                params.camera.diffusion_filter = family_parameters(family, 0.5);
                params.enlarger.diffusion_filter = family_parameters(family, 1.0);
                let (width, height) = match case {
                    0 => (257, 193),
                    3 => {
                        params.camera.diffusion_filter.spatial_scale = 2.0;
                        params.enlarger.diffusion_filter.spatial_scale = 2.0;
                        (2501, 527)
                    }
                    _ => (2305, 193),
                };
                let image = RgbImage::from_fn(width, height, |x, y| {
                    if (x == width / 2 || x == 0 || x + 1 == width)
                        && (y == 0
                            || y == stripe_height - 1
                            || y == stripe_height
                            || y + 1 == height)
                    {
                        [2.0, 1.1, 0.8]
                    } else {
                        [
                            0.04 + ((x * 7 + y * 5) % 19) as f64 / 73.0,
                            0.06 + ((x * 5 + y * 11) % 23) as f64 / 83.0,
                            0.08 + ((x * 3 + y * 13) % 17) as f64 / 97.0,
                        ]
                    }
                });
                let (full, full_status) = simulate_with_schedule_and_status(
                    context.clone(),
                    &image,
                    &params,
                    42,
                    ForceFullFrame,
                    false,
                )
                .unwrap();
                let (striped, striped_status) = simulate_with_schedule_and_status(
                    context.clone(),
                    &image,
                    &params,
                    42,
                    ForceStriped { stripe_height },
                    false,
                )
                .unwrap();
                assert!(striped.report.stage_names.contains(&"camera_diffusion"));
                assert_eq!(
                    striped.report.stage_names.contains(&"enlarger_diffusion"),
                    !positive
                );
                assert_eq!(striped.report.stripe_count, height.div_ceil(stripe_height));
                assert!(striped.rgb8 == full.rgb8, "{family}, positive={positive}");
                assert_eq!(striped_status, full_status, "{family}, positive={positive}");
                for output in [full, striped] {
                    let report = output.report;
                    let owner = "finite_support_scratch";
                    let certified = report.resources.predicted_bytes[owner];
                    let observed = report.resources.actual_bytes[owner];
                    assert!(observed > 0 && observed <= certified);
                    assert!(
                        report.execution_reserved_bytes <= report.predicted_phases.execution_bytes
                    );
                    eprintln!(
                        "{family}, positive={positive}, {width}x{height}, {:?}, {}: scratch certified {certified}, reserved {observed}; execution certified {}, reserved {}",
                        report.schedule, output.adapter_name, report.predicted_phases.execution_bytes,
                        report.execution_reserved_bytes,
                    );
                }
            }
        }
    }

    #[test]
    fn striped_fir_filters_match_full_frame_across_boundaries_short_stripes_and_reflection() {
        let Some(context) = GpuContext::new().map(Arc::new) else {
            return;
        };
        let mut neg_stacked = super::super::grain_only_fixture();
        neg_stacked.film_render.dir_couplers.active = false;
        neg_stacked.film_render.grain.sublayers_active = false;
        neg_stacked.camera.lens_blur_um = 1500.0;
        neg_stacked.film_render.grain.active = true;
        neg_stacked.film_render.grain.blur = 40.0;
        neg_stacked.scanner.lens_blur = 40.0;
        neg_stacked.scanner.unsharp_mask = [40.0, 0.75];

        let mut pos_stacked = super::super::positive_fixture();
        pos_stacked.debug.deactivate_spatial_effects = false;
        pos_stacked.film_render.halation.active = false;
        pos_stacked.camera.diffusion_filter.active = false;
        pos_stacked.enlarger.diffusion_filter.active = false;
        pos_stacked.print_render.glare.active = false;
        pos_stacked.film_render.dir_couplers.active = false;
        pos_stacked.film_render.grain.active = false;
        pos_stacked.camera.lens_blur_um = 1500.0;
        pos_stacked.scanner.lens_blur = 40.0;
        pos_stacked.scanner.unsharp_mask = [40.0, 0.6];

        let geometries = [(31usize, 53usize), (47usize, 39usize)];
        // Include stripe_height=3 (shorter than cumulative support), 16 (boundary), 19 (odd).
        let stripe_heights = [3usize, 16usize, 19usize];

        for (label, params) in [("neg_stacked", &neg_stacked), ("pos_stacked", &pos_stacked)] {
            for &(w, h) in &geometries {
                // Place impulses at top edge (y=0,1), internal stripe boundary (y=15,16,17),
                // and bottom edge (y=h-2, h-1) on a non-zero background.
                let image = RgbImage::from_fn(w, h, |x, y| {
                    let is_impulse = (x == w / 2 || x == 0 || x + 1 == w)
                        && (y <= 1 || (15..=17).contains(&y) || y + 2 >= h);
                    if is_impulse {
                        [0.95, 0.85, 0.75]
                    } else {
                        [
                            0.12 + 0.08 * ((x * 7 + y * 5) % 19) as f64 / 19.0,
                            0.10 + 0.07 * ((x * 5 + y * 11) % 23) as f64 / 23.0,
                            0.08 + 0.06 * ((x * 3 + y * 13) % 17) as f64 / 17.0,
                        ]
                    }
                });
                let full = simulate_with_schedule_override(
                    context.clone(),
                    &image,
                    params,
                    42,
                    crate::execution::ScheduleOverride::ForceFullFrame,
                    false,
                )
                .unwrap_or_else(|e| panic!("{label} {w}x{h} full failed: {e}"));
                assert_eq!(
                    full.report.schedule,
                    crate::execution::ExecutionScheduleKind::FullFrame
                );

                for &stripe_height in &stripe_heights {
                    let striped = simulate_with_schedule_override(
                        context.clone(),
                        &image,
                        params,
                        42,
                        crate::execution::ScheduleOverride::ForceStriped { stripe_height },
                        false,
                    )
                    .unwrap_or_else(|e| panic!("{label} {w}x{h} sh={stripe_height} failed: {e}"));
                    assert_eq!(
                        striped.rgb8, full.rgb8,
                        "{label} {w}x{h} sh={stripe_height} pixel mismatch"
                    );
                    match striped.report.schedule {
                        crate::execution::ExecutionScheduleKind::StripedFiniteSupport {
                            stripe_height: actual_sh,
                            cumulative_halo,
                        } => {
                            assert_eq!(actual_sh, stripe_height.min(h));
                            assert!(cumulative_halo > 0);
                        }
                        other => panic!("expected StripedFiniteSupport, got {other:?}"),
                    }
                    assert_eq!(
                        striped.report.stripe_count,
                        h.div_ceil(stripe_height.min(h))
                    );
                }
            }
        }
    }

    #[test]
    fn striped_sensor_denoise_with_fixed_noise_matches_full_frame_and_global_estimate_stays_full_frame(
    ) {
        let Some(context) = GpuContext::new().map(Arc::new) else {
            return;
        };
        let mut manual_chroma = super::super::grain_only_fixture();
        manual_chroma.film_render.dir_couplers.active = false;
        manual_chroma.film_render.grain.active = false;
        manual_chroma.camera.sensor_denoise = false;
        manual_chroma.camera.sensor_chroma_denoise = 0.85;
        manual_chroma.scanner.unsharp_mask = [40.0, 0.5];

        let mut profile_auto = super::super::grain_only_fixture();
        profile_auto.film_render.dir_couplers.active = false;
        profile_auto.film_render.grain.active = false;
        profile_auto.camera.sensor_denoise = true;
        profile_auto.camera.sensor_denoise_noise_profile =
            Some([2.0e-4, 1.0e-5, 1.8e-4, 9.0e-6, 2.5e-4, 1.2e-5]);

        for (label, params) in [
            ("manual_chroma", &manual_chroma),
            ("profile_auto", &profile_auto),
        ] {
            for &(w, h) in &[(29usize, 47usize), (41usize, 35usize)] {
                let image = RgbImage::from_fn(w, h, |x, y| {
                    let spike = if (x == 0 || x == w / 2) && (y <= 1 || y == 16 || y + 2 >= h) {
                        0.45
                    } else {
                        0.0
                    };
                    [
                        0.15 + spike + 0.05 * ((x * 11 + y * 3) % 13) as f64 / 13.0,
                        0.14 + 0.04 * ((x * 7 + y * 5) % 17) as f64 / 17.0,
                        0.13 + spike * 0.5 + 0.06 * ((x * 5 + y * 9) % 19) as f64 / 19.0,
                    ]
                });
                let full = simulate_with_schedule_override(
                    context.clone(),
                    &image,
                    params,
                    11,
                    crate::execution::ScheduleOverride::ForceFullFrame,
                    false,
                )
                .unwrap_or_else(|e| panic!("{label} {w}x{h} full failed: {e}"));

                for &stripe_height in &[2usize, 16usize] {
                    let striped = simulate_with_schedule_override(
                        context.clone(),
                        &image,
                        params,
                        11,
                        crate::execution::ScheduleOverride::ForceStriped { stripe_height },
                        false,
                    )
                    .unwrap_or_else(|e| panic!("{label} {w}x{h} sh={stripe_height} failed: {e}"));
                    assert_eq!(
                        striped.rgb8, full.rgb8,
                        "{label} {w}x{h} sh={stripe_height} pixel mismatch"
                    );
                }
            }
        }

        // Global Laplacian-quantile estimate (`sensor_denoise = true` without noise profile)
        // must reject striped execution and succeed in full-frame.
        let mut global_auto = profile_auto;
        global_auto.camera.sensor_denoise_noise_profile = None;
        let image = RgbImage::filled(29, 37, [0.18, 0.18, 0.18]);
        assert!(simulate_with_schedule_override(
            context.clone(),
            &image,
            &global_auto,
            11,
            crate::execution::ScheduleOverride::ForceStriped { stripe_height: 8 },
            false,
        )
        .is_err());
        assert!(simulate_with_schedule_override(
            context.clone(),
            &image,
            &global_auto,
            11,
            crate::execution::ScheduleOverride::ForceFullFrame,
            false,
        )
        .is_ok());
    }

    #[test]
    fn ordered_iir_planner_admits_budget_fallback_and_rejects_unproven_sweeps() {
        use crate::execution::{
            ExecutionPlanner, ExecutionScheduleKind, FrameInputMemory, NumericalContract,
            ResourceBudget, ScheduleOverride,
        };

        let Some(context) = GpuContext::new() else {
            return;
        };
        let geometry = FrameGeometry::new(2048, 1536).unwrap();
        let device = DeviceFacts::from_context(&context);
        let mut params = super::super::dir_fixture(false, true);
        let pixel_um = params.camera.film_format_mm * 1000.0 / 2048.0;
        params.film_render.dir_couplers.diffusion_size_um = 4.0 * pixel_um;
        params.film_render.dir_couplers.diffusion_tail_um = 1.2 * pixel_um;
        params.print_render.glare.active = true;
        params.print_render.glare.percent = 12.0;
        params.print_render.glare.blur = 4.0;
        let recipe = BalancedRecipe::new(&params).unwrap();
        let budget = ResourceBudget::native_working_set(256 * 1024 * 1024);
        let input = FrameInputMemory::DirectF32 {
            bytes: geometry.pixels() as u64 * 12,
        };
        let request = recipe
            .build_plan_request(geometry, device, budget, 23)
            .unwrap();
        let full = ExecutionPlanner::plan_with_input(request.clone(), input).unwrap();
        assert_eq!(full.schedule(), ExecutionScheduleKind::FullFrame);
        let mut constrained = request.clone();
        constrained.budget =
            ResourceBudget::native_working_set(full.certificate().total_predicted_bytes - 1);
        let striped = ExecutionPlanner::plan_with_input(constrained, input).unwrap();
        let ExecutionScheduleKind::StripedFiniteSupport { stripe_height, .. } = striped.schedule()
        else {
            panic!("expected the ordered stripe fallback");
        };
        let owners = &striped.certificate().owner_bytes;
        assert_eq!(
            owners["finite_support_scratch"],
            2 * 2048 * 1536 * 12 + 3 * 2048 * 12
        );
        eprintln!("2048x1536 combined IIR: full peak {}, striped peak {}, sweep {}, stripe height {stripe_height}",
            full.certificate().total_predicted_bytes, striped.certificate().total_predicted_bytes,
            owners["finite_support_scratch"]);

        let before = GpuContext::completed_submissions();
        let mut short = request.clone();
        short.budget =
            ResourceBudget::native_working_set(striped.certificate().total_predicted_bytes - 1);
        assert!(ExecutionPlanner::plan_with_override(
            short,
            input,
            ScheduleOverride::ForceStriped { stripe_height },
        )
        .is_err());

        let mut unproven = request;
        unproven
            .stages
            .iter_mut()
            .find(|stage| stage.name == "dir_tail")
            .unwrap()
            .numerical_contract = NumericalContract::ReassociatedF32;
        assert_eq!(
            ExecutionPlanner::plan_with_input(unproven.clone(), input)
                .unwrap()
                .schedule(),
            ExecutionScheduleKind::FullFrame
        );
        assert!(ExecutionPlanner::plan_with_override(
            unproven,
            input,
            ScheduleOverride::ForceStriped { stripe_height },
        )
        .is_err());
        assert_eq!(GpuContext::completed_submissions(), before);
    }

    #[test]
    fn ordered_iir_sweeps_match_full_frame_f32_at_image_edges() {
        use crate::execution::{ExecutionShell, FrameInputMemory, ScheduleOverride};

        let Some(context) = GpuContext::new().map(Arc::new) else {
            return;
        };
        let (width, height) = (67, 23);
        let geometry = FrameGeometry::new(width, height).unwrap();
        let device = DeviceFacts::from_context(&context);
        let budget = super::super::adaptive_budget(&context);
        let image = RgbImage::from_fn(width, height, |x, y| match (x, y) {
            (0, 0) => [0.96, 0.21, 0.48],
            (66, 22) => [0.23, 0.87, 0.62],
            _ => [0.12, 0.15, 0.18],
        });

        // Exercise Gaussian alone, tail with both FIR and IIR components,
        // multiple recursive tail components, and both retained fields.
        for (sigma, decay, glare) in [
            (0.0, 0.0, true),
            (3.5, 0.0, false),
            (3.5, 0.8, false),
            (1.5, 1.2, false),
            (3.5, 6.0, true),
        ] {
            let mut params = super::super::dir_fixture(false, true);
            let pixel_um = params.camera.film_format_mm * 1000.0 / width as f64;
            let dir = &mut params.film_render.dir_couplers;
            dir.active = sigma > 0.0;
            dir.diffusion_size_um = sigma * pixel_um;
            dir.diffusion_tail_um = decay * pixel_um;
            dir.diffusion_tail_weight = 0.4;
            params.print_render.glare.active = glare;
            params.print_render.glare.percent = 12.0;
            params.print_render.glare.roughness = 0.5;
            params.print_render.glare.blur = 4.0;
            // Readback must include halos consumed by a subsequent spatial stage.
            params.scanner.unsharp_mask = [40.0, 0.5];
            let recipe = BalancedRecipe::new(&params).unwrap();
            let run = |schedule| {
                let plan = recipe
                    .plan_for_input_with_override(
                        geometry,
                        device,
                        budget,
                        23,
                        FrameInputMemory::UnspecifiedSource,
                        schedule,
                    )
                    .unwrap();
                let adapter =
                    VulkanAdapter::new(context.clone(), recipe.clone(), image.clone(), &plan, 23)
                        .unwrap();
                let mut shell = ExecutionShell::bind(adapter, &plan).unwrap();
                shell.adapter_mut().tail_fusion = TailFusion::None;
                let report = shell.prepare_stages().unwrap();
                let actual = report.resources.actual_bytes["finite_support_scratch"];
                let certified = plan.certificate().owner_bytes["finite_support_scratch"];
                assert!(actual <= certified);
                let striped = !plan.stripes().is_empty();
                let align = |bytes: u64| bytes.div_ceil(256) * 256;
                let pixels = geometry.pixels() as u64;
                let state = width as u64 * 3;
                let (logical, expected) = if !striped {
                    (0, 0)
                } else if sigma > 0.0 {
                    (
                        (pixels * 2 + state) * 12,
                        align((pixels + state) * 12) + align(pixels * 12),
                    )
                } else {
                    ((pixels + state) * 4, align((pixels + state) * 4))
                };
                assert_eq!(certified, expected);
                assert!(actual >= logical);
                let capture = Arc::new(
                    context
                        .buffer(pixels * 12, vk::BufferUsageFlags::TRANSFER_DST)
                        .unwrap(),
                );
                let correction_capture = Arc::new(
                    context
                        .buffer(pixels * 12, vk::BufferUsageFlags::TRANSFER_DST)
                        .unwrap(),
                );
                let adapter = shell.adapter_mut();
                let stages = &plan.stages()[..plan.stages().len() - 1];
                if striped {
                    adapter.begin_striped_execution().unwrap();
                    adapter.prepare_striped_passes(&plan).unwrap();
                    if let Some(correction) = adapter.sweep_dir_result.clone() {
                        adapter
                            .copy_sweep_rows((&correction, 0), (&correction_capture, 0), height, 12)
                            .unwrap();
                    }
                    for &stripe in plan.stripes() {
                        adapter.begin_stripe(stripe).unwrap();
                        for (stage, result) in stages.iter().zip(plan.cross_epoch_results()) {
                            adapter.execute(stage, result).unwrap();
                        }
                        let canvas = adapter.canvas(stages.last().unwrap().epoch).unwrap();
                        adapter
                            .copy_sweep_rows(
                                (&canvas, stripe.y0 - stripe.input_y0),
                                (&capture, stripe.y0),
                                stripe.height(),
                                12,
                            )
                            .unwrap();
                    }
                } else {
                    for (stage, result) in stages.iter().zip(plan.cross_epoch_results()) {
                        adapter.execute(stage, result).unwrap();
                    }
                    if sigma > 0.0 {
                        let correction = adapter.persistent_frame.clone().unwrap();
                        adapter
                            .copy_sweep_rows((&correction, 0), (&correction_capture, 0), height, 12)
                            .unwrap();
                    }
                    let canvas = adapter.canvas(stages.last().unwrap().epoch).unwrap();
                    adapter
                        .copy_sweep_rows((&canvas, 0), (&capture, 0), height, 12)
                        .unwrap();
                }
                adapter.flush_batch().unwrap();
                let mut values = vec![0.0f32; pixels as usize * 3];
                capture.read_f32(&mut values).unwrap();
                assert!(values.iter().all(|value| value.is_finite()));
                assert!(values.iter().any(|&value| value != values[0]));
                if matches!(
                    schedule,
                    ScheduleOverride::ForceStriped { stripe_height: 3 }
                ) {
                    eprintln!("ordered IIR {sigma}/{decay}/glare={glare}: sweep cert {certified}, actual {actual}, execution cert {}", plan.certificate().phases.execution_bytes);
                }
                let correction = if sigma > 0.0 {
                    let mut correction = vec![0.0f32; pixels as usize * 3];
                    correction_capture.read_f32(&mut correction).unwrap();
                    correction.into_iter().map(f32::to_bits).collect::<Vec<_>>()
                } else {
                    Vec::new()
                };
                (
                    values.into_iter().map(f32::to_bits).collect::<Vec<_>>(),
                    correction,
                )
            };
            let full = run(ScheduleOverride::ForceFullFrame);
            for stripe_height in [1, 3, 8, 3] {
                let striped = run(ScheduleOverride::ForceStriped { stripe_height });
                assert!(
                    full.1 == striped.1,
                    "DIR correction sigma={sigma}, decay={decay}, stripe={stripe_height}, first differing samples: {:?}",
                    full.1.iter().zip(&striped.1).enumerate().filter(|(_, (a, b))| a != b).take(4).collect::<Vec<_>>(),
                );
                assert!(
                    full.0 == striped.0,
                    "sigma={sigma}, decay={decay}, glare={glare}, stripe={stripe_height}, first differing sample: {:?}",
                    full.0.iter().zip(&striped.0).enumerate().filter(|(_, (a, b))| a != b).take(4).collect::<Vec<_>>(),
                );
            }
        }
    }

    #[test]
    fn scalar_glare_recurrence_preserves_impulses_at_opposite_corners() {
        use crate::execution::{ExecutionShell, FrameInputMemory, ScheduleOverride};

        let Some(context) = GpuContext::new().map(Arc::new) else {
            return;
        };
        let (width, height) = (11, 13);
        let geometry = FrameGeometry::new(width, height).unwrap();
        let mut impulse = vec![0.0f32; geometry.pixels()];
        impulse[0] = 1.0;
        *impulse.last_mut().unwrap() = 0.5;
        let mut params = super::super::grain_only_fixture();
        params.film_render.dir_couplers.active = false;
        params.film_render.grain.active = false;
        params.print_render.glare.active = true;
        params.print_render.glare.percent = 12.0;
        params.print_render.glare.blur = 4.0;
        let recipe = BalancedRecipe::new(&params).unwrap();
        let run = |schedule| {
            let plan = recipe
                .plan_for_input_with_override(
                    geometry,
                    DeviceFacts::from_context(&context),
                    super::super::adaptive_budget(&context),
                    23,
                    FrameInputMemory::UnspecifiedSource,
                    schedule,
                )
                .unwrap();
            let adapter = VulkanAdapter::new(
                context.clone(),
                recipe.clone(),
                RgbImage::filled(width, height, [0.0; 3]),
                &plan,
                23,
            )
            .unwrap();
            let mut shell = ExecutionShell::bind(adapter, &plan).unwrap();
            shell.prepare_stages().unwrap();
            let adapter = shell.adapter_mut();
            let kernel = adapter.kernels["print_glare_filter"].clone();
            let filter = adapter.print_glare_filter.clone().unwrap();
            let field = adapter.input.clone().unwrap();
            let horizontal = adapter.canvas(0).unwrap();
            let output = Arc::new(
                context
                    .buffer(
                        geometry.pixels() as u64 * 4,
                        vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST,
                    )
                    .unwrap(),
            );
            if plan.stripes().is_empty() {
                field.write_raw(&impulse).unwrap();
                let origin = adapter.tile_origin_views[0].clone();
                VulkanAdapter::dispatch_filter_into(
                    geometry,
                    &kernel,
                    &filter,
                    &field,
                    &horizontal,
                    &output,
                    &origin,
                    adapter.batch_graph(2).unwrap(),
                )
                .unwrap();
            } else {
                for &stripe in plan.stripes() {
                    adapter.begin_stripe(stripe).unwrap();
                    field
                        .write_raw(&impulse[stripe.input_y0 * width..stripe.input_y1 * width])
                        .unwrap();
                    adapter
                        .sweep_forward(stripe, &kernel, &filter, &field, &horizontal, &output, 4)
                        .unwrap();
                }
                adapter
                    .sweep_reverse(&plan, &kernel, &filter, &output)
                    .unwrap();
                let work = adapter.sweep_work.clone().unwrap();
                adapter
                    .copy_sweep_rows((&work, 0), (&output, 0), height, 4)
                    .unwrap();
            }
            adapter.flush_batch().unwrap();
            let mut values = vec![0.0f32; impulse.len()];
            output.read_f32(&mut values).unwrap();
            values
        };
        let full = run(ScheduleOverride::ForceFullFrame);
        assert!(full[0] > full[width / 2] && full[width * (height - 1) + width - 1] > 0.0);
        for stripe_height in [1, 2, 6] {
            let striped = run(ScheduleOverride::ForceStriped { stripe_height });
            assert_eq!(
                striped.into_iter().map(f32::to_bits).collect::<Vec<_>>(),
                full.iter().copied().map(f32::to_bits).collect::<Vec<_>>(),
            );
        }
    }

    #[test]
    fn striped_print_glare_matches_full_frame() {
        let Some(context) = GpuContext::new().map(Arc::new) else {
            return;
        };
        let mut fir_glare = super::super::grain_only_fixture();
        fir_glare.film_render.dir_couplers.active = false;
        fir_glare.film_render.grain.active = false;
        fir_glare.print_render.glare.active = true;
        fir_glare.print_render.glare.percent = 12.0;
        fir_glare.print_render.glare.roughness = 0.4;
        fir_glare.print_render.glare.blur = 1.8;
        fir_glare.scanner.unsharp_mask = [40.0, 0.5];

        for &(w, h) in &[(31usize, 49usize), (43usize, 37usize)] {
            let image = RgbImage::from_fn(w, h, |x, y| {
                [
                    0.18 + 0.12 * ((x * 7 + y * 3) % 19) as f64 / 19.0,
                    0.16 + 0.10 * ((x * 5 + y * 11) % 23) as f64 / 23.0,
                    0.14 + 0.08 * ((x * 3 + y * 13) % 17) as f64 / 17.0,
                ]
            });
            let full = simulate_with_schedule_override(
                context.clone(),
                &image,
                &fir_glare,
                23,
                crate::execution::ScheduleOverride::ForceFullFrame,
                false,
            )
            .unwrap();
            for &stripe_height in &[3usize, 16usize] {
                let striped = simulate_with_schedule_override(
                    context.clone(),
                    &image,
                    &fir_glare,
                    23,
                    crate::execution::ScheduleOverride::ForceStriped { stripe_height },
                    false,
                )
                .unwrap();
                assert_eq!(
                    striped.rgb8, full.rgb8,
                    "fir glare {w}x{h} sh={stripe_height} pixel mismatch"
                );
            }
        }

        let mut iir_glare = fir_glare;
        iir_glare.print_render.glare.blur = 4.0;
        let image = RgbImage::filled(31, 49, [0.18, 0.18, 0.18]);
        let full = simulate_with_schedule_override(
            context.clone(),
            &image,
            &iir_glare,
            23,
            crate::execution::ScheduleOverride::ForceFullFrame,
            false,
        )
        .unwrap();
        for stripe_height in [1, 3, 16] {
            let striped = simulate_with_schedule_override(
                context.clone(),
                &image,
                &iir_glare,
                23,
                crate::execution::ScheduleOverride::ForceStriped { stripe_height },
                false,
            )
            .unwrap();
            assert_eq!(striped.rgb8, full.rgb8);
        }
    }

    #[test]
    fn striped_highlight_boost_matches_full_frame_and_preserves_global_max_across_stripes() {
        let Some(context) = GpuContext::new().map(Arc::new) else {
            return;
        };
        let mut params = super::super::vertical_fixture();
        params.film_render.grain.active = false;
        params.film_render.halation.active = false;
        params.film_render.halation.boost_ev = 2.0;
        params.film_render.halation.boost_range = 0.6;
        params.film_render.halation.protect_ev = 1.0;

        let geometries = [(19usize, 13usize), (33, 25)];
        let stripe_heights = [1usize, 4, 7];

        for &(w, h) in &geometries {
            // Move an isolated bright highlight across stripe boundaries:
            // top stripe (y=0), middle stripe (y=h/2), bottom stripe (y=h-1).
            for &(hot_x, hot_y) in &[(3usize, 0usize), (w / 2, h / 2), (w - 2, h - 1)] {
                let mut image = RgbImage::from_fn(w, h, |x, y| {
                    [
                        0.05 + 0.15 * ((x * 7 + y * 3) % 17) as f64 / 17.0,
                        0.06 + 0.15 * ((x * 5 + y * 11) % 19) as f64 / 19.0,
                        0.04 + 0.15 * ((x * 3 + y * 13) % 23) as f64 / 23.0,
                    ]
                });
                image.data[(hot_y * w + hot_x) * 3..(hot_y * w + hot_x) * 3 + 3]
                    .copy_from_slice(&[3.2, 2.4, 1.8]);

                let full = simulate_with_schedule_override(
                    context.clone(),
                    &image,
                    &params,
                    42,
                    crate::execution::ScheduleOverride::ForceFullFrame,
                    false,
                )
                .unwrap_or_else(|e| panic!("{w}x{h} hot=({hot_x},{hot_y}) full failed: {e}"));

                let recipe = super::super::BalancedRecipe::new(&params).unwrap();
                let geometry = FrameGeometry::new(w, h).unwrap();
                let f32_data: Vec<f32> = image.data.iter().map(|v| *v as f32).collect();
                let full_plan = recipe
                    .plan_for_input_with_override(
                        geometry,
                        DeviceFacts::from_context(&context),
                        super::super::adaptive_budget(&context),
                        42,
                        crate::execution::FrameInputMemory::DirectF32 {
                            bytes: (f32_data.capacity() * std::mem::size_of::<f32>()) as u64,
                        },
                        crate::execution::ScheduleOverride::ForceFullFrame,
                    )
                    .unwrap();
                let mut full_shell = crate::execution::ExecutionShell::bind(
                    VulkanAdapter::new_f32(
                        context.clone(),
                        recipe.clone(),
                        f32_data.clone(),
                        &full_plan,
                        42,
                    )
                    .unwrap(),
                    &full_plan,
                )
                .unwrap();
                full_shell.prepare_stages().unwrap();
                full_shell.execute_stages().unwrap();
                let full_state_buf = full_shell.adapter().boost_state.clone().unwrap();
                let full_state_readback = Arc::new(
                    context
                        .readback_buffer(
                            full_state_buf.allocated_bytes().unwrap(),
                            vk::BufferUsageFlags::TRANSFER_DST,
                        )
                        .unwrap(),
                );
                {
                    let mut graph =
                        crate::graph::ComputeGraph::new_owned(Arc::clone(&context), 1).unwrap();
                    graph
                        .copy(&full_state_buf, &full_state_readback, 24)
                        .unwrap();
                    graph.finish().unwrap();
                }
                full_state_readback.invalidate_host_cache().unwrap();
                let mut full_boost_state = [0.0f32; 6];
                let full_state_view = full_state_readback.subview(0, 24).unwrap();
                full_state_view.read_raw(&mut full_boost_state).unwrap();

                for &stripe_height in &stripe_heights {
                    let plan = recipe
                        .plan_for_input_with_override(
                            geometry,
                            DeviceFacts::from_context(&context),
                            super::super::adaptive_budget(&context),
                            42,
                            crate::execution::FrameInputMemory::DirectF32 {
                                bytes: (f32_data.capacity() * std::mem::size_of::<f32>()) as u64,
                            },
                            crate::execution::ScheduleOverride::ForceStriped { stripe_height },
                        )
                        .unwrap();
                    let adapter = VulkanAdapter::new_f32(
                        context.clone(),
                        recipe.clone(),
                        f32_data.clone(),
                        &plan,
                        42,
                    )
                    .unwrap();
                    let mut shell = crate::execution::ExecutionShell::bind(adapter, &plan).unwrap();
                    shell.prepare_stages().unwrap();
                    let report = shell.execute_stages().unwrap();
                    assert_eq!(
                        report.schedule,
                        crate::execution::ExecutionScheduleKind::StripedPointwise {
                            stripe_height: stripe_height.min(h)
                        }
                    );
                    let rgb8 = shell.adapter_mut().read_output().unwrap();
                    assert_eq!(
                        rgb8, full.rgb8,
                        "{w}x{h} hot=({hot_x},{hot_y}) sh={stripe_height} rgb8 mismatch"
                    );
                    let striped_state_buf = shell.adapter().boost_state.clone().unwrap();
                    let striped_state_readback = Arc::new(
                        context
                            .readback_buffer(
                                striped_state_buf.allocated_bytes().unwrap(),
                                vk::BufferUsageFlags::TRANSFER_DST,
                            )
                            .unwrap(),
                    );
                    {
                        let mut graph =
                            crate::graph::ComputeGraph::new_owned(Arc::clone(&context), 1).unwrap();
                        graph
                            .copy(&striped_state_buf, &striped_state_readback, 24)
                            .unwrap();
                        graph.finish().unwrap();
                    }
                    striped_state_readback.invalidate_host_cache().unwrap();
                    let mut striped_boost_state = [0.0f32; 6];
                    let striped_state_view = striped_state_readback.subview(0, 24).unwrap();
                    striped_state_view
                        .read_raw(&mut striped_boost_state)
                        .unwrap();
                    assert_eq!(
                        striped_boost_state
                            .iter()
                            .map(|v| v.to_bits())
                            .collect::<Vec<_>>(),
                        full_boost_state
                            .iter()
                            .map(|v| v.to_bits())
                            .collect::<Vec<_>>(),
                        "{w}x{h} hot=({hot_x},{hot_y}) sh={stripe_height} boost_state mismatch: {striped_boost_state:?} vs {full_boost_state:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn striped_sensor_denoise_estimate_matches_full_frame_across_odd_dims_and_calibrated_noise() {
        let Some(context) = GpuContext::new().map(Arc::new) else {
            return;
        };
        let kernel = context
            .balanced_kernel(
                "balanced-sensor-denoise-estimate",
                balanced_spirv::SENSOR_DENOISE_ESTIMATE_SPV,
                5,
                [8, 8],
            )
            .unwrap();

        let cases = [
            (19usize, 13usize, 0.0f32, 0.04f64),
            (33, 25, 1600.0, 0.02),
            (257, 193, 0.0, 0.03),
        ];
        let stripe_heights = [1usize, 4, 7];

        for &(w, h, iso, noise_amp) in &cases {
            for &(spike_x, spike_y) in &[(1usize, 1usize), (w / 2, h / 2), (w - 2, h - 2)] {
                let mut input = vec![0.0f32; w * h * 3];
                for y in 0..h {
                    for x in 0..w {
                        let hash = ((x as u64).wrapping_mul(0x9e37_79b1)
                            ^ (y as u64).wrapping_mul(0x85eb_ca77))
                        .wrapping_mul(0xc2b2_ae3d);
                        let n0 = (((hash >> 16) & 0xff) as f64 / 255.0 - 0.5) * noise_amp;
                        let n1 = (((hash >> 24) & 0xff) as f64 / 255.0 - 0.5) * noise_amp;
                        let n2 = (((hash >> 32) & 0xff) as f64 / 255.0 - 0.5) * noise_amp;
                        let base_val =
                            0.14 + 0.2 * (x as f64 / w as f64) + 0.1 * (y as f64 / h as f64);
                        let idx = (y * w + x) * 3;
                        input[idx] = (base_val + n0).max(0.005) as f32;
                        input[idx + 1] = (base_val + n1).max(0.005) as f32;
                        input[idx + 2] = (base_val + n2).max(0.005) as f32;
                    }
                }
                let spike_idx = (spike_y * w + spike_x) * 3;
                input[spike_idx] += 0.18;
                input[spike_idx + 1] += 0.12;
                input[spike_idx + 2] += 0.09;

                let full_input_buf = context
                    .upload_buffer(
                        (input.len() * 4) as u64,
                        vk::BufferUsageFlags::STORAGE_BUFFER,
                    )
                    .unwrap();
                full_input_buf.write_raw(&input).unwrap();
                let full_input_buf = Arc::new(full_input_buf);
                let dummy_out = Arc::new(
                    context
                        .device_buffer(16, vk::BufferUsageFlags::STORAGE_BUFFER)
                        .unwrap(),
                );
                let full_state = Arc::new(
                    context
                        .device_buffer(
                            (SENSOR_DENOISE_STATE_FLOATS * 4) as u64,
                            vk::BufferUsageFlags::STORAGE_BUFFER
                                | vk::BufferUsageFlags::TRANSFER_SRC,
                        )
                        .unwrap(),
                );
                let full_origin = context
                    .upload_buffer(24, vk::BufferUsageFlags::STORAGE_BUFFER)
                    .unwrap();
                full_origin.write_raw(&[0u32; 6]).unwrap();
                let full_origin = Arc::new(full_origin);
                let full_params = context
                    .upload_buffer(
                        std::mem::size_of::<SensorDenoiseParams>() as u64,
                        vk::BufferUsageFlags::UNIFORM_BUFFER,
                    )
                    .unwrap();
                let base_params = SensorDenoiseParams {
                    width: w as u32,
                    height: h as u32,
                    operation: 1,
                    auto_mode: 1,
                    strength: 0.0,
                    iso,
                    decode_input: 0,
                    transfer_id: 0,
                    luma_weights: [0.2126, 0.7152, 0.0722, 0.0],
                    filters: [1.5, 0.03, 0.0, 0.0],
                    noise_profile_a: [0.0; 4],
                    noise_profile_b: [0.0; 4],
                };
                full_params.write(&base_params).unwrap();
                let full_params = Arc::new(full_params);

                let full_readback = Arc::new(
                    context
                        .readback_buffer(
                            full_state.allocated_bytes().unwrap(),
                            vk::BufferUsageFlags::TRANSFER_DST,
                        )
                        .unwrap(),
                );
                {
                    let mut graph =
                        crate::graph::ComputeGraph::new_owned(Arc::clone(&context), 2).unwrap();
                    graph
                        .dispatch(
                            &kernel,
                            &[
                                &full_params,
                                &full_input_buf,
                                &dummy_out,
                                &full_state,
                                &full_origin,
                            ],
                            1,
                            1,
                        )
                        .unwrap();
                    graph.copy(&full_state, &full_readback, 773 * 4).unwrap();
                    graph.finish().unwrap();
                }
                full_readback.invalidate_host_cache().unwrap();
                let mut full_slots = [0.0f32; 773];
                full_readback
                    .subview(0, 773 * 4)
                    .unwrap()
                    .read_raw(&mut full_slots)
                    .unwrap();

                for &stripe_height in &stripe_heights {
                    let stripe_rows = (stripe_height + 2).min(h);
                    let stripe_buf = Arc::new(
                        context
                            .upload_buffer(
                                (stripe_rows * w * 3 * 4) as u64,
                                vk::BufferUsageFlags::STORAGE_BUFFER,
                            )
                            .unwrap(),
                    );
                    let striped_state = Arc::new(
                        context
                            .device_buffer(
                                (SENSOR_DENOISE_STATE_FLOATS * 4) as u64,
                                vk::BufferUsageFlags::STORAGE_BUFFER
                                    | vk::BufferUsageFlags::TRANSFER_SRC,
                            )
                            .unwrap(),
                    );
                    let init_params = Arc::new(
                        context
                            .upload_buffer(
                                std::mem::size_of::<SensorDenoiseParams>() as u64,
                                vk::BufferUsageFlags::UNIFORM_BUFFER,
                            )
                            .unwrap(),
                    );
                    init_params
                        .write(&SensorDenoiseParams {
                            operation: 2,
                            ..base_params
                        })
                        .unwrap();
                    let stripe_params = Arc::new(
                        context
                            .upload_buffer(
                                std::mem::size_of::<SensorDenoiseParams>() as u64,
                                vk::BufferUsageFlags::UNIFORM_BUFFER,
                            )
                            .unwrap(),
                    );
                    stripe_params
                        .write(&SensorDenoiseParams {
                            operation: 3,
                            ..base_params
                        })
                        .unwrap();
                    let finalize_params = Arc::new(
                        context
                            .upload_buffer(
                                std::mem::size_of::<SensorDenoiseParams>() as u64,
                                vk::BufferUsageFlags::UNIFORM_BUFFER,
                            )
                            .unwrap(),
                    );
                    finalize_params
                        .write(&SensorDenoiseParams {
                            operation: 4,
                            ..base_params
                        })
                        .unwrap();
                    let origin_buf = Arc::new(
                        context
                            .upload_buffer(24, vk::BufferUsageFlags::STORAGE_BUFFER)
                            .unwrap(),
                    );
                    {
                        let mut graph =
                            crate::graph::ComputeGraph::new_owned(Arc::clone(&context), 1).unwrap();
                        graph
                            .dispatch(
                                &kernel,
                                &[
                                    &init_params,
                                    &stripe_buf,
                                    &dummy_out,
                                    &striped_state,
                                    &full_origin,
                                ],
                                1,
                                1,
                            )
                            .unwrap();
                        graph.finish().unwrap();
                    }
                    let mut y0 = 0usize;
                    while y0 < h {
                        let y1 = (y0 + stripe_height).min(h);
                        let sy0 = y0.saturating_sub(1);
                        let sy1 = (y1 + 1).min(h);
                        let slice = &input[sy0 * w * 3..sy1 * w * 3];
                        stripe_buf
                            .subview(0, (slice.len() * 4) as u64)
                            .unwrap()
                            .write_raw(slice)
                            .unwrap();
                        origin_buf
                            .write_raw(&[0u32, y0 as u32, 0u32, sy0 as u32, 0u32, y1 as u32])
                            .unwrap();
                        let mut graph =
                            crate::graph::ComputeGraph::new_owned(Arc::clone(&context), 1).unwrap();
                        graph
                            .dispatch(
                                &kernel,
                                &[
                                    &stripe_params,
                                    &stripe_buf,
                                    &dummy_out,
                                    &striped_state,
                                    &origin_buf,
                                ],
                                1,
                                1,
                            )
                            .unwrap();
                        graph.finish().unwrap();
                        y0 = y1;
                    }
                    let striped_readback = Arc::new(
                        context
                            .readback_buffer(
                                striped_state.allocated_bytes().unwrap(),
                                vk::BufferUsageFlags::TRANSFER_DST,
                            )
                            .unwrap(),
                    );
                    {
                        let mut graph =
                            crate::graph::ComputeGraph::new_owned(Arc::clone(&context), 2).unwrap();
                        graph
                            .dispatch(
                                &kernel,
                                &[
                                    &finalize_params,
                                    &stripe_buf,
                                    &dummy_out,
                                    &striped_state,
                                    &full_origin,
                                ],
                                1,
                                1,
                            )
                            .unwrap();
                        graph
                            .copy(&striped_state, &striped_readback, 773 * 4)
                            .unwrap();
                        graph.finish().unwrap();
                    }
                    striped_readback.invalidate_host_cache().unwrap();
                    let mut striped_slots = [0.0f32; 773];
                    striped_readback
                        .subview(0, 773 * 4)
                        .unwrap()
                        .read_raw(&mut striped_slots)
                        .unwrap();
                    assert_eq!(
                        striped_slots[768..772]
                            .iter()
                            .map(|v| v.to_bits())
                            .collect::<Vec<_>>(),
                        full_slots[768..772]
                            .iter()
                            .map(|v| v.to_bits())
                            .collect::<Vec<_>>(),
                        "{w}x{h} iso={iso} spike=({spike_x},{spike_y}) sh={stripe_height} noise_state mismatch: {:?} vs {:?}",
                        &striped_slots[768..772],
                        &full_slots[768..772]
                    );
                }
            }
        }
    }
}
