//! Backend selection: unified Vulkan simulation with explicit CPU fallback.

use std::path::{Path, PathBuf};
use std::sync::{mpsc, Arc, Mutex, OnceLock};
use std::time::Duration;

use crate::bake::BakeOptions;
use crate::context::{AdapterInfo, DeviceType, GpuContext, GpuContextOptions, PowerPreference};
use spektrafilm::error::{Error, Result};
use spektrafilm::image::RgbImage;
use spektrafilm::params::RuntimePhotoParams;
use spektrafilm::runtime::params_builder::digest_params;

/// Requested execution backend.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Backend {
    /// Use the unified GPU simulation when an adapter exists, otherwise use
    /// the explicit CPU reference.
    Auto,
    /// Require the GPU; fall back only if `fallback_to_cpu` is set.
    Gpu,
    /// Always use the full-frame CPU pipeline.
    Cpu,
}

/// Backend that actually produced an image.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BackendUsed {
    Gpu,
    Cpu,
}

/// Idempotent preparation outcome. `None` means that diffusion stage is inactive.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct GpuPrewarmReport {
    pub prepared_cache_hit: bool,
    pub pipeline_cache_status: String,
    pub pipeline_cache_blob_bytes: usize,
    pub camera_psf_cache_hit: Option<bool>,
    pub enlarger_psf_cache_hit: Option<bool>,
    pub diffusion_submissions: usize,
}

/// Options for [`simulate_with_backend`] and [`simulate_gpu`].
#[derive(Clone, Debug)]
pub struct GpuOptions {
    pub backend: Backend,
    /// Fall back to the CPU if GPU initialisation or execution fails.
    pub fallback_to_cpu: bool,
    /// Retained for source compatibility with the separate LUT-bake helpers.
    /// Saved-frame unified simulation does not bake or sample this LUT.
    pub bake: BakeOptions,
    /// Enable the unified spatial/stochastic graph. Pointwise runs do not need
    /// this switch; setting it false selects the CPU reference for other runs.
    pub effects: bool,
    /// Allow a software Vulkan adapter. The native CPU path is usually faster
    /// than lavapipe, so this defaults to `false`.
    pub allow_software_adapter: bool,
    /// Upper bound for preview-LUT bands and each reflected-FFT diffusion
    /// complex plane, in bytes. It is not a claim about total graph arena use.
    pub max_band_bytes: u64,
    /// Global live mapped-buffer allocation guard. Full-frame graphs stop with
    /// `Unsupported` before the next allocation would exceed this budget.
    pub max_live_bytes: u64,
}

impl Default for GpuOptions {
    fn default() -> Self {
        Self {
            backend: Backend::Auto,
            fallback_to_cpu: true,
            bake: BakeOptions::default(),
            effects: true,
            allow_software_adapter: false,
            max_band_bytes: 64 * 1024 * 1024,
            max_live_bytes: 3 * 1024 * 1024 * 1024,
        }
    }
}

static PIPELINE_CACHE_DIR: OnceLock<PathBuf> = OnceLock::new();

/// Configure advisory pipeline persistence before the first GPU call. Repeated
/// configuration with the same directory is idempotent. The environment
/// variable is available for native harnesses without a JNI initialization call.
pub fn configure_pipeline_cache_dir(directory: impl AsRef<Path>) -> Result<()> {
    let directory = directory.as_ref();
    if directory.as_os_str().is_empty() {
        return Err(Error::InvalidParameter(
            "persistent pipeline-cache directory cannot be empty".to_string(),
        ));
    }
    if let Some(existing) = PIPELINE_CACHE_DIR.get() {
        if existing == directory {
            return Ok(());
        }
        return Err(Error::InvalidParameter(
            "persistent pipeline-cache directory is already configured".to_string(),
        ));
    }
    PIPELINE_CACHE_DIR
        .set(directory.to_path_buf())
        .map_err(|_| {
            Error::Internal("pipeline-cache configuration already initialized".to_string())
        })
}

fn configured_pipeline_cache_dir() -> Option<PathBuf> {
    PIPELINE_CACHE_DIR.get().cloned().or_else(|| {
        std::env::var_os("SPEKTRAFILM_PIPELINE_CACHE_DIR")
            .filter(|value| !value.is_empty())
            .map(PathBuf::from)
    })
}

fn context_options(options: &GpuOptions) -> GpuContextOptions {
    GpuContextOptions {
        power_preference: PowerPreference::HighPerformance,
        allow_software_adapter: options.allow_software_adapter,
        max_band_bytes: options.max_band_bytes,
        max_live_bytes: options.max_live_bytes,
        pipeline_cache_dir: configured_pipeline_cache_dir(),
    }
}

/// The default context is cached because adapter and device creation is
/// relatively expensive compared with a preview render.
fn shared_context() -> Option<Arc<GpuContext>> {
    static SHARED: OnceLock<Option<Arc<GpuContext>>> = OnceLock::new();
    SHARED
        .get_or_init(|| {
            GpuContext::with_options(&context_options(&GpuOptions::default())).map(Arc::new)
        })
        .clone()
}

fn acquire_context(options: &GpuOptions) -> Option<Arc<GpuContext>> {
    let defaults = GpuOptions::default();
    if options.allow_software_adapter
        || options.max_band_bytes != defaults.max_band_bytes
        || options.max_live_bytes != defaults.max_live_bytes
    {
        GpuContext::with_options(&context_options(options)).map(Arc::new)
    } else {
        shared_context()
    }
}

/// Whether a non-software GPU adapter can be acquired.  The result is cached
/// together with the shared context.
pub fn gpu_available() -> bool {
    shared_context().is_some()
}

/// Information about the cached GPU adapter, if one is available.
///
/// This uses the same context as [`simulate_with_backend`], so calling it first
/// warms up adapter/device creation for subsequent renders.
pub fn gpu_info() -> Option<AdapterInfo> {
    shared_context().map(|context| context.info().clone())
}

/// Whether a configuration has no spatial or stochastic effects. This remains
/// useful to callers selecting the separate preview-LUT baking path.
pub fn is_pointwise(params: &RuntimePhotoParams) -> bool {
    params.debug.deactivate_spatial_effects && params.debug.deactivate_stochastic_effects
}

/// Run the full simulation, preferring the GPU when it is available.
///
/// Supported runs use one GPU-resident preprocessing and simulation graph.
/// Spatial or stochastic runs require `options.effects`; otherwise they use
/// the CPU reference. CPU fallback occurs only when explicitly enabled.
pub fn simulate_with_backend(
    image: &RgbImage,
    params: &RuntimePhotoParams,
    options: &GpuOptions,
) -> Result<(RgbImage, BackendUsed)> {
    let digested = digest_params(params);
    if options.backend == Backend::Cpu || (!is_pointwise(&digested) && !options.effects) {
        return Ok((spektrafilm::simulate(image, params)?, BackendUsed::Cpu));
    }
    simulate_with_backend_owned(image.clone(), params, options)
}

/// Owned-input variant of [`simulate_with_backend`].
pub fn simulate_with_backend_owned(
    image: RgbImage,
    params: &RuntimePhotoParams,
    options: &GpuOptions,
) -> Result<(RgbImage, BackendUsed)> {
    let digested = digest_params(params);
    let pointwise = is_pointwise(&digested);

    if options.backend == Backend::Cpu || (!pointwise && !options.effects) {
        return Ok((spektrafilm::simulate(&image, params)?, BackendUsed::Cpu));
    }

    let Some(context) = acquire_context(options) else {
        if options.backend == Backend::Gpu && !options.fallback_to_cpu {
            return Err(Error::Unsupported(
                "no non-software GPU adapter is available".to_string(),
            ));
        }
        return Ok((spektrafilm::simulate(&image, params)?, BackendUsed::Cpu));
    };

    match crate::reference::unified::simulate_cached(&context, &image, digested) {
        Ok(output) => {
            context.flush_pipeline_cache();
            Ok((output, BackendUsed::Gpu))
        }
        Err(error) if options.fallback_to_cpu => {
            let _ = error;
            Ok((spektrafilm::simulate(&image, params)?, BackendUsed::Cpu))
        }
        Err(error) => Err(error),
    }
}

fn prewarm_context(options: &GpuOptions) -> Result<Arc<GpuContext>> {
    if options.backend == Backend::Cpu {
        return Err(Error::InvalidParameter(
            "GPU prewarming cannot use the CPU backend".to_string(),
        ));
    }
    if !options.effects {
        return Err(Error::Unsupported(
            "GPU prewarming requires the unified effects graph".to_string(),
        ));
    }
    acquire_context(options).ok_or_else(|| {
        Error::Unsupported("no GPU adapter is available for recipe prewarming".to_string())
    })
}

/// Idempotently prepare kernels, profiles and LUTs for one complete recipe.
/// No synthetic image is allocated or executed.
pub fn prewarm_gpu(params: &RuntimePhotoParams, options: &GpuOptions) -> Result<GpuPrewarmReport> {
    let context = prewarm_context(options)?;
    let hit = crate::reference::unified::prepare_cached(&context, digest_params(params))?;
    context.flush_pipeline_cache();
    Ok(GpuPrewarmReport {
        prepared_cache_hit: hit,
        pipeline_cache_status: context.pipeline_cache_status().as_str().to_string(),
        pipeline_cache_blob_bytes: context.pipeline_cache_blob_bytes(),
        ..GpuPrewarmReport::default()
    })
}

/// Prepare one recipe and only its missing camera/enlarger transformed PSFs at
/// post-decode input geometry. No image convolution or output readback occurs.
pub fn prewarm_diffusion_gpu(
    input_width: usize,
    input_height: usize,
    params: &RuntimePhotoParams,
    options: &GpuOptions,
) -> Result<GpuPrewarmReport> {
    let context = prewarm_context(options)?;
    let report = crate::reference::unified::prewarm_diffusion_cached(
        &context,
        input_width,
        input_height,
        digest_params(params),
    )?;
    context.flush_pipeline_cache();
    Ok(GpuPrewarmReport {
        prepared_cache_hit: report.prepared_cache_hit,
        camera_psf_cache_hit: report.camera_psf_cache_hit,
        enlarger_psf_cache_hit: report.enlarger_psf_cache_hit,
        diffusion_submissions: report.diffusion_submissions,
        pipeline_cache_status: context.pipeline_cache_status().as_str().to_string(),
        pipeline_cache_blob_bytes: context.pipeline_cache_blob_bytes(),
    })
}

fn balanced_adapter_is_admissible(info: &AdapterInfo, allow_software_adapter: bool) -> bool {
    // Model/vendor identity never selects quality or support. The sealed plan
    // validates the generic Vulkan limits and resources needed by the request.
    info.device_type != DeviceType::Cpu || allow_software_adapter
}

fn balanced_context(options: &GpuOptions) -> Result<Arc<GpuContext>> {
    static CONTEXT: OnceLock<Mutex<Option<Arc<GpuContext>>>> = OnceLock::new();
    let mut slot = CONTEXT
        .get_or_init(|| Mutex::new(None))
        .lock()
        .map_err(|_| Error::Internal("Balanced device context lock is poisoned".to_string()))?;
    let fresh_epoch = slot
        .as_ref()
        .is_none_or(|context| context.generation().validity_epoch != 0);
    if fresh_epoch {
        // Any timed-out/lost worker keeps its own Arc through GPU completion or
        // process abandonment. Retiring only this engine reference is safe; the
        // in-flight resources are not destroyed by epoch invalidation.
        *slot = None;
        let context = GpuContext::with_options(&context_options(options))
            .map(Arc::new)
            .ok_or_else(|| {
                Error::Unsupported("no non-software GPU adapter is available".to_string())
            })?;
        *slot = Some(context);
    }
    let context = slot
        .as_ref()
        .expect("Balanced context was initialized")
        .clone();
    let info = context.info();
    if !balanced_adapter_is_admissible(info, options.allow_software_adapter) {
        return Err(Error::Unsupported(format!(
            "MobileBalanced requires a non-software Vulkan 1.1 adapter by default; '{}' is software and no fallback was attempted",
            info.name
        )));
    }
    Ok(context)
}

const BALANCED_WAIT_TIMEOUT: Duration = Duration::from_secs(10);

fn run_bounded_balanced(
    context: Arc<GpuContext>,
    image: RgbImage,
    params: RuntimePhotoParams,
    seed: u64,
) -> Result<crate::execution::BalancedOutput> {
    run_bounded_balanced_with_timeout(context, image, params, seed, 0, BALANCED_WAIT_TIMEOUT)
}

/// Balanced entry point for a decoded image already converted to f32. The
/// caller has released the f64 buffer, so the worker never retains it.
pub fn simulate_mobile_balanced_gpu_owned_f32(
    width: usize,
    height: usize,
    image: Vec<f32>,
    params: &RuntimePhotoParams,
    seed: u64,
    options: &GpuOptions,
) -> Result<crate::execution::BalancedOutput> {
    if options.backend == Backend::Cpu || options.fallback_to_cpu {
        return Err(Error::Unsupported(
            "MobileBalanced requires a strict non-fallback GPU request".to_string(),
        ));
    }
    let context = balanced_context(options)?;
    let output =
        run_bounded_balanced_f32(context.clone(), width, height, image, params.clone(), seed)?;
    context.flush_pipeline_cache();
    Ok(output)
}

/// Largest Balanced geometry for the current device memory and the fitted
/// spatial envelope, preserving the supplied aspect. The caller must use this
/// as a visible cap, not as a silent resize.
pub fn max_mobile_balanced_dimension(
    params: &RuntimePhotoParams,
    width: usize,
    height: usize,
    options: &GpuOptions,
) -> Result<usize> {
    if options.backend == Backend::Cpu || options.fallback_to_cpu {
        return Err(Error::Unsupported(
            "MobileBalanced requires a strict non-fallback GPU request".to_string(),
        ));
    }
    let context = balanced_context(options)?;
    let recipe = crate::execution::balanced::BalancedRecipe::new(params)?;
    let facts = crate::execution::DeviceFacts::from_context(&context);
    let budget = crate::execution::balanced::adaptive_budget(&context);
    let geometry = recipe
        .max_geometry(facts, budget, width, height)
        .ok_or_else(|| {
            Error::Unsupported(
                "no MobileBalanced geometry fits the available device memory".to_string(),
            )
        })?;
    Ok(geometry.width().max(geometry.height()))
}

/// Evidence for one exactly admitted MobileBalanced geometry.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BalancedGeometryPlan {
    pub width: usize,
    pub height: usize,
    /// Deterministic plan identity produced by the Balanced planner.
    pub plan_id: String,
    /// Ordered Balanced stage names admitted for this geometry.
    pub stages: Vec<String>,
    /// Accepted native working-set envelope used for planning, in bytes.
    pub budget_bytes: u64,
}

/// Why an exact MobileBalanced geometry could not be admitted.
///
/// The distinction is deliberate: callers must not present a temporary
/// inability to establish device facts as a proven unsupported geometry.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BalancedGeometryAdmissionError {
    /// The requested dimensions are not a valid frame geometry.
    Invalid(String),
    /// Device facts or an admissible GPU context could not be established.
    Unavailable(String),
    /// The exact geometry was evaluated and does not fit the accepted plan.
    Rejected(String),
}

impl std::fmt::Display for BalancedGeometryAdmissionError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Invalid(message) | Self::Unavailable(message) | Self::Rejected(message) => {
                formatter.write_str(message)
            }
        }
    }
}

impl std::error::Error for BalancedGeometryAdmissionError {}

/// Plan one exact MobileBalanced geometry without rendering it.
///
/// Unlike [`max_mobile_balanced_dimension`], this checks the supplied width and
/// height themselves rather than taking a coarse ladder candidate. It is the
/// admission authority for exact export geometries (for example 1920 or 3840)
/// and returns the concrete plan identity and stage evidence the caller must
/// bind to the eventual render request. It never executes a frame, never
/// resizes, and never falls back to CPU.
pub fn plan_mobile_balanced_geometry(
    params: &RuntimePhotoParams,
    width: usize,
    height: usize,
    options: &GpuOptions,
) -> std::result::Result<BalancedGeometryPlan, BalancedGeometryAdmissionError> {
    plan_mobile_balanced_geometry_with_input(
        params,
        width,
        height,
        crate::execution::FrameInputMemory::UnspecifiedSource,
        options,
    )
}

/// Plan one exact MobileBalanced geometry bound to explicit source-input
/// memory facts without rendering it.
pub fn plan_mobile_balanced_geometry_with_input(
    params: &RuntimePhotoParams,
    width: usize,
    height: usize,
    input: crate::execution::FrameInputMemory,
    options: &GpuOptions,
) -> std::result::Result<BalancedGeometryPlan, BalancedGeometryAdmissionError> {
    if options.backend == Backend::Cpu || options.fallback_to_cpu {
        return Err(BalancedGeometryAdmissionError::Unavailable(
            "MobileBalanced requires a strict non-fallback GPU request".to_string(),
        ));
    }
    let context = balanced_context(options)
        .map_err(|error| BalancedGeometryAdmissionError::Unavailable(error.to_string()))?;
    let recipe = crate::execution::balanced::BalancedRecipe::new(params)
        .map_err(|error| BalancedGeometryAdmissionError::Rejected(error.to_string()))?;
    let facts = crate::execution::DeviceFacts::from_context(&context);
    let budget = crate::execution::balanced::adaptive_budget(&context);
    let geometry = crate::execution::FrameGeometry::new(width, height).map_err(|error| {
        BalancedGeometryAdmissionError::Invalid(format!(
            "MobileBalanced exact geometry {width}x{height} is invalid: {error:?}"
        ))
    })?;
    let plan = recipe
        .plan_for_input(geometry, facts, budget, 0, input)
        .map_err(|error| BalancedGeometryAdmissionError::Rejected(error.to_string()))?;
    Ok(BalancedGeometryPlan {
        width: geometry.width(),
        height: geometry.height(),
        plan_id: plan.certificate().plan_id.clone(),
        stages: plan
            .stages()
            .iter()
            .map(|stage| stage.contract.name.to_string())
            .collect(),
        budget_bytes: budget.native_working_set_bytes,
    })
}

fn run_bounded_balanced_f32(
    context: Arc<GpuContext>,
    width: usize,
    height: usize,
    image: Vec<f32>,
    params: RuntimePhotoParams,
    seed: u64,
) -> Result<crate::execution::BalancedOutput> {
    let (sender, receiver) = mpsc::sync_channel(1);
    let worker_context = context.clone();
    std::thread::spawn(move || {
        let output = crate::execution::simulate_balanced_f32(
            worker_context,
            width,
            height,
            image,
            &params,
            seed,
        );
        let _ = sender.send(output);
    });
    match receiver.recv_timeout(BALANCED_WAIT_TIMEOUT) {
        Ok(output) => output,
        Err(mpsc::RecvTimeoutError::Timeout) => {
            context.invalidate_device();
            Err(Error::Unsupported(
                "MobileBalanced execution exceeded its finite wait bound; the device epoch was abandoned without fallback or partial output".to_string(),
            ))
        }
        Err(mpsc::RecvTimeoutError::Disconnected) => Err(Error::Internal(
            "MobileBalanced worker terminated before delivering an execution result".to_string(),
        )),
    }
}

fn run_bounded_balanced_with_timeout(
    context: Arc<GpuContext>,
    image: RgbImage,
    params: RuntimePhotoParams,
    seed: u64,
    preparation_peak_bytes: u64,
    wait: Duration,
) -> Result<crate::execution::BalancedOutput> {
    let (sender, receiver) = mpsc::sync_channel(1);
    let worker_context = context.clone();
    std::thread::spawn(move || {
        let output = crate::execution::simulate_balanced_decoded(
            worker_context,
            image,
            &params,
            seed,
            preparation_peak_bytes,
        );
        let _ = sender.send(output);
    });
    match receiver.recv_timeout(wait) {
        Ok(output) => output,
        Err(mpsc::RecvTimeoutError::Timeout) => {
            // A timeout is a failure signal, never a claim that GPU work was
            // cancelled. Its owning worker stays alive with all in-flight state.
            context.invalidate_device();
            Err(Error::Unsupported(
                "MobileBalanced execution exceeded its finite wait bound; the device epoch was abandoned without fallback or partial output".to_string(),
            ))
        }
        Err(mpsc::RecvTimeoutError::Disconnected) => Err(Error::Internal(
            "MobileBalanced worker terminated before delivering an execution result".to_string(),
        )),
    }
}

/// Develop one frame through the experimental bounded MobileBalanced profile.
///
/// This is deliberately a separate selection, never a retry or fallback around
/// the scientific unified engine. Unsupported Recipes and execution failures
/// return directly without invoking Reference, a CPU model, or the Live LUT.
pub fn simulate_mobile_balanced_gpu_owned(
    image: RgbImage,
    params: &RuntimePhotoParams,
    seed: u64,
    options: &GpuOptions,
) -> Result<crate::execution::BalancedOutput> {
    if options.backend == Backend::Cpu || options.fallback_to_cpu {
        return Err(Error::Unsupported(
            "MobileBalanced requires a strict non-fallback GPU request".to_string(),
        ));
    }
    let context = balanced_context(options)?;
    let output = run_bounded_balanced(context.clone(), image, params.clone(), seed)?;
    context.flush_pipeline_cache();
    Ok(output)
}

/// Develop an f64 RGB frame with a known peak of host allocations during
/// its source preparation. The preparation peak excludes external decoder memory.
pub fn simulate_mobile_balanced_gpu_owned_decoded(
    image: RgbImage,
    params: &RuntimePhotoParams,
    seed: u64,
    preparation_peak_bytes: u64,
    options: &GpuOptions,
) -> Result<crate::execution::BalancedOutput> {
    if options.backend == Backend::Cpu || options.fallback_to_cpu {
        return Err(Error::Unsupported(
            "MobileBalanced requires a strict non-fallback GPU request".to_string(),
        ));
    }
    let context = balanced_context(options)?;
    let output = run_bounded_balanced_with_timeout(
        context.clone(),
        image,
        params.clone(),
        seed,
        preparation_peak_bytes,
        BALANCED_WAIT_TIMEOUT,
    )?;
    context.flush_pipeline_cache();
    Ok(output)
}

/// Force GPU execution.  This is intended for tests and tools that want to
/// verify the GPU path; application code should normally use
/// [`simulate_with_backend`].
pub fn simulate_gpu(
    image: &RgbImage,
    params: &RuntimePhotoParams,
    options: &GpuOptions,
) -> Result<RgbImage> {
    simulate_gpu_owned(image.clone(), params, options)
}

/// Owned-input variant of [`simulate_gpu`].
pub fn simulate_gpu_owned(
    image: RgbImage,
    params: &RuntimePhotoParams,
    options: &GpuOptions,
) -> Result<RgbImage> {
    simulate_gpu_owned_with_adapter(image, params, options).map(|(output, _adapter)| output)
}

/// [`simulate_gpu_owned`] plus the adapter from the exact context that executed
/// the request. Nondefault execution options may acquire a different context from
/// the process default, so callers must not reconstruct this evidence afterward.
pub fn simulate_gpu_owned_with_adapter(
    image: RgbImage,
    params: &RuntimePhotoParams,
    options: &GpuOptions,
) -> Result<(RgbImage, AdapterInfo)> {
    let digested = digest_params(params);
    let context = acquire_context(options).ok_or_else(|| {
        Error::Unsupported("no non-software GPU adapter is available".to_string())
    })?;

    if !options.effects && !is_pointwise(&digested) {
        return Err(Error::Unsupported(
            "the unified spatial/stochastic GPU graph is disabled".to_string(),
        ));
    }
    let output = crate::reference::unified::simulate_cached(&context, &image, digested)?;
    context.flush_pipeline_cache();
    Ok((output, context.info().clone()))
}

/// Force the unified multi-pass GPU graph, without CPU fallback.
pub fn simulate_gpu_effects(
    image: &RgbImage,
    params: &RuntimePhotoParams,
    options: &GpuOptions,
) -> Result<RgbImage> {
    let digested = digest_params(params);
    let context = acquire_context(options).ok_or_else(|| {
        Error::Unsupported("no non-software GPU adapter is available".to_string())
    })?;
    let output = crate::reference::unified::simulate_cached(&context, image, digested)?;
    context.flush_pipeline_cache();
    Ok(output)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn adapter(vendor: u32, device: u32, device_type: DeviceType) -> AdapterInfo {
        AdapterInfo {
            name: "test adapter".to_string(),
            vendor,
            device,
            device_type,
            driver: String::new(),
            driver_info: String::new(),
            backend: crate::context::Backend::Vulkan,
            api_version: 0,
            driver_version: 0,
        }
    }

    #[test]
    fn balanced_hardware_admission_is_model_independent() {
        for (vendor, device, device_type) in [
            (0x0000_5143, 0x0701_0000, DeviceType::IntegratedGpu),
            (0x0000_10de, 0x0000_2503, DeviceType::DiscreteGpu),
            (0x1234, 0x5678, DeviceType::Other),
        ] {
            assert!(balanced_adapter_is_admissible(
                &adapter(vendor, device, device_type),
                false
            ));
        }
    }

    #[test]
    fn balanced_software_admission_remains_explicit() {
        let software = adapter(0x0001_0005, 0, DeviceType::Cpu);
        assert!(!balanced_adapter_is_admissible(&software, false));
        assert!(balanced_adapter_is_admissible(&software, true));
    }

    #[test]
    fn exact_geometry_plan_reports_the_requested_dimensions() {
        let options = GpuOptions {
            backend: Backend::Gpu,
            fallback_to_cpu: false,
            ..GpuOptions::default()
        };
        let parameters = crate::execution::balanced::vertical_fixture();
        let Ok(plan) = plan_mobile_balanced_geometry(&parameters, 1920, 1280, &options) else {
            // No admissible Vulkan adapter on this host; the function is still
            // compile- and contract-checked by the rest of the suite.
            return;
        };
        assert_eq!((plan.width, plan.height), (1920, 1280));
        assert!(!plan.plan_id.is_empty());
        assert!(!plan.stages.is_empty());
        assert!(plan.budget_bytes > 0);
    }

    #[test]
    fn balanced_timeout_poisons_the_epoch_and_an_explicit_retry_uses_a_new_one() {
        let options = GpuOptions {
            backend: Backend::Gpu,
            fallback_to_cpu: false,
            ..GpuOptions::default()
        };
        let Ok(context) = balanced_context(&options) else {
            return;
        };
        let prior_generation = context.generation();
        let image = RgbImage::filled(4, 3, [0.184; 3]);
        let parameters = crate::execution::balanced::vertical_fixture();
        let error = run_bounded_balanced_with_timeout(
            context.clone(),
            image.clone(),
            parameters.clone(),
            0,
            0,
            Duration::ZERO,
        )
        .expect_err("a zero-time wait must time out before accepting output");
        assert!(error.to_string().contains("finite wait bound"), "{error}");
        assert_eq!(context.generation().validity_epoch, 1);
        assert_ne!(context.generation(), prior_generation);

        let retry_context = balanced_context(&options).expect("retry context");
        let retry_generation = retry_context.generation();
        assert_ne!(retry_generation.context, prior_generation.context);
        assert_eq!(retry_generation.validity_epoch, 0);
        let retry = run_bounded_balanced_with_timeout(
            retry_context,
            image,
            parameters,
            0,
            0,
            BALANCED_WAIT_TIMEOUT,
        )
        .expect("explicit retry develops from the original negative");
        assert_eq!((retry.width, retry.height), (4, 3));
        assert_eq!(retry.rgb8.len(), 4 * 3 * 3);
    }

    #[test]
    fn exact_geometry_admission_binds_to_source_facts_and_rejects_excessive_preparation() {
        let options = GpuOptions {
            backend: Backend::Gpu,
            fallback_to_cpu: false,
            ..GpuOptions::default()
        };
        let Ok(_context) = balanced_context(&options) else {
            return;
        };
        let parameters = crate::execution::balanced::vertical_fixture();
        let unspecified =
            plan_mobile_balanced_geometry(&parameters, 2048, 1536, &options).expect("2048");
        let direct = plan_mobile_balanced_geometry_with_input(
            &parameters,
            2048,
            1536,
            crate::execution::FrameInputMemory::DirectF32 {
                bytes: 2048 * 1536 * 12,
            },
            &options,
        )
        .expect("direct f32 2048");
        assert_ne!(unspecified.plan_id, direct.plan_id);
        let decoded_same = plan_mobile_balanced_geometry_with_input(
            &parameters,
            2048,
            1536,
            crate::execution::FrameInputMemory::DecodedF64 {
                bytes: 2048 * 1536 * 24,
                preparation_peak_bytes: 128 * 1024 * 1024,
            },
            &options,
        )
        .expect("decoded 2048 with bounded preparation");
        assert_ne!(decoded_same.plan_id, unspecified.plan_id);
        let rejected = plan_mobile_balanced_geometry_with_input(
            &parameters,
            2048,
            1536,
            crate::execution::FrameInputMemory::DecodedF64 {
                bytes: 2048 * 1536 * 24,
                preparation_peak_bytes: 2 * 1024 * 1024 * 1024,
            },
            &options,
        )
        .expect_err("excessive source preparation must reject before submission");
        assert!(matches!(
            rejected,
            BalancedGeometryAdmissionError::Rejected(_)
        ));
    }
}
