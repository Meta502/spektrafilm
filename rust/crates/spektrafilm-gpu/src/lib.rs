//! Direct Vulkan 1.1 compute backend for spektrafilm.
//!
//! Saved-frame simulation uses a unified GPU-resident stage graph. Original
//! frame preprocessing, spectral transforms, spatial effects, stochastic
//! models, printing, scanning and output conversion execute as dependent
//! Vulkan compute dispatches. Each frame has one input upload, one simulation
//! submission and one final selected-tap readback; no CPU model stage or
//! intermediate image/statistic readback is used.
//!
//! Unsupported configurations return explicit errors in strict GPU mode.
//! Automatic CPU fallback is available only through the existing backend
//! options. The separate CPU reference backend remains unchanged.
//!
//! ```no_run
//! use spektrafilm::{init_params, RgbImage};
//! use spektrafilm_gpu::{simulate_with_backend, GpuOptions};
//!
//! let mut params = init_params("kodak_portra_400", "kodak_portra_endura").unwrap();
//! params.debug.deactivate_spatial_effects = true;
//! params.debug.deactivate_stochastic_effects = true;
//! let image = RgbImage::filled(64, 48, [0.184, 0.184, 0.184]);
//! let (output, used) = simulate_with_backend(&image, &params, &GpuOptions::default()).unwrap();
//! println!("rendered with {used:?}");
//! ```
//!
//! `ash` creates a Vulkan 1.1 device directly and Naga compiles WGSL to
//! SPIR-V 1.3. There is no `wgpu` runtime. Software adapters are rejected by
//! default; `GpuOptions::effects = false` selects the CPU reference for
//! spatial/stochastic runs. The all-21 deterministic Python fixture matrix
//! meets `max_abs <= 2e-4`. Seeded RNG is distribution-equivalent, not
//! NumPy-stream-identical.
//!
//! Callers that already have preprocessed `f32` storage (for example a mobile
//! camera pipeline) can bake once with [`bake_pointwise`] and reuse the LUT:
//!
//! ```no_run
//! use spektrafilm_gpu::{bake_pointwise, BakeOptions, GpuContext};
//! # let mut params = spektrafilm::init_params("kodak_portra_400", "kodak_portra_endura").unwrap();
//! # params.debug.deactivate_spatial_effects = true;
//! # params.debug.deactivate_stochastic_effects = true;
//! # let context = GpuContext::new().unwrap();
//! # let (width, height) = (64, 48);
//! # let input = vec![0.184f32; width * height * 3];
//! let lut = bake_pointwise(&params, None, &BakeOptions::default()).unwrap();
//! let output = context.apply_lut(&input, width, height, &lut).unwrap();
//! # let _ = output;
//! ```

pub mod backend;
pub mod bake;
pub mod context;
pub mod execution;
mod graph;
pub mod pipeline;
mod pipeline_cache;

pub use backend::{
    configure_pipeline_cache_dir, gpu_available, gpu_info, is_pointwise,
    max_mobile_balanced_dimension, plan_mobile_balanced_geometry,
    plan_mobile_balanced_geometry_with_input, prewarm_diffusion_gpu, prewarm_gpu, simulate_gpu,
    simulate_gpu_effects, simulate_gpu_owned, simulate_gpu_owned_with_adapter,
    simulate_mobile_balanced_gpu_owned, simulate_mobile_balanced_gpu_owned_decoded,
    simulate_mobile_balanced_gpu_owned_f32, simulate_with_backend, simulate_with_backend_owned,
    Backend, BackendUsed, BalancedGeometryAdmissionError, BalancedGeometryPlan, GpuOptions,
    GpuPrewarmReport,
};
pub use bake::{
    bake_pointwise, bake_pointwise_with, bake_segment, bake_segment_with, BakeOptions, BakedLut,
    LutDomain, Shaper,
};
pub use context::{
    AdapterInfo as GpuAdapterInfo, Backend as GpuBackend, DeviceType as GpuDeviceType, GpuContext,
    GpuContextOptions, PipelineCacheStatus as GpuPipelineCacheStatus,
    PowerPreference as GpuPowerPreference,
};
pub use execution::{BalancedOutput, FrameInputMemory, ResourcePhases};
pub use pipeline::{GpuPipeline, GrainGpuParams};

mod reference;
#[cfg(test)]
mod test_support;

mod shader_bundle {
    include!(concat!(env!("OUT_DIR"), "/shader_bundle.rs"));
}

pub(crate) mod balanced_spirv {
    include!(concat!(env!("OUT_DIR"), "/balanced_spirv.rs"));
}

pub use shader_bundle::SHADER_BUNDLE_SHA256;
