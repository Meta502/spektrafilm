//! GPU-resident input preprocessing and auto-exposure metering.
//!
//! [`PreprocessPlan`] owns all host-side dimension planning and exposes the
//! geometry required by Prepare. [`PreprocessReferenceState::record`] appends
//! dependent preview, statistics, median selection, original-RGB exposure and
//! crop/rescale passes to a caller's [`ComputeGraph`]. No scalar or image is
//! downloaded between those passes; the optional raw-highlight maximum is a
//! device buffer too. The convenience `execute` path is test-only and performs
//! exactly one final RGB readback after the graph's single queue submission.

use super::*;

use std::sync::Arc;

use spektrafilm::error::{Error, Result};
use spektrafilm::runtime::services::ResizingService;
use spektrafilm::util::autoexposure::measure_autoexposure_ev;
use spektrafilm::RuntimePhotoParams;

const PREVIEW_SHADER: &str = concat!(
    include_str!("preprocess_common.wgsl"),
    "\n",
    include_str!("preprocess_preview.wgsl")
);
const LUMINANCE_SHADER: &str = concat!(
    include_str!("transfer.wgsl"),
    "\n",
    include_str!("preprocess_common.wgsl"),
    "\n",
    include_str!("preprocess_luminance.wgsl")
);
const REDUCTION_SHADER: &str = concat!(
    include_str!("preprocess_common.wgsl"),
    "\n",
    include_str!("preprocess_reduce.wgsl")
);
const METER_SHADER: &str = concat!(
    include_str!("preprocess_common.wgsl"),
    "\n",
    include_str!("preprocess_meter.wgsl")
);
const OUTPUT_SHADER: &str = concat!(
    include_str!("preprocess_common.wgsl"),
    "\n",
    include_str!("preprocess_output.wgsl")
);
const HIGHLIGHT_MAX_SHADER: &str = concat!(
    include_str!("preprocess_common.wgsl"),
    "\n",
    include_str!("preprocess_max.wgsl")
);

const REDUCTION_JOB_COUNT: usize = 35;
const METERING_METHODS: [&str; 7] = [
    "average",
    "median",
    "center_weighted",
    "partial",
    "matrix",
    "multi_zone",
    "highlight_weighted",
];
const TOLERANCE: f64 = 2e-4;

fn unsupported(reason: impl Into<String>) -> Error {
    Error::Unsupported(format!("GPU preprocessing: {}", reason.into()))
}

fn checked_samples(width: usize, height: usize) -> Result<usize> {
    width
        .checked_mul(height)
        .and_then(|pixels| pixels.checked_mul(3))
        .ok_or_else(|| unsupported("RGB sample count overflows usize"))
}

/// Resampling branch for the final crop/rescale pass. `Cubic` is the runtime
/// ResizingService behavior; `Nearest` shares exact order-0 sampling with the
/// metering preview and is available to unified graph users explicitly.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub(super) enum PreprocessResizeMode {
    Nearest = 0,
    Cubic = 1,
}

impl TryFrom<&str> for PreprocessResizeMode {
    type Error = Error;

    fn try_from(value: &str) -> Result<Self> {
        match value {
            "nearest" => Ok(Self::Nearest),
            "cubic" => Ok(Self::Cubic),
            other => Err(Error::InvalidParameter(format!(
                "unknown preprocessing resize mode {other:?}; expected nearest or cubic"
            ))),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub(super) enum MeteringMode {
    Average = 0,
    Median = 1,
    CenterWeighted = 2,
    Partial = 3,
    Matrix = 4,
    MultiZone = 5,
    HighlightWeighted = 6,
    Unknown = 7,
}

impl MeteringMode {
    fn from_reference(method: &str) -> Self {
        match method {
            "average" => Self::Average,
            "median" => Self::Median,
            "center_weighted" => Self::CenterWeighted,
            "partial" => Self::Partial,
            "matrix" => Self::Matrix,
            "multi_zone" => Self::MultiZone,
            "highlight_weighted" => Self::HighlightWeighted,
            _ => Self::Unknown,
        }
    }
}

/// The exposed position of one `rgb_pre` pixel, in both packed output samples
/// and pre-crop input coordinates. Later Prepare/graph nodes use this same
/// geometry instead of reconstructing an opaque crop origin.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct PreprocessOutputPosition {
    pub output_sample_offset: usize,
    pub input_origin: [usize; 2],
    pub crop_coordinates: [f64; 2],
    pub pixel_size_um: f64,
}

/// Scalar-only preprocessing plan. Pixel values are never inspected here.
#[derive(Clone, Debug)]
pub(super) struct PreprocessPlan {
    pub input_width: usize,
    pub input_height: usize,
    pub preview_width: usize,
    pub preview_height: usize,
    pub crop_x: usize,
    pub crop_y: usize,
    pub crop_width: usize,
    pub crop_height: usize,
    pub output_width: usize,
    pub output_height: usize,
    pub pixel_size_um: f64,
    pub upscale_factor: f64,
    pub auto_exposure: bool,
    pub cctf_decoding: bool,
    pub metering_mode: MeteringMode,
    pub rescale_mode: PreprocessResizeMode,
    luminance_weights: [f32; 4],
    cctf_id: u32,
}

impl PreprocessPlan {
    pub(super) fn new(
        parameters: &RuntimePhotoParams,
        input_width: usize,
        input_height: usize,
    ) -> Result<Self> {
        Self::with_resize_mode(
            parameters,
            input_width,
            input_height,
            PreprocessResizeMode::Cubic,
        )
    }

    pub(super) fn from_resize_mode_name(
        parameters: &RuntimePhotoParams,
        input_width: usize,
        input_height: usize,
        mode: &str,
    ) -> Result<Self> {
        Self::with_resize_mode(
            parameters,
            input_width,
            input_height,
            PreprocessResizeMode::try_from(mode)?,
        )
    }

    pub(super) fn with_resize_mode(
        parameters: &RuntimePhotoParams,
        input_width: usize,
        input_height: usize,
        rescale_mode: PreprocessResizeMode,
    ) -> Result<Self> {
        if input_width == 0 || input_height == 0 {
            return Err(Error::InvalidParameter(
                "GPU preprocessing requires a non-empty input frame".to_string(),
            ));
        }
        let factor = parameters.io.upscale_factor;
        if !factor.is_finite() || factor <= 0.0 {
            return Err(Error::InvalidParameter(format!(
                "io.upscale_factor must be finite and positive, got {factor}"
            )));
        }
        if !parameters.camera.film_format_mm.is_finite() || parameters.camera.film_format_mm <= 0.0
        {
            return Err(Error::InvalidParameter(
                "camera.film_format_mm must be finite and positive".to_string(),
            ));
        }
        if !parameters
            .io
            .crop_center
            .iter()
            .chain(parameters.io.crop_size.iter())
            .all(|value| value.is_finite())
        {
            return Err(Error::InvalidParameter(
                "crop center and size must be finite".to_string(),
            ));
        }

        // ResizingService::small_preview, longest edge = 256. Rounded output
        // dimensions are planned on the host; samples stay entirely in WGSL.
        let longest = input_width.max(input_height);
        let (preview_width, preview_height) = if longest > 256 {
            let scale = 256.0 / longest as f64;
            (
                (input_width as f64 * scale).round().max(1.0) as usize,
                (input_height as f64 * scale).round().max(1.0) as usize,
            )
        } else {
            (input_width, input_height)
        };

        // Literal Rust crop_image geometry, including its minimum one-pixel
        // final size and edge clamping. No host image crop is performed.
        let (crop_x, crop_y, crop_width, crop_height) = if parameters.io.crop {
            let center_y = (input_height as f64 * parameters.io.crop_center[1]).round();
            let center_x = (input_width as f64 * parameters.io.crop_center[0]).round();
            let mut size_y = (longest as f64 * parameters.io.crop_size[1]).round();
            let mut size_x = (longest as f64 * parameters.io.crop_size[0]).round();
            let mut y0 = (center_y - size_y / 2.0).round();
            let mut x0 = (center_x - size_x / 2.0).round();
            size_y = size_y.max(1.0);
            size_x = size_x.max(1.0);
            y0 = y0.max(0.0);
            x0 = x0.max(0.0);
            if y0 + size_y > input_height as f64 {
                y0 = input_height as f64 - size_y;
            }
            if x0 + size_x > input_width as f64 {
                x0 = input_width as f64 - size_x;
            }
            let crop_y = y0.max(0.0) as usize;
            let crop_x = x0.max(0.0) as usize;
            let crop_height = (size_y as usize).min(input_height - crop_y);
            let crop_width = (size_x as usize).min(input_width - crop_x);
            (crop_x, crop_y, crop_width, crop_height)
        } else {
            (0, 0, input_width, input_height)
        };
        if crop_width == 0 || crop_height == 0 {
            return Err(Error::InvalidParameter(
                "crop geometry produced an empty frame".to_string(),
            ));
        }

        let (output_width, output_height) = if factor == 1.0 {
            (crop_width, crop_height)
        } else {
            (
                (crop_width as f64 * factor).round().max(1.0) as usize,
                (crop_height as f64 * factor).round().max(1.0) as usize,
            )
        };
        let mut pixel_size_um = parameters.camera.film_format_mm * 1000.0 / longest as f64;
        if factor != 1.0 {
            // Derive from ORIGINAL dimensions, not crop/output dimensions.
            pixel_size_um /= factor;
        }

        let color_space = find_rgb_space(&parameters.io.input_color_space)?;
        let cctf_id = if parameters.io.input_cctf_decoding {
            match color_space.cctf_decoding {
                None | Some("linear_function") => 0,
                Some(name) => {
                    let id = cctf_id(Some(name));
                    if id == 0 {
                        return Err(unsupported(format!(
                            "input CCTF {name:?} has no WGSL decoding branch"
                        )));
                    }
                    id
                }
            }
        } else {
            0
        };
        let green = color_space.matrix_rgb_to_xyz[1];

        Ok(Self {
            input_width,
            input_height,
            preview_width,
            preview_height,
            crop_x,
            crop_y,
            crop_width,
            crop_height,
            output_width,
            output_height,
            pixel_size_um,
            upscale_factor: factor,
            auto_exposure: parameters.camera.auto_exposure,
            cctf_decoding: parameters.io.input_cctf_decoding,
            metering_mode: MeteringMode::from_reference(&parameters.camera.auto_exposure_method),
            rescale_mode,
            luminance_weights: [green[0] as f32, green[1] as f32, green[2] as f32, 0.0],
            cctf_id,
        })
    }

    pub(super) fn output_position(&self, x: usize, y: usize) -> Option<PreprocessOutputPosition> {
        if x >= self.output_width || y >= self.output_height {
            return None;
        }
        Some(PreprocessOutputPosition {
            output_sample_offset: (y * self.output_width + x) * 3,
            input_origin: [self.crop_x, self.crop_y],
            crop_coordinates: [
                (x as f64 + 0.5) * self.crop_width as f64 / self.output_width as f64 - 0.5,
                (y as f64 + 0.5) * self.crop_height as f64 / self.output_height as f64 - 0.5,
            ],
            pixel_size_um: self.pixel_size_um,
        })
    }

    fn shader_parameters(&self) -> Result<PreprocessParams> {
        for (source, destination) in [
            (self.input_width, self.preview_width),
            (self.input_height, self.preview_height),
            (self.crop_width, self.output_width),
            (self.crop_height, self.output_height),
        ] {
            let largest_numerator = (2 * (destination as u128 - 1) + 1) * source as u128;
            if destination as u128 > u32::MAX as u128 / 2 || largest_numerator > u32::MAX as u128 {
                return Err(unsupported(
                    "exact order-0 source addressing exceeds the u32 planning envelope",
                ));
            }
        }
        let values = [
            self.input_width,
            self.input_height,
            self.preview_width,
            self.preview_height,
            self.crop_x,
            self.crop_y,
            self.crop_width,
            self.crop_height,
            self.output_width,
            self.output_height,
        ]
        .map(|value| {
            u32::try_from(value).map_err(|_| unsupported("frame geometry exceeds u32 indexing"))
        });
        let [input_width, input_height, preview_width, preview_height, crop_x, crop_y, crop_width, crop_height, output_width, output_height] =
            values;
        Ok(PreprocessParams {
            input_width: input_width?,
            input_height: input_height?,
            preview_width: preview_width?,
            preview_height: preview_height?,
            crop_x: crop_x?,
            crop_y: crop_y?,
            crop_width: crop_width?,
            crop_height: crop_height?,
            output_width: output_width?,
            output_height: output_height?,
            flags: u32::from(self.auto_exposure)
                | (u32::from(self.cctf_decoding) << 1)
                | (u32::from(self.upscale_factor != 1.0) << 2),
            metering_mode: self.metering_mode as u32,
            rescale_mode: self.rescale_mode as u32,
            cctf_id: self.cctf_id,
            _reserved0: 0,
            _reserved1: 0,
            luminance_weights: self.luminance_weights,
        })
    }
}

#[repr(C)]
#[derive(Clone, Copy, Default, bytemuck::Pod, bytemuck::Zeroable)]
struct PreprocessParams {
    input_width: u32,
    input_height: u32,
    preview_width: u32,
    preview_height: u32,
    crop_x: u32,
    crop_y: u32,
    crop_width: u32,
    crop_height: u32,
    output_width: u32,
    output_height: u32,
    flags: u32,
    metering_mode: u32,
    rescale_mode: u32,
    cctf_id: u32,
    _reserved0: u32,
    _reserved1: u32,
    luminance_weights: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<PreprocessParams>() == 80);

/// Four device-status words share the production frame's final RGB readback.
/// Padding the otherwise-dead input allocation lets that readback reuse it.
pub(super) const FRAME_STATUS_VALUES: usize = 4;

fn allocate_storage(context: &GpuContext, samples: usize) -> Result<Arc<GpuBuffer>> {
    let bytes = samples
        .checked_mul(std::mem::size_of::<f32>())
        .ok_or_else(|| unsupported("device buffer size overflow"))?;
    Ok(Arc::new(context.buffer(
        bytes as u64,
        vk::BufferUsageFlags::STORAGE_BUFFER,
    )?))
}

fn upload_storage(context: &GpuContext, values: &[f32]) -> Result<Arc<GpuBuffer>> {
    let buffer = allocate_storage(context, values.len())?;
    buffer.write_raw(values)?;
    Ok(buffer)
}

fn upload_f64_storage(context: &GpuContext, values: &[f64]) -> Result<Arc<GpuBuffer>> {
    let buffer = allocate_storage(context, values.len())?;
    buffer.write_f32_from_f64(values)?;
    Ok(buffer)
}

fn upload_uniform<T: Copy>(context: &GpuContext, value: &T) -> Result<Arc<GpuBuffer>> {
    let buffer = Arc::new(context.buffer(
        std::mem::size_of::<T>() as u64,
        vk::BufferUsageFlags::UNIFORM_BUFFER,
    )?);
    buffer.write(value)?;
    Ok(buffer)
}

/// All reusable kernels. Immutable profile selection happens on the CPU; no
/// profile pixel simulation or statistics are performed by this type.
pub(super) struct PreprocessReferenceState {
    preview: Kernel,
    luminance: Kernel,
    reduce: Kernel,
    meter: Kernel,
    output: Kernel,
    highlight_max: Kernel,
}

struct MeteringResources {
    parameters: Arc<GpuBuffer>,
    preview: Arc<GpuBuffer>,
    luminance: Arc<GpuBuffer>,
    partials: Arc<GpuBuffer>,
    exposure: Arc<GpuBuffer>,
}

/// Device bindings handed to the later Prepare stage. Packed `rgb_pre` has the
/// planned output dimensions, and `exposure_state[0..2]` is `[EV, 2^EV]`.
pub(super) struct PreprocessDeviceState {
    pub plan: PreprocessPlan,
    parameters: Arc<GpuBuffer>,
    pub exposure_state: Arc<GpuBuffer>,
    pub rgb_pre: Arc<GpuBuffer>,
}

impl PreprocessDeviceState {
    pub(super) fn prepared_input(&self) -> (&Arc<GpuBuffer>, usize, usize, f64) {
        (
            &self.rgb_pre,
            self.plan.output_width,
            self.plan.output_height,
            self.plan.pixel_size_um,
        )
    }
}

pub(super) struct PreprocessReferenceOutput {
    pub device: PreprocessDeviceState,
    pub image: RgbImage,
    pub execution: crate::graph::ExecutionReport,
    pub final_output_readbacks: usize,
    pub intermediate_readbacks: usize,
    pub cpu_model_invocations: usize,
}

impl PreprocessReferenceState {
    pub(super) fn new(context: &GpuContext) -> Result<Self> {
        Ok(Self {
            preview: Kernel::new_conforming(context, "preprocess-preview", PREVIEW_SHADER, 3)?,
            luminance: Kernel::new_conforming(
                context,
                "preprocess-luminance",
                LUMINANCE_SHADER,
                3,
            )?,
            reduce: Kernel::new_conforming(context, "preprocess-reduce", REDUCTION_SHADER, 3)?,
            meter: Kernel::new_conforming(context, "preprocess-meter", METER_SHADER, 4)?,
            output: Kernel::new_conforming(context, "preprocess-output", OUTPUT_SHADER, 4)?,
            highlight_max: Kernel::new_conforming(
                context,
                "preprocess-highlight-max",
                HIGHLIGHT_MAX_SHADER,
                3,
            )?,
        })
    }

    fn allocate_metering(
        &self,
        context: &GpuContext,
        plan: &PreprocessPlan,
    ) -> Result<MeteringResources> {
        let parameters = upload_uniform(context, &plan.shader_parameters()?)?;
        let preview_pixels = plan
            .preview_width
            .checked_mul(plan.preview_height)
            .ok_or_else(|| unsupported("preview dimensions overflow usize"))?;
        let preview = allocate_storage(context, preview_pixels * 3)?;
        let luminance = allocate_storage(context, preview_pixels)?;
        let partials = allocate_storage(context, REDUCTION_JOB_COUNT * 4)?;
        // Disabled AE is a scalar configuration identity, not host metering.
        let exposure = upload_storage(context, &[0.0, 1.0, 1.0, 0.0])?;
        Ok(MeteringResources {
            parameters,
            preview,
            luminance,
            partials,
            exposure,
        })
    }

    fn record_metering_resources(
        &self,
        plan: &PreprocessPlan,
        original: &Arc<GpuBuffer>,
        resources: &MeteringResources,
        graph: &mut ComputeGraph,
    ) -> Result<()> {
        if !plan.auto_exposure {
            return Ok(());
        }
        graph.dispatch(
            &self.preview,
            &[&resources.parameters, original, &resources.preview],
            plan.preview_width,
            plan.preview_height,
        )?;
        graph.dispatch(
            &self.luminance,
            &[
                &resources.parameters,
                &resources.preview,
                &resources.luminance,
            ],
            plan.preview_width,
            plan.preview_height,
        )?;
        graph.dispatch(
            &self.reduce,
            &[
                &resources.parameters,
                &resources.luminance,
                &resources.partials,
            ],
            REDUCTION_JOB_COUNT * 8,
            8,
        )?;
        graph.dispatch(
            &self.meter,
            &[
                &resources.parameters,
                &resources.luminance,
                &resources.partials,
                &resources.exposure,
            ],
            8,
            8,
        )?;
        Ok(())
    }

    /// Record the complete original-RGB preprocessing branch without finishing
    /// or reading back the graph. The caller can append spectral Prepare nodes.
    pub(super) fn record(
        &self,
        context: &GpuContext,
        plan: &PreprocessPlan,
        image: &RgbImage,
        graph: &mut ComputeGraph,
    ) -> Result<PreprocessDeviceState> {
        if image.width != plan.input_width || image.height != plan.input_height {
            return Err(Error::Image(format!(
                "preprocess plan expects {}x{}, got {}x{}",
                plan.input_width, plan.input_height, image.width, image.height
            )));
        }
        let samples = checked_samples(image.width, image.height)?;
        // No shader addresses the status padding in the source. It is written
        // only if the unified frame later reuses this host-visible allocation.
        let original = allocate_storage(context, samples + FRAME_STATUS_VALUES)?;
        original.write_f32_from_f64(&image.data)?;
        let metering = self.allocate_metering(context, plan)?;
        self.record_metering_resources(plan, &original, &metering, graph)?;
        let exact_identity = !plan.auto_exposure
            && plan.upscale_factor == 1.0
            && plan.crop_x == 0
            && plan.crop_y == 0
            && plan.crop_width == plan.input_width
            && plan.crop_height == plan.input_height
            && plan.output_width == plan.input_width
            && plan.output_height == plan.input_height;
        let rgb_pre = if exact_identity {
            // The scalar plan proves that the output shader would copy every
            // original f32 unchanged. Keep the named RGB_PRE stage/tap while
            // reusing its existing storage instead of materializing a copy.
            original.clone()
        } else {
            let rgb_pre = allocate_storage(
                context,
                checked_samples(plan.output_width, plan.output_height)? + FRAME_STATUS_VALUES,
            )?;
            graph.dispatch(
                &self.output,
                &[
                    &metering.parameters,
                    &original,
                    &metering.exposure,
                    &rgb_pre,
                ],
                plan.output_width,
                plan.output_height,
            )?;
            rgb_pre
        };
        Ok(PreprocessDeviceState {
            plan: plan.clone(),
            parameters: metering.parameters,
            exposure_state: metering.exposure,
            rgb_pre,
        })
    }

    /// Append the optional highlighted-raw maximum after spectral exposure and
    /// camera EV. `raw` must use this frame's `rgb_pre` dimensions. The returned
    /// binding can feed unified highlight setup directly on the device.
    pub(super) fn record_highlighted_raw_max(
        &self,
        context: &GpuContext,
        device: &PreprocessDeviceState,
        raw: &Arc<GpuBuffer>,
        graph: &mut ComputeGraph,
    ) -> Result<Arc<GpuBuffer>> {
        let samples = checked_samples(device.plan.output_width, device.plan.output_height)?;
        let required_bytes = (samples * std::mem::size_of::<f32>()) as u64;
        if raw.size < required_bytes {
            return Err(Error::Image(format!(
                "raw-highlight buffer has {} bytes, needs at least {required_bytes}",
                raw.size
            )));
        }
        let maximum = allocate_storage(context, 2)?;
        graph.dispatch(
            &self.highlight_max,
            &[&device.parameters, raw, &maximum],
            8,
            8,
        )?;
        Ok(maximum)
    }

    /// One upload/submission/final-RGB readback convenience used by component
    /// tests. Unified simulation calls `record` instead and never calls this.
    pub(super) fn execute(
        &self,
        context: &GpuContext,
        plan: &PreprocessPlan,
        image: &RgbImage,
    ) -> Result<PreprocessReferenceOutput> {
        let operations = if plan.auto_exposure { 5 } else { 1 };
        let mut graph = ComputeGraph::new(context, operations)?;
        let device = self.record(context, plan, image, &mut graph)?;
        let execution = graph.finish()?;
        let mut samples = vec![0.0f64; checked_samples(plan.output_width, plan.output_height)?];
        device.rgb_pre.read_f32_as_f64(&mut samples)?;
        let image = RgbImage::new(plan.output_width, plan.output_height, samples)?;
        Ok(PreprocessReferenceOutput {
            device,
            image,
            execution,
            final_output_readbacks: 1,
            intermediate_readbacks: 0,
            cpu_model_invocations: 0,
        })
    }

    #[cfg(test)]
    fn execute_preview_for_test(
        &self,
        context: &GpuContext,
        plan: &PreprocessPlan,
        image: &RgbImage,
    ) -> Result<(RgbImage, crate::graph::ExecutionReport)> {
        let original = upload_f64_storage(context, &image.data)?;
        let parameters = upload_uniform(context, &plan.shader_parameters()?)?;
        let preview = allocate_storage(context, plan.preview_width * plan.preview_height * 3)?;
        let mut graph = ComputeGraph::new(context, 1)?;
        graph.dispatch(
            &self.preview,
            &[&parameters, &original, &preview],
            plan.preview_width,
            plan.preview_height,
        )?;
        let report = graph.finish()?;
        let mut samples = vec![0.0f64; plan.preview_width * plan.preview_height * 3];
        preview.read_f32_as_f64(&mut samples)?;
        Ok((
            RgbImage::new(plan.preview_width, plan.preview_height, samples)?,
            report,
        ))
    }

    #[cfg(test)]
    fn execute_metering_for_test(
        &self,
        context: &GpuContext,
        plan: &PreprocessPlan,
        image: &RgbImage,
    ) -> Result<(f32, crate::graph::ExecutionReport)> {
        let original = upload_f64_storage(context, &image.data)?;
        let metering = self.allocate_metering(context, plan)?;
        let mut graph = ComputeGraph::new(context, 4)?;
        self.record_metering_resources(plan, &original, &metering, &mut graph)?;
        let report = graph.finish()?;
        // This is the final output of a metering-only graph. Full preprocessing
        // never performs this scalar readback; its output pass consumes `exposure`.
        let mut state = [0.0f32; 4];
        metering.exposure.read_f32(&mut state)?;
        Ok((state[0], report))
    }
}

#[cfg(test)]
fn reference_preprocessing(
    parameters: &RuntimePhotoParams,
    input: &RgbImage,
) -> (RgbImage, RgbImage, f64, f64) {
    // Independent CPU test oracle only. It is never called by record/execute.
    let mut resizing =
        ResizingService::new(parameters.io.clone(), parameters.camera.film_format_mm);
    let preview = resizing.small_preview(input);
    let ev = if parameters.camera.auto_exposure {
        measure_autoexposure_ev(
            &preview,
            &parameters.io.input_color_space,
            parameters.io.input_cctf_decoding,
            &parameters.camera.auto_exposure_method,
        )
        .unwrap()
    } else {
        0.0
    };
    let exposed = if parameters.camera.auto_exposure {
        let factor = 2.0f64.powf(ev);
        RgbImage::new(
            input.width,
            input.height,
            input.data.iter().map(|value| value * factor).collect(),
        )
        .unwrap()
    } else {
        input.clone()
    };
    let output = resizing.crop_and_rescale(&exposed);
    let pixel_size_um = resizing.pixel_size_um.unwrap();
    (output, preview, ev, pixel_size_um)
}

#[cfg(test)]
fn test_parameters() -> RuntimePhotoParams {
    let mut parameters = init_params("kodak_portra_400", "kodak_portra_endura").unwrap();
    parameters.io.input_color_space = "sRGB".to_string();
    parameters.io.input_cctf_decoding = true;
    parameters.io.crop = false;
    parameters.io.upscale_factor = 1.0;
    parameters.camera.auto_exposure = true;
    parameters.camera.auto_exposure_method = "center_weighted".to_string();
    parameters
}

#[cfg(test)]
fn test_image(width: usize, height: usize) -> RgbImage {
    RgbImage::from_fn(width, height, |x, y| {
        let pixel = y * width + x;
        [
            0.035 + ((pixel * 17 + 3) % 191) as f64 / 255.0,
            0.025 + ((pixel * 29 + 11) % 173) as f64 / 271.0,
            0.015 + ((pixel * 43 + 7) % 157) as f64 / 293.0,
        ]
    })
}

#[cfg(test)]
fn assert_execution(report: crate::graph::ExecutionReport, dispatches: usize) {
    assert_eq!(report.frame_submissions, 1);
    assert_eq!(report.operations, dispatches);
    assert_eq!(report.dispatches, dispatches);
    assert_eq!(report.copies, 0);
}

#[test]
fn preprocess_shaders_compile_as_conforming_vulkan_11() {
    for (name, source) in [
        ("preview", PREVIEW_SHADER),
        ("luminance", LUMINANCE_SHADER),
        ("reductions", REDUCTION_SHADER),
        ("meter", METER_SHADER),
        ("output", OUTPUT_SHADER),
        ("highlight max", HIGHLIGHT_MAX_SHADER),
    ] {
        let words = crate::context::compile_vulkan_11_conforming(source, name).unwrap();
        assert_eq!(words[0], 0x0723_0203, "{name}");
        assert_eq!(words[1] & 0xffff_0000, 0x0001_0000, "{name}");
        assert_eq!((words[1] >> 8) & 0xff, 3, "{name}");
    }
}

#[test]
fn plan_matches_crop_geometry_physical_scale_and_prepare_positions() {
    let mut parameters = test_parameters();
    parameters.io.crop = true;
    parameters.io.crop_center = [0.61, 0.47];
    parameters.io.crop_size = [0.53, 0.39];
    parameters.io.upscale_factor = 1.375;
    parameters.camera.film_format_mm = 35.0;
    let plan = PreprocessPlan::new(&parameters, 313, 177).unwrap();
    let input = test_image(313, 177);
    let (_, preview, _, pixel_size) = reference_preprocessing(&parameters, &input);
    assert_eq!(
        (plan.preview_width, plan.preview_height),
        (preview.width, preview.height)
    );
    assert_eq!(plan.pixel_size_um, pixel_size);
    assert_eq!(plan.upscale_factor, 1.375);
    assert_eq!(plan.pixel_size_um, 35.0 * 1000.0 / 313.0 / 1.375);
    assert!(plan.crop_x > 0 || plan.crop_y > 0);
    let position = plan.output_position(7, 9).unwrap();
    assert_eq!(
        position.output_sample_offset,
        (9 * plan.output_width + 7) * 3
    );
    assert_eq!(position.input_origin, [plan.crop_x, plan.crop_y]);
    assert_eq!(position.pixel_size_um, plan.pixel_size_um);
    assert!(plan.output_position(plan.output_width, 0).is_none());

    parameters.io.crop = false;
    parameters.io.upscale_factor = 1.0;
    let no_scale = PreprocessPlan::from_resize_mode_name(&parameters, 313, 177, "nearest").unwrap();
    assert_eq!(
        no_scale.output_position(0, 0).unwrap().crop_coordinates,
        [0.0, 0.0]
    );
    assert!(matches!(
        PreprocessPlan::from_resize_mode_name(&parameters, 313, 177, "bilinear"),
        Err(Error::InvalidParameter(message)) if message.contains("unknown preprocessing resize mode")
    ));
}

#[test]
fn small_preview_matches_resizing_service_geometry_and_exact_source_samples() {
    let Some(context) = GpuContext::new() else {
        eprintln!("no Vulkan 1.1 compute adapter; skipping preprocessing preview test");
        return;
    };
    let state = PreprocessReferenceState::new(&context).unwrap();
    let parameters = test_parameters();
    for (width, height) in [(256usize, 129usize), (513, 259), (257, 1025)] {
        // Exactly representable f32 values make any source-index mismatch an
        // exact mismatch rather than hiding it under an interpolation error.
        let input = RgbImage::from_fn(width, height, |x, y| {
            let pixel = y * width + x;
            [
                ((pixel * 3 + 1) % 251) as f64 / 128.0,
                ((pixel * 5 + 2) % 239) as f64 / 128.0,
                ((pixel * 7 + 3) % 227) as f64 / 128.0,
            ]
        });
        let plan = PreprocessPlan::new(&parameters, width, height).unwrap();
        let expected =
            ResizingService::new(parameters.io.clone(), parameters.camera.film_format_mm)
                .small_preview(&input);
        let (actual, report) = state
            .execute_preview_for_test(&context, &plan, &input)
            .unwrap();
        assert_execution(report, 1);
        assert_eq!(
            (actual.width, actual.height),
            (expected.width, expected.height)
        );
        for (index, (actual, expected)) in actual.data.iter().zip(expected.data.iter()).enumerate()
        {
            assert_eq!(
                actual, expected,
                "source sample {index} for {width}x{height}"
            );
        }
    }
}

#[test]
fn all_metering_modes_match_reference_for_black_odd_even_and_small_frames() {
    let Some(context) = GpuContext::new() else {
        eprintln!("no Vulkan 1.1 compute adapter; skipping metering parity test");
        return;
    };
    let state = PreprocessReferenceState::new(&context).unwrap();
    let mut maximum_error = 0.0f64;
    for (label, width, height, black, encoded) in [
        ("odd", 13usize, 11usize, false, true),
        ("small/remainder-free", 3, 2, false, false),
        ("even", 8, 4, false, true),
        ("black", 9, 7, true, true),
        ("partial fallback", 1, 1, false, false),
    ] {
        let mut parameters = test_parameters();
        parameters.io.input_color_space = if encoded { "sRGB" } else { "ProPhoto RGB" }.to_string();
        parameters.io.input_cctf_decoding = encoded;
        let input = if black {
            RgbImage::zeros(width, height)
        } else {
            test_image(width, height)
        };
        for method in METERING_METHODS {
            parameters.camera.auto_exposure_method = method.to_string();
            let plan = PreprocessPlan::new(&parameters, width, height).unwrap();
            let (actual, report) = state
                .execute_metering_for_test(&context, &plan, &input)
                .unwrap();
            let (_, _, expected, _) = reference_preprocessing(&parameters, &input);
            let error = (actual as f64 - expected).abs();
            maximum_error = maximum_error.max(error);
            assert_execution(report, 4);
            assert!(
                error <= 5e-5,
                "{label} {width}x{height}, {method}: expected EV={expected}, got {actual}, error={error}"
            );
        }
    }
    println!("all metering modes/black/odd/even/small: max_EV_abs={maximum_error:.9e}");
}

#[test]
fn highlight_fallback_nonfinite_and_unknown_metering_match_scalar_semantics() {
    let Some(context) = GpuContext::new() else {
        eprintln!("no Vulkan 1.1 compute adapter; skipping nonfinite metering test");
        return;
    };
    let state = PreprocessReferenceState::new(&context).unwrap();
    let mut parameters = test_parameters();
    parameters.io.input_cctf_decoding = false;
    parameters.io.input_color_space = "ProPhoto RGB".to_string();

    // Nonzero tiny values distinguish Y^3/Y^2 metering from its uniform fallback.
    parameters.camera.auto_exposure_method = "highlight_weighted".to_string();
    let tiny = RgbImage::from_fn(5, 3, |x, y| {
        let value = (1.0 + (x + y * 5) as f64) * 1e-14;
        [value, value, value]
    });
    let plan = PreprocessPlan::new(&parameters, tiny.width, tiny.height).unwrap();
    let (actual, _) = state
        .execute_metering_for_test(&context, &plan, &tiny)
        .unwrap();
    let expected = measure_autoexposure_ev(
        &tiny,
        &parameters.io.input_color_space,
        false,
        "highlight_weighted",
    )
    .unwrap();
    assert!(
        (actual as f64 - expected).abs() <= 5e-5,
        "tiny fallback: {actual} vs {expected}"
    );

    for fill in [f64::NAN, f64::INFINITY] {
        let image = RgbImage::filled(5, 5, [fill; 3]);
        for method in METERING_METHODS {
            parameters.camera.auto_exposure_method = method.to_string();
            let plan = PreprocessPlan::new(&parameters, image.width, image.height).unwrap();
            let (actual, report) = state
                .execute_metering_for_test(&context, &plan, &image)
                .unwrap();
            let expected =
                measure_autoexposure_ev(&image, &parameters.io.input_color_space, false, method)
                    .unwrap();
            assert_eq!(expected, 0.0, "CPU {fill} {method}");
            assert_eq!(actual, 0.0, "GPU {fill} {method}");
            assert_execution(report, 4);
        }
    }

    parameters.camera.auto_exposure_method = "not_a_meter".to_string();
    let image = test_image(7, 5);
    let plan = PreprocessPlan::new(&parameters, image.width, image.height).unwrap();
    let (actual, _) = state
        .execute_metering_for_test(&context, &plan, &image)
        .unwrap();
    assert_eq!(actual, 0.0, "unknown methods have factor exp2(-0)=1");
}

#[test]
fn nearest_crop_rescale_uses_exact_clamped_source_positions() {
    let Some(context) = GpuContext::new() else {
        eprintln!("no Vulkan 1.1 compute adapter; skipping nearest rescale test");
        return;
    };
    let state = PreprocessReferenceState::new(&context).unwrap();
    let mut parameters = test_parameters();
    parameters.io.crop = true;
    parameters.io.crop_center = [0.57, 0.43];
    parameters.io.crop_size = [0.61, 0.72];
    parameters.io.upscale_factor = 1.6;
    parameters.camera.auto_exposure_method = "average".to_string();
    let input = test_image(63, 37);
    let plan =
        PreprocessPlan::from_resize_mode_name(&parameters, input.width, input.height, "nearest")
            .unwrap();
    let (_, _, ev, _) = reference_preprocessing(&parameters, &input);
    let factor = 2.0f64.powf(ev);
    let exposed = RgbImage::new(
        input.width,
        input.height,
        input.data.iter().map(|value| value * factor).collect(),
    )
    .unwrap();
    let cropped = spektrafilm::util::crop_resize::crop_image(
        &exposed,
        parameters.io.crop_center,
        parameters.io.crop_size,
    );
    assert_eq!(
        (cropped.width, cropped.height),
        (plan.crop_width, plan.crop_height)
    );

    // Independent scalar source-index oracle; no CPU work is used by the GPU run.
    let mut expected = RgbImage::zeros(plan.output_width, plan.output_height);
    let sx = cropped.width as f64 / plan.output_width as f64;
    let sy = cropped.height as f64 / plan.output_height as f64;
    for y in 0..plan.output_height {
        let source_y = ((y as f64 + 0.5) * sy - 0.5)
            .floor()
            .clamp(0.0, (cropped.height - 1) as f64) as usize;
        for x in 0..plan.output_width {
            let source_x = ((x as f64 + 0.5) * sx - 0.5)
                .floor()
                .clamp(0.0, (cropped.width - 1) as f64) as usize;
            expected.set_pixel(x, y, cropped.pixel(source_x, source_y));
        }
    }
    let actual = state.execute(&context, &plan, &input).unwrap();
    assert_execution(actual.execution, 5);
    assert_eq!(actual.intermediate_readbacks, 0);
    assert_eq!(actual.final_output_readbacks, 1);
    let mut max_abs = 0.0f64;
    for (actual, expected) in actual.image.data.iter().zip(expected.data.iter()) {
        max_abs = max_abs.max((actual - expected).abs());
    }
    println!("nearest crop/rescale: max_abs={max_abs:.9e}");
    assert!(max_abs <= TOLERANCE, "nearest max_abs={max_abs}");
}

#[test]
fn original_rgb_exposure_crop_cubic_rescale_matches_reference_in_one_graph() {
    let Some(context) = GpuContext::new() else {
        eprintln!("no Vulkan 1.1 compute adapter; skipping preprocessing output test");
        return;
    };
    let state = PreprocessReferenceState::new(&context).unwrap();
    let mut parameters = test_parameters();
    parameters.io.input_color_space = "sRGB".to_string();
    parameters.io.input_cctf_decoding = true;
    parameters.io.crop = true;
    parameters.io.crop_center = [0.56, 0.47];
    parameters.io.crop_size = [0.54, 0.43];
    parameters.io.upscale_factor = 1.25;
    parameters.camera.auto_exposure_method = "center_weighted".to_string();
    let input = test_image(301, 173);
    let plan = PreprocessPlan::new(&parameters, input.width, input.height).unwrap();
    let (expected, _, _, expected_pixel_size) = reference_preprocessing(&parameters, &input);
    assert_eq!(
        (plan.output_width, plan.output_height),
        (expected.width, expected.height)
    );
    assert_eq!(plan.pixel_size_um, expected_pixel_size);

    let actual = state.execute(&context, &plan, &input).unwrap();
    assert_execution(actual.execution, 5);
    assert_eq!(actual.final_output_readbacks, 1);
    assert_eq!(actual.intermediate_readbacks, 0);
    assert_eq!(actual.cpu_model_invocations, 0);
    assert_eq!(actual.device.prepared_input().1, expected.width);
    assert_eq!(actual.device.prepared_input().2, expected.height);
    assert_eq!(actual.device.prepared_input().3, expected_pixel_size);
    assert_eq!(
        actual.device.exposure_state.size,
        4 * std::mem::size_of::<f32>() as u64
    );
    let mut max_abs = 0.0f64;
    for (index, (actual, expected)) in actual
        .image
        .data
        .iter()
        .zip(expected.data.iter())
        .enumerate()
    {
        max_abs = max_abs.max((actual - expected).abs());
        assert!(
            (actual - expected).abs() <= TOLERANCE,
            "sample {index}: actual={actual}, expected={expected}"
        );
    }
    println!("encoded sRGB AE -> crop -> cubic: max_abs={max_abs:.9e}");
    assert!(max_abs <= TOLERANCE, "max_abs={max_abs}");
}

#[test]
fn disabled_auto_exposure_is_exact_original_noop_before_identity_resize() {
    let Some(context) = GpuContext::new() else {
        eprintln!("no Vulkan 1.1 compute adapter; skipping disabled-AE identity test");
        return;
    };
    let state = PreprocessReferenceState::new(&context).unwrap();
    let mut parameters = test_parameters();
    parameters.camera.auto_exposure = false;
    let mut input = test_image(17, 9);
    let nonfinite_pixel = input.index(8, 4);
    input.data[nonfinite_pixel] = f64::NAN;
    input.data[nonfinite_pixel + 1] = f64::INFINITY;
    input.data[nonfinite_pixel + 2] = f64::NEG_INFINITY;
    let plan = PreprocessPlan::new(&parameters, input.width, input.height).unwrap();
    let output = state.execute(&context, &plan, &input).unwrap();
    assert_execution(output.execution, 0);
    assert_eq!(output.intermediate_readbacks, 0);
    assert_eq!(output.final_output_readbacks, 1);
    for (index, (actual, original)) in output.image.data.iter().zip(input.data.iter()).enumerate() {
        assert_eq!(
            actual.to_bits(),
            (*original as f32 as f64).to_bits(),
            "sample {index}"
        );
    }
}

#[test]
fn highlighted_raw_max_prepass_composes_without_host_scalar_round_trip() {
    let Some(context) = GpuContext::new() else {
        eprintln!("no Vulkan 1.1 compute adapter; skipping highlighted raw-max test");
        return;
    };
    let state = PreprocessReferenceState::new(&context).unwrap();
    let mut parameters = test_parameters();
    parameters.camera.auto_exposure = false;
    let image = test_image(5, 3);
    let plan = PreprocessPlan::new(&parameters, image.width, image.height).unwrap();
    let raw_values = vec![
        -3.0,
        0.25,
        1.5,
        4.5,
        0.0,
        -2.0,
        3.75,
        0.125,
        2.0,
        1.0,
        0.5,
        0.75,
        0.0,
        0.0,
        0.0,
        0.1,
        0.2,
        0.3,
        2.25,
        1.25,
        -0.5,
        0.4,
        0.3,
        0.2,
        0.2,
        0.1,
        0.0,
        1.0,
        2.0,
        3.0,
        4.0,
        0.5,
        0.25,
        0.125,
        0.0625,
        0.03125,
        0.0,
        0.0,
        0.0,
        f32::NAN,
        1.0,
        0.5,
        0.25,
        0.125,
        0.0625,
        0.03125,
    ];
    let raw = upload_storage(&context, &raw_values).unwrap();
    let mut graph = ComputeGraph::new(&context, 2).unwrap();
    let device = state.record(&context, &plan, &image, &mut graph).unwrap();
    let maximum = state
        .record_highlighted_raw_max(&context, &device, &raw, &mut graph)
        .unwrap();
    let report = graph.finish().unwrap();
    assert_execution(report, 1);
    let mut maximum_value = [0.0f32; 2];
    maximum.read_f32(&mut maximum_value).unwrap();
    let expected = raw_values.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    assert_eq!(maximum_value[0], expected);
}
