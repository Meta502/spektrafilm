//! Full negative-film CMY -> printed CMY -> output RGB reference composition.
//!
//! Both native PCHIP LUTs, their cubes/slopes/cell bounds, the enlarger filter
//! and preflash integration, print exposure, fitted/morphed print curves,
//! scanner spectral integration, XYZ adaptation, output matrix and sRGB CCTF
//! execute in eleven dependent dispatches in one submission. Only final RGB is
//! downloaded. Midgray and compensated-midgray correction spectra are the one
//! permitted CPU preparation: their immutable 81-band tables come from the
//! same reference service as the native-enlarger slice. The per-frame exposure
//! factors from those spectra are evaluated by the enlarger shader.
//!
//! Supported inputs are deliberately narrow: bundled Kodak Portra 400 +
//! Portra Endura, CMY_FILM injection, native enlarger/scanner LUTs (resolution
//! 2..=64), the bundled three-layer paper CDF model with fitted or morphed
//! curves, sRGB output (optionally linear), and output gamut compression off.
//! Spatial/stochastic filters, DIR/grain/glare/halation/diffusion, scanner
//! blur/unsharp, camera preprocessing, Hanatos input recovery and unrelated IO
//! remaps are rejected. Scanner black/white correction must be explicitly off;
//! neither its printing-exposure nor XYZ correction is silently bypassed for
//! enabled configurations. Positive stocks, direct-spectral runtime, custom
//! profile tables, output gamut compression and non-sRGB spaces are unsupported.

use super::*;

use std::sync::Arc;

use spektrafilm::error::{Error, Result};
use spektrafilm::model::color_filters::DichroicFilters;
use spektrafilm::runtime::services::{EnlargerService, SpectralLUTService};
use spektrafilm::runtime::stages::{nanmax_columns, nanmin_columns, FilmingStage};
use spektrafilm::{RuntimePhotoParams, Simulator, TAP_CMY_FILM, TAP_RGB_OUT};

const PRINTING_ENLARGER_SETUP_SHADER: &str = include_str!("native_enlarger_setup.wgsl");
const PRINTING_ENLARGER_PREPARE_SHADER: &str = include_str!("native_enlarger_prepare.wgsl");
const PRINTING_ENLARGER_RUNTIME_SHADER: &str = include_str!("native_enlarger_runtime.wgsl");
const PRINTING_EXPOSURE_SHADER: &str = include_str!("printing_exposure.wgsl");
const PRINTING_CURVES_SHADER: &str = concat!(
    include_str!("numeric.wgsl"),
    "\n",
    include_str!("printing_curves.wgsl")
);
const PRINTING_SCANNER_CUBE_SHADER: &str = concat!(
    include_str!("numeric.wgsl"),
    "\n",
    include_str!("native_scanner_common.wgsl"),
    "\n",
    include_str!("native_scanner_cube.wgsl")
);
const PRINTING_SCANNER_SLOPES_SHADER: &str = concat!(
    include_str!("native_scanner_common.wgsl"),
    "\n",
    include_str!("native_scanner_slopes.wgsl")
);
const PRINTING_SCANNER_CELLS_SHADER: &str = concat!(
    include_str!("native_scanner_common.wgsl"),
    "\n",
    include_str!("native_scanner_cells.wgsl")
);
const PRINTING_SCANNER_EVAL_SHADER: &str = concat!(
    include_str!("native_scanner_common.wgsl"),
    "\n",
    include_str!("native_scanner_eval.wgsl")
);

const PRINTING_DISPATCHES: usize = 11;

#[repr(C)]
#[derive(Clone, Copy, Default, bytemuck::Pod, bytemuck::Zeroable)]
struct PrintingEnlargerParams {
    width: u32,
    height: u32,
    lut_size: u32,
    flags: u32,
    bounds_min: [f32; 4],
    bounds_max: [f32; 4],
    filter_cc: [f32; 4],
    preflash_cc_exposure: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<PrintingEnlargerParams>() == 80);

#[repr(C)]
#[derive(Clone, Copy, Default, bytemuck::Pod, bytemuck::Zeroable)]
struct PrintingExposureParams {
    width: u32,
    height: u32,
    _pad0: u32,
    _pad1: u32,
    exposure: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<PrintingExposureParams>() == 32);

#[repr(C)]
#[derive(Clone, Copy, Default, bytemuck::Pod, bytemuck::Zeroable)]
struct PrintingCurveParams {
    point_count: u32,
    layer_count: u32,
    morph_active: u32,
    positive: u32,
    gamma: [f32; 4],
    channel_gamma: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<PrintingCurveParams>() == 48);

#[repr(C)]
#[derive(Clone, Copy, Default, bytemuck::Pod, bytemuck::Zeroable)]
struct PrintingScannerParams {
    resolution: u32,
    bands: u32,
    sample_count: u32,
    _padding: u32,
    data_min: [f32; 4],
    data_max: [f32; 4],
    normalization: f32,
    _pad0: f32,
    _pad1: f32,
    _pad2: f32,
}

const _: () = assert!(std::mem::size_of::<PrintingScannerParams>() == 64);

struct PrintingSources {
    film_channel_density: Arc<GpuBuffer>,
    film_base_density: Arc<GpuBuffer>,
    print_sensitivity: Arc<GpuBuffer>,
    source_illuminant: Arc<GpuBuffer>,
    dichroic_transmittance: Arc<GpuBuffer>,
    midgray_density: Arc<GpuBuffer>,
    compensated_midgray_density: Arc<GpuBuffer>,
    curve_centers: Arc<GpuBuffer>,
    curve_amplitudes: Arc<GpuBuffer>,
    curve_sigmas: Arc<GpuBuffer>,
    curve_log_exposure: Arc<GpuBuffer>,
    print_channel_density: Arc<GpuBuffer>,
    print_base_density: Arc<GpuBuffer>,
    print_illuminant: Arc<GpuBuffer>,
    cmfs: Arc<GpuBuffer>,
    curve_dir_placeholder: Arc<GpuBuffer>,
    cmax_placeholder: Arc<GpuBuffer>,
}

struct PrintingState {
    resolution: usize,
    point_count: usize,
    enlarger: PrintingEnlargerParams,
    exposure: f32,
    curves: PrintingCurveParams,
    scanner_min: [f64; 3],
    scanner_max: [f64; 3],
    scanner_normalization: f32,
    curve_apply: Params,
    output: OutputParams,
    sources: PrintingSources,
}

struct PrintingReferenceSimulation {
    state: PrintingState,
    enlarger_setup: Kernel,
    enlarger_prepare: Kernel,
    enlarger_runtime: Kernel,
    exposure: Kernel,
    curve_build: Kernel,
    curve_apply: Kernel,
    scanner_cube: Kernel,
    scanner_slopes: Kernel,
    scanner_cells: Kernel,
    scanner_eval: Kernel,
    output: Kernel,
}

struct PrintingReferenceOutput {
    image: RgbImage,
    execution: crate::graph::ExecutionReport,
    final_output_readbacks: usize,
    intermediate_readbacks: usize,
}

fn unsupported(reason: impl Into<String>) -> Error {
    Error::Unsupported(format!("printing reference composition: {}", reason.into()))
}

fn require_supported(condition: bool, reason: &str) -> Result<()> {
    if condition {
        Ok(())
    } else {
        Err(unsupported(reason))
    }
}

fn upload_storage(context: &GpuContext, values: &[f32]) -> Result<Arc<GpuBuffer>> {
    let buffer = Arc::new(context.buffer(
        std::mem::size_of_val(values) as u64,
        vk::BufferUsageFlags::STORAGE_BUFFER,
    )?);
    buffer.write_raw(values)?;
    Ok(buffer)
}

fn upload_spectral(context: &GpuContext, values: &[f64]) -> Result<Arc<GpuBuffer>> {
    // The bundled spectral profiles deliberately carry NaN at uncovered bands;
    // density_to_light and the native shaders both map those samples to zero.
    let converted: Vec<f32> = values.iter().map(|value| *value as f32).collect();
    upload_storage(context, &converted)
}

fn upload_params<T: Copy>(context: &GpuContext, value: &T) -> Result<Arc<GpuBuffer>> {
    let buffer = Arc::new(context.buffer(
        std::mem::size_of::<T>() as u64,
        vk::BufferUsageFlags::UNIFORM_BUFFER,
    )?);
    buffer.write(value)?;
    Ok(buffer)
}

fn frame_buffer(context: &GpuContext, elements: usize) -> Result<Arc<GpuBuffer>> {
    let bytes = elements
        .checked_mul(std::mem::size_of::<f32>())
        .ok_or_else(|| unsupported("buffer size overflow"))?;
    Ok(Arc::new(context.buffer(
        bytes as u64,
        vk::BufferUsageFlags::STORAGE_BUFFER,
    )?))
}

fn shader_vector(values: [f64; 3]) -> [f32; 4] {
    [values[0] as f32, values[1] as f32, values[2] as f32, 0.0]
}

fn cube_elements(resolution: usize) -> Result<usize> {
    resolution
        .checked_mul(resolution)
        .and_then(|count| count.checked_mul(resolution))
        .and_then(|count| count.checked_mul(3))
        .ok_or_else(|| unsupported("LUT cube size overflow"))
}

impl PrintingState {
    fn validate(parameters: &RuntimePhotoParams) -> Result<()> {
        require_supported(
            parameters.film.stock() == "kodak_portra_400"
                && parameters.film.is_negative()
                && parameters.film.is_filming(),
            "only the bundled negative Kodak Portra 400 film is supported",
        )?;
        require_supported(
            parameters.print.stock() == "kodak_portra_endura"
                && parameters.print.is_negative()
                && parameters.print.is_paper(),
            "only the bundled negative Kodak Portra Endura paper is supported",
        )?;
        require_supported(!parameters.io.scan_film, "io.scan_film must be false")?;
        require_supported(
            parameters.settings.use_enlarger_lut && parameters.settings.use_scanner_lut,
            "this composition requires both native PCHIP LUTs",
        )?;
        require_supported(
            (2..=64).contains(&parameters.settings.lut_resolution),
            "native LUT resolution must be in 2..=64",
        )?;
        require_supported(
            parameters.settings.rgb_to_raw_method == "mallett2019"
                && !parameters.settings.apply_hanatos2025_adaptation_window
                && !parameters.settings.apply_hanatos2025_adaptation_surface
                && parameters.settings.spectral_gaussian_blur == 0.0,
            "midgray preparation supports only unmodified mallett2019 input recovery",
        )?;
        require_supported(
            !parameters.settings.neutral_print_filters_from_database
                && !parameters.settings.preview_mode
                && !parameters.debug.lut_mode,
            "database filters, preview mode and LUT-debug remaps are unsupported",
        )?;
        require_supported(
            parameters.io.output_color_space == "sRGB",
            "only sRGB output colour conversion is supported",
        )?;
        require_supported(
            parameters.io.output_gamut_compress.algorithm == "off",
            "output perceptual gamut compression is outside this composition",
        )?;
        require_supported(
            !parameters.io.input_gamut_compress.active && parameters.input_adjust.is_identity(),
            "input grading and input gamut compression are outside this composition",
        )?;
        require_supported(
            !parameters.camera.auto_exposure
                && !parameters.io.crop
                && parameters.io.upscale_factor == 1.0,
            "camera auto-exposure, crop and upscale preprocessing are unsupported",
        )?;
        require_supported(
            parameters.debug.deactivate_spatial_effects
                && parameters.debug.deactivate_stochastic_effects,
            "spatial and stochastic effects must be explicitly deactivated",
        )?;
        require_supported(
            !parameters.film_render.dir_couplers.active
                && !parameters.film_render.grain.active
                && !parameters.film_render.halation.active
                && parameters.film_render.halation.boost_ev == 0.0
                && !parameters.film_render.glare.active
                && !parameters.print_render.glare.active,
            "DIR, grain, halation/highlight boost and film/print glare are unsupported",
        )?;
        require_supported(
            !parameters.camera.diffusion_filter.active
                && parameters.camera.lens_blur_um == 0.0
                && parameters.camera.filter_uv[0] <= 0.0
                && parameters.camera.filter_ir[0] <= 0.0
                && !parameters.enlarger.diffusion_filter.active
                && parameters.enlarger.lens_blur == 0.0,
            "camera/enlarger diffusion, lens blur and camera spectral filters are unsupported",
        )?;
        require_supported(
            parameters.scanner.lens_blur == 0.0
                && !(parameters.scanner.unsharp_mask[0] > 0.0
                    && parameters.scanner.unsharp_mask[1] > 0.0),
            "scanner blur and unsharp masking are unsupported",
        )?;
        require_supported(
            !parameters.scanner.black_correction && !parameters.scanner.white_correction,
            "scanner black/white correction must be explicitly disabled",
        )?;
        require_supported(
            parameters.print_render.glare.blur == 0.0,
            "print glare blur must be explicitly zero",
        )?;
        require_supported(
            parameters.enlarger.print_exposure.is_finite()
                && parameters.enlarger.print_exposure >= 0.0
                && parameters.enlarger.print_exposure <= f32::MAX as f64
                && parameters.enlarger.preflash_exposure.is_finite()
                && parameters.enlarger.preflash_exposure >= 0.0
                && parameters.enlarger.preflash_exposure <= f32::MAX as f64,
            "print exposure and preflash exposure must be finite non-negative f32 values",
        )?;
        require_supported(
            parameters.film.data.channel_density.len() == 81
                && parameters.film.data.base_density.len() == 81
                && parameters.print.data.channel_density.len() == 81
                && parameters.print.data.base_density.len() == 81
                && parameters.print.data.log_sensitivity.len() == 81
                && parameters
                    .film
                    .data
                    .channel_density
                    .iter()
                    .chain(parameters.print.data.channel_density.iter())
                    .chain(parameters.print.data.log_sensitivity.iter())
                    .all(|row| row.len() == 3),
            "both profiles need complete 81-band RGB spectral tables",
        )?;
        require_supported(
            parameters.print.data.log_exposure.len() >= 2
                && parameters
                    .print
                    .data
                    .log_exposure
                    .iter()
                    .all(|value| value.is_finite()),
            "the paper needs a finite characteristic-curve log-exposure axis",
        )?;
        let model = &parameters.print.data.density_curves_model;
        require_supported(
            model.centers.len() == 3
                && model.amplitudes.len() == 3
                && model.sigmas.len() == 3
                && model.centers.iter().all(|row| row.len() == 3)
                && model.amplitudes.iter().all(|row| row.len() == 3)
                && model.sigmas.iter().all(|row| row.len() == 3)
                && model
                    .centers
                    .iter()
                    .chain(model.amplitudes.iter())
                    .chain(model.sigmas.iter())
                    .flatten()
                    .all(|value| value.is_finite())
                && model.sigmas.iter().flatten().all(|value| *value > 0.0),
            "only the finite three-channel/three-layer Endura CDF model is supported",
        )?;
        let morph = &parameters.print_render.density_curves_morph;
        require_supported(
            !morph.active
                || ([
                    morph.gamma_factor,
                    morph.gamma_factor_fast,
                    morph.gamma_factor_slow,
                    morph.gamma_factor_red,
                    morph.gamma_factor_green,
                    morph.gamma_factor_blue,
                ]
                .iter()
                .all(|value| value.is_finite() && *value > 0.0)
                    && (0.0..=1.0).contains(&morph.developer_exhaustion)),
            "active print morph needs positive finite gains and exhaustion in [0, 1]",
        )?;
        require_supported(
            parameters
                .print
                .data
                .density_curves
                .iter()
                .all(|row| row.len() == 3)
                && parameters
                    .film
                    .data
                    .density_curves
                    .iter()
                    .all(|row| row.len() == 3),
            "film and paper density tables must be RGB",
        )?;
        Ok(())
    }

    fn new(context: &GpuContext, parameters: RuntimePhotoParams) -> Result<Self> {
        Self::validate(&parameters)?;
        let resolution = parameters.settings.lut_resolution;
        cube_elements(resolution)?;
        cube_elements(resolution - 1)?;
        let point_count = parameters.print.data.log_exposure.len();
        require_supported(
            point_count <= u32::MAX as usize,
            "paper curve point count exceeds u32 indexing",
        )?;

        let sensitivity: Vec<f64> = parameters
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
            .collect();
        require_supported(
            sensitivity.iter().all(|value| value.is_finite()),
            "paper sensitivity exponentiation produced non-finite values",
        )?;
        let source_illuminant = standard_illuminant(&parameters.enlarger.illuminant)?;
        let filters = DichroicFilters::new("custom")?;
        let filter_values: Vec<f64> = filters.filters.concat();
        require_supported(
            filters.filters.len() == 81 && filters.filters.iter().all(|row| row.len() == 3),
            "custom dichroic filters need 81 RGB bands",
        )?;

        // Immutable source preparation only. No frame values, LUT samples,
        // fitted curves or output pixels are generated by this CPU service.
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
        let mut lut_service = SpectralLUTService::new(resolution);
        let mut enlarger_service = EnlargerService::new(parameters.enlarger.clone());
        filming.compute_density_spectral_midgray_to_balance_print(
            &mut lut_service,
            &mut enlarger_service,
        )?;
        let midgray = enlarger_service
            .density_spectral_midgray
            .as_ref()
            .ok_or_else(|| unsupported("midgray preparation returned no spectrum"))?
            .data
            .clone();
        let compensated = enlarger_service
            .density_spectral_midgray_comp
            .as_ref()
            .map_or_else(|| midgray.clone(), |spectrum| spectrum.data.clone());
        require_supported(
            midgray.len() == 81 && compensated.len() == 81,
            "midgray preparation did not return 81-band spectra",
        )?;

        let enlarger_minimum = parameters.film_render.grain.density_min.map(|value| -value);
        let enlarger_maximum = nanmax_columns(&parameters.film.data.density_curves);
        let scanner_min = nanmin_columns(&parameters.print.data.density_curves);
        let scanner_max = nanmax_columns(&parameters.print.data.density_curves);
        for (label, minimum, maximum) in [
            ("enlarger", enlarger_minimum, enlarger_maximum),
            ("scanner", scanner_min, scanner_max),
        ] {
            require_supported(
                (0..3).all(|channel| {
                    minimum[channel].is_finite()
                        && maximum[channel].is_finite()
                        && maximum[channel] > minimum[channel]
                }),
                &format!("{label} LUT domain is not finite and increasing"),
            )?;
        }

        let model = &parameters.print.data.density_curves_model;
        let curve_centers: Vec<f64> = model.centers.concat();
        let curve_amplitudes: Vec<f64> = model.amplitudes.concat();
        let curve_sigmas: Vec<f64> = model.sigmas.concat();
        let morph = &parameters.print_render.density_curves_morph;

        let print_illuminant = standard_illuminant(&parameters.print.info.viewing_illuminant)?;
        let scanner_normalization = 1.0
            / print_illuminant
                .iter()
                .enumerate()
                .map(|(index, value)| value * CMFS[index][1])
                .sum::<f64>();
        require_supported(
            scanner_normalization.is_finite()
                && scanner_normalization > 0.0
                && scanner_normalization <= f32::MAX as f64,
            "scanner response normalization is singular",
        )?;
        let illuminant_xyz =
            illuminant_xyz(&print_illuminant).map(|value| value / scanner_normalization);
        let illuminant_xy = xyz_to_xy(illuminant_xyz);
        let output_space = find_rgb_space(&parameters.io.output_color_space)?;
        let adaptation = if illuminant_xy == output_space.whitepoint {
            [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
        } else {
            chromatic_adaptation_matrix(illuminant_xy, output_space.whitepoint, "CAT02")?
        };
        let transfer = if parameters.io.output_cctf_encoding {
            cctf_id(output_space.cctf_encoding)
        } else {
            0
        };
        require_supported(
            transfer == 1 || !parameters.io.output_cctf_encoding,
            "sRGB CCTF mapping is unavailable",
        )?;
        let response_weights: Vec<f32> = CMFS
            .iter()
            .flat_map(|weights| weights.map(|value| value as f32))
            .collect();

        let enlarger = PrintingEnlargerParams {
            width: 0,
            height: 0,
            lut_size: resolution as u32,
            flags: u32::from(parameters.enlarger.normalize_print_exposure)
                | (u32::from(parameters.enlarger.print_exposure_compensation) << 1),
            bounds_min: shader_vector(enlarger_minimum),
            bounds_max: shader_vector(enlarger_maximum),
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
        let curves = PrintingCurveParams {
            point_count: point_count as u32,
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

        let sources = PrintingSources {
            film_channel_density: upload_spectral(
                context,
                &parameters.film.data.channel_density.concat(),
            )?,
            film_base_density: upload_spectral(context, &parameters.film.data.base_density)?,
            print_sensitivity: upload_spectral(context, &sensitivity)?,
            source_illuminant: upload_spectral(context, &source_illuminant)?,
            dichroic_transmittance: upload_spectral(context, &filter_values)?,
            midgray_density: upload_spectral(context, &midgray)?,
            compensated_midgray_density: upload_spectral(context, &compensated)?,
            curve_centers: upload_spectral(context, &curve_centers)?,
            curve_amplitudes: upload_spectral(context, &curve_amplitudes)?,
            curve_sigmas: upload_spectral(context, &curve_sigmas)?,
            curve_log_exposure: upload_spectral(context, &parameters.print.data.log_exposure)?,
            print_channel_density: upload_spectral(
                context,
                &parameters.print.data.channel_density.concat(),
            )?,
            print_base_density: upload_spectral(context, &parameters.print.data.base_density)?,
            print_illuminant: upload_spectral(context, &print_illuminant)?,
            cmfs: upload_storage(context, &response_weights)?,
            curve_dir_placeholder: upload_storage(context, &[0.0])?,
            cmax_placeholder: upload_storage(context, &[0.0])?,
        };

        Ok(Self {
            resolution,
            point_count,
            enlarger,
            exposure: parameters.enlarger.print_exposure as f32,
            curves,
            scanner_min,
            scanner_max,
            scanner_normalization: scanner_normalization as f32,
            curve_apply: Params {
                point_count: point_count as u32,
                ..Params::default()
            },
            output: OutputParams {
                width: 0,
                height: 0,
                flags: u32::from(illuminant_xy != output_space.whitepoint) | 2,
                _pad: 0,
                output_matrix: shader_matrix(output_space.matrix_xyz_to_rgb),
                cat_matrix: shader_matrix(adaptation),
                knee: [0.0; 4],
                cctf: [f32::from_bits(transfer), 0.0, 0.0, 0.0],
                rgb_to_xyz: shader_matrix([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]),
                oklab_m2_inverse: shader_matrix(mat_inv(&OKLAB_M2)),
                oklab_m1_inverse: shader_matrix(mat_inv(&OKLAB_M1)),
                lightness: [0.0; 4],
            },
            sources,
        })
    }
}

impl PrintingReferenceSimulation {
    fn new(context: &GpuContext, parameters: RuntimePhotoParams) -> Result<Self> {
        let state = PrintingState::new(context, parameters)?;
        Ok(Self {
            state,
            enlarger_setup: Kernel::new_conforming(
                context,
                "printing-enlarger-setup",
                PRINTING_ENLARGER_SETUP_SHADER,
                9,
            )?,
            enlarger_prepare: Kernel::new_conforming(
                context,
                "printing-enlarger-prepare",
                PRINTING_ENLARGER_PREPARE_SHADER,
                7,
            )?,
            enlarger_runtime: Kernel::new_conforming(
                context,
                "printing-enlarger-runtime",
                PRINTING_ENLARGER_RUNTIME_SHADER,
                9,
            )?,
            exposure: Kernel::new_conforming(
                context,
                "printing-exposure-log",
                PRINTING_EXPOSURE_SHADER,
                3,
            )?,
            curve_build: Kernel::new_conforming(
                context,
                "printing-fitted-morph-curves",
                PRINTING_CURVES_SHADER,
                7,
            )?,
            curve_apply: Kernel::new_conforming(
                context,
                "printing-curve-interpolation",
                CURVE_SHADER,
                6,
            )?,
            scanner_cube: Kernel::new_conforming(
                context,
                "printing-scanner-cube",
                PRINTING_SCANNER_CUBE_SHADER,
                6,
            )?,
            scanner_slopes: Kernel::new_conforming(
                context,
                "printing-scanner-slopes",
                PRINTING_SCANNER_SLOPES_SHADER,
                5,
            )?,
            scanner_cells: Kernel::new_conforming(
                context,
                "printing-scanner-cells",
                PRINTING_SCANNER_CELLS_SHADER,
                4,
            )?,
            scanner_eval: Kernel::new_conforming(
                context,
                "printing-scanner-eval",
                PRINTING_SCANNER_EVAL_SHADER,
                9,
            )?,
            output: Kernel::new_conforming(context, "printing-output", OUTPUT_SHADER, 4)?,
        })
    }

    fn execute(&self, context: &GpuContext, input: &RgbImage) -> Result<PrintingReferenceOutput> {
        require_supported(
            input.width > 0 && input.height > 0 && input.data.iter().all(|v| v.is_finite()),
            "frames must be non-empty and finite",
        )?;
        let width = u32::try_from(input.width)
            .map_err(|_| unsupported("frame width exceeds u32 indexing"))?;
        let height = u32::try_from(input.height)
            .map_err(|_| unsupported("frame height exceeds u32 indexing"))?;
        let pixel_count = input
            .width
            .checked_mul(input.height)
            .ok_or_else(|| unsupported("frame pixel count overflow"))?;
        let sample_count = u32::try_from(pixel_count)
            .map_err(|_| unsupported("frame sample count exceeds u32 indexing"))?;
        let input_values: Vec<f32> = input.data.iter().map(|value| *value as f32).collect();
        let input_buffer = upload_storage(context, &input_values)?;

        let resolution = self.state.resolution;
        let cube_values = cube_elements(resolution)?;
        let cell_values = cube_elements(resolution - 1)?;
        let enlarger_samples = frame_buffer(context, cube_values)?;
        let enlarger_slope_x = frame_buffer(context, cube_values)?;
        let enlarger_slope_y = frame_buffer(context, cube_values)?;
        let enlarger_slope_z = frame_buffer(context, cube_values)?;
        let enlarger_cell_min = frame_buffer(context, cell_values)?;
        let enlarger_cell_max = frame_buffer(context, cell_values)?;
        let log_e_enlarger = frame_buffer(context, input.data.len())?;
        let log_e_print = frame_buffer(context, input.data.len())?;
        let axes = frame_buffer(context, self.state.point_count * 3)?;
        let curves = frame_buffer(context, self.state.point_count * 3)?;
        let cmy_print = frame_buffer(context, input.data.len())?;
        let scanner_cube = frame_buffer(context, cube_values)?;
        let scanner_slope_x = frame_buffer(context, cube_values)?;
        let scanner_slope_y = frame_buffer(context, cube_values)?;
        let scanner_slope_z = frame_buffer(context, cube_values)?;
        let scanner_cell_min = frame_buffer(context, cell_values)?;
        let scanner_cell_max = frame_buffer(context, cell_values)?;
        let log_xyz = frame_buffer(context, input.data.len())?;
        let output_rgb = frame_buffer(context, input.data.len())?;

        let mut enlarger = self.state.enlarger;
        enlarger.width = width;
        enlarger.height = height;
        let enlarger_params = upload_params(context, &enlarger)?;
        let exposure_params = upload_params(
            context,
            &PrintingExposureParams {
                width,
                height,
                exposure: [self.state.exposure, 0.0, 0.0, 0.0],
                ..PrintingExposureParams::default()
            },
        )?;
        let curve_build_params = upload_params(context, &self.state.curves)?;
        let curve_apply_params = upload_params(
            context,
            &Params {
                width,
                height,
                ..self.state.curve_apply
            },
        )?;
        let scanner_params = upload_params(
            context,
            &PrintingScannerParams {
                resolution: resolution as u32,
                bands: 81,
                sample_count,
                data_min: shader_vector(self.state.scanner_min),
                data_max: shader_vector(self.state.scanner_max),
                normalization: self.state.scanner_normalization,
                ..PrintingScannerParams::default()
            },
        )?;
        let output_params = upload_params(
            context,
            &OutputParams {
                width,
                height,
                ..self.state.output
            },
        )?;
        let sources = &self.state.sources;

        let mut graph = ComputeGraph::new(context, PRINTING_DISPATCHES)?;
        graph.dispatch(
            &self.enlarger_setup,
            &[
                &enlarger_params,
                &sources.film_channel_density,
                &sources.film_base_density,
                &sources.print_sensitivity,
                &sources.source_illuminant,
                &sources.dichroic_transmittance,
                &sources.midgray_density,
                &sources.compensated_midgray_density,
                &enlarger_samples,
            ],
            resolution,
            resolution * resolution,
        )?;
        graph.dispatch(
            &self.enlarger_prepare,
            &[
                &enlarger_params,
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
        graph.dispatch(
            &self.enlarger_runtime,
            &[
                &enlarger_params,
                &input_buffer,
                &enlarger_samples,
                &enlarger_slope_x,
                &enlarger_slope_y,
                &enlarger_slope_z,
                &enlarger_cell_min,
                &enlarger_cell_max,
                &log_e_enlarger,
            ],
            input.width,
            input.height,
        )?;
        graph.dispatch(
            &self.exposure,
            &[&exposure_params, &log_e_enlarger, &log_e_print],
            input.width,
            input.height,
        )?;
        graph.dispatch(
            &self.curve_build,
            &[
                &curve_build_params,
                &sources.curve_centers,
                &sources.curve_amplitudes,
                &sources.curve_sigmas,
                &sources.curve_log_exposure,
                &axes,
                &curves,
            ],
            self.state.point_count,
            3,
        )?;
        graph.dispatch(
            &self.curve_apply,
            &[
                &curve_apply_params,
                &log_e_print,
                &axes,
                &curves,
                &cmy_print,
                &sources.curve_dir_placeholder,
            ],
            input.width,
            input.height,
        )?;
        graph.dispatch(
            &self.scanner_cube,
            &[
                &scanner_params,
                &sources.print_channel_density,
                &sources.print_base_density,
                &sources.print_illuminant,
                &sources.cmfs,
                &scanner_cube,
            ],
            resolution * resolution * resolution,
            1,
        )?;
        graph.dispatch(
            &self.scanner_slopes,
            &[
                &scanner_params,
                &scanner_cube,
                &scanner_slope_x,
                &scanner_slope_y,
                &scanner_slope_z,
            ],
            resolution * resolution * resolution,
            1,
        )?;
        graph.dispatch(
            &self.scanner_cells,
            &[
                &scanner_params,
                &scanner_cube,
                &scanner_cell_min,
                &scanner_cell_max,
            ],
            (resolution - 1) * (resolution - 1) * (resolution - 1),
            1,
        )?;
        graph.dispatch(
            &self.scanner_eval,
            &[
                &scanner_params,
                &cmy_print,
                &scanner_cube,
                &scanner_slope_x,
                &scanner_slope_y,
                &scanner_slope_z,
                &scanner_cell_min,
                &scanner_cell_max,
                &log_xyz,
            ],
            pixel_count,
            1,
        )?;
        graph.dispatch(
            &self.output,
            &[
                &output_params,
                &log_xyz,
                &output_rgb,
                &sources.cmax_placeholder,
            ],
            input.width,
            input.height,
        )?;
        assert_eq!(graph.operation_count(), PRINTING_DISPATCHES);
        let execution = graph.finish()?;

        // The only device read in this complete CMY_FILM -> RGB_OUT path.
        let mut samples = vec![0.0; input.data.len()];
        output_rgb.read_f32(&mut samples)?;
        let image = RgbImage::new(
            input.width,
            input.height,
            samples.into_iter().map(|value| value as f64).collect(),
        )?;
        Ok(PrintingReferenceOutput {
            image,
            execution,
            final_output_readbacks: 1,
            intermediate_readbacks: 0,
        })
    }
}

fn supported_printing_params() -> RuntimePhotoParams {
    let mut parameters = init_params("kodak_portra_400", "kodak_portra_endura").unwrap();
    parameters.io.scan_film = false;
    parameters.io.input_color_space = "sRGB".to_string();
    parameters.io.input_cctf_decoding = false;
    parameters.io.output_color_space = "sRGB".to_string();
    parameters.io.output_cctf_encoding = true;
    parameters.io.input_gamut_compress.active = false;
    parameters.io.output_gamut_compress.algorithm = "off".to_string();
    parameters.io.crop = false;
    parameters.io.upscale_factor = 1.0;
    parameters.camera.auto_exposure = false;
    parameters.camera.exposure_compensation_ev = 0.375;
    parameters.camera.filter_uv = [0.0; 3];
    parameters.camera.filter_ir = [0.0; 3];
    parameters.camera.diffusion_filter.active = false;
    parameters.camera.lens_blur_um = 0.0;
    parameters.settings.rgb_to_raw_method = "mallett2019".to_string();
    parameters.settings.apply_hanatos2025_adaptation_window = false;
    parameters.settings.apply_hanatos2025_adaptation_surface = false;
    parameters.settings.spectral_gaussian_blur = 0.0;
    parameters.settings.use_enlarger_lut = true;
    parameters.settings.use_scanner_lut = true;
    parameters.settings.lut_resolution = 4;
    parameters.settings.neutral_print_filters_from_database = false;
    parameters.settings.preview_mode = false;
    parameters.debug.deactivate_spatial_effects = true;
    parameters.debug.deactivate_stochastic_effects = true;
    parameters.debug.lut_mode = false;
    parameters.film_render.dir_couplers.active = false;
    parameters.film_render.grain.active = false;
    parameters.film_render.halation.active = false;
    parameters.film_render.halation.boost_ev = 0.0;
    parameters.film_render.glare.active = false;
    parameters.print_render.glare.active = false;
    parameters.print_render.glare.blur = 0.0;
    parameters.enlarger.print_exposure = 1.3;
    parameters.enlarger.print_exposure_compensation = true;
    parameters.enlarger.normalize_print_exposure = true;
    parameters.enlarger.y_filter_shift = 7.0;
    parameters.enlarger.m_filter_shift = -5.0;
    parameters.enlarger.preflash_exposure = 0.0125;
    parameters.enlarger.preflash_y_filter_shift = -9.0;
    parameters.enlarger.preflash_m_filter_shift = 13.0;
    parameters.enlarger.diffusion_filter.active = false;
    parameters.enlarger.lens_blur = 0.0;
    parameters.scanner.black_correction = false;
    parameters.scanner.white_correction = false;
    parameters.scanner.lens_blur = 0.0;
    parameters.scanner.unsharp_mask = [0.0, 0.0];
    parameters.input_adjust = InputAdjustParams::default();
    parameters
}

fn exercise_cmy_film(parameters: &RuntimePhotoParams) -> RgbImage {
    let minimum = parameters.film_render.grain.density_min.map(|value| -value);
    let maximum = nanmax_columns(&parameters.film.data.density_curves);
    let delta = [
        maximum[0] - minimum[0],
        maximum[1] - minimum[1],
        maximum[2] - minimum[2],
    ];
    let center = [
        (minimum[0] + maximum[0]) * 0.5,
        (minimum[1] + maximum[1]) * 0.5,
        (minimum[2] + maximum[2]) * 0.5,
    ];
    RgbImage::from_fn(8, 4, |x, y| {
        let pixel = y * 8 + x;
        match pixel {
            0 => minimum,
            1 => maximum,
            2 => [minimum[0], maximum[1], minimum[2]],
            3 => [maximum[0], minimum[1], maximum[2]],
            4 => [
                minimum[0] - 0.2 * delta[0],
                minimum[1] - 0.2 * delta[1],
                minimum[2] - 0.2 * delta[2],
            ],
            5 => [
                maximum[0] + 0.2 * delta[0],
                maximum[1] + 0.2 * delta[1],
                maximum[2] + 0.2 * delta[2],
            ],
            6 => [
                minimum[0] - 0.1 * delta[0],
                center[1],
                maximum[2] + 0.1 * delta[2],
            ],
            7 => [
                minimum[0] + 1e-5 * delta[0],
                minimum[1] + 1e-5 * delta[1],
                minimum[2] + 1e-5 * delta[2],
            ],
            8 => [
                maximum[0] - 1e-5 * delta[0],
                maximum[1] - 1e-5 * delta[1],
                maximum[2] - 1e-5 * delta[2],
            ],
            _ => {
                let mut cmy = [0.0; 3];
                for (channel, value) in cmy.iter_mut().enumerate() {
                    let coordinate = ((pixel * 17 + channel * 11) % 97) as f64 / 96.0;
                    *value = minimum[channel] + delta[channel] * (0.025 + 0.95 * coordinate);
                }
                cmy
            }
        }
    })
}

#[test]
fn printing_composition_shaders_compile_as_vulkan_11_spirv() {
    for (name, source) in [
        ("enlarger setup", PRINTING_ENLARGER_SETUP_SHADER),
        ("enlarger prepare", PRINTING_ENLARGER_PREPARE_SHADER),
        ("enlarger runtime", PRINTING_ENLARGER_RUNTIME_SHADER),
        ("exposure/log", PRINTING_EXPOSURE_SHADER),
        ("fitted/morph curves", PRINTING_CURVES_SHADER),
        ("curve interpolation", CURVE_SHADER),
        ("scanner cube", PRINTING_SCANNER_CUBE_SHADER),
        ("scanner slopes", PRINTING_SCANNER_SLOPES_SHADER),
        ("scanner cells", PRINTING_SCANNER_CELLS_SHADER),
        ("scanner eval", PRINTING_SCANNER_EVAL_SHADER),
        ("output", OUTPUT_SHADER),
    ] {
        let words = crate::context::compile_vulkan_11_conforming(source, name).unwrap();
        assert_eq!(words[0], 0x0723_0203, "{name}");
        assert_eq!(words[1] & 0xffff_0000, 0x0001_0000, "{name}");
        assert_eq!((words[1] >> 8) & 0xff, 3, "{name}");
    }
}

#[test]
fn full_native_printing_matches_process_between_with_one_final_readback() {
    let Some(context) = GpuContext::new() else {
        eprintln!("no Vulkan 1.1 compute adapter; skipping printing composition test");
        return;
    };
    for (label, morph_mode) in [
        ("default fitted curve", 0u32),
        ("active morph defaults", 1u32),
        ("nontrivial morph", 2u32),
    ] {
        let mut parameters = supported_printing_params();
        let morph = &mut parameters.print_render.density_curves_morph;
        morph.active = morph_mode != 0;
        if morph_mode == 2 {
            morph.gamma_factor = 1.1;
            morph.gamma_factor_fast = 0.92;
            morph.gamma_factor_slow = 1.07;
            morph.gamma_factor_red = 1.03;
            morph.gamma_factor_green = 0.97;
            morph.gamma_factor_blue = 1.05;
            morph.developer_exhaustion = 0.2;
        }
        PrintingState::validate(&parameters).unwrap();
        let input = exercise_cmy_film(&parameters);
        let prepared = PrintingReferenceSimulation::new(&context, parameters.clone()).unwrap();
        let actual = prepared.execute(&context, &input).unwrap();

        // Separate oracle: no Simulator or assembled CPU stages are called by
        // PrintingState::execute or its device-side composition.
        let expected = Simulator::new(parameters)
            .unwrap()
            .process_between(&input, TAP_CMY_FILM, TAP_RGB_OUT)
            .unwrap();
        assert_eq!(actual.execution.frame_submissions, 1);
        assert_eq!(actual.execution.operations, PRINTING_DISPATCHES);
        assert_eq!(actual.execution.dispatches, PRINTING_DISPATCHES);
        assert_eq!(actual.execution.copies, 0);
        assert_eq!(actual.final_output_readbacks, 1);
        assert_eq!(actual.intermediate_readbacks, 0);
        assert_eq!(actual.image.data.len(), expected.data.len());
        assert!(actual.image.data.iter().all(|value| value.is_finite()));
        assert!(expected.data.iter().all(|value| value.is_finite()));

        let max_abs = actual
            .image
            .data
            .iter()
            .zip(&expected.data)
            .map(|(actual, expected)| (actual - expected).abs())
            .fold(0.0f64, f64::max);
        println!("printing {label}: max_abs={max_abs:.9e}");
        assert!(max_abs <= 2e-4, "{label}: max_abs={max_abs} exceeds 2e-4");
    }
}

#[test]
fn printing_rejects_disabled_lut_corrections_effects_and_preprocessing() {
    fn assert_unsupported(parameters: RuntimePhotoParams, needle: &str) {
        let error = PrintingState::validate(&parameters).unwrap_err();
        match error {
            Error::Unsupported(message) => assert!(
                message.contains(needle),
                "expected {needle:?} in {message:?}"
            ),
            other => panic!("expected unsupported error, got {other:?}"),
        }
    }

    let mut parameters = supported_printing_params();
    parameters.io.scan_film = true;
    assert_unsupported(parameters, "scan_film");

    let mut parameters = supported_printing_params();
    parameters.settings.use_enlarger_lut = false;
    assert_unsupported(parameters, "both native PCHIP LUTs");

    let mut parameters = supported_printing_params();
    parameters.settings.use_scanner_lut = false;
    assert_unsupported(parameters, "both native PCHIP LUTs");

    let mut parameters = supported_printing_params();
    parameters.scanner.black_correction = true;
    assert_unsupported(parameters, "black/white correction");

    let mut parameters = supported_printing_params();
    parameters.scanner.white_correction = true;
    assert_unsupported(parameters, "black/white correction");

    let mut parameters = supported_printing_params();
    parameters.io.output_gamut_compress.algorithm = "cam16ucs".to_string();
    assert_unsupported(parameters, "gamut compression");

    let mut parameters = supported_printing_params();
    parameters.film_render.dir_couplers.active = true;
    assert_unsupported(parameters, "DIR");

    let mut parameters = supported_printing_params();
    parameters.film_render.grain.active = true;
    assert_unsupported(parameters, "grain");

    let mut parameters = supported_printing_params();
    parameters.print_render.glare.active = true;
    assert_unsupported(parameters, "glare");

    let mut parameters = supported_printing_params();
    parameters.enlarger.diffusion_filter.active = true;
    assert_unsupported(parameters, "diffusion");

    let mut parameters = supported_printing_params();
    parameters.scanner.unsharp_mask = [0.7, 0.7];
    assert_unsupported(parameters, "unsharp");

    let mut parameters = supported_printing_params();
    parameters.camera.auto_exposure = true;
    assert_unsupported(parameters, "preprocessing");

    let mut parameters = supported_printing_params();
    parameters.debug.deactivate_spatial_effects = false;
    assert_unsupported(parameters, "explicitly deactivated");

    let mut parameters = supported_printing_params();
    parameters.print_render.density_curves_morph.active = true;
    parameters.print_render.density_curves_morph.gamma_factor = 0.0;
    assert_unsupported(parameters, "positive finite gains");
}
