//! Test-only prepared negative-film scan built from the reference pointwise kernels.
//!
//! The prepared state owns immutable profile packs. A frame records five dependent
//! dispatches and submits once; the only image download is the final RGB output.

use super::*;

use std::sync::Arc;

use spektrafilm::error::{Error, Result};
use spektrafilm::{RuntimePhotoParams, Simulator};

const PREPARED_EXPOSURE_SHADER: &str = concat!(
    include_str!("numeric.wgsl"),
    "\n",
    include_str!("prepared_exposure.wgsl")
);

#[repr(C)]
#[derive(Clone, Copy, Default, bytemuck::Pod, bytemuck::Zeroable)]
struct PreparedExposureParams {
    width: u32,
    height: u32,
    _pad0: u32,
    _pad1: u32,
    exposure: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<PreparedExposureParams>() == 32);

struct PreparedReferenceState {
    mallett: MallettParams,
    development: Params,
    spectrum: SpectrumParams,
    output: OutputParams,
    exposure_multiplier: f32,
    axes: Arc<GpuBuffer>,
    curves: Arc<GpuBuffer>,
    dir_curves_placeholder: Arc<GpuBuffer>,
    channel_density: Arc<GpuBuffer>,
    base_density: Arc<GpuBuffer>,
    illuminant: Arc<GpuBuffer>,
    response_weights: Arc<GpuBuffer>,
    cmax_placeholder: Arc<GpuBuffer>,
}

struct PreparedReferenceSimulation {
    state: PreparedReferenceState,
    forward: Kernel,
    exposure: Kernel,
    development: Kernel,
    spectrum: Kernel,
    output: Kernel,
}

struct PreparedReferenceOutput {
    image: RgbImage,
    execution: crate::graph::ExecutionReport,
    final_output_readbacks: usize,
    intermediate_readbacks: usize,
}

fn unsupported(reason: impl Into<String>) -> Error {
    Error::Unsupported(format!("prepared reference simulation: {}", reason.into()))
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

fn upload_params<T: Copy>(context: &GpuContext, value: &T) -> Result<Arc<GpuBuffer>> {
    let buffer = Arc::new(context.buffer(
        std::mem::size_of::<T>() as u64,
        vk::BufferUsageFlags::UNIFORM_BUFFER,
    )?);
    buffer.write(value)?;
    Ok(buffer)
}

fn frame_buffer(context: &GpuContext, sample_count: usize) -> Result<Arc<GpuBuffer>> {
    let bytes = sample_count
        .checked_mul(std::mem::size_of::<f32>())
        .ok_or_else(|| unsupported("frame buffer size overflow"))?;
    Ok(Arc::new(context.buffer(
        bytes as u64,
        vk::BufferUsageFlags::STORAGE_BUFFER,
    )?))
}

fn supported_transfer_id(name: Option<&str>, direction: &str) -> Result<u32> {
    match name {
        None | Some("linear_function") => Ok(0),
        Some(name) => {
            let id = cctf_id(Some(name));
            if id == 0 {
                Err(unsupported(format!(
                    "{direction} transfer function {name:?} has no reference WGSL branch"
                )))
            } else {
                Ok(id)
            }
        }
    }
}

impl PreparedReferenceState {
    fn validate(parameters: &RuntimePhotoParams) -> Result<()> {
        require_supported(
            parameters.io.scan_film,
            "io.scan_film=false requires printing",
        )?;
        require_supported(
            parameters.film.is_negative(),
            "only negative film development is covered",
        )?;
        require_supported(
            parameters.settings.rgb_to_raw_method == "mallett2019",
            "Hanatos/other input recovery and its IO remaps are not implemented",
        )?;
        require_supported(
            !parameters.settings.use_scanner_lut,
            "settings.use_scanner_lut requires the unimplemented PCHIP scanner remap",
        )?;
        require_supported(
            parameters.io.output_gamut_compress.algorithm == "off",
            "only output_gamut_compress.algorithm=off is covered",
        )?;
        require_supported(
            !parameters.camera.auto_exposure,
            "camera auto-exposure is CPU preprocessing; input must already be rgb_pre",
        )?;
        require_supported(
            !parameters.io.crop && parameters.io.upscale_factor == 1.0,
            "crop/upscale is CPU preprocessing; input must already be rgb_pre",
        )?;
        require_supported(
            parameters.input_adjust.is_identity(),
            "this slice requires identity InputAdjustParams",
        )?;
        require_supported(
            parameters.debug.deactivate_spatial_effects
                && parameters.debug.deactivate_stochastic_effects,
            "spatial and stochastic effects must be deactivated explicitly",
        )?;
        require_supported(
            !parameters.film_render.dir_couplers.active,
            "DIR couplers are outside this slice",
        )?;
        require_supported(
            !parameters.film_render.grain.active,
            "grain is outside this slice",
        )?;
        require_supported(
            !parameters.film_render.halation.active
                && parameters.film_render.halation.boost_ev == 0.0,
            "halation and highlight boost are outside this slice",
        )?;
        require_supported(
            !parameters.camera.diffusion_filter.active
                && parameters.camera.lens_blur_um == 0.0
                && parameters.camera.filter_uv[0] <= 0.0
                && parameters.camera.filter_ir[0] <= 0.0,
            "camera diffusion, lens blur and spectral filters are outside this slice",
        )?;
        require_supported(
            parameters.scanner.lens_blur == 0.0
                && !(parameters.scanner.unsharp_mask[0] > 0.0
                    && parameters.scanner.unsharp_mask[1] > 0.0),
            "scanner blur and unsharp masking are outside this slice",
        )?;
        require_supported(
            !parameters.scanner.black_correction && !parameters.scanner.white_correction,
            "scanner black/white correction is outside this slice",
        )?;
        require_supported(
            parameters.camera.exposure_compensation_ev.is_finite()
                && parameters.film_render.density_curve_gamma.is_finite()
                && parameters.film_render.density_curve_gamma > 0.0,
            "exposure and density-curve gamma must be finite and supported",
        )?;

        let input_space = find_rgb_space(&parameters.io.input_color_space)?;
        let output_space = find_rgb_space(&parameters.io.output_color_space)?;
        if parameters.io.input_cctf_decoding {
            supported_transfer_id(input_space.cctf_decoding, "input decoding")?;
        }
        if parameters.io.output_cctf_encoding {
            supported_transfer_id(output_space.cctf_encoding, "output encoding")?;
        }
        Ok(())
    }

    fn new(context: &GpuContext, parameters: RuntimePhotoParams) -> Result<Self> {
        Self::validate(&parameters)?;
        let film = &parameters.film;
        let band_count = film.data.log_sensitivity.len();
        require_supported(
            band_count == 81
                && film.data.channel_density.len() == 81
                && film.data.base_density.len() == 81
                && film
                    .data
                    .log_sensitivity
                    .iter()
                    .chain(film.data.channel_density.iter())
                    .all(|row| row.len() == 3),
            "the spectral kernels require complete 81-band RGB profile tables",
        )?;
        let point_count = film.data.log_exposure.len();
        require_supported(
            point_count >= 2
                && film.data.density_curves.len() == point_count
                && film.data.density_curves.iter().all(|row| row.len() == 3),
            "malformed characteristic-curve table",
        )?;

        let sensitivity: Vec<Vec<f64>> = film
            .data
            .log_sensitivity
            .iter()
            .map(|row| {
                row.iter()
                    .map(|value| {
                        if value.is_nan() {
                            0.0
                        } else {
                            10.0f64.powf(*value)
                        }
                    })
                    .collect()
            })
            .collect();
        let reference_illuminant = standard_illuminant(&film.info.reference_illuminant)?;
        let mut mallett = [[0.0; 3]; 3];
        let mut midgray = [0.0; 3];
        for band in 0..81 {
            for basis in 0..3 {
                for channel in 0..3 {
                    mallett[basis][channel] += MALLETT2019_BASIS[band][basis]
                        * reference_illuminant[band]
                        * sensitivity[band][channel];
                }
            }
            for channel in 0..3 {
                midgray[channel] += reference_illuminant[band] * 0.184 * sensitivity[band][channel];
            }
        }
        require_supported(
            midgray[1].is_finite() && midgray[1] != 0.0,
            "Mallett midgray normalization is singular",
        )?;
        let input_space = find_rgb_space(&parameters.io.input_color_space)?;
        let linear_srgb = find_rgb_space("sRGB")?;
        let adaptation =
            chromatic_adaptation_matrix(input_space.whitepoint, linear_srgb.whitepoint, "CAT02")?;
        let weights = luminance_weights(&parameters.io.input_color_space)?;
        let input_transfer = if parameters.io.input_cctf_decoding {
            supported_transfer_id(input_space.cctf_decoding, "input decoding")?
        } else {
            0
        };
        let adjust = &parameters.input_adjust;
        let mallett_params = MallettParams {
            width: 0,
            height: 0,
            decode_adjust: 0,
            decode_transform: u32::from(parameters.io.input_cctf_decoding),
            grade: [
                adjust.saturation as f32,
                adjust.contrast as f32,
                2.0f32.powf(adjust.brightness_ev as f32),
                f32::from_bits(input_transfer),
            ],
            luminance_weights: [weights[0] as f32, weights[1] as f32, weights[2] as f32, 0.0],
            input_matrix: shader_matrix(input_space.matrix_rgb_to_xyz),
            adaptation_matrix: shader_matrix(adaptation),
            output_matrix: shader_matrix(linear_srgb.matrix_xyz_to_rgb),
            mallett_matrix: shader_matrix(mallett),
            midgray_divisor: [midgray[1] as f32, 0.0, 0.0, 0.0],
        };

        let gamma = parameters.film_render.density_curve_gamma;
        let mut minima = [f64::INFINITY; 3];
        for row in &film.data.density_curves {
            for channel in 0..3 {
                minima[channel] = minima[channel].min(row[channel]);
            }
        }
        let mut axes = Vec::with_capacity(point_count * 3);
        let mut curves = Vec::with_capacity(point_count * 3);
        for channel in 0..3 {
            for (index, exposure) in film.data.log_exposure.iter().enumerate() {
                axes.push((exposure / gamma) as f32);
                curves.push((film.data.density_curves[index][channel] - minima[channel]) as f32);
            }
        }
        let development = Params {
            width: 0,
            height: 0,
            point_count: point_count as u32,
            flags: 0,
            matrix_donor: [[0.0; 4]; 3],
            density_max: [0.0; 4],
        };

        let scan_illuminant = standard_illuminant(&film.info.viewing_illuminant)?;
        let normalization = 1.0
            / scan_illuminant
                .iter()
                .enumerate()
                .map(|(index, value)| value * CMFS[index][1])
                .sum::<f64>();
        let spectrum = SpectrumParams {
            width: 0,
            height: 0,
            bands: 81,
            log_output: 1,
            normalization: normalization as f32,
            _pad0: 0.0,
            _pad1: 0.0,
            _pad2: 0.0,
        };

        let ill_xyz = illuminant_xyz(&scan_illuminant).map(|value| value / normalization);
        let ill_xy = xyz_to_xy(ill_xyz);
        let output_space = find_rgb_space(&parameters.io.output_color_space)?;
        let cat = if ill_xy == output_space.whitepoint {
            [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
        } else {
            chromatic_adaptation_matrix(ill_xy, output_space.whitepoint, "CAT02")?
        };
        let output_transfer = if parameters.io.output_cctf_encoding {
            supported_transfer_id(output_space.cctf_encoding, "output encoding")?
        } else {
            0
        };
        let output = OutputParams {
            width: 0,
            height: 0,
            flags: u32::from(ill_xy != output_space.whitepoint) | 2,
            _pad: 0,
            output_matrix: shader_matrix(output_space.matrix_xyz_to_rgb),
            cat_matrix: shader_matrix(cat),
            knee: [0.0; 4],
            cctf: [f32::from_bits(output_transfer), 0.0, 0.0, 0.0],
            rgb_to_xyz: shader_matrix([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]),
            oklab_m2_inverse: shader_matrix(mat_inv(&OKLAB_M2)),
            oklab_m1_inverse: shader_matrix(mat_inv(&OKLAB_M1)),
            lightness: [0.0; 4],
        };

        let exposure_multiplier = 2.0f64.powf(parameters.camera.exposure_compensation_ev) as f32;
        require_supported(
            exposure_multiplier.is_finite() && exposure_multiplier > 0.0,
            "camera exposure multiplier is outside the finite f32 range",
        )?;
        let channel_density: Vec<f32> = film
            .data
            .channel_density
            .iter()
            .flat_map(|row| row.iter().map(|value| *value as f32))
            .collect();
        let base_density: Vec<f32> = film
            .data
            .base_density
            .iter()
            .map(|value| *value as f32)
            .collect();
        let scan_illuminant_f32: Vec<f32> =
            scan_illuminant.iter().map(|value| *value as f32).collect();
        let response_weights: Vec<f32> = CMFS
            .iter()
            .flat_map(|cmf| cmf.map(|value| value as f32))
            .collect();

        Ok(Self {
            mallett: mallett_params,
            development,
            spectrum,
            output,
            exposure_multiplier,
            axes: upload_storage(context, &axes)?,
            curves: upload_storage(context, &curves)?,
            dir_curves_placeholder: upload_storage(context, &[0.0])?,
            channel_density: upload_storage(context, &channel_density)?,
            base_density: upload_storage(context, &base_density)?,
            illuminant: upload_storage(context, &scan_illuminant_f32)?,
            response_weights: upload_storage(context, &response_weights)?,
            cmax_placeholder: upload_storage(context, &[0.0])?,
        })
    }
}

impl PreparedReferenceSimulation {
    fn new(context: &GpuContext, parameters: RuntimePhotoParams) -> Result<Self> {
        let state = PreparedReferenceState::new(context, parameters)?;
        Ok(Self {
            state,
            forward: Kernel::new_conforming(context, "prepared-forward", FORWARD_SHADER, 3)?,
            exposure: Kernel::new_conforming(
                context,
                "prepared-exposure-log",
                PREPARED_EXPOSURE_SHADER,
                3,
            )?,
            development: Kernel::new_conforming(
                context,
                "prepared-development",
                DEVELOPMENT_SHADER,
                6,
            )?,
            spectrum: Kernel::new_conforming(context, "prepared-spectrum", SPECTRUM_SHADER, 7)?,
            output: Kernel::new_conforming(context, "prepared-output", OUTPUT_SHADER, 4)?,
        })
    }

    fn execute(&self, context: &GpuContext, input: &RgbImage) -> Result<PreparedReferenceOutput> {
        require_supported(
            input.width > 0 && input.height > 0 && input.data.iter().all(|v| v.is_finite()),
            "frames must be non-empty and finite",
        )?;
        let width = u32::try_from(input.width)
            .map_err(|_| unsupported("frame width exceeds u32 indexing"))?;
        let height = u32::try_from(input.height)
            .map_err(|_| unsupported("frame height exceeds u32 indexing"))?;
        let input_values: Vec<f32> = input.data.iter().map(|value| *value as f32).collect();
        let input_buffer = upload_storage(context, &input_values)?;
        let raw = frame_buffer(context, input.data.len())?;
        let log_film = frame_buffer(context, input.data.len())?;
        let cmy = frame_buffer(context, input.data.len())?;
        let log_xyz = frame_buffer(context, input.data.len())?;
        let output_rgb = frame_buffer(context, input.data.len())?;

        let mut mallett = self.state.mallett;
        mallett.width = width;
        mallett.height = height;
        let mallett_params = upload_params(context, &mallett)?;
        let exposure_params = upload_params(
            context,
            &PreparedExposureParams {
                width,
                height,
                exposure: [self.state.exposure_multiplier, 0.0, 0.0, 0.0],
                ..PreparedExposureParams::default()
            },
        )?;
        let mut development = self.state.development;
        development.width = width;
        development.height = height;
        let development_params = upload_params(context, &development)?;
        let mut spectrum = self.state.spectrum;
        spectrum.width = width;
        spectrum.height = height;
        let spectrum_params = upload_params(context, &spectrum)?;
        let mut output = self.state.output;
        output.width = width;
        output.height = height;
        let output_params = upload_params(context, &output)?;

        let mut graph = ComputeGraph::new(context, 5)?;
        graph.dispatch(
            &self.forward,
            &[&mallett_params, &input_buffer, &raw],
            input.width,
            input.height,
        )?;
        graph.dispatch(
            &self.exposure,
            &[&exposure_params, &raw, &log_film],
            input.width,
            input.height,
        )?;
        graph.dispatch(
            &self.development,
            &[
                &development_params,
                &log_film,
                &self.state.axes,
                &self.state.curves,
                &cmy,
                &self.state.dir_curves_placeholder,
            ],
            input.width,
            input.height,
        )?;
        graph.dispatch(
            &self.spectrum,
            &[
                &spectrum_params,
                &cmy,
                &self.state.channel_density,
                &self.state.base_density,
                &self.state.illuminant,
                &self.state.response_weights,
                &log_xyz,
            ],
            input.width,
            input.height,
        )?;
        graph.dispatch(
            &self.output,
            &[
                &output_params,
                &log_xyz,
                &output_rgb,
                &self.state.cmax_placeholder,
            ],
            input.width,
            input.height,
        )?;
        let execution = graph.finish()?;

        let mut samples = vec![0.0f32; input.data.len()];
        output_rgb.read_f32(&mut samples)?;
        let image = RgbImage::new(
            input.width,
            input.height,
            samples.into_iter().map(|value| value as f64).collect(),
        )?;
        Ok(PreparedReferenceOutput {
            image,
            execution,
            final_output_readbacks: 1,
            intermediate_readbacks: 0,
        })
    }
}

#[cfg(test)]
fn supported_params() -> RuntimePhotoParams {
    let mut parameters = init_params("kodak_portra_400", "kodak_portra_endura").unwrap();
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
    parameters.camera.exposure_compensation_ev = 0.0;
    parameters.camera.filter_uv = [0.0; 3];
    parameters.camera.filter_ir = [0.0; 3];
    parameters.settings.rgb_to_raw_method = "mallett2019".to_string();
    parameters.settings.apply_hanatos2025_adaptation_window = false;
    parameters.settings.apply_hanatos2025_adaptation_surface = false;
    parameters.settings.use_scanner_lut = false;
    parameters.debug.deactivate_spatial_effects = true;
    parameters.debug.deactivate_stochastic_effects = true;
    parameters.scanner.black_correction = false;
    parameters.scanner.white_correction = false;
    parameters.scanner.lens_blur = 0.0;
    parameters.scanner.unsharp_mask = [0.0, 0.0];
    parameters.film_render.dir_couplers.active = false;
    parameters.film_render.halation.boost_ev = 0.0;
    parameters.input_adjust = InputAdjustParams::default();
    spektrafilm::runtime::params_builder::digest_params(&parameters)
}

#[test]
fn prepared_pipeline_compiles_as_vulkan_11_spirv() {
    for (name, source) in [
        ("prepared-forward", FORWARD_SHADER),
        ("prepared-exposure-log", PREPARED_EXPOSURE_SHADER),
        ("prepared-development", DEVELOPMENT_SHADER),
        ("prepared-spectrum", SPECTRUM_SHADER),
        ("prepared-output", OUTPUT_SHADER),
    ] {
        let words = crate::context::compile_vulkan_11_conforming(source, name).unwrap();
        assert_eq!(words[0], 0x0723_0203, "{name}");
        assert_eq!(words[1] & 0xffff_0000, 0x0001_0000, "{name}");
        assert_eq!((words[1] >> 8) & 0xff, 3, "{name}");
    }
}

#[test]
fn prepared_negative_scan_matches_cpu_in_one_submission_and_one_final_readback() {
    let Some(context) = GpuContext::new() else {
        eprintln!("no Vulkan 1.1 compute adapter; skipping prepared simulation test");
        return;
    };
    let input = RgbImage::new(
        6,
        2,
        vec![
            -0.04, 0.0, 0.02, // negative / zero exposure
            0.0, 0.0, 0.0, // exact zero
            0.184, 0.184, 0.184, // middle gray
            1e-8, 1e-8, 1e-8, // toe
            0.0145, 0.18, 0.9, // saturated blue
            0.95, 0.02, 0.04, // saturated red
            1.8, 1.2, 2.4, // HDR neutral-ish
            4.0, 0.3, 0.02, // HDR highlight
            0.02, 1.5, -0.1, // outside sRGB after colour conversion
            -0.2, 0.4, 1.2, // mixed negative and HDR
            0.7, 0.11, 0.25, 2.0, -0.05, 0.6,
        ],
    )
    .unwrap();

    for output_space in ["sRGB", "ProPhoto RGB"] {
        let mut parameters = supported_params();
        parameters.io.output_color_space = output_space.to_string();
        PreparedReferenceState::validate(&parameters).unwrap();
        let prepared = PreparedReferenceSimulation::new(&context, parameters.clone()).unwrap();
        let actual = prepared.execute(&context, &input).unwrap();

        // This CPU simulator is a separate test oracle. It is never called by
        // PreparedReferenceState or PreparedReferenceSimulation.
        let expected = Simulator::new(parameters)
            .unwrap()
            .process_preprocessed(&input)
            .unwrap();
        assert_eq!(actual.execution.frame_submissions, 1);
        assert_eq!(actual.execution.operations, 5);
        assert_eq!(actual.execution.dispatches, 5);
        assert_eq!(actual.execution.copies, 0);
        assert_eq!(actual.final_output_readbacks, 1);
        assert_eq!(actual.intermediate_readbacks, 0);
        assert_eq!(actual.image.data.len(), expected.data.len());
        assert!(actual.image.data.iter().all(|value| value.is_finite()));

        let mut max_abs = 0.0f64;
        for (index, (actual, expected)) in actual
            .image
            .data
            .iter()
            .zip(expected.data.iter())
            .enumerate()
        {
            assert!(expected.is_finite(), "oracle sample {index} is non-finite");
            max_abs = max_abs.max((actual - expected).abs());
        }
        println!("prepared {output_space} scan: max_abs={max_abs:.9e}");
        assert!(
            max_abs <= 2e-4,
            "{output_space}: max_abs={max_abs} exceeds 2e-4"
        );
    }
}

#[test]
fn prepared_rejects_printing_hanatos_and_cpu_preprocessing() {
    fn assert_unsupported(parameters: RuntimePhotoParams, needle: &str) {
        let error = PreparedReferenceState::validate(&parameters).unwrap_err();
        match error {
            Error::Unsupported(message) => assert!(
                message.contains(needle),
                "expected {needle:?} in {message:?}"
            ),
            other => panic!("expected unsupported error, got {other:?}"),
        }
    }

    let mut parameters = supported_params();
    parameters.io.scan_film = false;
    assert_unsupported(parameters, "requires printing");

    let mut parameters = supported_params();
    parameters.settings.rgb_to_raw_method = "hanatos2025".to_string();
    assert_unsupported(parameters, "Hanatos");

    let mut parameters = supported_params();
    parameters.camera.auto_exposure = true;
    assert_unsupported(parameters, "CPU preprocessing");

    let mut parameters = supported_params();
    parameters.io.crop = true;
    assert_unsupported(parameters, "CPU preprocessing");

    let mut parameters = supported_params();
    parameters.io.upscale_factor = 2.0;
    assert_unsupported(parameters, "CPU preprocessing");

    let mut parameters = supported_params();
    parameters.settings.use_scanner_lut = true;
    assert_unsupported(parameters, "PCHIP");

    let mut parameters = supported_params();
    parameters.film_render.dir_couplers.active = true;
    assert_unsupported(parameters, "DIR couplers");
}
