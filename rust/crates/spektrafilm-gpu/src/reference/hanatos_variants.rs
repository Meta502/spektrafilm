//! Differential coverage for the Hanatos branches excluded by the baseline
//! packages: xy-warped poly4 surfaces, source-spectrum Gaussian blur and
//! logiflex8 windows. Setup, correction tables, spectral filtering, TC
//! contraction, optional IO remapping and forward recovery execute on the GPU.
//!
//! The Rust reference utility currently selects direct `poly4` only. The
//! explicit `eval_poly4_warp_log_exposure_surface` oracle below therefore
//! follows the active Python helper literally (quad2tri -> radial xy Mobius
//! warp -> tri2quad -> polynomial); it does not reuse or strengthen that
//! unwarped fallback. All other oracles use the active Rust/Python-consistent
//! `compute_hanatos2025_tc_lut` implementation.

use super::*;

const VARIANT_SIZE: usize = 192;
const VARIANT_BANDS: usize = 81;
const VARIANT_PIXELS: usize = VARIANT_SIZE * VARIANT_SIZE;
const CMAX_CELLS: usize = 64 * 720;

const SETUP_SHADER: &str = concat!(
    include_str!("hanatos_variants_common.wgsl"),
    "\n",
    include_str!("hanatos_variants_setup.wgsl")
);
const BLUR_SETUP_SHADER: &str = concat!(
    include_str!("hanatos_variants_common.wgsl"),
    "\n",
    include_str!("hanatos_variants_blur_setup.wgsl")
);
const BLUR_SHADER: &str = concat!(
    include_str!("hanatos_variants_common.wgsl"),
    "\n",
    include_str!("hanatos_variants_blur.wgsl")
);
const SURFACE_SHADER: &str = concat!(
    include_str!("hanatos_variants_common.wgsl"),
    "\n",
    include_str!("hanatos_variants_surface.wgsl")
);
const TABLE_SHADER: &str = concat!(
    include_str!("hanatos_variants_common.wgsl"),
    "\n",
    include_str!("hanatos_variants_table.wgsl")
);
const WINDOW_SHADER: &str = concat!(
    include_str!("hanatos_variants_common.wgsl"),
    "\n",
    include_str!("hanatos_variants_window.wgsl")
);
const REMAP_SHADER: &str = concat!(
    include_str!("oklab.wgsl"),
    "\n",
    include_str!("hanatos_io_remap.wgsl")
);
const CMAX_SHADER: &str = concat!(
    include_str!("oklab.wgsl"),
    "\n",
    include_str!("hanatos_io_cmax.wgsl")
);
const FORWARD_SHADER: &str = concat!(
    include_str!("numeric.wgsl"),
    "\n",
    include_str!("transfer.wgsl"),
    "\n",
    include_str!("hanatos_forward.wgsl")
);

const ERF4: u32 = 0;
const LOGIFLEX8: u32 = 1;
const SURFACE_OFF: u32 = 0;
const POLY4: u32 = 1;
const POLY4_WARP_XY: u32 = 2;

#[repr(C)]
#[derive(Clone, Copy, Default, bytemuck::Pod, bytemuck::Zeroable)]
struct VariantBuildParams {
    size: u32,
    bands: u32,
    apply_window: u32,
    window_model: u32,
    surface_model: u32,
    blur_radius: u32,
    reserved: [u32; 2],
    window_uv: [f32; 4],
    window_flex: [f32; 4],
    surface_center: [f32; 4],
    blur: [f32; 4],
    surface_coefficients: [[f32; 4]; 12],
}

const _: () = assert!(std::mem::size_of::<VariantBuildParams>() == 288);

#[repr(C)]
#[derive(Clone, Copy, Default, bytemuck::Pod, bytemuck::Zeroable)]
struct VariantForwardParams {
    width: u32,
    height: u32,
    cctf: u32,
    pad: u32,
    rgb_to_xyz: [[f32; 4]; 3],
    cat16: [[f32; 4]; 3],
}

#[repr(C)]
#[derive(Clone, Copy, Default, bytemuck::Pod, bytemuck::Zeroable)]
struct VariantRemapParams {
    size: u32,
    algorithm: u32,
    locus_count: u32,
    pad: u32,
    knee: [f32; 4],
    reference_xy: [f32; 4],
    m2_inverse: [[f32; 4]; 3],
    m1_inverse: [[f32; 4]; 3],
}

const _: () = assert!(std::mem::size_of::<VariantRemapParams>() == 144);

fn checked_model_ids(window: u32, surface: u32) -> Result<(), String> {
    if window != ERF4 && window != LOGIFLEX8 {
        return Err(format!(
            "unsupported Hanatos adaptation window model {window}"
        ));
    }
    if surface != SURFACE_OFF && surface != POLY4 && surface != POLY4_WARP_XY {
        return Err(format!(
            "unsupported Hanatos exposure surface model {surface}"
        ));
    }
    Ok(())
}

fn selected_window_model(window: &[f64]) -> u32 {
    if window.len() >= 8 {
        LOGIFLEX8
    } else {
        ERF4
    }
}

fn selected_surface_model(photo: &spektrafilm::RuntimePhotoParams) -> u32 {
    if !photo.settings.apply_hanatos2025_adaptation_surface {
        SURFACE_OFF
    } else if photo
        .film
        .data
        .hanatos2025_adaptation_surface_params
        .iter()
        .any(|row| row.len() > 15)
    {
        POLY4_WARP_XY
    } else {
        POLY4
    }
}

fn pack_window(params: &[f64]) -> ([f32; 4], [f32; 4]) {
    let p = |index: usize, default: f64| params.get(index).copied().unwrap_or(default);
    let base = [p(0, 0.0), p(1, 1.0), p(2, 780.0), p(3, 1.0)];
    let flex = [p(4, base[0]), p(5, base[2]), p(6, 1.0), p(7, 1.0)];
    // The same defaults are packed for erf4, although only logiflex8 consumes
    // them. This makes sparse-profile decoding explicit and independent of shader state.
    (
        base.map(|value| value as f32),
        flex.map(|value| value as f32),
    )
}

fn actual_stock() -> spektrafilm::RuntimePhotoParams {
    init_params("kodak_portra_400", "kodak_portra_endura").unwrap()
}

fn linear_sensitivity(photo: &spektrafilm::RuntimePhotoParams) -> Vec<Vec<f64>> {
    assert_eq!(photo.film.data.log_sensitivity.len(), VARIANT_BANDS);
    photo
        .film
        .data
        .log_sensitivity
        .iter()
        .map(|row| {
            assert_eq!(row.len(), 3);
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
        .collect()
}

fn source_spectra() -> Vec<f32> {
    assert_eq!(
        spektrafilm::generated_data::HANATOS_SPECTRA_LUT_DIMS,
        [VARIANT_SIZE, VARIANT_SIZE, VARIANT_BANDS]
    );
    spektrafilm::generated_data::HANATOS_SPECTRA_LUT_F32
        .as_chunks::<4>()
        .0
        .iter()
        .map(|bytes| f32::from_le_bytes(*bytes))
        .collect()
}

fn reference_illuminant(photo: &spektrafilm::RuntimePhotoParams) -> [f64; VARIANT_BANDS] {
    standard_illuminant(&photo.film.info.reference_illuminant).unwrap()
}

fn reference_xy(photo: &spektrafilm::RuntimePhotoParams) -> [f64; 2] {
    spektrafilm::color::illuminant_xy_from_spectrum(&reference_illuminant(photo))
}

fn build_params(photo: &spektrafilm::RuntimePhotoParams) -> VariantBuildParams {
    let window_model = selected_window_model(&photo.film.data.hanatos2025_adaptation_window_params);
    let surface_model = selected_surface_model(photo);
    checked_model_ids(window_model, surface_model).unwrap();
    let (window_uv, window_flex) =
        pack_window(&photo.film.data.hanatos2025_adaptation_window_params);
    let reference = reference_xy(photo);
    let center = spektrafilm::util::spectral_upsampling::tri2quad(reference);
    let mut coefficients = [0.0f32; 48];
    for channel in 0..3 {
        for index in 0..16 {
            coefficients[channel * 16 + index] = photo
                .film
                .data
                .hanatos2025_adaptation_surface_params
                .get(channel)
                .and_then(|row| row.get(index))
                .copied()
                .unwrap_or(0.0) as f32;
        }
    }
    let sigma = photo.settings.spectral_gaussian_blur;
    let blur_radius = if sigma > 0.0 {
        (4.0 * sigma + 0.5) as usize
    } else {
        0
    };
    VariantBuildParams {
        size: VARIANT_SIZE as u32,
        bands: VARIANT_BANDS as u32,
        apply_window: u32::from(photo.settings.apply_hanatos2025_adaptation_window),
        window_model,
        surface_model,
        blur_radius: blur_radius as u32,
        reserved: [0; 2],
        window_uv,
        window_flex,
        surface_center: [
            center[0] as f32,
            center[1] as f32,
            reference[0] as f32,
            reference[1] as f32,
        ],
        blur: [sigma as f32, 0.0, 0.0, 0.0],
        surface_coefficients: coefficients.as_chunks::<4>().0.to_vec().try_into().unwrap(),
    }
}

fn pack_sensitivity(sensitivity: &[Vec<f64>]) -> Vec<f32> {
    sensitivity
        .iter()
        .flat_map(|row| row.iter().map(|value| *value as f32))
        .collect()
}

fn algorithm_id(spec: &spektrafilm::InputGamutCompressSpec) -> Result<u32, String> {
    match spec.algorithm.as_str() {
        "xy" => Ok(0),
        "oklch" => Ok(1),
        other => Err(format!("unsupported input-gamut algorithm {other:?}")),
    }
}

fn remap_params(
    photo: &spektrafilm::RuntimePhotoParams,
    locus_count: usize,
) -> Result<VariantRemapParams, String> {
    let spec = &photo.io.input_gamut_compress;
    Ok(VariantRemapParams {
        size: VARIANT_SIZE as u32,
        algorithm: algorithm_id(spec)?,
        locus_count: locus_count as u32,
        pad: 0,
        knee: [
            spec.knee[0] as f32,
            spec.knee[1] as f32,
            spec.knee[2] as f32,
            0.0,
        ],
        reference_xy: {
            let xy = reference_xy(photo);
            [xy[0] as f32, xy[1] as f32, 0.0, 0.0]
        },
        m2_inverse: shader_matrix(mat_inv(&OKLAB_M2)),
        m1_inverse: shader_matrix(mat_inv(&OKLAB_M1)),
    })
}

fn spectral_locus() -> Vec<[f64; 2]> {
    let points = spektrafilm::color::spectral_locus_xy();
    assert_eq!(points.first(), points.last());
    assert!(points.len() >= 4);
    points
}

fn read_f32(buffer: &GpuBuffer, len: usize) -> Vec<f32> {
    let mut result = vec![0.0; len];
    buffer.read_f32(&mut result).unwrap();
    result
}

struct PipelineOutput {
    table: Vec<f32>,
    correction: Option<Vec<f32>>,
    raw: Option<Vec<f32>>,
    operations: usize,
}

fn gpu_pipeline(
    context: &GpuContext,
    photo: &spektrafilm::RuntimePhotoParams,
    sensitivity: &[Vec<f64>],
    input: Option<&RgbImage>,
    apply_io_remap: bool,
) -> PipelineOutput {
    let values = build_params(photo);
    let blurred = values.blur[0] > 0.0;
    let surface = values.surface_model != SURFACE_OFF;
    if apply_io_remap {
        assert!(input.is_some());
        assert!(photo.io.input_gamut_compress.active);
    }

    let setup = Kernel::new_conforming(context, "reference-hanatos-variant-setup", SETUP_SHADER, 4)
        .unwrap();
    let table = Kernel::new_conforming(context, "reference-hanatos-variant-table", TABLE_SHADER, 5)
        .unwrap();
    let blur_setup = blurred.then(|| {
        Kernel::new_conforming(
            context,
            "reference-hanatos-variant-blur-setup",
            BLUR_SETUP_SHADER,
            2,
        )
        .unwrap()
    });
    let blur = blurred.then(|| {
        Kernel::new_conforming(context, "reference-hanatos-variant-blur", BLUR_SHADER, 4).unwrap()
    });
    let surface_kernel = surface.then(|| {
        Kernel::new_conforming(
            context,
            "reference-hanatos-variant-surface",
            SURFACE_SHADER,
            2,
        )
        .unwrap()
    });

    let build = params(context, &values);
    let source_values = source_spectra();
    let source = storage(context, &source_values);
    let blurred_source = storage(
        context,
        &vec![0.0; if blurred { source_values.len() } else { 1 }],
    );
    let gaussian_kernel = storage(
        context,
        &vec![
            0.0;
            if blurred {
                2 * values.blur_radius as usize + 1
            } else {
                1
            }
        ],
    );
    let prepared = storage(context, &vec![0.0; VARIANT_BANDS * 3]);
    let correction = storage(
        context,
        &vec![0.0; if surface { VARIANT_PIXELS * 3 } else { 1 }],
    );
    let original = storage(context, &vec![0.0; VARIANT_PIXELS * 3]);
    let sensor = storage(context, &pack_sensitivity(sensitivity));
    let illuminant = storage(
        context,
        &reference_illuminant(photo)
            .iter()
            .map(|value| *value as f32)
            .collect::<Vec<_>>(),
    );
    let table_input = if blurred { &blurred_source } else { &source };

    let mut graph = ComputeGraph::new(context, 32).unwrap();
    // ComputeGraph retains buffer allocations; pipelines remain owned here for
    // the whole submission, including conditionally constructed IO kernels.
    let mut scoped_kernels = Vec::new();
    graph
        .dispatch(
            &setup,
            &[&build, &sensor, &illuminant, &prepared],
            VARIANT_BANDS,
            1,
        )
        .unwrap();
    if let (Some(kernel), Some(filter)) = (blur_setup.as_ref(), blur.as_ref()) {
        graph
            .dispatch(
                kernel,
                &[&build, &gaussian_kernel],
                2 * values.blur_radius as usize + 1,
                1,
            )
            .unwrap();
        graph
            .dispatch(
                filter,
                &[&build, &source, &gaussian_kernel, &blurred_source],
                VARIANT_PIXELS,
                VARIANT_BANDS,
            )
            .unwrap();
    }
    if let Some(kernel) = surface_kernel.as_ref() {
        graph
            .dispatch(kernel, &[&build, &correction], VARIANT_SIZE, VARIANT_SIZE)
            .unwrap();
    }
    graph
        .dispatch(
            &table,
            &[&build, table_input, &prepared, &correction, &original],
            VARIANT_SIZE,
            VARIANT_SIZE,
        )
        .unwrap();

    let remapped = storage(
        context,
        &vec![
            0.0;
            if apply_io_remap {
                VARIANT_PIXELS * 3
            } else {
                1
            }
        ],
    );
    if apply_io_remap {
        let remap_values = remap_params(photo, spectral_locus().len()).unwrap();
        let remap =
            Kernel::new_conforming(context, "reference-hanatos-variant-remap", REMAP_SHADER, 5)
                .unwrap();
        let points = spectral_locus();
        let packed_locus: Vec<f32> = points
            .iter()
            .flat_map(|point| [point[0] as f32, point[1] as f32])
            .collect();
        let locus = storage(context, &packed_locus);
        let (lower, upper) = if remap_values.algorithm == 1 {
            (
                storage(context, &vec![0.0; CMAX_CELLS]),
                storage(context, &vec![0.5; CMAX_CELLS]),
            )
        } else {
            (storage(context, &[0.0]), storage(context, &[0.0]))
        };
        let remap_build = params(context, &remap_values);
        if remap_values.algorithm == 1 {
            let cmax =
                Kernel::new_conforming(context, "reference-hanatos-variant-cmax", CMAX_SHADER, 4)
                    .unwrap();
            for _ in 0..18 {
                graph
                    .dispatch(&cmax, &[&remap_build, &locus, &lower, &upper], 720, 64)
                    .unwrap();
            }
            scoped_kernels.push(cmax);
        }
        graph
            .dispatch(
                &remap,
                &[&remap_build, &original, &remapped, &locus, &lower],
                VARIANT_SIZE,
                VARIANT_SIZE,
            )
            .unwrap();
        scoped_kernels.push(remap);
    }

    let final_table = if apply_io_remap { &remapped } else { &original };
    let mut raw_buffer = None;
    if let Some(input) = input {
        let input_space = find_rgb_space(&photo.io.input_color_space).unwrap();
        let reference = reference_xy(photo);
        let cat16 = if reference == input_space.whitepoint {
            [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
        } else {
            chromatic_adaptation_matrix(input_space.whitepoint, reference, "CAT16").unwrap()
        };
        let decoding = if photo.io.input_cctf_decoding {
            input_space.cctf_decoding
        } else {
            None
        };
        let forward_values = params(
            context,
            &VariantForwardParams {
                width: input.width as u32,
                height: input.height as u32,
                cctf: cctf_id(decoding),
                pad: 0,
                rgb_to_xyz: shader_matrix(input_space.matrix_rgb_to_xyz),
                cat16: shader_matrix(cat16),
            },
        );
        let forward = Kernel::new_conforming(
            context,
            "reference-hanatos-variant-forward",
            FORWARD_SHADER,
            4,
        )
        .unwrap();
        let input_values: Vec<f32> = input.data.iter().map(|value| *value as f32).collect();
        let input_buffer = storage(context, &input_values);
        let raw = storage(context, &vec![0.0; input_values.len()]);
        graph
            .dispatch(
                &forward,
                &[&forward_values, &input_buffer, final_table, &raw],
                input.width,
                input.height,
            )
            .unwrap();
        scoped_kernels.push(forward);
        raw_buffer = Some(raw);
    }
    let operations = graph.operation_count();
    let report = graph.finish().unwrap();
    assert_eq!(report.frame_submissions, 1);
    assert_eq!(report.operations, operations);
    assert_eq!(report.copies, 0);

    PipelineOutput {
        table: read_f32(final_table, VARIANT_PIXELS * 3),
        correction: (surface && input.is_none()).then(|| read_f32(&correction, VARIANT_PIXELS * 3)),
        raw: raw_buffer.map(|buffer| read_f32(&buffer, input.unwrap().data.len())),
        operations,
    }
}

fn adaptation(
    photo: &spektrafilm::RuntimePhotoParams,
    include_warp: bool,
) -> spektrafilm::util::spectral_upsampling::HanatosAdaptation {
    let mut adaptation = spektrafilm::util::spectral_upsampling::HanatosAdaptation::from_profile(
        &photo.film.data,
        &photo.film.info.reference_illuminant,
    );
    adaptation.apply_window = photo.settings.apply_hanatos2025_adaptation_window;
    adaptation.apply_surface = photo.settings.apply_hanatos2025_adaptation_surface && !include_warp;
    adaptation.spectral_gaussian_blur = photo.settings.spectral_gaussian_blur;
    adaptation
}

fn poly2d_deg4(tc: [f64; 2], params: &[f64], center: [f64; 2]) -> f64 {
    let x = tc[0] - center[0];
    let y = tc[1] - center[1];
    let x2 = x * x;
    let y2 = y * y;
    let x3 = x2 * x;
    let y3 = y2 * y;
    let c = |index: usize| params.get(index).copied().unwrap_or(0.0);
    c(1) * x
        + c(2) * y
        + c(3) * x2
        + c(4) * y2
        + c(5) * x * y
        + c(6) * x3
        + c(7) * y3
        + c(8) * x2 * y
        + c(9) * x * y2
        + c(10) * x2 * x2
        + c(11) * y2 * y2
        + c(12) * x3 * y
        + c(13) * x2 * y2
        + c(14) * x * y3
}

/// Literal f64 port of Python `eval_poly4_warp_log_exposure_surface`.
fn eval_poly4_warp_log_exposure_surface(params: &[Vec<f64>], illuminant_xy: [f64; 2]) -> Vec<f64> {
    let center = spektrafilm::util::spectral_upsampling::tri2quad(illuminant_xy);
    let mut output = vec![0.0; VARIANT_PIXELS * 3];
    for channel in 0..3 {
        let polynomial = params.get(channel).cloned().unwrap_or_default();
        let alpha = polynomial.get(15).copied().unwrap_or(0.0);
        for i in 0..VARIANT_SIZE {
            for j in 0..VARIANT_SIZE {
                let tc = [
                    i as f64 / (VARIANT_SIZE - 1) as f64,
                    j as f64 / (VARIANT_SIZE - 1) as f64,
                ];
                let xy = spektrafilm::util::spectral_upsampling::quad2tri(tc);
                let delta = [xy[0] - illuminant_xy[0], xy[1] - illuminant_xy[1]];
                let distance = (delta[0] * delta[0] + delta[1] * delta[1]).sqrt();
                let scale = 1.0 / (1.0 + alpha * distance);
                let warped = [
                    illuminant_xy[0] + delta[0] * scale,
                    illuminant_xy[1] + delta[1] * scale,
                ];
                let warped_tc = spektrafilm::util::spectral_upsampling::tri2quad(warped);
                let raw = poly2d_deg4(warped_tc, &polynomial, center);
                output[(i * VARIANT_SIZE + j) * 3 + channel] =
                    raw / (1.0 + (raw / 2.0).powi(2)).sqrt();
            }
        }
    }
    output
}

fn expected_table(photo: &spektrafilm::RuntimePhotoParams, sensitivity: &[Vec<f64>]) -> Vec<f64> {
    let warp = selected_surface_model(photo) == POLY4_WARP_XY;
    let mut table = spektrafilm::util::spectral_upsampling::compute_hanatos2025_tc_lut(
        sensitivity,
        &adaptation(photo, warp),
        None,
    )
    .unwrap();
    if warp {
        let correction = eval_poly4_warp_log_exposure_surface(
            &photo.film.data.hanatos2025_adaptation_surface_params,
            reference_xy(photo),
        );
        for (value, correction) in table.iter_mut().zip(correction) {
            *value *= 2.0f64.powf(correction);
        }
    }
    table
}

fn assert_close(label: &str, actual: &[f32], expected: &[f64], tolerance: f64) -> f64 {
    assert_eq!(actual.len(), expected.len(), "{label}");
    assert!(actual.iter().all(|value| value.is_finite()), "{label}");
    let mut maximum = 0.0f64;
    let mut worst = 0usize;
    for (index, (actual, expected)) in actual.iter().zip(expected).enumerate() {
        let error = (*actual as f64 - expected).abs();
        if error > maximum {
            maximum = error;
            worst = index;
        }
    }
    assert!(
        maximum <= tolerance,
        "{label}: max_abs={maximum} at {worst}; expected {}, got {}",
        expected[worst],
        actual[worst]
    );
    maximum
}

fn max_delta(left: &[f32], right: &[f32]) -> f64 {
    left.iter()
        .zip(right)
        .map(|(left, right)| (*left as f64 - *right as f64).abs())
        .fold(0.0, f64::max)
}

fn non_stock_warp_surface(photo: &mut spektrafilm::RuntimePhotoParams) {
    assert!(photo
        .film
        .data
        .hanatos2025_adaptation_surface_params
        .iter()
        .all(|row| row.len() == 15));
    for (channel, row) in photo
        .film
        .data
        .hanatos2025_adaptation_surface_params
        .iter_mut()
        .enumerate()
    {
        row[1] *= 1.07 + channel as f64 * 0.03;
        row[5] -= 0.19 * channel as f64;
        row.push([1.35, 0.62, 2.1][channel]);
    }
    photo.settings.apply_hanatos2025_adaptation_surface = true;
}

fn non_stock_logiflex(photo: &mut spektrafilm::RuntimePhotoParams) {
    photo.film.data.hanatos2025_adaptation_window_params =
        vec![409.0, 17.3, 681.0, 48.2, 427.0, 653.0, 0.63, 1.7];
    photo.settings.apply_hanatos2025_adaptation_window = true;
}

fn locked_logistic_rising(wavelength: f64, mu: f64, sigma: f64, nu: f64) -> f64 {
    let nu = nu.max(1e-5);
    let slope = 1.0 / (sigma * (2.0 * std::f64::consts::PI).sqrt());
    let k = 2.0 * nu * slope / (1.0 - 2.0f64.powf(-nu));
    let exponent = (-k * (wavelength - mu)).clamp(-500.0, 500.0);
    let nu_log2 = nu * std::f64::consts::LN_2;
    let log_q = if nu_log2 > 50.0 {
        nu_log2 + (-(-nu_log2).exp()).ln_1p()
    } else {
        nu_log2.exp_m1().ln()
    };
    let z = log_q + exponent;
    let m = z.max(0.0);
    let log_denom = m + ((-m).exp() + (z - m).exp()).ln();
    (-log_denom / nu).exp()
}

fn expected_logiflex8_window(params: &[f64]) -> Vec<f64> {
    let p = |index: usize, default: f64| params.get(index).copied().unwrap_or(default);
    let base = [p(0, 0.0), p(1, 1.0), p(2, 780.0), p(3, 1.0)];
    let flex = [p(4, base[0]), p(5, base[2]), p(6, 1.0), p(7, 1.0)];
    let mut output = Vec::with_capacity(VARIANT_BANDS * 3);
    for band in 0..VARIANT_BANDS {
        let wavelength = 380.0 + 5.0 * band as f64;
        for channel in 0..3 {
            let c_uv = if channel == 2 { flex[0] } else { base[0] };
            let c_ir = if channel == 0 { flex[1] } else { base[2] };
            let uv = locked_logistic_rising(wavelength, c_uv, base[1], flex[2]);
            let ir = 1.0 - locked_logistic_rising(wavelength, c_ir, base[3], flex[3]);
            output.push(uv * ir);
        }
    }
    output
}

fn gpu_window(context: &GpuContext, photo: &spektrafilm::RuntimePhotoParams) -> Vec<f32> {
    let kernel = Kernel::new_conforming(
        context,
        "reference-hanatos-variant-window",
        WINDOW_SHADER,
        2,
    )
    .unwrap();
    let build = params(context, &build_params(photo));
    let output = storage(context, &vec![0.0; VARIANT_BANDS * 3]);
    let mut graph = ComputeGraph::new(context, 1).unwrap();
    graph
        .dispatch(&kernel, &[&build, &output], VARIANT_BANDS, 1)
        .unwrap();
    graph.finish().unwrap();
    read_f32(&output, VARIANT_BANDS * 3)
}

fn challenge_image() -> RgbImage {
    let pixels = [
        [0.184, 0.184, 0.184],
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [2.0, -0.35, 0.1],
        [-0.4, 1.5, -0.25],
        [1.5, 1.5, -0.5],
        [5.0, -3.0, 2.0],
        [-2.0, 0.5, 3.0],
        [0.75, 0.25, 0.05],
        [0.02, 0.9, 0.4],
        [1.2, 0.7, -0.1],
        [0.1, -0.1, 1.4],
        [0.5, 0.5, 0.5],
        [0.01, 0.02, 0.03],
        [0.9, 0.1, 0.2],
        [0.05, 0.4, 0.8],
        [0.7, 0.2, 0.9],
        [1.4, 0.2, 0.3],
        [0.3, 1.7, 0.1],
        [0.2, 0.1, 1.8],
        [0.4, 0.3, 0.2],
        [f64::NAN, 0.25, 0.5],
    ];
    RgbImage::new(8, 3, pixels.concat()).unwrap()
}

#[test]
fn variant_shaders_compile_as_vulkan_11_spirv() {
    for (name, shader) in [
        ("hanatos-variants-setup", SETUP_SHADER),
        ("hanatos-variants-blur-setup", BLUR_SETUP_SHADER),
        ("hanatos-variants-blur", BLUR_SHADER),
        ("hanatos-variants-surface", SURFACE_SHADER),
        ("hanatos-variants-table", TABLE_SHADER),
        ("hanatos-variants-window", WINDOW_SHADER),
        ("hanatos-variants-remap", REMAP_SHADER),
        ("hanatos-variants-cmax", CMAX_SHADER),
        ("hanatos-variants-forward", FORWARD_SHADER),
    ] {
        let words = crate::context::compile_vulkan_11_conforming(shader, name).unwrap();
        assert_eq!(words[0], 0x0723_0203);
        assert_eq!(words[1] & 0xffff_0000, 0x0001_0000);
        assert_eq!((words[1] >> 8) & 0xff, 3);
    }
}

#[test]
fn model_selection_and_sparse_defaults_never_fall_through() {
    checked_model_ids(ERF4, SURFACE_OFF).unwrap();
    checked_model_ids(LOGIFLEX8, POLY4_WARP_XY).unwrap();
    assert!(checked_model_ids(2, POLY4)
        .unwrap_err()
        .contains("window model"));
    assert!(checked_model_ids(ERF4, 3)
        .unwrap_err()
        .contains("surface model"));
    assert!(algorithm_id(&spektrafilm::InputGamutCompressSpec {
        active: true,
        algorithm: "not-a-remap".into(),
        knee: [0.0, 1.0, 6.0],
    })
    .unwrap_err()
    .contains("unsupported"));

    let (base, flex) = pack_window(&[]);
    assert_eq!(base, [0.0, 1.0, 780.0, 1.0]);
    assert_eq!(flex, [0.0, 780.0, 1.0, 1.0]);
    let (base, flex) = pack_window(&[410.0, 20.0, 690.0, 50.0]);
    assert_eq!(base, [410.0, 20.0, 690.0, 50.0]);
    assert_eq!(flex, [410.0, 690.0, 1.0, 1.0]);
    assert_eq!(selected_window_model(&[0.0; 4]), ERF4);
    assert_eq!(selected_window_model(&[0.0; 8]), LOGIFLEX8);

    let mut photo = actual_stock();
    assert_eq!(selected_surface_model(&photo), SURFACE_OFF);
    photo.settings.apply_hanatos2025_adaptation_surface = true;
    assert_eq!(selected_surface_model(&photo), POLY4);
    photo.film.data.hanatos2025_adaptation_surface_params[0].push(1.0);
    assert_eq!(selected_surface_model(&photo), POLY4_WARP_XY);
}

#[test]
fn poly4_warp_xy_surface_and_tc_match_python_formula() {
    let Some(context) = GpuContext::new() else {
        eprintln!("no Vulkan 1.1 compute adapter; skipping Hanatos warp test");
        return;
    };
    let mut photo = actual_stock();
    photo.io.input_gamut_compress.active = false;
    non_stock_warp_surface(&mut photo);
    let sensitivity = linear_sensitivity(&photo);
    let expected = expected_table(&photo, &sensitivity);
    let expected_correction = eval_poly4_warp_log_exposure_surface(
        &photo.film.data.hanatos2025_adaptation_surface_params,
        reference_xy(&photo),
    );
    let output = gpu_pipeline(&context, &photo, &sensitivity, None, false);
    let correction_error = assert_close(
        "poly4_warp_xy log-exposure correction",
        output.correction.as_deref().unwrap(),
        &expected_correction,
        3e-6,
    );
    let table_error = assert_close("poly4_warp_xy TC", &output.table, &expected, 3e-5);

    let mut unwarped = photo.clone();
    for row in &mut unwarped.film.data.hanatos2025_adaptation_surface_params {
        row.pop();
    }
    let direct_expected = expected_table(&unwarped, &sensitivity);
    let unwarped = gpu_pipeline(&context, &unwarped, &sensitivity, None, false);
    let direct_error = assert_close(
        "direct poly4 control TC",
        &unwarped.table,
        &direct_expected,
        3e-5,
    );
    let impact = max_delta(&output.table, &unwarped.table);
    assert!(
        impact > 1e-3,
        "warp correction was hidden by TC assertions: {impact}"
    );
    eprintln!(
        "poly4_warp_xy: ops={}, correction max_abs={correction_error:.9e}, TC max_abs={table_error:.9e}, direct control max_abs={direct_error:.9e}, Δwarp TC={impact:.9e}",
        output.operations
    );
}

#[test]
fn spectral_gaussian_blur_precedes_tc_and_zero_is_unblurred_baseline() {
    let Some(context) = GpuContext::new() else {
        eprintln!("no Vulkan 1.1 compute adapter; skipping Hanatos spectral blur test");
        return;
    };
    let mut photo = actual_stock();
    photo.io.input_gamut_compress.active = false;
    photo.settings.apply_hanatos2025_adaptation_surface = false;
    photo.settings.spectral_gaussian_blur = 0.0;
    let sensitivity = linear_sensitivity(&photo);

    let baseline = gpu_pipeline(&context, &photo, &sensitivity, None, false);
    assert!(baseline.correction.is_none());
    let baseline_expected = expected_table(&photo, &sensitivity);
    let off_error = assert_close(
        "blur=0 baseline TC",
        &baseline.table,
        &baseline_expected,
        3e-5,
    );

    // Deliberately nonintegral: scipy/Rust radius=int(4*sigma+0.5)=9. Sigma is
    // in source-band units as in both runtimes; no additional nm conversion or
    // re-normalization after TC is permitted.
    photo.settings.spectral_gaussian_blur = 2.35;
    let blurred = gpu_pipeline(&context, &photo, &sensitivity, None, false);
    let blurred_expected = expected_table(&photo, &sensitivity);
    let on_error = assert_close("blur=2.35 TC", &blurred.table, &blurred_expected, 3e-5);
    let impact = max_delta(&blurred.table, &baseline.table);
    assert!(
        impact > 1e-3,
        "source-spectrum blur had no measurable effect: {impact}"
    );
    assert_eq!(baseline.operations + 2, blurred.operations);
    eprintln!(
        "spectral blur: off TC max_abs={off_error:.9e}, on TC max_abs={on_error:.9e}, Δblur TC={impact:.9e}, ops {} -> {}",
        baseline.operations, blurred.operations
    );
}

#[test]
fn logiflex8_locked_window_and_illuminant_compensation_match_reference() {
    let Some(context) = GpuContext::new() else {
        eprintln!("no Vulkan 1.1 compute adapter; skipping Hanatos logiflex8 test");
        return;
    };
    let mut photo = actual_stock();
    photo.io.input_gamut_compress.active = false;
    photo.settings.apply_hanatos2025_adaptation_surface = false;
    non_stock_logiflex(&mut photo);
    let actual_window = gpu_window(&context, &photo);
    let expected_window =
        expected_logiflex8_window(&photo.film.data.hanatos2025_adaptation_window_params);
    let window_error = assert_close(
        "logiflex8 locked window",
        &actual_window,
        &expected_window,
        2e-6,
    );
    let sensitivity = linear_sensitivity(&photo);
    let expected = expected_table(&photo, &sensitivity);
    let output = gpu_pipeline(&context, &photo, &sensitivity, None, false);
    let error = assert_close("logiflex8 normalized TC", &output.table, &expected, 3e-5);

    let mut erf = photo.clone();
    erf.film
        .data
        .hanatos2025_adaptation_window_params
        .truncate(4);
    let erf = gpu_pipeline(&context, &erf, &sensitivity, None, false);
    let impact = max_delta(&output.table, &erf.table);
    assert!(
        impact > 1e-3,
        "logiflex8 silently collapsed to erf4: {impact}"
    );
    eprintln!(
        "logiflex8: window max_abs={window_error:.9e}, ops={}, TC max_abs={error:.9e}, Δflex/erf TC={impact:.9e}",
        output.operations
    );
}

#[test]
fn combined_variants_and_xy_or_oklch_forward_are_one_graph() {
    let Some(context) = GpuContext::new() else {
        eprintln!("no Vulkan 1.1 compute adapter; skipping combined Hanatos variant graph");
        return;
    };
    let mut photo = actual_stock();
    non_stock_warp_surface(&mut photo);
    non_stock_logiflex(&mut photo);
    photo.settings.spectral_gaussian_blur = 2.35;
    photo.io.input_color_space = "sRGB".into();
    photo.io.input_cctf_decoding = true;
    assert!(photo.io.input_gamut_compress.active);
    let sensitivity = linear_sensitivity(&photo);
    let input = challenge_image();
    let original = expected_table(&photo, &sensitivity);

    for algorithm in ["xy", "oklch"] {
        photo.io.input_gamut_compress.algorithm = algorithm.into();
        let expected_table = spektrafilm::util::gamut_compression::remap_tc_lut_for_compression(
            &original,
            reference_xy(&photo),
            &photo.io.input_gamut_compress,
        )
        .unwrap();
        let expected_raw = spektrafilm::util::spectral_upsampling::rgb_to_raw_hanatos2025(
            &input,
            &sensitivity,
            &photo.io.input_color_space,
            photo.io.input_cctf_decoding,
            &photo.film.info.reference_illuminant,
            Some(&expected_table),
        )
        .unwrap();
        let output = gpu_pipeline(&context, &photo, &sensitivity, Some(&input), true);
        let table_error = assert_close(
            &format!("combined {algorithm} remapped TC"),
            &output.table,
            &expected_table,
            3e-5,
        );
        let raw = output.raw.as_deref().unwrap();
        let last = raw.len() - 3;
        assert_eq!(&raw[last..], &[0.0; 3]);
        let raw_error = assert_close(
            &format!("combined {algorithm} raw"),
            &raw[..last],
            &expected_raw.data[..last],
            2e-4,
        );
        let expected_operations = if algorithm == "xy" { 7 } else { 25 };
        assert_eq!(output.operations, expected_operations);
        eprintln!(
            "combined logiflex8+blur+warp+{algorithm}: ops={}, TC max_abs={table_error:.9e}, raw max_abs={raw_error:.9e}",
            output.operations
        );
    }
}
