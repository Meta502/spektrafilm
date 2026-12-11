//! Strict Vulkan reference implementation and its differential numeric tests.
//!
//! `UnifiedPreparedSimulation` is the production frame engine. The remaining
//! modules are differential stage harnesses; none of them is a CPU processing
//! fallback for an unsupported GPU configuration.
#![allow(dead_code, unused_imports)]

use ash::vk;
use spektrafilm::color::oklab::{
    oklab_to_xyz as reference_oklab_to_xyz, M1 as OKLAB_M1, M2 as OKLAB_M2,
};
use spektrafilm::color::transfer::encode_rgb;
use spektrafilm::color::{
    chromatic_adaptation_matrix, find_rgb_space, mat_inv, mat_vec, xyz_to_xy, XyzToRgbTransform,
};
use spektrafilm::generated_data::{CMFS, MALLETT2019_BASIS};
use spektrafilm::model::conversions::illuminant_xyz;
use spektrafilm::model::couplers::{
    apply_density_correction_dir_couplers, compute_density_curves_before_dir_couplers,
    compute_dir_couplers_matrix,
};
use spektrafilm::model::density_curves::{interp_value, interpolate_exposure_to_density};
use spektrafilm::model::illuminants::standard_illuminant;
use spektrafilm::model::input_adjust::{apply_input_adjust, luminance_weights};
use spektrafilm::runtime::stages::ScanCalc;
use spektrafilm::util::gamut_compression::compress_rgb;
use spektrafilm::util::spectral_upsampling::rgb_to_raw_mallett2019;
use spektrafilm::{init_params, InputAdjustParams, RgbImage};

use crate::context::{GpuBuffer, GpuContext, Kernel};
use crate::graph::ComputeGraph;

/// Compose the full-distribution library into the regular stochastic stage.
/// The standalone statistics shader keeps its own bindings/entry point; only
/// its pure sampling helpers are reused here. Prefixing the Philox helpers
/// avoids colliding with the fast stream while both use the same frame params.
fn stochastic_shader_with_full_statistics() -> String {
    let frame = include_str!("stochastic.wgsl");
    let statistics = include_str!("statistics.wgsl");
    let library_start = statistics
        .find("fn watchdog_error")
        .expect("statistics library start marker");
    let library_end = statistics
        .find("fn write_count_sample")
        .expect("statistics library end marker");
    let library = statistics[library_start..library_end]
        .replace("mulhilo(", "statistics_mulhilo(")
        .replace("philox4x32_10(", "statistics_philox4x32_10(")
        .replace("random_u32(", "statistics_random_u32(")
        .replace("uniform_open(", "statistics_uniform_open(");
    let entry = frame
        .find("@compute @workgroup_size(8, 8, 1)")
        .expect("stochastic entry-point marker");
    format!("{}\n{}\n{}", &frame[..entry], library, &frame[entry..])
}

const NUMERIC_SHADER: &str = concat!(
    include_str!("numeric.wgsl"),
    "\n",
    include_str!("numeric_test.wgsl")
);
const CURVE_SHADER: &str = concat!(
    include_str!("numeric.wgsl"),
    "\n",
    include_str!("curve_common.wgsl"),
    "\n",
    include_str!("curve.wgsl")
);
const DEVELOPMENT_SHADER: &str = concat!(
    include_str!("numeric.wgsl"),
    "\n",
    include_str!("curve_common.wgsl"),
    "\n",
    include_str!("development.wgsl")
);
const SPECTRUM_SHADER: &str = concat!(
    include_str!("numeric.wgsl"),
    "\n",
    include_str!("spectrum.wgsl")
);
const OUTPUT_SHADER: &str = concat!(
    include_str!("numeric.wgsl"),
    "\n",
    include_str!("transfer.wgsl"),
    "\n",
    include_str!("oklab.wgsl"),
    "\n",
    include_str!("output_transform.wgsl")
);
const CMAX_SHADER: &str = concat!(
    include_str!("numeric.wgsl"),
    "\n",
    include_str!("oklab.wgsl"),
    "\n",
    include_str!("cmax.wgsl")
);
const FORWARD_SHADER: &str = concat!(
    include_str!("numeric.wgsl"),
    "\n",
    include_str!("transfer.wgsl"),
    "\n",
    include_str!("forward.wgsl")
);

#[repr(C)]
#[derive(Clone, Copy, Default, bytemuck::Pod, bytemuck::Zeroable)]
struct Params {
    width: u32,
    height: u32,
    point_count: u32,
    flags: u32,
    matrix_donor: [[f32; 4]; 3],
    density_max: [f32; 4],
}

fn storage(context: &GpuContext, data: &[f32]) -> std::sync::Arc<GpuBuffer> {
    let buffer = std::sync::Arc::new(
        context
            .buffer(
                std::mem::size_of_val(data) as u64,
                vk::BufferUsageFlags::STORAGE_BUFFER,
            )
            .unwrap(),
    );
    buffer.write_raw(data).unwrap();
    buffer
}

fn params<T: Copy>(context: &GpuContext, params: &T) -> std::sync::Arc<GpuBuffer> {
    let buffer = std::sync::Arc::new(
        context
            .buffer(
                std::mem::size_of::<T>() as u64,
                vk::BufferUsageFlags::UNIFORM_BUFFER,
            )
            .unwrap(),
    );
    buffer.write(params).unwrap();
    buffer
}

fn run_numeric(context: &GpuContext, operation: u32, values: &[f32]) -> Vec<f32> {
    let kernel =
        Kernel::new_conforming(context, "reference-numeric-test", NUMERIC_SHADER, 3).unwrap();
    let width = values.len() / 2;
    let params = params(
        context,
        &Params {
            width: width as u32,
            height: 1,
            point_count: operation,
            flags: operation,
            ..Params::default()
        },
    );
    let input = storage(context, values);
    let output = std::sync::Arc::new(
        context
            .buffer(
                std::mem::size_of_val(values) as u64,
                vk::BufferUsageFlags::STORAGE_BUFFER,
            )
            .unwrap(),
    );
    let mut graph = ComputeGraph::new(context, 1).unwrap();
    graph
        .dispatch(&kernel, &[&params, &input, &output], width, 1)
        .unwrap();
    graph.finish().unwrap();
    let mut result = vec![0.0; values.len()];
    output.read_f32(&mut result).unwrap();
    result
}

#[test]
fn reference_shaders_compile_as_vulkan_11_spirv() {
    for (name, source) in [
        ("numeric", NUMERIC_SHADER),
        ("curve", CURVE_SHADER),
        ("development", DEVELOPMENT_SHADER),
        ("spectrum", SPECTRUM_SHADER),
        ("output_transform", OUTPUT_SHADER),
        ("forward", FORWARD_SHADER),
        ("cmax", CMAX_SHADER),
    ] {
        let words = crate::context::compile_vulkan_11_conforming(source, name).unwrap();
        assert_eq!(words[0], 0x0723_0203);
        assert_eq!(words[1] & 0xffff_0000, 0x0001_0000);
        assert_eq!((words[1] >> 8) & 0xff, 3);
    }
}

#[test]
fn double_single_arithmetic_matches_f64_inputs() {
    let Some(context) = GpuContext::new() else {
        eprintln!("no Vulkan 1.1 compute adapter; skipping numeric test");
        return;
    };
    let scale = 2.0f32.powi(-24);
    let cases = [
        (0, [1.0, scale, 1.0e20, -1.0, 1.0e-20, 1.0]),
        (1, [1.1, std::f32::consts::PI, 1.0e20, 1.0e-20, -0.1, 0.3]),
        (2, [1.0, 3.0, 1.0e20, std::f32::consts::PI, -0.1, 0.3]),
    ];
    for (operation, values) in cases {
        let output = run_numeric(&context, operation, &values);
        for (i, actual) in output.as_chunks::<2>().0.iter().enumerate() {
            let a = values[i * 2] as f64;
            let b = values[i * 2 + 1] as f64;
            let expected = match operation {
                0 => a + b,
                1 => a * b,
                _ => a / b,
            };
            let actual = actual[0] as f64 + actual[1] as f64;
            let tolerance = expected.abs().max(1.0) * 2e-7;
            assert!(
                (actual - expected).abs() <= tolerance,
                "operation {operation}, pair {i}: expected {expected}, got {actual}"
            );
        }
    }
    let product = run_numeric(&context, 1, &[1.1, std::f32::consts::PI]);
    let exact_product = 1.1f32 as f64 * std::f32::consts::PI as f64;
    let compensated_product = product[0] as f64 + product[1] as f64;
    assert_ne!(product[1], 0.0, "split-product residual was discarded");
    assert!(
        (compensated_product - exact_product).abs() < 2e-8,
        "expected {exact_product}, got {compensated_product}"
    );
    let cancellation = run_numeric(&context, 0, &[1.0, scale]);
    assert_eq!(cancellation[0], 1.0, "f32 rounds away the low part");
    assert!(
        (cancellation[1] - scale).abs() <= f32::EPSILON * scale,
        "expected low component {scale}, got {} (high {})",
        cancellation[1],
        cancellation[0]
    );
}

#[test]
fn characteristic_curve_matches_reference_partition_and_interpolation() {
    let Some(context) = GpuContext::new() else {
        eprintln!("no Vulkan 1.1 compute adapter; skipping curve test");
        return;
    };
    let kernel = Kernel::new_conforming(&context, "reference-curve", CURVE_SHADER, 5).unwrap();
    let base_axis = [-4.0, -2.25, -1.0, 0.0, 0.5, 0.5, 2.125, 4.0];
    let base_values = [0.25, 0.75, -0.125, 1.25, 2.0, 3.0, -1.0, 2.5];
    let mut axes = Vec::new();
    let mut values = Vec::new();
    let mut axes_f64 = Vec::new();
    let mut values_f64 = Vec::new();
    for channel in 0..3 {
        let channel_offset = channel as f64 * 0.125;
        let channel_scale = 1.0 + channel as f64 * 0.25;
        let channel_axes: Vec<f64> = base_axis.map(|x| x + channel_offset).to_vec();
        let channel_values: Vec<f64> = base_values
            .map(|value| value * channel_scale + channel_offset)
            .to_vec();
        axes.extend(channel_axes.iter().map(|v| *v as f32));
        values.extend(channel_values.iter().map(|v| *v as f32));
        axes_f64.push(channel_axes);
        values_f64.push(channel_values);
    }

    let (width, height) = (11usize, 5usize);
    let mut input = Vec::new();
    let mut expected = Vec::new();
    let samples = [-7.0, -4.0, -2.25, -1.0, 0.0, 0.5, 0.5000001, 2.125, 8.0];
    for pixel in 0..width * height {
        for channel in 0..3 {
            let x = if pixel < samples.len() {
                samples[pixel] + channel as f64 * 0.125
            } else {
                -3.875 + pixel as f64 * 0.125 + channel as f64 * 0.015625
            } as f32;
            input.push(x);
            expected.push(interp_value(x as f64, &axes_f64[channel], &values_f64[channel]) as f32);
        }
    }

    let params = params(
        &context,
        &Params {
            width: width as u32,
            height: height as u32,
            point_count: base_axis.len() as u32,
            ..Params::default()
        },
    );
    let input = storage(&context, &input);
    let axes = storage(&context, &axes);
    let values = storage(&context, &values);
    let output = std::sync::Arc::new(
        context
            .buffer(
                (width * height * 3 * 4) as u64,
                vk::BufferUsageFlags::STORAGE_BUFFER,
            )
            .unwrap(),
    );
    let mut graph = ComputeGraph::new(&context, 1).unwrap();
    graph
        .dispatch(
            &kernel,
            &[&params, &input, &axes, &values, &output],
            width,
            height,
        )
        .unwrap();
    graph.finish().unwrap();
    let mut actual = vec![0.0; expected.len()];
    output.read_f32(&mut actual).unwrap();
    for (index, (actual, expected)) in actual.into_iter().zip(expected).enumerate() {
        assert!(
            (actual - expected).abs() <= 2e-6,
            "sample {index}: expected {expected}, got {actual}"
        );
    }
}

#[test]
fn pointwise_dir_development_matches_negative_positive_and_inactive_paths() {
    let Some(context) = GpuContext::new() else {
        eprintln!("no Vulkan 1.1 compute adapter; skipping development test");
        return;
    };
    let kernel =
        Kernel::new_conforming(&context, "reference-development", DEVELOPMENT_SHADER, 6).unwrap();
    for (stock, active) in [
        ("kodak_portra_400", false),
        ("kodak_portra_400", true),
        ("fujifilm_velvia_100", true),
    ] {
        let photo = init_params(stock, "kodak_portra_endura").unwrap();
        let mut dir = photo.film_render.dir_couplers.clone();
        dir.active = active;
        dir.diffusion_size_um = 0.0;
        let gamma = photo.film_render.density_curve_gamma;
        let mut minima = [f64::INFINITY; 3];
        let mut maxima = [f64::NEG_INFINITY; 3];
        for row in &photo.film.data.density_curves {
            for channel in 0..3 {
                minima[channel] = minima[channel].min(row[channel]);
                maxima[channel] = maxima[channel].max(row[channel]);
            }
        }
        let normalized: Vec<Vec<f64>> = photo
            .film
            .data
            .density_curves
            .iter()
            .map(|row| {
                (0..3)
                    .map(|channel| row[channel] - minima[channel])
                    .collect()
            })
            .collect();
        let density_max: Vec<f64> = (0..3)
            .map(|channel| maxima[channel] - minima[channel])
            .collect();
        let mut matrix = compute_dir_couplers_matrix(&dir);
        for row in &mut matrix {
            for value in row {
                *value *= dir.amount;
            }
        }
        let dir_curves = compute_density_curves_before_dir_couplers(
            &normalized,
            &photo.film.data.log_exposure,
            matrix,
            photo.film.is_positive(),
        );

        let point_count = photo.film.data.log_exposure.len();
        let mut axes = Vec::with_capacity(point_count * 3);
        let mut curves = Vec::with_capacity(point_count * 3);
        let mut corrected = Vec::with_capacity(point_count * 3);
        for channel in 0..3 {
            for (index, exposure) in photo.film.data.log_exposure.iter().enumerate() {
                axes.push((exposure / gamma) as f32);
                curves.push(normalized[index][channel] as f32);
                corrected.push(dir_curves[index][channel] as f32);
            }
        }
        let (width, height) = (9usize, 4usize);
        let log_image = RgbImage::from_fn(width, height, |x, y| {
            (0..3)
                .map(|channel| {
                    let index = (y * width + x) * 3 + channel;
                    -3.5 + (index % 79) as f64 * 0.1 + channel as f64 * 0.015625
                })
                .collect::<Vec<_>>()
                .try_into()
                .unwrap()
        });
        let initial = interpolate_exposure_to_density(
            &log_image,
            &normalized,
            &photo.film.data.log_exposure,
            [gamma; 3],
        );
        let expected = apply_density_correction_dir_couplers(
            &initial,
            &log_image,
            1.0,
            &photo.film.data.log_exposure,
            &normalized,
            &dir,
            &photo.film.info.kind,
            gamma,
        );
        let input: Vec<f32> = log_image.data.iter().map(|value| *value as f32).collect();

        let flags = u32::from(active) | if photo.film.is_positive() { 2 } else { 0 };
        let params = params(
            &context,
            &Params {
                width: width as u32,
                height: height as u32,
                point_count: point_count as u32,
                flags,
                matrix_donor: matrix.map(|row| [row[0] as f32, row[1] as f32, row[2] as f32, 0.0]),
                density_max: [
                    density_max[0] as f32,
                    density_max[1] as f32,
                    density_max[2] as f32,
                    0.0,
                ],
            },
        );
        let input = storage(&context, &input);
        let axes = storage(&context, &axes);
        let curves = storage(&context, &curves);
        let corrected = storage(&context, &corrected);
        let output = std::sync::Arc::new(
            context
                .buffer(
                    expected.data.len() as u64 * 4,
                    vk::BufferUsageFlags::STORAGE_BUFFER,
                )
                .unwrap(),
        );
        let mut graph = ComputeGraph::new(&context, 1).unwrap();
        graph
            .dispatch(
                &kernel,
                &[&params, &input, &axes, &curves, &output, &corrected],
                width,
                height,
            )
            .unwrap();
        graph.finish().unwrap();
        let mut actual = vec![0.0; expected.data.len()];
        output.read_f32(&mut actual).unwrap();

        let mut max_error = 0.0f64;
        for (actual, expected) in actual.into_iter().zip(&expected.data) {
            max_error = max_error.max((actual as f64 - expected).abs());
        }
        // Positive-film toe slopes amplify f32 table quantization. This stays
        // four times tighter than the full-simulation 2e-4 acceptance gate.
        assert!(
            max_error <= 5e-5,
            "{stock}, DIR active={active}: max error {max_error}"
        );
    }
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct SpectrumParams {
    width: u32,
    height: u32,
    bands: u32,
    log_output: u32,
    normalization: f32,
    _pad0: f32,
    _pad1: f32,
    _pad2: f32,
}

#[test]
fn fused_spectral_transport_matches_film_and_print_scans() {
    let Some(context) = GpuContext::new() else {
        eprintln!("no Vulkan 1.1 compute adapter; skipping spectral test");
        return;
    };
    let kernel =
        Kernel::new_conforming(&context, "reference-spectrum", SPECTRUM_SHADER, 7).unwrap();
    let (width, height) = (8usize, 3usize);
    let density = RgbImage::from_fn(width, height, |x, y| {
        let pixel = y * width + x;
        [
            -0.75 + pixel as f64 * 0.093,
            -0.60 + pixel as f64 * 0.087,
            -0.90 + pixel as f64 * 0.101,
        ]
    });
    for scan_film in [true, false] {
        let photo = init_params("kodak_portra_400", "kodak_portra_endura").unwrap();
        let calculator = ScanCalc {
            film: photo.film.clone(),
            print: photo.print.clone(),
            scan_film,
        };
        let expected = calculator.cmy_to_log_xyz(&density).unwrap();
        let (channel_density, base_density, viewing_illuminant) = if scan_film {
            (
                &photo.film.data.channel_density,
                &photo.film.data.base_density,
                &photo.film.info.viewing_illuminant,
            )
        } else {
            (
                &photo.print.data.channel_density,
                &photo.print.data.base_density,
                &photo.print.info.viewing_illuminant,
            )
        };
        let illuminant = standard_illuminant(viewing_illuminant).unwrap();
        let normalization = 1.0
            / illuminant
                .iter()
                .enumerate()
                .map(|(index, value)| value * CMFS[index][1])
                .sum::<f64>();
        let spectral_values = |values: &[f64]| values.iter().map(|v| *v as f32).collect::<Vec<_>>();
        let channel_density = storage(&context, &spectral_values(&channel_density.concat()));
        let base_density = storage(&context, &spectral_values(base_density));
        let illuminant = storage(&context, &spectral_values(&illuminant));
        let response_weights: Vec<f32> = CMFS
            .iter()
            .flat_map(|cmf| cmf.map(|value| value as f32))
            .collect();
        let response_weights = storage(&context, &response_weights);
        let input: Vec<f32> = density.data.iter().map(|v| *v as f32).collect();
        let input = storage(&context, &input);
        let output = std::sync::Arc::new(
            context
                .buffer(
                    expected.data.len() as u64 * 4,
                    vk::BufferUsageFlags::STORAGE_BUFFER,
                )
                .unwrap(),
        );
        let params = params(
            &context,
            &SpectrumParams {
                width: width as u32,
                height: height as u32,
                bands: 81,
                log_output: 1,
                normalization: normalization as f32,
                _pad0: 0.0,
                _pad1: 0.0,
                _pad2: 0.0,
            },
        );
        let mut graph = ComputeGraph::new(&context, 1).unwrap();
        graph
            .dispatch(
                &kernel,
                &[
                    &params,
                    &input,
                    &channel_density,
                    &base_density,
                    &illuminant,
                    &response_weights,
                    &output,
                ],
                width,
                height,
            )
            .unwrap();
        graph.finish().unwrap();
        let mut actual = vec![0.0; expected.data.len()];
        output.read_f32(&mut actual).unwrap();
        assert!(
            actual.iter().all(|value| value.is_finite()),
            "scan_film={scan_film}: non-finite spectral output"
        );
        let mut max_error = 0.0f64;
        for (actual, expected) in actual.into_iter().zip(&expected.data) {
            max_error = max_error.max((actual as f64 - expected).abs());
        }
        assert!(
            max_error <= 2e-4,
            "scan_film={scan_film}: max error {max_error}"
        );
    }
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct OutputParams {
    width: u32,
    height: u32,
    flags: u32,
    _pad: u32,
    output_matrix: [[f32; 4]; 3],
    cat_matrix: [[f32; 4]; 3],
    knee: [f32; 4],
    cctf: [f32; 4],
    rgb_to_xyz: [[f32; 4]; 3],
    oklab_m2_inverse: [[f32; 4]; 3],
    oklab_m1_inverse: [[f32; 4]; 3],
    lightness: [f32; 4],
}

pub(crate) fn shader_matrix(matrix: [[f64; 3]; 3]) -> [[f32; 4]; 3] {
    let mut columns = [[0.0f32; 4]; 3];
    for column in 0..3 {
        for row in 0..3 {
            columns[column][row] = matrix[row][column] as f32;
        }
    }
    columns
}

#[test]
fn spectral_and_output_passes_share_one_submission_without_intermediate_reads() {
    let Some(context) = GpuContext::new() else {
        eprintln!("no Vulkan 1.1 compute adapter; skipping composed output test");
        return;
    };
    let spectrum =
        Kernel::new_conforming(&context, "reference-spectrum", SPECTRUM_SHADER, 7).unwrap();
    let output = Kernel::new_conforming(&context, "reference-output", OUTPUT_SHADER, 4).unwrap();
    let (width, height) = (8usize, 3usize);
    let density = RgbImage::from_fn(width, height, |x, y| {
        let pixel = y * width + x;
        [
            -0.75 + pixel as f64 * 0.093,
            -0.60 + pixel as f64 * 0.087,
            -0.90 + pixel as f64 * 0.101,
        ]
    });
    let photo = init_params("kodak_portra_400", "kodak_portra_endura").unwrap();
    let calculator = ScanCalc {
        film: photo.film.clone(),
        print: photo.print.clone(),
        scan_film: true,
    };
    let expected_log_xyz = calculator.cmy_to_log_xyz(&density).unwrap();
    let illuminant = standard_illuminant(&photo.film.info.viewing_illuminant).unwrap();
    let normalization = 1.0
        / illuminant
            .iter()
            .enumerate()
            .map(|(index, value)| value * CMFS[index][1])
            .sum::<f64>();
    let ill_xyz = illuminant_xyz(&illuminant).map(|value| value / normalization);
    let ill_xy = xyz_to_xy(ill_xyz);
    let output_space = find_rgb_space(&photo.io.output_color_space).unwrap();
    let ref_transform =
        XyzToRgbTransform::new(&photo.io.output_color_space, Some(ill_xy), Some("CAT02")).unwrap();
    let cat = if ill_xy == output_space.whitepoint {
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    } else {
        chromatic_adaptation_matrix(ill_xy, output_space.whitepoint, "CAT02").unwrap()
    };

    let input: Vec<f32> = density.data.iter().map(|v| *v as f32).collect();
    let input = storage(&context, &input);
    let channel_density = storage(
        &context,
        &photo
            .film
            .data
            .channel_density
            .concat()
            .iter()
            .map(|value| *value as f32)
            .collect::<Vec<_>>(),
    );
    let base_density = storage(
        &context,
        &photo
            .film
            .data
            .base_density
            .iter()
            .map(|value| *value as f32)
            .collect::<Vec<_>>(),
    );
    let illuminant = storage(
        &context,
        &illuminant
            .iter()
            .map(|value| *value as f32)
            .collect::<Vec<_>>(),
    );
    let response_weights: Vec<f32> = CMFS
        .iter()
        .flat_map(|cmf| cmf.map(|value| value as f32))
        .collect();
    let response_weights = storage(&context, &response_weights);
    let log_xyz = std::sync::Arc::new(
        context
            .buffer(
                expected_log_xyz.data.len() as u64 * 4,
                vk::BufferUsageFlags::STORAGE_BUFFER,
            )
            .unwrap(),
    );
    let output_rgb = std::sync::Arc::new(
        context
            .buffer(
                expected_log_xyz.data.len() as u64 * 4,
                vk::BufferUsageFlags::STORAGE_BUFFER,
            )
            .unwrap(),
    );
    let cmax_placeholder = storage(&context, &[0.0]);
    let spectrum_params = params(
        &context,
        &SpectrumParams {
            width: width as u32,
            height: height as u32,
            bands: 81,
            log_output: 1,
            normalization: normalization as f32,
            _pad0: 0.0,
            _pad1: 0.0,
            _pad2: 0.0,
        },
    );
    let output_params = params(
        &context,
        &OutputParams {
            width: width as u32,
            height: height as u32,
            flags: u32::from(ill_xy != output_space.whitepoint) | 2,
            _pad: 0,
            output_matrix: shader_matrix(output_space.matrix_xyz_to_rgb),
            cat_matrix: shader_matrix(cat),
            knee: [0.0; 4],
            cctf: [0.0; 4],
            rgb_to_xyz: shader_matrix([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]),
            oklab_m2_inverse: shader_matrix(mat_inv(&OKLAB_M2)),
            oklab_m1_inverse: shader_matrix(mat_inv(&OKLAB_M1)),
            lightness: [0.0; 4],
        },
    );

    let mut graph = ComputeGraph::new(&context, 2).unwrap();
    graph
        .dispatch(
            &spectrum,
            &[
                &spectrum_params,
                &input,
                &channel_density,
                &base_density,
                &illuminant,
                &response_weights,
                &log_xyz,
            ],
            width,
            height,
        )
        .unwrap();
    graph
        .dispatch(
            &output,
            &[&output_params, &log_xyz, &output_rgb, &cmax_placeholder],
            width,
            height,
        )
        .unwrap();
    graph.finish().unwrap();

    let mut actual = vec![0.0; expected_log_xyz.data.len()];
    output_rgb.read_f32(&mut actual).unwrap();
    for (index, log_xyz) in expected_log_xyz.data.as_chunks::<3>().0.iter().enumerate() {
        let expected = ref_transform.apply([
            10.0f64.powf(log_xyz[0]),
            10.0f64.powf(log_xyz[1]),
            10.0f64.powf(log_xyz[2]),
        ]);
        for channel in 0..3 {
            let actual = actual[index * 3 + channel] as f64;
            assert!(
                actual.is_finite() && (actual - expected[channel]).abs() <= 2e-4,
                "pixel {index}, channel {channel}: expected {}, got {actual}",
                expected[channel]
            );
        }
    }
}

#[test]
fn output_off_and_aces_rgc_match_reference() {
    let Some(context) = GpuContext::new() else {
        eprintln!("no Vulkan 1.1 compute adapter; skipping output gamut test");
        return;
    };
    let kernel =
        Kernel::new_conforming(&context, "reference-output-gamut", OUTPUT_SHADER, 4).unwrap();
    let (width, height) = (8usize, 2usize);
    let cmax_placeholder = storage(&context, &[0.0]);
    let input = RgbImage::from_fn(width, height, |_x, y| match y * width % 8 {
        0 => [-0.5, -0.2, -0.1],
        1 => [0.0, 0.0, 0.0],
        2 => [1.0, 0.2, 0.1],
        3 => [2.0, 1.2, 1.5],
        4 => [0.2, 0.7, 0.3],
        5 => [0.01, 0.012, 0.02],
        6 => [1.0, -0.2, 0.4],
        _ => [1e-13, 1e-13, -1.0],
    });
    for (algorithm, flags) in [("off", 0u32), ("aces_rgc", 4u32)] {
        let photo = init_params("kodak_portra_400", "kodak_portra_endura").unwrap();
        let mut spec = photo.io.output_gamut_compress.clone();
        spec.algorithm = algorithm.to_string();
        let expected = compress_rgb(&input, &spec, &photo.io.output_color_space).unwrap();
        let input_values: Vec<f32> = input.data.iter().map(|value| *value as f32).collect();
        let input_buffer = storage(&context, &input_values);
        let output_buffer = std::sync::Arc::new(
            context
                .buffer(
                    expected.data.len() as u64 * 4,
                    vk::BufferUsageFlags::STORAGE_BUFFER,
                )
                .unwrap(),
        );
        let params = params(
            &context,
            &OutputParams {
                width: width as u32,
                height: height as u32,
                flags,
                _pad: 0,
                output_matrix: shader_matrix([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]),
                cat_matrix: shader_matrix([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]),
                knee: [
                    spec.knee[0] as f32,
                    spec.knee[1] as f32,
                    spec.knee[2] as f32,
                    0.0,
                ],
                cctf: [0.0; 4],
                rgb_to_xyz: shader_matrix([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]),
                oklab_m2_inverse: shader_matrix(mat_inv(&OKLAB_M2)),
                oklab_m1_inverse: shader_matrix(mat_inv(&OKLAB_M1)),
                lightness: [0.0; 4],
            },
        );
        let mut graph = ComputeGraph::new(&context, 1).unwrap();
        graph
            .dispatch(
                &kernel,
                &[&params, &input_buffer, &output_buffer, &cmax_placeholder],
                width,
                height,
            )
            .unwrap();
        graph.finish().unwrap();
        let mut actual = vec![0.0; expected.data.len()];
        output_buffer.read_f32(&mut actual).unwrap();
        let mut max_error = 0.0f64;
        for (actual, expected) in actual.into_iter().zip(&expected.data) {
            max_error = max_error.max((actual as f64 - expected).abs());
        }
        assert!(
            max_error <= 5e-6,
            "algorithm={algorithm}: max error {max_error}"
        );
    }
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct MallettParams {
    width: u32,
    height: u32,
    decode_adjust: u32,
    decode_transform: u32,
    grade: [f32; 4],
    luminance_weights: [f32; 4],
    input_matrix: [[f32; 4]; 3],
    adaptation_matrix: [[f32; 4]; 3],
    output_matrix: [[f32; 4]; 3],
    mallett_matrix: [[f32; 4]; 3],
    midgray_divisor: [f32; 4],
}

pub(crate) fn cctf_id(name: Option<&str>) -> u32 {
    match name {
        Some("eotf_sRGB") => 1,
        Some("cctf_decoding_ROMMRGB") => 2,
        Some("oetf_inverse_BT709") => 3,
        Some("oetf_inverse_BT2020") => 4,
        Some("oetf_inverse_SMPTE240M") => 5,
        Some("cctf_decoding_RIMMRGB") => 6,
        Some("log_decoding_VLog") => 7,
        Some("log_decoding_SLog3") | Some("log_decoding_SLog3_Cine") => 8,
        Some("eotf_inverse_sRGB") => 1,
        Some("cctf_encoding_ROMMRGB") => 2,
        Some("oetf_BT709") => 3,
        Some("oetf_BT2020") => 4,
        Some("oetf_SMPTE240M") => 5,
        Some("cctf_encoding_RIMMRGB") => 6,
        Some("log_encoding_VLog") => 7,
        Some("log_encoding_SLog3") | Some("log_encoding_SLog3_Cine") => 8,
        _ => 0,
    }
}

#[test]
fn mallett_forward_matches_grade_colour_transform_and_normalization() {
    let Some(context) = GpuContext::new() else {
        eprintln!("no Vulkan 1.1 compute adapter; skipping Mallett test");
        return;
    };
    let kernel = Kernel::new_conforming(&context, "reference-mallett", FORWARD_SHADER, 3).unwrap();
    let input = RgbImage::new(
        4,
        2,
        vec![
            0.0145, 0.18, 0.9, 0.05, 0.5, 0.02, -0.02, 0.3, 0.4, 0.95, 0.02, 0.04, 0.2, 0.6, 1.4,
            0.184, 0.184, 0.184, 0.01, 0.9, 0.03, 0.7, 0.11, 0.25,
        ],
    )
    .unwrap();
    for (color_space, apply_cctf, adjust) in [
        ("sRGB", true, InputAdjustParams::default()),
        (
            "sRGB",
            true,
            InputAdjustParams {
                brightness_ev: 0.4,
                contrast: 1.35,
                saturation: 0.55,
            },
        ),
        ("ProPhoto RGB", false, InputAdjustParams::default()),
    ] {
        let photo = init_params("kodak_portra_400", "kodak_portra_endura").unwrap();
        let sensitivity: Vec<Vec<f64>> = photo
            .film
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
        let mut graded = input.clone();
        apply_input_adjust(&mut graded, &adjust, color_space, apply_cctf).unwrap();
        let expected_decode = if adjust.is_identity() {
            apply_cctf
        } else {
            false
        };
        let expected = rgb_to_raw_mallett2019(
            &graded,
            &sensitivity,
            color_space,
            expected_decode,
            &photo.film.info.reference_illuminant,
        )
        .unwrap();

        let illuminant = standard_illuminant(&photo.film.info.reference_illuminant).unwrap();
        let mut mallett = [[0.0; 3]; 3];
        let mut midgray = [0.0; 3];
        for band in 0..81 {
            for basis in 0..3 {
                for channel in 0..3 {
                    mallett[basis][channel] += MALLETT2019_BASIS[band][basis]
                        * illuminant[band]
                        * sensitivity[band][channel];
                }
            }
            for channel in 0..3 {
                midgray[channel] += illuminant[band] * 0.184 * sensitivity[band][channel];
            }
        }
        let input_space = find_rgb_space(color_space).unwrap();
        let output_space = find_rgb_space("sRGB").unwrap();
        let adaptation =
            chromatic_adaptation_matrix(input_space.whitepoint, output_space.whitepoint, "CAT02")
                .unwrap();
        let weights = luminance_weights(color_space).unwrap();
        let cctf = if apply_cctf {
            cctf_id(input_space.cctf_decoding)
        } else {
            0
        };
        let params = params(
            &context,
            &MallettParams {
                width: input.width as u32,
                height: input.height as u32,
                decode_adjust: u32::from(apply_cctf && !adjust.is_identity()),
                decode_transform: u32::from(expected_decode),
                grade: [
                    adjust.saturation as f32,
                    adjust.contrast as f32,
                    2.0f32.powf(adjust.brightness_ev as f32),
                    f32::from_bits(cctf),
                ],
                luminance_weights: [weights[0] as f32, weights[1] as f32, weights[2] as f32, 0.0],
                input_matrix: shader_matrix(input_space.matrix_rgb_to_xyz),
                adaptation_matrix: shader_matrix(adaptation),
                output_matrix: shader_matrix(output_space.matrix_xyz_to_rgb),
                mallett_matrix: shader_matrix(mallett),
                midgray_divisor: [midgray[1] as f32, 0.0, 0.0, 0.0],
            },
        );
        let input_values: Vec<f32> = input.data.iter().map(|value| *value as f32).collect();
        let input_buffer = storage(&context, &input_values);
        let output_buffer = std::sync::Arc::new(
            context
                .buffer(
                    expected.data.len() as u64 * 4,
                    vk::BufferUsageFlags::STORAGE_BUFFER,
                )
                .unwrap(),
        );
        let mut graph = ComputeGraph::new(&context, 1).unwrap();
        graph
            .dispatch(
                &kernel,
                &[&params, &input_buffer, &output_buffer],
                input.width,
                input.height,
            )
            .unwrap();
        graph.finish().unwrap();
        let mut actual = vec![0.0; expected.data.len()];
        output_buffer.read_f32(&mut actual).unwrap();
        let mut max_error = 0.0f64;
        for (actual, expected) in actual.into_iter().zip(&expected.data) {
            max_error = max_error.max((actual as f64 - expected).abs());
        }
        assert!(
            max_error <= 2e-4,
            "{color_space}, grade active={} CCTF={apply_cctf}: max error {max_error}",
            !adjust.is_identity(),
        );
    }
}

#[test]
fn every_core_output_cctf_matches_reference() {
    let Some(context) = GpuContext::new() else {
        eprintln!("no Vulkan 1.1 compute adapter; skipping CCTF test");
        return;
    };
    let kernel =
        Kernel::new_conforming(&context, "reference-output-cctf", OUTPUT_SHADER, 4).unwrap();
    let cmax_placeholder = storage(&context, &[0.0]);
    let values = vec![
        0.0, 0.001, 0.004, 0.01, 0.0181, 0.04, 0.08145, 0.1115, 0.184, 0.2, 0.5, 1.0, 1.2, 1.8,
        2.0, 2.4, 4.0, 5.0, 0.0031308, 0.0228, 0.081, 0.184, 0.9, 1.1, 0.01125, 0.010166, 0.003,
    ];
    let input = RgbImage::new(3, 3, values).unwrap();
    let raw: Vec<f32> = input.data.iter().map(|value| *value as f32).collect();
    let input_buffer = storage(&context, &raw);
    for (expected_id, name) in [
        (1u32, "eotf_inverse_sRGB"),
        (2, "cctf_encoding_ROMMRGB"),
        (3, "oetf_BT709"),
        (4, "oetf_BT2020"),
        (5, "oetf_SMPTE240M"),
        (6, "cctf_encoding_RIMMRGB"),
        (7, "log_encoding_VLog"),
        (8, "log_encoding_SLog3"),
    ] {
        let output_buffer = std::sync::Arc::new(
            context
                .buffer(
                    input.data.len() as u64 * 4,
                    vk::BufferUsageFlags::STORAGE_BUFFER,
                )
                .unwrap(),
        );
        let params = params(
            &context,
            &OutputParams {
                width: input.width as u32,
                height: input.height as u32,
                flags: 0,
                _pad: 0,
                output_matrix: shader_matrix([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]),
                cat_matrix: shader_matrix([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]),
                knee: [0.0; 4],
                cctf: [f32::from_bits(expected_id), 0.0, 0.0, 0.0],
                rgb_to_xyz: shader_matrix([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]),
                oklab_m2_inverse: shader_matrix(mat_inv(&OKLAB_M2)),
                oklab_m1_inverse: shader_matrix(mat_inv(&OKLAB_M1)),
                lightness: [0.0; 4],
            },
        );
        let mut graph = ComputeGraph::new(&context, 1).unwrap();
        graph
            .dispatch(
                &kernel,
                &[&params, &input_buffer, &output_buffer, &cmax_placeholder],
                input.width,
                input.height,
            )
            .unwrap();
        graph.finish().unwrap();
        let mut actual = vec![0.0; input.data.len()];
        output_buffer.read_f32(&mut actual).unwrap();
        for (index, raw) in input.data.as_chunks::<3>().0.iter().enumerate() {
            let expected = encode_rgb(*raw, Some(name));
            for channel in 0..3 {
                let actual = actual[index * 3 + channel];
                let scale = expected[channel].abs().max(1.0);
                assert!(
                    (actual as f64 - expected[channel]).abs() <= 2e-4 * scale,
                    "{name}, pixel {index}, channel {channel}: expected {} got {actual}",
                    expected[channel]
                );
            }
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct CmaxParams {
    width: u32,
    height: u32,
    chroma_upper: f32,
    _pad: u32,
    output_matrix: [[f32; 4]; 3],
    m2_inverse: [[f32; 4]; 3],
    m1_inverse: [[f32; 4]; 3],
}

fn check_oklch_reference(lightness_compression: Option<[f64; 3]>) {
    let Some(context) = GpuContext::new() else {
        eprintln!("no Vulkan 1.1 compute adapter; skipping Oklch table test");
        return;
    };
    let builder =
        Kernel::new_conforming(&context, "reference-cmax-builder", CMAX_SHADER, 3).unwrap();
    let kernel = Kernel::new_conforming(&context, "reference-oklch", OUTPUT_SHADER, 4).unwrap();
    let photo = init_params("kodak_portra_400", "kodak_portra_endura").unwrap();
    let output_space = find_rgb_space("sRGB").unwrap();
    let lower = storage(&context, &vec![0.0; 64 * 720]);
    let upper = storage(&context, &vec![0.5; 64 * 720]);
    let cmax_params = params(
        &context,
        &CmaxParams {
            width: 720,
            height: 64,
            chroma_upper: 0.5,
            _pad: 0,
            output_matrix: shader_matrix(output_space.matrix_xyz_to_rgb),
            m2_inverse: shader_matrix(mat_inv(&OKLAB_M2)),
            m1_inverse: shader_matrix(mat_inv(&OKLAB_M1)),
        },
    );
    let (width, height) = (4usize, 2usize);
    let input = RgbImage::new(
        width,
        height,
        vec![
            0.2, 0.1, 0.3, 0.6, 0.9, 0.1, -0.1, 0.2, 0.3, 1.2, -0.1, 0.2, 0.184, 0.184, 0.184, 0.9,
            0.4, 0.05, 0.02, 0.08, 0.25, 0.7, 0.3, 0.6,
        ],
    )
    .unwrap();
    let mut spec = photo.io.output_gamut_compress.clone();
    spec.algorithm = "oklch".to_string();
    spec.lightness_compression = lightness_compression;
    let expected = compress_rgb(&input, &spec, "sRGB").unwrap();
    let xyz_values: Vec<f32> = input
        .data
        .as_chunks::<3>()
        .0
        .iter()
        .flat_map(|rgb| mat_vec(&output_space.matrix_rgb_to_xyz, rgb).map(|v| v as f32))
        .collect();
    let input_buffer = storage(&context, &xyz_values);
    let output_buffer = std::sync::Arc::new(
        context
            .buffer(
                expected.data.len() as u64 * 4,
                vk::BufferUsageFlags::STORAGE_BUFFER,
            )
            .unwrap(),
    );

    let mut graph = ComputeGraph::new(&context, 19).unwrap();
    for _ in 0..18 {
        graph
            .dispatch(&builder, &[&cmax_params, &lower, &upper], 720, 64)
            .unwrap();
    }
    let lightness = spec.lightness_compression.map_or([0.0; 4], |values| {
        [values[0] as f32, values[1] as f32, values[2] as f32, 1.0]
    });
    let output_params = params(
        &context,
        &OutputParams {
            width: width as u32,
            height: height as u32,
            flags: if lightness_compression.is_some() {
                8 | 32
            } else {
                8
            },
            _pad: 0,
            output_matrix: shader_matrix(output_space.matrix_xyz_to_rgb),
            cat_matrix: shader_matrix([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]),
            knee: [
                spec.knee[0] as f32,
                spec.knee[1] as f32,
                spec.knee[2] as f32,
                0.0,
            ],
            cctf: [0.0; 4],
            rgb_to_xyz: shader_matrix(output_space.matrix_rgb_to_xyz),
            oklab_m2_inverse: shader_matrix(mat_inv(&OKLAB_M2)),
            oklab_m1_inverse: shader_matrix(mat_inv(&OKLAB_M1)),
            lightness,
        },
    );
    graph
        .dispatch(
            &kernel,
            &[&output_params, &input_buffer, &output_buffer, &lower],
            width,
            height,
        )
        .unwrap();
    graph.finish().unwrap();
    let mut gpu_table = vec![0.0; 64 * 720];
    lower.read_f32(&mut gpu_table).unwrap();
    let mut expected_lower = vec![0.0; 64 * 720];
    let mut expected_upper = vec![0.5; 64 * 720];
    for _ in 0..18 {
        for lightness_index in 0..64 {
            for hue_index in 0..720 {
                let index = lightness_index * 720 + hue_index;
                let lightness = 0.02 + (1.0 - 0.02) * lightness_index as f64 / 63.0;
                let hue =
                    -std::f64::consts::PI + 2.0 * std::f64::consts::PI * hue_index as f64 / 720.0;
                let midpoint = 0.5 * (expected_lower[index] + expected_upper[index]);
                let xyz =
                    reference_oklab_to_xyz([lightness, midpoint * hue.cos(), midpoint * hue.sin()]);
                let rgb = mat_vec(&output_space.matrix_xyz_to_rgb, &xyz);
                if rgb.iter().all(|v| *v >= -1e-6 && *v <= 1.0 + 1e-6) {
                    expected_lower[index] = midpoint;
                } else {
                    expected_upper[index] = midpoint;
                }
            }
        }
    }
    let table_error = gpu_table
        .iter()
        .zip(&expected_lower)
        .map(|(a, b)| (*a as f64 - *b).abs())
        .fold(0.0, f64::max);
    assert!(table_error <= 1e-5, "CMax table max error {table_error}");
    let mut actual = vec![0.0; expected.data.len()];
    output_buffer.read_f32(&mut actual).unwrap();
    let mut max_error = 0.0f64;
    for (actual, expected) in actual.into_iter().zip(&expected.data) {
        assert!(actual.is_finite());
        let error = (actual as f64 - expected).abs();
        if error > max_error {
            max_error = error;
        }
    }
    assert!(
        max_error <= 2e-4,
        "Oklch lightness={:?}: max error {max_error}",
        lightness_compression
    );
}

#[test]
fn gpu_built_cmax_table_matches_oklch_reference() {
    check_oklch_reference(Some([0.7, 1.0, 2.2]));
    check_oklch_reference(None);
}

#[cfg(test)]
mod cam16;
#[cfg(test)]
mod diffusion;
mod diffusion_fused;
mod diffusion_schedule;
mod diffusion_tiled;
#[cfg(test)]
mod filters;
#[cfg(test)]
mod halation;
#[cfg(test)]
mod hanatos;
#[cfg(test)]
mod hanatos_io;
#[cfg(test)]
mod hanatos_variants;
mod hybrid_mip;
#[cfg(test)]
mod jzazbz;
#[cfg(test)]
mod native_enlarger;
#[cfg(test)]
mod native_scanner;
#[cfg(test)]
mod oklrab;
#[cfg(test)]
mod prepared;
mod preprocess;
#[cfg(test)]
mod printing;
#[cfg(test)]
mod reductions;
#[cfg(test)]
mod statistics;
#[cfg(test)]
mod stochastic;
pub(crate) mod unified;
