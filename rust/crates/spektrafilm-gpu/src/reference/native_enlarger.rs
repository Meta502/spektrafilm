//! Independent native-enlarger PCHIP slice.
//!
//! The spectral cube, its per-axis monotone slopes, and its local cell ranges
//! are all generated on the GPU. The CPU reference service is used only as a
//! test oracle after the single setup/prepare/apply submission has completed.

use super::*;
use spektrafilm::model::color_filters::DichroicFilters;
use spektrafilm::model::illuminants::standard_illuminant;
use spektrafilm::runtime::services::{EnlargerService, SpectralLUTService};
use spektrafilm::runtime::stages::{nanmax_columns, FilmingStage};
use spektrafilm::util::fast_interp_lut::PchipLut;
use spektrafilm::{RuntimePhotoParams, Simulator, TAP_CMY_FILM, TAP_LOG_E_PRINT};

const ENLARGER_SETUP_SHADER: &str = include_str!("native_enlarger_setup.wgsl");
const ENLARGER_PREPARE_SHADER: &str = include_str!("native_enlarger_prepare.wgsl");
const ENLARGER_RUNTIME_SHADER: &str = include_str!("native_enlarger_runtime.wgsl");

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct NativeEnlargerParams {
    width: u32,
    height: u32,
    lut_size: u32,
    flags: u32,
    bounds_min: [f32; 4],
    bounds_max: [f32; 4],
    filter_cc: [f32; 4],
    preflash_cc_exposure: [f32; 4],
}

struct DeviceSources {
    film_channel_density: std::sync::Arc<GpuBuffer>,
    film_base_density: std::sync::Arc<GpuBuffer>,
    print_sensitivity: std::sync::Arc<GpuBuffer>,
    source_illuminant: std::sync::Arc<GpuBuffer>,
    dichroic_transmittance: std::sync::Arc<GpuBuffer>,
    midgray_density: std::sync::Arc<GpuBuffer>,
    compensated_midgray_density: std::sync::Arc<GpuBuffer>,
}

struct NativeOutput {
    samples: Vec<f32>,
    slope_x: Vec<f32>,
    slope_y: Vec<f32>,
    slope_z: Vec<f32>,
    cell_min: Vec<f32>,
    cell_max: Vec<f32>,
    image: Vec<f32>,
}

fn empty_storage(context: &GpuContext, elements: usize) -> std::sync::Arc<GpuBuffer> {
    std::sync::Arc::new(
        context
            .buffer(
                (elements * std::mem::size_of::<f32>()) as u64,
                vk::BufferUsageFlags::STORAGE_BUFFER,
            )
            .unwrap(),
    )
}

fn spectral_storage(context: &GpuContext, values: &[f64]) -> std::sync::Arc<GpuBuffer> {
    storage(
        context,
        &values.iter().map(|value| *value as f32).collect::<Vec<_>>(),
    )
}

fn enlarger_bounds(photo: &RuntimePhotoParams) -> ([f64; 3], [f64; 3]) {
    (
        photo.film_render.grain.density_min.map(|value| -value),
        nanmax_columns(&photo.film.data.density_curves),
    )
}

fn portra_endura(size: usize) -> RuntimePhotoParams {
    let mut photo = init_params("kodak_portra_400", "kodak_portra_endura").unwrap();
    photo.io.scan_film = false;
    photo.settings.rgb_to_raw_method = "mallett2019".to_string();
    photo.settings.neutral_print_filters_from_database = false;
    photo.settings.use_enlarger_lut = true;
    photo.settings.lut_resolution = size;
    photo.camera.exposure_compensation_ev = 0.375;
    photo.enlarger.print_exposure = 1.0;
    photo.enlarger.print_exposure_compensation = true;
    photo.enlarger.normalize_print_exposure = true;
    photo.enlarger.y_filter_shift = 7.0;
    photo.enlarger.m_filter_shift = -5.0;
    photo.enlarger.preflash_exposure = 0.0125;
    photo.enlarger.preflash_y_filter_shift = -9.0;
    photo.enlarger.preflash_m_filter_shift = 13.0;
    photo.enlarger.diffusion_filter.active = false;
    photo.scanner.black_correction = false;
    photo.scanner.white_correction = false;
    photo
}

fn upload_sources(context: &GpuContext, photo: &RuntimePhotoParams) -> DeviceSources {
    let sensitivity = photo
        .print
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
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>()
        .concat();
    let source_illuminant = standard_illuminant(&photo.enlarger.illuminant).unwrap();
    let filters = DichroicFilters::new("custom").unwrap();
    let filter_values = filters
        .filters
        .iter()
        .flat_map(|row| row.iter().copied())
        .collect::<Vec<_>>();

    // These are two one-pixel correction spectra, not any portion of the cube.
    // Reuse the reference stage to mirror the configured midgray/compensation
    // source definitions exactly before uploading them as immutable tables.
    let filming = FilmingStage {
        film: photo.film.clone(),
        film_render: photo.film_render.clone(),
        camera: photo.camera.clone(),
        io: photo.io.clone(),
        settings: photo.settings.clone(),
        input_adjust: photo.input_adjust.clone(),
        rng_seed: 0,
        micro_seed: 0,
        highlight_max: None,
    };
    let mut lut_service = SpectralLUTService::new(photo.settings.lut_resolution);
    let mut enlarger = EnlargerService::new(photo.enlarger.clone());
    filming
        .compute_density_spectral_midgray_to_balance_print(&mut lut_service, &mut enlarger)
        .unwrap();
    let midgray = enlarger.density_spectral_midgray.unwrap().data;
    let compensated = enlarger
        .density_spectral_midgray_comp
        .map_or_else(|| midgray.clone(), |spectrum| spectrum.data);

    DeviceSources {
        film_channel_density: spectral_storage(context, &photo.film.data.channel_density.concat()),
        film_base_density: spectral_storage(context, &photo.film.data.base_density),
        print_sensitivity: spectral_storage(context, &sensitivity),
        source_illuminant: spectral_storage(context, &source_illuminant),
        dichroic_transmittance: spectral_storage(context, &filter_values),
        midgray_density: spectral_storage(context, &midgray),
        compensated_midgray_density: spectral_storage(context, &compensated),
    }
}

fn shader_params(
    photo: &RuntimePhotoParams,
    image: &RgbImage,
    size: usize,
) -> NativeEnlargerParams {
    let (minimum, maximum) = enlarger_bounds(photo);
    let enlarger = &photo.enlarger;
    NativeEnlargerParams {
        width: image.width as u32,
        height: image.height as u32,
        lut_size: size as u32,
        flags: u32::from(enlarger.normalize_print_exposure)
            | (u32::from(enlarger.print_exposure_compensation) << 1),
        bounds_min: [minimum[0] as f32, minimum[1] as f32, minimum[2] as f32, 0.0],
        bounds_max: [maximum[0] as f32, maximum[1] as f32, maximum[2] as f32, 0.0],
        filter_cc: [
            enlarger.c_filter_neutral as f32,
            (enlarger.m_filter_neutral + enlarger.m_filter_shift) as f32,
            (enlarger.y_filter_neutral + enlarger.y_filter_shift) as f32,
            0.0,
        ],
        preflash_cc_exposure: [
            enlarger.c_filter_neutral as f32,
            (enlarger.m_filter_neutral + enlarger.preflash_m_filter_shift) as f32,
            (enlarger.y_filter_neutral + enlarger.preflash_y_filter_shift) as f32,
            enlarger.preflash_exposure as f32,
        ],
    }
}

fn run_native_enlarger(
    context: &GpuContext,
    photo: &RuntimePhotoParams,
    sources: &DeviceSources,
    image: &RgbImage,
    size: usize,
) -> (NativeOutput, crate::graph::ExecutionReport) {
    let setup = Kernel::new_conforming(
        context,
        "reference-native-enlarger-setup",
        ENLARGER_SETUP_SHADER,
        9,
    )
    .unwrap();
    let prepare = Kernel::new_conforming(
        context,
        "reference-native-enlarger-prepare",
        ENLARGER_PREPARE_SHADER,
        7,
    )
    .unwrap();
    let runtime = Kernel::new_conforming(
        context,
        "reference-native-enlarger-runtime",
        ENLARGER_RUNTIME_SHADER,
        9,
    )
    .unwrap();
    let parameters = params(context, &shader_params(photo, image, size));
    let input = storage(
        context,
        &image
            .data
            .iter()
            .map(|value| *value as f32)
            .collect::<Vec<_>>(),
    );
    let sample_count = size * size * size * 3;
    let cell_count = (size - 1) * (size - 1) * (size - 1) * 3;
    let samples = empty_storage(context, sample_count);
    let slope_x = empty_storage(context, sample_count);
    let slope_y = empty_storage(context, sample_count);
    let slope_z = empty_storage(context, sample_count);
    let cell_min = empty_storage(context, cell_count);
    let cell_max = empty_storage(context, cell_count);
    let output = empty_storage(context, image.data.len());

    let mut graph = ComputeGraph::new(context, 3).unwrap();
    graph
        .dispatch(
            &setup,
            &[
                &parameters,
                &sources.film_channel_density,
                &sources.film_base_density,
                &sources.print_sensitivity,
                &sources.source_illuminant,
                &sources.dichroic_transmittance,
                &sources.midgray_density,
                &sources.compensated_midgray_density,
                &samples,
            ],
            size,
            size * size,
        )
        .unwrap();
    graph
        .dispatch(
            &prepare,
            &[
                &parameters,
                &samples,
                &slope_x,
                &slope_y,
                &slope_z,
                &cell_min,
                &cell_max,
            ],
            size,
            size * size,
        )
        .unwrap();
    graph
        .dispatch(
            &runtime,
            &[
                &parameters,
                &input,
                &samples,
                &slope_x,
                &slope_y,
                &slope_z,
                &cell_min,
                &cell_max,
                &output,
            ],
            image.width,
            image.height,
        )
        .unwrap();
    let report = graph.finish().unwrap();

    // All readbacks are final results of the same submission. There is no
    // sample/slope round trip between setup, preparation, and image application.
    let mut result = NativeOutput {
        samples: vec![0.0; sample_count],
        slope_x: vec![0.0; sample_count],
        slope_y: vec![0.0; sample_count],
        slope_z: vec![0.0; sample_count],
        cell_min: vec![0.0; cell_count],
        cell_max: vec![0.0; cell_count],
        image: vec![0.0; image.data.len()],
    };
    samples.read_f32(&mut result.samples).unwrap();
    slope_x.read_f32(&mut result.slope_x).unwrap();
    slope_y.read_f32(&mut result.slope_y).unwrap();
    slope_z.read_f32(&mut result.slope_z).unwrap();
    cell_min.read_f32(&mut result.cell_min).unwrap();
    cell_max.read_f32(&mut result.cell_max).unwrap();
    output.read_f32(&mut result.image).unwrap();
    (result, report)
}

fn lut_grid(photo: &RuntimePhotoParams, size: usize) -> RgbImage {
    let (minimum, maximum) = enlarger_bounds(photo);
    RgbImage::from_fn(size, size * size, |k, row| {
        let indices = [row / size, row % size, k];
        let mut cmy = [0.0; 3];
        for channel in 0..3 {
            cmy[channel] = minimum[channel]
                + (maximum[channel] - minimum[channel]) * indices[channel] as f64
                    / (size - 1) as f64;
        }
        cmy
    })
}

fn exercise_image(photo: &RuntimePhotoParams) -> RgbImage {
    let (minimum, maximum) = enlarger_bounds(photo);
    let deltas = [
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
                minimum[0] - 0.2 * deltas[0],
                minimum[1] - 0.2 * deltas[1],
                minimum[2] - 0.2 * deltas[2],
            ],
            5 => [
                maximum[0] + 0.2 * deltas[0],
                maximum[1] + 0.2 * deltas[1],
                maximum[2] + 0.2 * deltas[2],
            ],
            6 => [
                minimum[0] - 0.1 * deltas[0],
                center[1],
                maximum[2] + 0.1 * deltas[2],
            ],
            7 => [
                minimum[0] + 1e-5 * deltas[0],
                minimum[1] + 1e-5 * deltas[1],
                minimum[2] + 1e-5 * deltas[2],
            ],
            8 => [
                maximum[0] - 1e-5 * deltas[0],
                maximum[1] - 1e-5 * deltas[1],
                maximum[2] - 1e-5 * deltas[2],
            ],
            _ => {
                let mut cmy = [0.0; 3];
                for channel in 0..3 {
                    let coordinate = ((pixel * 17 + channel * 11) % 97) as f64 / 96.0;
                    cmy[channel] = minimum[channel] + deltas[channel] * (0.025 + 0.95 * coordinate);
                }
                cmy
            }
        }
    })
}

fn max_abs(actual: &[f32], expected: &[f64]) -> f64 {
    assert_eq!(actual.len(), expected.len());
    actual
        .iter()
        .zip(expected)
        .map(|(actual, expected)| (*actual as f64 - expected).abs())
        .fold(0.0, f64::max)
}

fn assert_local_cell_ranges(
    result: &NativeOutput,
    photo: &RuntimePhotoParams,
    image: &RgbImage,
    size: usize,
) {
    let (minimum, maximum) = enlarger_bounds(photo);
    let minimum = minimum.map(|value| value as f32);
    let maximum = maximum.map(|value| value as f32);
    let cell_size = size - 1;
    let scale = cell_size as f32;
    for (pixel, input) in image.data.as_chunks::<3>().0.iter().enumerate() {
        let mut base = [0usize; 3];
        for channel in 0..3 {
            let normalized =
                (input[channel] as f32 - minimum[channel]) / (maximum[channel] - minimum[channel]);
            let coordinate = (normalized * scale).clamp(0.0, scale);
            base[channel] = if coordinate >= scale {
                size - 2
            } else {
                coordinate.floor() as usize
            };
        }
        let cell = ((base[0] * cell_size + base[1]) * cell_size + base[2]) * 3;
        for channel in 0..3 {
            let value = result.image[pixel * 3 + channel];
            assert!(
                value.is_finite(),
                "non-finite runtime output at pixel {pixel}"
            );
            assert!(
                value >= result.cell_min[cell + channel]
                    && value <= result.cell_max[cell + channel],
                "pixel {pixel}, channel {channel}: {value} outside cell [{}, {}]",
                result.cell_min[cell + channel],
                result.cell_max[cell + channel]
            );
        }
    }
}

#[test]
fn native_enlarger_shaders_compile_as_vulkan_11_spirv() {
    for (name, source) in [
        ("native-enlarger-setup", ENLARGER_SETUP_SHADER),
        ("native-enlarger-prepare", ENLARGER_PREPARE_SHADER),
        ("native-enlarger-runtime", ENLARGER_RUNTIME_SHADER),
    ] {
        let words = crate::context::compile_vulkan_11_conforming(source, name).unwrap();
        assert_eq!(words[0], 0x0723_0203);
        assert_eq!(words[1] & 0xffff_0000, 0x0001_0000);
        assert_eq!((words[1] >> 8) & 0xff, 3);
    }
}

#[test]
fn portra_endura_n4_n9_tables_and_images_match_reference_with_endpoint_clamps() {
    let Some(context) = GpuContext::new() else {
        eprintln!("no Vulkan 1.1 compute adapter; skipping native enlarger test");
        return;
    };
    for size in [4usize, 9usize] {
        let photo = portra_endura(size);
        let sources = upload_sources(&context, &photo);
        let image = exercise_image(&photo);

        let grid = lut_grid(&photo, size);
        let mut direct_photo = photo.clone();
        direct_photo.settings.use_enlarger_lut = false;
        let expected_samples = Simulator::new(direct_photo)
            .unwrap()
            .process_between(&grid, TAP_CMY_FILM, TAP_LOG_E_PRINT)
            .unwrap()
            .data;
        let expected_prepared = PchipLut::prepare(&expected_samples);
        let expected_image = Simulator::new(photo.clone())
            .unwrap()
            .process_between(&image, TAP_CMY_FILM, TAP_LOG_E_PRINT)
            .unwrap()
            .data;

        let (actual, report) = run_native_enlarger(&context, &photo, &sources, &image, size);
        assert_eq!(report.frame_submissions, 1);
        assert_eq!(report.dispatches, 3);
        assert_eq!(report.operations, 3);

        let sample_error = max_abs(&actual.samples, &expected_samples);
        let slope_x_error = max_abs(&actual.slope_x, &expected_prepared.slope_x);
        let slope_y_error = max_abs(&actual.slope_y, &expected_prepared.slope_y);
        let slope_z_error = max_abs(&actual.slope_z, &expected_prepared.slope_z);
        let cell_min_error = max_abs(&actual.cell_min, &expected_prepared.cell_min);
        let cell_max_error = max_abs(&actual.cell_max, &expected_prepared.cell_max);
        let image_error = max_abs(&actual.image, &expected_image);
        println!(
            "N={size}: samples={sample_error:.9e}, slope_x={slope_x_error:.9e}, \
             slope_y={slope_y_error:.9e}, slope_z={slope_z_error:.9e}, \
             cell_min={cell_min_error:.9e}, cell_max={cell_max_error:.9e}, image={image_error:.9e}"
        );
        for (label, error) in [
            ("samples", sample_error),
            ("slope_x", slope_x_error),
            ("slope_y", slope_y_error),
            ("slope_z", slope_z_error),
            ("cell_min", cell_min_error),
            ("cell_max", cell_max_error),
            ("LUT image", image_error),
        ] {
            assert!(error <= 2e-4, "N={size}, {label}: max_abs={error}");
        }

        assert_local_cell_ranges(&actual, &photo, &image, size);
        for channel in 0..3 {
            let below = actual.image[4 * 3 + channel];
            let above = actual.image[5 * 3 + channel];
            let low_endpoint = actual.samples[channel];
            let high_endpoint = actual.samples[actual.samples.len() - 3 + channel];
            assert!((below - low_endpoint).abs() <= 2e-6);
            assert!((above - high_endpoint).abs() <= 2e-6);
        }
    }
}
