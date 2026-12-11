//! Native scanner CMY-cube construction and sequential PCHIP interpolation.
//!
//! The GPU receives only static spectral profile arrays. It builds the original
//! logarithmic XYZ cube, all three native slope arrays and the per-cell extrema,
//! then evaluates physical-CMY inputs in one submission. The independently
//! generated Rust LUT below is a test oracle only and is never uploaded.

use super::*;
use spektrafilm::runtime::services::SpectralLUTService;
use spektrafilm::runtime::stages::{nanmax_columns, nanmin_columns};
use spektrafilm::util::fast_interp_lut::PchipLut;
use spektrafilm::util::lut::create_lut_3d;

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

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct NativeScannerParams {
    resolution: u32,
    bands: u32,
    sample_count: u32,
    row_stride: u32,
    data_min: [f32; 4],
    data_max: [f32; 4],
    normalization: f32,
    pad0: f32,
    pad1: f32,
    pad2: f32,
}

const _: () = assert!(std::mem::size_of::<NativeScannerParams>() == 64);

fn output_storage(context: &GpuContext, values: usize) -> std::sync::Arc<GpuBuffer> {
    std::sync::Arc::new(
        context
            .buffer(
                (values * std::mem::size_of::<f32>()) as u64,
                vk::BufferUsageFlags::STORAGE_BUFFER,
            )
            .unwrap(),
    )
}

fn spectral_values(values: &[f64]) -> Vec<f32> {
    values.iter().map(|value| *value as f32).collect()
}

fn scanner_bounds(
    photo: &spektrafilm::RuntimePhotoParams,
    scan_film: bool,
) -> ([f64; 3], [f64; 3]) {
    if scan_film {
        (
            photo.film_render.grain.density_min.map(|value| -value),
            nanmax_columns(&photo.film.data.density_curves),
        )
    } else {
        (
            nanmin_columns(&photo.print.data.density_curves),
            nanmax_columns(&photo.print.data.density_curves),
        )
    }
}

fn physical_samples(data_min: [f64; 3], data_max: [f64; 3]) -> RgbImage {
    // Exactly hit both endpoints, every side of the domain, and coordinates
    // below/above it. The remaining samples cross cells at non-binary fractions
    // so the native Hermite slopes and local clamps are all exercised.
    let fractions = [
        [-0.35, -0.2, -0.1],
        [0.0, 0.0, 0.0],
        [1.0, 1.0, 1.0],
        [1.1, 1.25, 1.4],
        [0.0, 0.5, 1.0],
        [1.0, 0.5, 0.0],
        [-0.1, 0.5, 0.5],
        [1.1, 0.5, 0.5],
        [0.5, -0.1, 0.5],
        [0.5, 1.1, 0.5],
        [0.5, 0.5, -0.1],
        [0.5, 0.5, 1.1],
        [1e-7, 0.333_333_34, 0.666_666_7],
        [0.999_999, 0.666_666_7, 0.333_333_34],
        [0.137, 0.619, 0.283],
        [0.731, 0.113, 0.907],
    ];
    let extra = (0..48).map(|index| {
        let item = index as f64;
        [
            -0.05 + (item * 0.173_205_080_7 % 1.1),
            (item * 0.314_159_265_4 + 0.037) % 1.0,
            -0.025 + (item * 0.271_828_182_8 + 0.091) % 1.05,
        ]
    });
    let values: Vec<f64> = fractions
        .into_iter()
        .chain(extra)
        .flat_map(|coord| {
            (0..3).map(move |channel| {
                data_min[channel] + coord[channel] * (data_max[channel] - data_min[channel])
            })
        })
        .collect();
    RgbImage::new(values.len() / 3, 1, values).unwrap()
}

fn maximum_error(actual: &[f32], expected: &[f64]) -> f64 {
    assert_eq!(actual.len(), expected.len());
    actual
        .iter()
        .zip(expected)
        .map(|(actual, expected)| (*actual as f64 - expected).abs())
        .fold(0.0, f64::max)
}

fn check_native_case(context: &GpuContext, resolution: usize, scan_film: bool) {
    let photo = init_params("kodak_portra_400", "kodak_portra_endura").unwrap();
    let (data_min, data_max) = scanner_bounds(&photo, scan_film);
    let calculator = ScanCalc {
        film: photo.film.clone(),
        print: photo.print.clone(),
        scan_film,
    };
    let spectral_calculation = |image: &RgbImage| calculator.cmy_to_log_xyz(image).unwrap();
    let input = physical_samples(data_min, data_max);

    // This service call is the configured native PCHIP runtime oracle, not a
    // direct-spectral result substituted for an interpolated result.
    let mut lut_service = SpectralLUTService::new(resolution);
    let expected = lut_service.spectral_compute_scanner(
        &input,
        &spectral_calculation,
        data_min,
        data_max,
        true,
    );
    let expected_cube = create_lut_3d(&spectral_calculation, data_min, data_max, resolution);
    let expected_pchip = PchipLut::prepare(&expected_cube);

    let profile = if scan_film { &photo.film } else { &photo.print };
    let illuminant = standard_illuminant(&profile.info.viewing_illuminant).unwrap();
    let normalization = 1.0
        / illuminant
            .iter()
            .enumerate()
            .map(|(index, value)| value * CMFS[index][1])
            .sum::<f64>();
    let parameters = params(
        context,
        &NativeScannerParams {
            resolution: resolution as u32,
            bands: 81,
            sample_count: input.data.len() as u32 / 3,
            row_stride: input.width as u32,
            data_min: [
                data_min[0] as f32,
                data_min[1] as f32,
                data_min[2] as f32,
                0.0,
            ],
            data_max: [
                data_max[0] as f32,
                data_max[1] as f32,
                data_max[2] as f32,
                0.0,
            ],
            normalization: normalization as f32,
            pad0: 0.0,
            pad1: 0.0,
            pad2: 0.0,
        },
    );
    let channel_density = storage(
        context,
        &spectral_values(&profile.data.channel_density.concat()),
    );
    let base_density = storage(context, &spectral_values(&profile.data.base_density));
    let illuminant = storage(context, &spectral_values(&illuminant));
    let response_weights: Vec<f32> = CMFS
        .iter()
        .flat_map(|weights| weights.map(|value| value as f32))
        .collect();
    let response_weights = storage(context, &response_weights);
    let input_values = spectral_values(&input.data);
    let input_buffer = storage(context, &input_values);

    let cube_values = resolution.pow(3) * 3;
    let cell_values = (resolution - 1).pow(3) * 3;
    let cube = output_storage(context, cube_values);
    let slope_x = output_storage(context, cube_values);
    let slope_y = output_storage(context, cube_values);
    let slope_z = output_storage(context, cube_values);
    let cell_min = output_storage(context, cell_values);
    let cell_max = output_storage(context, cell_values);
    let output = output_storage(context, expected.data.len());

    let cube_kernel = Kernel::new_conforming(
        context,
        "reference-native-scanner-cube",
        NATIVE_SCANNER_CUBE_SHADER,
        6,
    )
    .unwrap();
    let slopes_kernel = Kernel::new_conforming(
        context,
        "reference-native-scanner-slopes",
        NATIVE_SCANNER_SLOPES_SHADER,
        5,
    )
    .unwrap();
    let cells_kernel = Kernel::new_conforming(
        context,
        "reference-native-scanner-cells",
        NATIVE_SCANNER_CELLS_SHADER,
        4,
    )
    .unwrap();
    let eval_kernel = Kernel::new_conforming(
        context,
        "reference-native-scanner-eval",
        NATIVE_SCANNER_EVAL_SHADER,
        9,
    )
    .unwrap();

    let mut graph = ComputeGraph::new(context, 4).unwrap();
    graph
        .dispatch(
            &cube_kernel,
            &[
                &parameters,
                &channel_density,
                &base_density,
                &illuminant,
                &response_weights,
                &cube,
            ],
            resolution.pow(3),
            1,
        )
        .unwrap();
    graph
        .dispatch(
            &slopes_kernel,
            &[&parameters, &cube, &slope_x, &slope_y, &slope_z],
            resolution.pow(3),
            1,
        )
        .unwrap();
    graph
        .dispatch(
            &cells_kernel,
            &[&parameters, &cube, &cell_min, &cell_max],
            (resolution - 1).pow(3),
            1,
        )
        .unwrap();
    graph
        .dispatch(
            &eval_kernel,
            &[
                &parameters,
                &input_buffer,
                &cube,
                &slope_x,
                &slope_y,
                &slope_z,
                &cell_min,
                &cell_max,
                &output,
            ],
            input.width,
            1,
        )
        .unwrap();
    assert_eq!(graph.operation_count(), 4);
    let execution = graph.finish().unwrap();
    assert_eq!(execution.frame_submissions, 1);
    assert_eq!(execution.dispatches, 4);

    // All device work is complete before the first read. In particular, no CPU
    // native-cube values are generated for upload between these dispatches.
    let mut actual_cube = vec![0.0; cube_values];
    let mut actual_slope_x = vec![0.0; cube_values];
    let mut actual_slope_y = vec![0.0; cube_values];
    let mut actual_slope_z = vec![0.0; cube_values];
    let mut actual_cell_min = vec![0.0; cell_values];
    let mut actual_cell_max = vec![0.0; cell_values];
    let mut actual = vec![0.0; expected.data.len()];
    cube.read_f32(&mut actual_cube).unwrap();
    slope_x.read_f32(&mut actual_slope_x).unwrap();
    slope_y.read_f32(&mut actual_slope_y).unwrap();
    slope_z.read_f32(&mut actual_slope_z).unwrap();
    cell_min.read_f32(&mut actual_cell_min).unwrap();
    cell_max.read_f32(&mut actual_cell_max).unwrap();
    output.read_f32(&mut actual).unwrap();

    let errors = [
        ("cube", maximum_error(&actual_cube, &expected_pchip.lut)),
        (
            "slope_x",
            maximum_error(&actual_slope_x, &expected_pchip.slope_x),
        ),
        (
            "slope_y",
            maximum_error(&actual_slope_y, &expected_pchip.slope_y),
        ),
        (
            "slope_z",
            maximum_error(&actual_slope_z, &expected_pchip.slope_z),
        ),
        (
            "cell_min",
            maximum_error(&actual_cell_min, &expected_pchip.cell_min),
        ),
        (
            "cell_max",
            maximum_error(&actual_cell_max, &expected_pchip.cell_max),
        ),
        ("samples", maximum_error(&actual, &expected.data)),
    ];
    assert!(actual.iter().all(|value| value.is_finite()));
    eprintln!(
        "native scanner N={resolution}, scan_film={scan_film}, samples={}: {errors:?}",
        input.width
    );
    for (stage, error) in errors {
        assert!(
            error <= 2e-4,
            "native scanner N={resolution}, scan_film={scan_film}, {stage}: max_abs={error}"
        );
    }
}

#[test]
fn native_scanner_shaders_compile_as_vulkan_11_spirv() {
    for (name, source) in [
        ("native scanner cube", NATIVE_SCANNER_CUBE_SHADER),
        ("native scanner slopes", NATIVE_SCANNER_SLOPES_SHADER),
        ("native scanner cells", NATIVE_SCANNER_CELLS_SHADER),
        ("native scanner eval", NATIVE_SCANNER_EVAL_SHADER),
    ] {
        let words = crate::context::compile_vulkan_11_conforming(source, name).unwrap();
        assert_eq!(words[0], 0x0723_0203);
        assert_eq!(words[1] & 0xffff_0000, 0x0001_0000);
        assert_eq!((words[1] >> 8) & 0xff, 3);
    }
}

#[test]
fn native_scanner_n4_matches_tables_and_runtime_with_domain_clamps() {
    let Some(context) = GpuContext::new() else {
        eprintln!("no Vulkan 1.1 compute adapter; skipping native scanner N=4 test");
        return;
    };
    for scan_film in [true, false] {
        check_native_case(&context, 4, scan_film);
    }
}

#[test]
fn native_scanner_n9_matches_tables_and_runtime_with_domain_clamps() {
    let Some(context) = GpuContext::new() else {
        eprintln!("no Vulkan 1.1 compute adapter; skipping native scanner N=9 test");
        return;
    };
    for scan_film in [true, false] {
        check_native_case(&context, 9, scan_film);
    }
}
