//! Independent GPU Hanatos input-gamut remap differential tests.
//!
//! The integrated paths generate the original per-stock TC response, remap it,
//! and recover raw RGB in one [`ComputeGraph`] submission. Only the completed
//! remap and raw products are read. Arbitrary-size remap tests upload a
//! synthetic source table as test input, but its resampling is still entirely
//! GPU-side. Both the reference `xy` radial compressor and `oklch` (including
//! GPU spectral-locus C_max construction) are covered.
//!
//! This package deliberately rejects source-spectrum Gaussian blur,
//! `poly4_warp_xy`, `logiflex8`, and unknown input algorithms. It does not
//! claim coverage for those branches or alter the actual Portra defaults.

use super::*;

const IO_SIZE: usize = 192;
const IO_BANDS: usize = 81;
const CMAX_SIZE: usize = 64 * 720;
const IO_SETUP_SHADER: &str = concat!(
    include_str!("hanatos_common.wgsl"),
    "\n",
    include_str!("hanatos_setup.wgsl")
);
const IO_TABLE_SHADER: &str = concat!(
    include_str!("hanatos_common.wgsl"),
    "\n",
    include_str!("hanatos_table.wgsl")
);
const IO_REMAP_SHADER: &str = concat!(
    include_str!("oklab.wgsl"),
    "\n",
    include_str!("hanatos_io_remap.wgsl")
);
const IO_CMAX_SHADER: &str = concat!(
    include_str!("oklab.wgsl"),
    "\n",
    include_str!("hanatos_io_cmax.wgsl")
);
const IO_FORWARD_SHADER: &str = concat!(
    include_str!("numeric.wgsl"),
    "\n",
    include_str!("transfer.wgsl"),
    "\n",
    include_str!("hanatos_forward.wgsl")
);

#[repr(C)]
#[derive(Clone, Copy, Default, bytemuck::Pod, bytemuck::Zeroable)]
struct IoBuildParams {
    size: u32,
    bands: u32,
    apply_window: u32,
    apply_surface: u32,
    window_uv: [f32; 4],
    surface_center: [f32; 4],
    surface_coefficients: [[f32; 4]; 12],
}

#[repr(C)]
#[derive(Clone, Copy, Default, bytemuck::Pod, bytemuck::Zeroable)]
struct IoForwardParams {
    width: u32,
    height: u32,
    cctf: u32,
    _pad: u32,
    rgb_to_xyz: [[f32; 4]; 3],
    cat16: [[f32; 4]; 3],
}

#[repr(C)]
#[derive(Clone, Copy, Default, bytemuck::Pod, bytemuck::Zeroable)]
struct RemapParams {
    size: u32,
    algorithm: u32,
    locus_count: u32,
    _pad: u32,
    knee: [f32; 4],
    reference_xy: [f32; 4],
    m2_inverse: [[f32; 4]; 3],
    m1_inverse: [[f32; 4]; 3],
}

const _: () = assert!(std::mem::size_of::<RemapParams>() == 144);

fn actual_stock() -> spektrafilm::RuntimePhotoParams {
    // Unlike the baseline sibling package, do not disable the global-default
    // active input remap or change any film/adaptation parameter.
    init_params("kodak_portra_400", "kodak_portra_endura").unwrap()
}

fn algorithm_id(spec: &spektrafilm::InputGamutCompressSpec) -> Result<u32, String> {
    if !spec.active {
        return Err("the active IO graph does not accept a remap-off specification".into());
    }
    match spec.algorithm.as_str() {
        "xy" => Ok(0),
        "oklch" => Ok(1),
        other => Err(format!("unsupported input-gamut algorithm {other:?}")),
    }
}

fn validate_supported(photo: &spektrafilm::RuntimePhotoParams) -> Result<u32, String> {
    if photo.settings.spectral_gaussian_blur != 0.0 {
        return Err("source-spectrum Gaussian blur is not implemented".into());
    }
    if photo.film.data.hanatos2025_adaptation_window_params.len() >= 8 {
        return Err("logiflex8 adaptation windows are not implemented".into());
    }
    if photo.settings.apply_hanatos2025_adaptation_surface
        && photo
            .film
            .data
            .hanatos2025_adaptation_surface_params
            .iter()
            .any(|row| row.len() > 15)
    {
        return Err("poly4_warp_xy adaptation surfaces are not implemented".into());
    }
    algorithm_id(&photo.io.input_gamut_compress)
}

fn linear_sensitivity(photo: &spektrafilm::RuntimePhotoParams) -> Vec<Vec<f64>> {
    assert_eq!(photo.film.data.log_sensitivity.len(), IO_BANDS);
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
        [IO_SIZE, IO_SIZE, IO_BANDS]
    );
    // Transport unpacking is not TC construction: spectral contraction,
    // adaptation, and every subsequent operation remain device-side.
    spektrafilm::generated_data::HANATOS_SPECTRA_LUT_F32
        .as_chunks::<4>()
        .0
        .iter()
        .map(|bytes| f32::from_le_bytes(*bytes))
        .collect()
}

fn reference_illuminant(photo: &spektrafilm::RuntimePhotoParams) -> [f64; IO_BANDS] {
    standard_illuminant(&photo.film.info.reference_illuminant).unwrap()
}

fn reference_xy(photo: &spektrafilm::RuntimePhotoParams) -> [f64; 2] {
    spektrafilm::color::illuminant_xy_from_spectrum(&reference_illuminant(photo))
}

fn build_params(photo: &spektrafilm::RuntimePhotoParams) -> IoBuildParams {
    let window = &photo.film.data.hanatos2025_adaptation_window_params;
    let p = |index: usize, default: f64| window.get(index).copied().unwrap_or(default);
    let reference = reference_xy(photo);
    let center = spektrafilm::util::spectral_upsampling::tri2quad(reference);
    let mut coefficients = [0.0f32; 48];
    for channel in 0..3 {
        for index in 0..15 {
            coefficients[channel * 15 + index] = photo
                .film
                .data
                .hanatos2025_adaptation_surface_params
                .get(channel)
                .and_then(|row| row.get(index))
                .copied()
                .unwrap_or(0.0) as f32;
        }
    }
    IoBuildParams {
        size: IO_SIZE as u32,
        bands: IO_BANDS as u32,
        apply_window: u32::from(photo.settings.apply_hanatos2025_adaptation_window),
        apply_surface: u32::from(photo.settings.apply_hanatos2025_adaptation_surface),
        window_uv: [
            p(0, 0.0) as f32,
            p(1, 1.0) as f32,
            p(2, 780.0) as f32,
            p(3, 1.0) as f32,
        ],
        surface_center: [
            center[0] as f32,
            center[1] as f32,
            reference[0] as f32,
            reference[1] as f32,
        ],
        surface_coefficients: coefficients.as_chunks::<4>().0.to_vec().try_into().unwrap(),
    }
}

fn pack_sensitivity(sensitivity: &[Vec<f64>]) -> Vec<f32> {
    sensitivity
        .iter()
        .flat_map(|row| row.iter().map(|value| *value as f32))
        .collect()
}

fn locus() -> Vec<[f64; 2]> {
    let points = spektrafilm::color::spectral_locus_xy();
    assert_eq!(points.first(), points.last());
    assert!(points.len() >= 4);
    points
}

fn pack_locus(points: &[[f64; 2]]) -> Vec<f32> {
    points
        .iter()
        .flat_map(|point| [point[0] as f32, point[1] as f32])
        .collect()
}

fn remap_params(
    size: usize,
    reference: [f64; 2],
    spec: &spektrafilm::InputGamutCompressSpec,
    locus_count: usize,
) -> Result<RemapParams, String> {
    assert!(size >= 2);
    Ok(RemapParams {
        size: size as u32,
        algorithm: algorithm_id(spec)?,
        locus_count: locus_count as u32,
        _pad: 0,
        knee: [
            spec.knee[0] as f32,
            spec.knee[1] as f32,
            spec.knee[2] as f32,
            0.0,
        ],
        reference_xy: [reference[0] as f32, reference[1] as f32, 0.0, 0.0],
        m2_inverse: shader_matrix(mat_inv(&OKLAB_M2)),
        m1_inverse: shader_matrix(mat_inv(&OKLAB_M1)),
    })
}

fn cmax_buffers(
    context: &GpuContext,
    algorithm: u32,
) -> (std::sync::Arc<GpuBuffer>, std::sync::Arc<GpuBuffer>) {
    if algorithm == 1 {
        (
            storage(context, &vec![0.0; CMAX_SIZE]),
            storage(context, &vec![0.5; CMAX_SIZE]),
        )
    } else {
        (storage(context, &[0.0]), storage(context, &[0.0]))
    }
}

fn finish_cmax(context: &GpuContext, algorithm: u32) -> Option<Kernel> {
    (algorithm == 1).then(|| {
        Kernel::new_conforming(context, "reference-hanatos-io-cmax", IO_CMAX_SHADER, 4).unwrap()
    })
}

fn record_cmax(
    graph: &mut ComputeGraph<'_>,
    kernel: Option<&Kernel>,
    remap: &std::sync::Arc<GpuBuffer>,
    locus: &std::sync::Arc<GpuBuffer>,
    lower: &std::sync::Arc<GpuBuffer>,
    upper: &std::sync::Arc<GpuBuffer>,
) {
    if let Some(kernel) = kernel {
        for _ in 0..18 {
            graph
                .dispatch(kernel, &[remap, locus, lower, upper], 720, 64)
                .unwrap();
        }
    }
}

fn read_f32(buffer: &GpuBuffer, len: usize) -> Vec<f32> {
    let mut output = vec![0.0; len];
    buffer.read_f32(&mut output).unwrap();
    output
}

fn gpu_remap_table(
    context: &GpuContext,
    size: usize,
    source: &[f32],
    reference: [f64; 2],
    spec: &spektrafilm::InputGamutCompressSpec,
) -> (Vec<f32>, usize) {
    assert_eq!(source.len(), size * size * 3);
    let points = locus();
    let remap_values = remap_params(size, reference, spec, points.len()).unwrap();
    let remap_buffer = params(context, &remap_values);
    let remap = Kernel::new_conforming(
        context,
        "reference-hanatos-io-remap-table",
        IO_REMAP_SHADER,
        5,
    )
    .unwrap();
    let cmax = finish_cmax(context, remap_values.algorithm);
    let source = storage(context, source);
    let remapped = storage(context, &vec![0.0; size * size * 3]);
    let locus_buffer = storage(context, &pack_locus(&points));
    let (lower, upper) = cmax_buffers(context, remap_values.algorithm);
    let mut graph = ComputeGraph::new(context, if cmax.is_some() { 19 } else { 1 }).unwrap();
    record_cmax(
        &mut graph,
        cmax.as_ref(),
        &remap_buffer,
        &locus_buffer,
        &lower,
        &upper,
    );
    graph
        .dispatch(
            &remap,
            &[&remap_buffer, &source, &remapped, &locus_buffer, &lower],
            size,
            size,
        )
        .unwrap();
    let operations = graph.operation_count();
    let report = graph.finish().unwrap();
    assert_eq!(report.frame_submissions, 1);
    assert_eq!(report.dispatches, operations);
    // The synthetic source is test input, never a host-read intermediate. The
    // only readback is the completed GPU remap.
    (read_f32(&remapped, size * size * 3), operations)
}

fn forward_params(
    context: &GpuContext,
    photo: &spektrafilm::RuntimePhotoParams,
    input: &RgbImage,
) -> std::sync::Arc<GpuBuffer> {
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
    params(
        context,
        &IoForwardParams {
            width: input.width as u32,
            height: input.height as u32,
            cctf: cctf_id(decoding),
            _pad: 0,
            rgb_to_xyz: shader_matrix(input_space.matrix_rgb_to_xyz),
            cat16: shader_matrix(cat16),
        },
    )
}

fn gpu_profile(
    context: &GpuContext,
    photo: &spektrafilm::RuntimePhotoParams,
    sensitivity: &[Vec<f64>],
    input: &RgbImage,
) -> (Vec<f32>, Vec<f32>, usize) {
    let algorithm = validate_supported(photo).unwrap();
    let setup =
        Kernel::new_conforming(context, "reference-hanatos-io-setup", IO_SETUP_SHADER, 4).unwrap();
    let table =
        Kernel::new_conforming(context, "reference-hanatos-io-table", IO_TABLE_SHADER, 4).unwrap();
    let remap =
        Kernel::new_conforming(context, "reference-hanatos-io-remap", IO_REMAP_SHADER, 5).unwrap();
    let forward = Kernel::new_conforming(
        context,
        "reference-hanatos-io-forward",
        IO_FORWARD_SHADER,
        4,
    )
    .unwrap();
    let cmax = finish_cmax(context, algorithm);

    let points = locus();
    let remap_values = remap_params(
        IO_SIZE,
        reference_xy(photo),
        &photo.io.input_gamut_compress,
        points.len(),
    )
    .unwrap();
    let build = params(context, &build_params(photo));
    let forward_values = forward_params(context, photo, input);
    let remap_buffer = params(context, &remap_values);
    let input_values: Vec<f32> = input.data.iter().map(|value| *value as f32).collect();
    let input_buffer = storage(context, &input_values);
    let source = storage(context, &source_spectra());
    let sensor = storage(context, &pack_sensitivity(sensitivity));
    let illuminant = storage(
        context,
        &reference_illuminant(photo)
            .iter()
            .map(|value| *value as f32)
            .collect::<Vec<_>>(),
    );
    let prepared = storage(context, &vec![0.0; IO_BANDS * 3]);
    let original = storage(context, &vec![0.0; IO_SIZE * IO_SIZE * 3]);
    let remapped = storage(context, &vec![0.0; IO_SIZE * IO_SIZE * 3]);
    let raw = storage(context, &vec![0.0; input.data.len()]);
    let locus_buffer = storage(context, &pack_locus(&points));
    let (lower, upper) = cmax_buffers(context, algorithm);

    let operations = if cmax.is_some() { 22 } else { 4 };
    let mut graph = ComputeGraph::new(context, operations).unwrap();
    graph
        .dispatch(
            &setup,
            &[&build, &sensor, &illuminant, &prepared],
            IO_BANDS,
            1,
        )
        .unwrap();
    graph
        .dispatch(
            &table,
            &[&build, &source, &prepared, &original],
            IO_SIZE,
            IO_SIZE,
        )
        .unwrap();
    record_cmax(
        &mut graph,
        cmax.as_ref(),
        &remap_buffer,
        &locus_buffer,
        &lower,
        &upper,
    );
    graph
        .dispatch(
            &remap,
            &[&remap_buffer, &original, &remapped, &locus_buffer, &lower],
            IO_SIZE,
            IO_SIZE,
        )
        .unwrap();
    graph
        .dispatch(
            &forward,
            &[&forward_values, &input_buffer, &remapped, &raw],
            input.width,
            input.height,
        )
        .unwrap();
    assert_eq!(graph.operation_count(), operations);
    let report = graph.finish().unwrap();
    assert_eq!(report.frame_submissions, 1);
    assert_eq!(report.operations, operations);
    assert_eq!(report.copies, 0);

    // Setup → original TC → remap TC → raw is one device-resident graph.
    // Neither the original response nor either C_max work buffer is read back.
    (
        read_f32(&remapped, IO_SIZE * IO_SIZE * 3),
        read_f32(&raw, input.data.len()),
        operations,
    )
}

fn adaptation(
    photo: &spektrafilm::RuntimePhotoParams,
) -> spektrafilm::util::spectral_upsampling::HanatosAdaptation {
    let mut adaptation = spektrafilm::util::spectral_upsampling::HanatosAdaptation::from_profile(
        &photo.film.data,
        &photo.film.info.reference_illuminant,
    );
    adaptation.apply_window = photo.settings.apply_hanatos2025_adaptation_window;
    adaptation.apply_surface = photo.settings.apply_hanatos2025_adaptation_surface;
    adaptation.spectral_gaussian_blur = photo.settings.spectral_gaussian_blur;
    adaptation
}

fn original_table(photo: &spektrafilm::RuntimePhotoParams, sensitivity: &[Vec<f64>]) -> Vec<f64> {
    spektrafilm::util::spectral_upsampling::compute_hanatos2025_tc_lut(
        sensitivity,
        &adaptation(photo),
        None,
    )
    .unwrap()
}

fn max_error(actual: &[f32], expected: &[f64]) -> (f64, usize) {
    assert_eq!(actual.len(), expected.len());
    let mut result = (0.0f64, 0usize);
    for (index, (actual, expected)) in actual.iter().zip(expected).enumerate() {
        let error = (*actual as f64 - expected).abs();
        if error > result.0 {
            result = (error, index);
        }
    }
    result
}

fn max_difference(left: &[f32], right: &[f64]) -> f64 {
    left.iter()
        .zip(right)
        .map(|(left, right)| (*left as f64 - right).abs())
        .fold(0.0, f64::max)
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

fn check_profile_case(
    context: &GpuContext,
    photo: &spektrafilm::RuntimePhotoParams,
    sensitivity: &[Vec<f64>],
    label: &str,
) {
    let input = challenge_image();
    let original = original_table(photo, sensitivity);
    let spec = &photo.io.input_gamut_compress;
    let expected_table = spektrafilm::util::gamut_compression::remap_tc_lut_for_compression(
        &original,
        reference_xy(photo),
        spec,
    )
    .unwrap();
    let expected_raw = spektrafilm::util::spectral_upsampling::rgb_to_raw_hanatos2025(
        &input,
        sensitivity,
        &photo.io.input_color_space,
        photo.io.input_cctf_decoding,
        &photo.film.info.reference_illuminant,
        Some(&expected_table),
    )
    .unwrap();
    let baseline_raw = spektrafilm::util::spectral_upsampling::rgb_to_raw_hanatos2025(
        &input,
        sensitivity,
        &photo.io.input_color_space,
        photo.io.input_cctf_decoding,
        &photo.film.info.reference_illuminant,
        Some(&original),
    )
    .unwrap();
    let (actual_table, actual_raw, operations) = gpu_profile(context, photo, sensitivity, &input);
    assert!(actual_table.iter().all(|value| value.is_finite()));
    assert!(actual_raw.iter().all(|value| value.is_finite()));
    let last = actual_raw.len() - 3;
    assert_eq!(&actual_raw[last..], &[0.0; 3]);

    let (table_error, table_worst) = max_error(&actual_table, &expected_table);
    let (raw_error, raw_worst) = max_error(&actual_raw[..last], &expected_raw.data[..last]);
    let table_impact = max_difference(&actual_table, &original);
    let raw_impact = expected_raw
        .data
        .iter()
        .zip(&baseline_raw.data)
        .map(|(active, baseline)| (active - baseline).abs())
        .fold(0.0, f64::max);
    assert!(
        table_impact > 1e-4,
        "{label}: global-default remap had no measurable TC impact ({table_impact})"
    );
    assert!(
        raw_impact > 2e-4,
        "{label}: tolerance headroom could hide the remap ({raw_impact})"
    );
    assert!(
        table_error <= 3e-5,
        "{label}: TC max_abs={table_error} at {table_worst}; expected {}, got {}",
        expected_table[table_worst],
        actual_table[table_worst]
    );
    assert!(
        raw_error <= 2e-4,
        "{label}: raw max_abs={raw_error} at {raw_worst}; expected {}, got {}",
        expected_raw.data[raw_worst],
        actual_raw[raw_worst]
    );
    eprintln!(
        "{label}: ops={operations}, TC max_abs={table_error:.9e}, remap ΔTC={table_impact:.9e}, forward max_abs={raw_error:.9e}, remap Δraw={raw_impact:.9e}"
    );
}

#[test]
fn io_shaders_compile_as_vulkan_11_spirv() {
    for (name, shader) in [
        ("hanatos-io-setup", IO_SETUP_SHADER),
        ("hanatos-io-table", IO_TABLE_SHADER),
        ("hanatos-io-remap", IO_REMAP_SHADER),
        ("hanatos-io-cmax", IO_CMAX_SHADER),
        ("hanatos-io-forward", IO_FORWARD_SHADER),
    ] {
        let words = crate::context::compile_vulkan_11_conforming(shader, name).unwrap();
        assert_eq!(words[0], 0x0723_0203);
        assert_eq!(words[1] & 0xffff_0000, 0x0001_0000);
        assert_eq!((words[1] >> 8) & 0xff, 3);
    }
}

#[test]
fn unsupported_non_default_adaptation_branches_are_rejected() {
    let mut photo = actual_stock();
    assert!(validate_supported(&photo).is_ok());
    photo.settings.spectral_gaussian_blur = 2.0;
    assert!(validate_supported(&photo).unwrap_err().contains("Gaussian"));
    photo = actual_stock();
    photo.film.data.hanatos2025_adaptation_window_params = vec![0.0; 8];
    assert!(validate_supported(&photo)
        .unwrap_err()
        .contains("logiflex8"));
    photo = actual_stock();
    photo.settings.apply_hanatos2025_adaptation_surface = true;
    photo.film.data.hanatos2025_adaptation_surface_params = vec![vec![0.0; 16]; 3];
    assert!(validate_supported(&photo)
        .unwrap_err()
        .contains("poly4_warp_xy"));
    photo = actual_stock();
    photo.io.input_gamut_compress.algorithm = "not-an-input-algorithm".into();
    assert!(validate_supported(&photo)
        .unwrap_err()
        .contains("unsupported"));
    photo.io.input_gamut_compress.algorithm = "xy".into();
    photo.io.input_gamut_compress.active = false;
    assert!(validate_supported(&photo)
        .unwrap_err()
        .contains("remap-off"));
}

#[test]
fn arbitrary_n_xy_remap_matches_cpu_at_boundaries_and_outside_locus() {
    let Some(context) = GpuContext::new() else {
        eprintln!("no Vulkan 1.1 compute adapter; skipping Hanatos IO xy remap test");
        return;
    };
    for (size, reference, knee) in [
        (2usize, [0.34567, 0.35850], [0.0, 1.0, 6.0]),
        (7, [0.31271, 0.32902], [0.45, 1.25, 2.3]),
        (13, [0.34567, 0.35850], [0.1, 1.0, 4.0]),
    ] {
        let mut source_f32 = Vec::with_capacity(size * size * 3);
        for i in 0..size {
            for j in 0..size {
                let u = i as f64 / (size - 1) as f64;
                let v = j as f64 / (size - 1) as f64;
                for channel in 0..3 {
                    source_f32.push(
                        (0.025 + 0.37 * u + 0.19 * v + 0.23 * u * v + 0.07 * channel as f64) as f32,
                    );
                }
            }
        }
        let spec = spektrafilm::InputGamutCompressSpec {
            active: true,
            algorithm: "xy".into(),
            knee,
        };
        let source: Vec<f64> = source_f32.iter().map(|value| *value as f64).collect();
        let expected = spektrafilm::util::gamut_compression::remap_tc_lut_for_compression(
            &source, reference, &spec,
        )
        .unwrap();
        let (actual, operations) = gpu_remap_table(&context, size, &source_f32, reference, &spec);
        assert_eq!(operations, 1);
        assert!(actual.iter().all(|value| value.is_finite()));
        let (error, worst) = max_error(&actual, &expected);
        let impact = max_difference(&actual, &source);
        assert!(impact > 1e-4, "N={size}: xy remap was hidden");
        assert!(
            error <= 3e-5,
            "N={size}, knee={knee:?}: error {error} at {worst}; expected {}, got {}",
            expected[worst],
            actual[worst]
        );
        eprintln!("xy N={size}, knee={knee:?}: max_abs={error:.9e}, ΔTC={impact:.9e}");
    }
}

#[test]
fn arbitrary_n_oklch_remap_builds_cmax_and_samples_on_gpu() {
    let Some(context) = GpuContext::new() else {
        eprintln!("no Vulkan 1.1 compute adapter; skipping Hanatos IO Oklch remap test");
        return;
    };
    let size = 9usize;
    let reference = [0.34567, 0.35850];
    let mut source_f32 = Vec::with_capacity(size * size * 3);
    for i in 0..size {
        for j in 0..size {
            let u = i as f64 / (size - 1) as f64;
            let v = j as f64 / (size - 1) as f64;
            for channel in 0..3 {
                source_f32.push(
                    (0.04 + 0.29 * u + 0.13 * v + 0.11 * u * v + 0.06 * channel as f64) as f32,
                );
            }
        }
    }
    let spec = spektrafilm::InputGamutCompressSpec {
        active: true,
        algorithm: "oklch".into(),
        knee: [0.0, 1.0, 6.0],
    };
    let source: Vec<f64> = source_f32.iter().map(|value| *value as f64).collect();
    let expected = spektrafilm::util::gamut_compression::remap_tc_lut_for_compression(
        &source, reference, &spec,
    )
    .unwrap();
    let (actual, operations) = gpu_remap_table(&context, size, &source_f32, reference, &spec);
    assert_eq!(operations, 19);
    assert!(actual.iter().all(|value| value.is_finite()));
    let (error, worst) = max_error(&actual, &expected);
    let impact = max_difference(&actual, &source);
    assert!(impact > 1e-4, "Oklch remap was hidden");
    assert!(
        error <= 3e-5,
        "Oklch N={size}: error {error} at {worst}; expected {}, got {}",
        expected[worst],
        actual[worst]
    );
    eprintln!("oklch N={size}: max_abs={error:.9e}, ΔTC={impact:.9e}");
}

#[test]
fn default_xy_remap_and_forward_match_cpu_for_stock_and_changed_sensitivity() {
    let Some(context) = GpuContext::new() else {
        eprintln!("no Vulkan 1.1 compute adapter; skipping Hanatos IO default graph test");
        return;
    };
    let photo = actual_stock();
    assert!(photo.io.input_gamut_compress.active);
    assert_eq!(photo.io.input_gamut_compress.algorithm, "xy");
    assert_eq!(photo.io.input_gamut_compress.knee, [0.0, 1.0, 6.0]);
    assert_eq!(photo.settings.rgb_to_raw_method, "hanatos2025");
    assert!(photo.settings.apply_hanatos2025_adaptation_window);
    assert!(!photo.settings.apply_hanatos2025_adaptation_surface);
    assert_eq!(photo.settings.spectral_gaussian_blur, 0.0);
    let sensitivity = linear_sensitivity(&photo);
    check_profile_case(&context, &photo, &sensitivity, "Portra global-default xy");

    let mut changed = sensitivity.clone();
    for (band, row) in changed.iter_mut().enumerate() {
        let phase = band as f64 * 0.19;
        row[0] *= 1.07 + 0.025 * phase.sin();
        row[1] *= 0.93 + 0.02 * phase.cos();
        row[2] *= 1.03 - 0.015 * phase.sin();
    }
    check_profile_case(
        &context,
        &photo,
        &changed,
        "Portra xy/changed profile sensitivity",
    );
}

#[test]
fn integrated_oklch_setup_cmax_remap_forward_is_one_submission() {
    let Some(context) = GpuContext::new() else {
        eprintln!("no Vulkan 1.1 compute adapter; skipping Hanatos IO Oklch graph test");
        return;
    };
    let mut photo = actual_stock();
    photo.io.input_gamut_compress.algorithm = "oklch".into();
    let sensitivity = linear_sensitivity(&photo);
    check_profile_case(&context, &photo, &sensitivity, "Portra integrated Oklch");
}
