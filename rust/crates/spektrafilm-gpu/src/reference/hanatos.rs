//! GPU-resident Hanatos 2025 spectral recovery differential tests.
//!
//! Covered here are the immutable f32 transport of the original float16
//! spectra, stock `erf4` adaptation windows with reference-illuminant
//! compensation, direct `poly4` correction surfaces, both profile adaptation
//! switches, CAT16 RGB→XYZ, shared input CCTF decoding, `tri2quad`, B scaling,
//! and reflected/normalized 16-tap Mitchell TC sampling. Building and using the
//! response is one compute graph; there is no intermediate image or TC readback.
//!
//! Deliberately outside this B1 slice: `poly4_warp_xy`, input-gamut LUT remaps,
//! optional source-spectrum Gaussian blur, and custom `logiflex8` windows.
//! The tests explicitly disable only input gamut compression and reject the
//! other unimplemented configurations rather than silently approximating them.
//! The bundled Portra stock uses erf4 and keeps its Hanatos defaults (window
//! on, surface off) in these tests. Its separate global default input-gamut
//! remap is the one disabled IO feature; this is not full-default-IO coverage.

use super::*;

const HANATOS_SIZE: usize = 192;
const HANATOS_BANDS: usize = 81;
const HANATOS_SETUP_SHADER: &str = concat!(
    include_str!("hanatos_common.wgsl"),
    "\n",
    include_str!("hanatos_setup.wgsl")
);
const HANATOS_TABLE_SHADER: &str = concat!(
    include_str!("hanatos_common.wgsl"),
    "\n",
    include_str!("hanatos_table.wgsl")
);
const HANATOS_FORWARD_SHADER: &str = concat!(
    include_str!("numeric.wgsl"),
    "\n",
    include_str!("transfer.wgsl"),
    "\n",
    include_str!("hanatos_forward.wgsl")
);

#[repr(C)]
#[derive(Clone, Copy, Default, bytemuck::Pod, bytemuck::Zeroable)]
struct HanatosBuildParams {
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
struct HanatosForwardParams {
    width: u32,
    height: u32,
    cctf: u32,
    _pad: u32,
    rgb_to_xyz: [[f32; 4]; 3],
    cat16: [[f32; 4]; 3],
}

fn actual_stock() -> spektrafilm::RuntimePhotoParams {
    let mut photo = init_params("kodak_portra_400", "kodak_portra_endura").unwrap();
    // Input-gamut remap-resampling is a separate optional TC-remap pass and is
    // not hidden in this slice. All film/Hanatos defaults remain untouched.
    photo.io.input_gamut_compress.active = false;
    assert_eq!(photo.settings.spectral_gaussian_blur, 0.0);
    assert_eq!(photo.camera.filter_uv[0], 0.0);
    assert_eq!(photo.camera.filter_ir[0], 0.0);
    assert!(
        photo.film.data.hanatos2025_adaptation_window_params.len() < 8,
        "custom logiflex8 windows are outside this erf4 differential slice"
    );
    photo
}

fn linear_sensitivity(photo: &spektrafilm::RuntimePhotoParams) -> Vec<Vec<f64>> {
    assert_eq!(photo.film.data.log_sensitivity.len(), HANATOS_BANDS);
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
        [HANATOS_SIZE, HANATOS_SIZE, HANATOS_BANDS]
    );
    // This is transport unpacking only. The generated file is the verbatim
    // little-endian f32 copy of the Python float16 irradiance LUT. All spectral
    // contraction and adaptation arithmetic happens in the submitted kernels.
    spektrafilm::generated_data::HANATOS_SPECTRA_LUT_F32
        .as_chunks::<4>()
        .0
        .iter()
        .map(|bytes| f32::from_le_bytes(*bytes))
        .collect()
}

fn reference_illuminant(photo: &spektrafilm::RuntimePhotoParams) -> [f64; HANATOS_BANDS] {
    standard_illuminant(&photo.film.info.reference_illuminant).unwrap()
}

fn build_params(
    photo: &spektrafilm::RuntimePhotoParams,
    apply_window: bool,
    apply_surface: bool,
) -> HanatosBuildParams {
    let window = &photo.film.data.hanatos2025_adaptation_window_params;
    let p = |index: usize, default: f64| window.get(index).copied().unwrap_or(default);
    assert!(
        window.len() < 8,
        "logiflex8 requires its own differential implementation"
    );
    assert_eq!(
        photo.settings.spectral_gaussian_blur, 0.0,
        "source-spectrum Gaussian blur is outside this slice"
    );
    assert!(
        !photo.io.input_gamut_compress.active,
        "active input gamut remapping must not be silently skipped"
    );

    let illuminant = reference_illuminant(photo);
    let reference_xy = spektrafilm::color::illuminant_xy_from_spectrum(&illuminant);
    let center = spektrafilm::util::spectral_upsampling::tri2quad(reference_xy);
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
    let surface_coefficients = coefficients.as_chunks::<4>().0.to_vec();
    HanatosBuildParams {
        size: HANATOS_SIZE as u32,
        bands: HANATOS_BANDS as u32,
        apply_window: u32::from(apply_window),
        apply_surface: u32::from(apply_surface),
        window_uv: [
            p(0, 0.0) as f32,
            p(1, 1.0) as f32,
            p(2, 780.0) as f32,
            p(3, 1.0) as f32,
        ],
        surface_center: [
            center[0] as f32,
            center[1] as f32,
            reference_xy[0] as f32,
            reference_xy[1] as f32,
        ],
        surface_coefficients: surface_coefficients.try_into().unwrap(),
    }
}

fn adaptation(
    photo: &spektrafilm::RuntimePhotoParams,
    apply_window: bool,
    apply_surface: bool,
) -> spektrafilm::util::spectral_upsampling::HanatosAdaptation {
    let mut adaptation = spektrafilm::util::spectral_upsampling::HanatosAdaptation::from_profile(
        &photo.film.data,
        &photo.film.info.reference_illuminant,
    );
    adaptation.apply_window = apply_window;
    adaptation.apply_surface = apply_surface;
    assert_eq!(adaptation.spectral_gaussian_blur, 0.0);
    adaptation
}

fn expected_table(
    photo: &spektrafilm::RuntimePhotoParams,
    sensitivity: &[Vec<f64>],
    apply_window: bool,
    apply_surface: bool,
) -> Vec<f64> {
    spektrafilm::util::spectral_upsampling::compute_hanatos2025_tc_lut(
        sensitivity,
        &adaptation(photo, apply_window, apply_surface),
        None,
    )
    .unwrap()
}

fn pack_sensitivity(sensitivity: &[Vec<f64>]) -> Vec<f32> {
    sensitivity
        .iter()
        .flat_map(|row| row.iter().map(|value| *value as f32))
        .collect()
}

fn pack_illuminant(illuminant: &[f64; HANATOS_BANDS]) -> Vec<f32> {
    illuminant.iter().map(|value| *value as f32).collect()
}

fn gpu_table(
    context: &GpuContext,
    photo: &spektrafilm::RuntimePhotoParams,
    sensitivity: &[Vec<f64>],
    apply_window: bool,
    apply_surface: bool,
) -> std::sync::Arc<GpuBuffer> {
    let setup = Kernel::new_conforming(context, "reference-hanatos-setup", HANATOS_SETUP_SHADER, 4)
        .unwrap();
    let table = Kernel::new_conforming(context, "reference-hanatos-table", HANATOS_TABLE_SHADER, 4)
        .unwrap();
    let build = params(context, &build_params(photo, apply_window, apply_surface));
    let source = storage(context, &source_spectra());
    let sensor = storage(context, &pack_sensitivity(sensitivity));
    let illuminant = storage(context, &pack_illuminant(&reference_illuminant(photo)));
    let prepared = storage(context, &vec![0.0; HANATOS_BANDS * 3]);
    let response = storage(context, &vec![0.0; HANATOS_SIZE * HANATOS_SIZE * 3]);
    let mut graph = ComputeGraph::new(context, 2).unwrap();
    graph
        .dispatch(
            &setup,
            &[&build, &sensor, &illuminant, &prepared],
            HANATOS_BANDS,
            1,
        )
        .unwrap();
    graph
        .dispatch(
            &table,
            &[&build, &source, &prepared, &response],
            HANATOS_SIZE,
            HANATOS_SIZE,
        )
        .unwrap();
    assert_eq!(graph.operation_count(), 2);
    graph.finish().unwrap();
    response
}

fn gpu_raw(
    context: &GpuContext,
    photo: &spektrafilm::RuntimePhotoParams,
    input: &RgbImage,
    sensitivity: &[Vec<f64>],
    apply_window: bool,
    apply_surface: bool,
) -> Vec<f32> {
    let setup = Kernel::new_conforming(context, "reference-hanatos-setup", HANATOS_SETUP_SHADER, 4)
        .unwrap();
    let table = Kernel::new_conforming(context, "reference-hanatos-table", HANATOS_TABLE_SHADER, 4)
        .unwrap();
    let forward = Kernel::new_conforming(
        context,
        "reference-hanatos-forward",
        HANATOS_FORWARD_SHADER,
        4,
    )
    .unwrap();
    let build = params(context, &build_params(photo, apply_window, apply_surface));
    let input_space = find_rgb_space(&photo.io.input_color_space).unwrap();
    let illuminant = reference_illuminant(photo);
    let reference_xy = spektrafilm::color::illuminant_xy_from_spectrum(&illuminant);
    let cat16 = if reference_xy == input_space.whitepoint {
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    } else {
        chromatic_adaptation_matrix(input_space.whitepoint, reference_xy, "CAT16").unwrap()
    };
    let decoding = if photo.io.input_cctf_decoding {
        input_space.cctf_decoding
    } else {
        None
    };
    let forward_params = params(
        context,
        &HanatosForwardParams {
            width: input.width as u32,
            height: input.height as u32,
            cctf: cctf_id(decoding),
            _pad: 0,
            rgb_to_xyz: shader_matrix(input_space.matrix_rgb_to_xyz),
            cat16: shader_matrix(cat16),
        },
    );

    let input_values: Vec<f32> = input.data.iter().map(|value| *value as f32).collect();
    let input_buffer = storage(context, &input_values);
    let source = storage(context, &source_spectra());
    let sensor = storage(context, &pack_sensitivity(sensitivity));
    let illuminant_buffer = storage(context, &pack_illuminant(&illuminant));
    let prepared = storage(context, &vec![0.0; HANATOS_BANDS * 3]);
    let response = storage(context, &vec![0.0; HANATOS_SIZE * HANATOS_SIZE * 3]);
    let raw = storage(context, &vec![0.0; input.data.len()]);

    let mut graph = ComputeGraph::new(context, 3).unwrap();
    graph
        .dispatch(
            &setup,
            &[&build, &sensor, &illuminant_buffer, &prepared],
            HANATOS_BANDS,
            1,
        )
        .unwrap();
    graph
        .dispatch(
            &table,
            &[&build, &source, &prepared, &response],
            HANATOS_SIZE,
            HANATOS_SIZE,
        )
        .unwrap();
    graph
        .dispatch(
            &forward,
            &[&forward_params, &input_buffer, &response, &raw],
            input.width,
            input.height,
        )
        .unwrap();
    // Setup → TC response → raw image is a single device-resident submission.
    assert_eq!(graph.operation_count(), 3);
    graph.finish().unwrap();

    // The sole image readback in the forward path is final raw RGB.
    let mut result = vec![0.0; input.data.len()];
    raw.read_f32(&mut result).unwrap();
    result
}

fn test_image() -> RgbImage {
    let (width, height) = (8usize, 3usize);
    let mut image = RgbImage::from_fn(width, height, |x, y| {
        let pixel = y * width + x;
        if pixel == 0 {
            return [0.184; 3];
        }
        if pixel == 1 {
            return [0.0; 3];
        }
        [
            ((pixel * 37 + 11) % 113) as f64 / 100.0 - 0.06,
            ((pixel * 53 + 7) % 107) as f64 / 100.0 - 0.03,
            ((pixel * 29 + 19) % 109) as f64 / 100.0 - 0.04,
        ]
    });
    image.set_pixel(width - 1, height - 1, [f64::NAN, 0.25, 0.5]);
    image
}

fn check_raw_case(
    context: &GpuContext,
    photo: &spektrafilm::RuntimePhotoParams,
    input: &RgbImage,
    sensitivity: &[Vec<f64>],
    apply_window: bool,
    apply_surface: bool,
    label: &str,
) {
    let table = expected_table(photo, sensitivity, apply_window, apply_surface);
    let expected = spektrafilm::util::spectral_upsampling::rgb_to_raw_hanatos2025(
        input,
        sensitivity,
        &photo.io.input_color_space,
        photo.io.input_cctf_decoding,
        &photo.film.info.reference_illuminant,
        Some(&table),
    )
    .unwrap();
    let actual = gpu_raw(
        context,
        photo,
        input,
        sensitivity,
        apply_window,
        apply_surface,
    );
    assert!(actual.iter().all(|value| value.is_finite()), "{label}");
    let pixels = input.width * input.height;
    let nan_pixel = pixels - 1;
    assert_eq!(&actual[nan_pixel * 3..nan_pixel * 3 + 3], &[0.0; 3]);
    let mut max_error = 0.0f64;
    for (index, (actual, expected)) in actual
        .iter()
        .zip(&expected.data)
        .take(nan_pixel * 3)
        .enumerate()
    {
        let error = (*actual as f64 - expected).abs();
        assert!(
            error <= 2e-4,
            "{label}, component {index}: expected {expected}, got {actual}, error {error}"
        );
        max_error = max_error.max(error);
    }
    eprintln!("{label}: final raw max_abs={max_error:.9e}");
}

#[test]
fn hanatos_shaders_compile_as_vulkan_11_spirv() {
    for (name, shader) in [
        ("hanatos-setup", HANATOS_SETUP_SHADER),
        ("hanatos-table", HANATOS_TABLE_SHADER),
        ("hanatos-forward", HANATOS_FORWARD_SHADER),
    ] {
        let words = crate::context::compile_vulkan_11_conforming(shader, name).unwrap();
        assert_eq!(words[0], 0x0723_0203);
        assert_eq!(words[1] & 0xffff_0000, 0x0001_0000);
        assert_eq!((words[1] >> 8) & 0xff, 3);
    }
}

#[test]
fn gpu_tc_table_matches_stock_cpu_oracle() {
    let Some(context) = GpuContext::new() else {
        eprintln!("no Vulkan 1.1 compute adapter; skipping Hanatos TC test");
        return;
    };
    let photo = actual_stock();
    let sensitivity = linear_sensitivity(&photo);
    for (window, surface) in [(true, false), (false, false), (true, true), (false, true)] {
        let expected = expected_table(&photo, &sensitivity, window, surface);
        let response = gpu_table(&context, &photo, &sensitivity, window, surface);
        let mut actual = vec![0.0; expected.len()];
        response.read_f32(&mut actual).unwrap();
        assert!(actual.iter().all(|value| value.is_finite()));
        let mut max_error = 0.0f64;
        let mut worst = 0usize;
        for (index, (actual, expected)) in actual.iter().zip(&expected).enumerate() {
            let error = (*actual as f64 - expected).abs();
            if error > max_error {
                max_error = error;
                worst = index;
            }
        }
        eprintln!("window={window}, surface={surface}: TC max_abs={max_error:.9e} at {worst}");
        assert!(
            max_error <= 3e-5,
            "window={window}, surface={surface}: TC max error {max_error} at {worst}; expected {}, got {}",
            expected[worst], actual[worst]
        );
    }
}

#[test]
fn default_hanatos_adaptation_raw_matches_cpu_in_one_device_resident_graph() {
    let Some(context) = GpuContext::new() else {
        eprintln!("no Vulkan 1.1 compute adapter; skipping Hanatos forward test");
        return;
    };
    let photo = actual_stock();
    assert!(photo.settings.apply_hanatos2025_adaptation_window);
    assert!(!photo.settings.apply_hanatos2025_adaptation_surface);
    assert_eq!(photo.io.input_color_space, "ProPhoto RGB");
    assert!(!photo.io.input_cctf_decoding);
    let sensitivity = linear_sensitivity(&photo);
    check_raw_case(
        &context,
        &photo,
        &test_image(),
        &sensitivity,
        photo.settings.apply_hanatos2025_adaptation_window,
        photo.settings.apply_hanatos2025_adaptation_surface,
        "Portra default ProPhoto/linear/window",
    );
}

#[test]
fn encoded_srgb_and_poly4_surface_match_cpu() {
    let Some(context) = GpuContext::new() else {
        eprintln!("no Vulkan 1.1 compute adapter; skipping Hanatos CCTF/surface test");
        return;
    };
    let mut photo = actual_stock();
    photo.io.input_color_space = "sRGB".to_string();
    photo.io.input_cctf_decoding = true;
    let sensitivity = linear_sensitivity(&photo);
    check_raw_case(
        &context,
        &photo,
        &test_image(),
        &sensitivity,
        true,
        true,
        "Portra sRGB/eotf/window/poly4",
    );
}
