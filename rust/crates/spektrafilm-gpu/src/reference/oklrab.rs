use super::*;

const OKLRAB_SHADER: &str = concat!(
    include_str!("numeric.wgsl"),
    "\n",
    include_str!("transfer.wgsl"),
    "\n",
    include_str!("oklab.wgsl"),
    "\n",
    include_str!("oklrab.wgsl")
);
const OKLRAB_CMAX_SHADER: &str = concat!(
    include_str!("numeric.wgsl"),
    "\n",
    include_str!("oklab.wgsl"),
    "\n",
    include_str!("oklrab_cmax.wgsl")
);

const IDENTITY: [[f64; 3]; 3] = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
const OKLRAB_K1: f64 = 0.206;
const OKLRAB_K2: f64 = 0.03;
const OKLRAB_K3: f64 = (1.0 + OKLRAB_K1) / (1.0 + OKLRAB_K2);

fn build_gpu_table(
    context: &GpuContext,
    output_matrix: [[f64; 3]; 3],
) -> std::sync::Arc<GpuBuffer> {
    let builder = Kernel::new_conforming(
        context,
        "reference-oklrab-cmax-builder",
        OKLRAB_CMAX_SHADER,
        3,
    )
    .unwrap();
    let lower = storage(context, &vec![0.0; 64 * 720]);
    let upper = storage(context, &vec![0.5; 64 * 720]);
    let cmax_params = params(
        context,
        &CmaxParams {
            width: 720,
            height: 64,
            chroma_upper: 0.5,
            _pad: 0,
            output_matrix: shader_matrix(output_matrix),
            m2_inverse: shader_matrix(mat_inv(&OKLAB_M2)),
            m1_inverse: shader_matrix(mat_inv(&OKLAB_M1)),
        },
    );
    let mut graph = ComputeGraph::new(context, 18).unwrap();
    for _ in 0..18 {
        graph
            .dispatch(&builder, &[&cmax_params, &lower, &upper], 720, 64)
            .unwrap();
    }
    graph.finish().unwrap();
    lower
}

fn build_cpu_table(output_matrix: &[[f64; 3]; 3]) -> Vec<f64> {
    let mut lower = vec![0.0; 64 * 720];
    let mut upper = vec![0.5; 64 * 720];
    for _ in 0..18 {
        for lr_index in 0..64 {
            for hue_index in 0..720 {
                let index = lr_index * 720 + hue_index;
                let lr = 0.02 + (1.0 - 0.02) * lr_index as f64 / 63.0;
                let hue =
                    -std::f64::consts::PI + 2.0 * std::f64::consts::PI * hue_index as f64 / 720.0;
                let midpoint = 0.5 * (lower[index] + upper[index]);
                let lightness = (lr * (lr + OKLRAB_K1)) / (OKLRAB_K3 * (lr + OKLRAB_K2));
                let xyz =
                    reference_oklab_to_xyz([lightness, midpoint * hue.cos(), midpoint * hue.sin()]);
                let rgb = mat_vec(output_matrix, &xyz);
                if rgb.iter().all(|v| *v >= -1e-6 && *v <= 1.0 + 1e-6) {
                    lower[index] = midpoint;
                } else {
                    upper[index] = midpoint;
                }
            }
        }
    }
    lower
}

fn test_image() -> RgbImage {
    RgbImage::new(
        4,
        2,
        vec![
            0.2, 0.1, 0.3, 0.6, 0.9, 0.1, -0.1, 0.2, 0.3, 1.2, -0.1, 0.2, 0.184, 0.184, 0.184, 0.9,
            0.4, 0.05, 0.02, 0.08, 0.25, 0.7, 0.3, 0.6,
        ],
    )
    .unwrap()
}

fn check_output(spec: spektrafilm::params::OutputGamutCompressSpec, label: &str) {
    let Some(context) = GpuContext::new() else {
        eprintln!("no Vulkan 1.1 compute adapter; skipping Oklrab output test ({label})");
        return;
    };
    let output_space = find_rgb_space("sRGB").unwrap();
    let cmax_table = if spec.algorithm == "oklrab" {
        build_gpu_table(&context, output_space.matrix_xyz_to_rgb)
    } else {
        storage(&context, &[0.0])
    };
    let kernel = Kernel::new_conforming(&context, "reference-oklrab", OKLRAB_SHADER, 4).unwrap();
    let input = test_image();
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
    let lightness = spec.lightness_compression.map_or([0.0; 4], |values| {
        [values[0] as f32, values[1] as f32, values[2] as f32, 1.0]
    });
    let flags = if spec.algorithm == "oklrab" {
        if spec.lightness_compression.is_some() {
            8 | 32
        } else {
            8
        }
    } else {
        0
    };
    let output_params = params(
        &context,
        &OutputParams {
            width: input.width as u32,
            height: input.height as u32,
            flags,
            _pad: 0,
            output_matrix: shader_matrix(output_space.matrix_xyz_to_rgb),
            cat_matrix: shader_matrix(IDENTITY),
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
    let mut graph = ComputeGraph::new(&context, 1).unwrap();
    graph
        .dispatch(
            &kernel,
            &[&output_params, &input_buffer, &output_buffer, &cmax_table],
            input.width,
            input.height,
        )
        .unwrap();
    graph.finish().unwrap();

    let mut actual = vec![0.0; expected.data.len()];
    output_buffer.read_f32(&mut actual).unwrap();
    let mut max_error = 0.0f64;
    for (actual, expected) in actual.into_iter().zip(&expected.data) {
        assert!(actual.is_finite(), "{label}: non-finite output");
        max_error = max_error.max((actual as f64 - expected).abs());
    }
    assert!(max_error <= 2e-4, "{label}: max error {max_error}");
    eprintln!("{label}: max_abs={max_error:e}");
}

#[test]
fn oklrab_shaders_compile_as_vulkan_11_spirv() {
    for (name, source) in [
        ("oklrab", OKLRAB_SHADER),
        ("oklrab_cmax", OKLRAB_CMAX_SHADER),
    ] {
        let words = crate::context::compile_vulkan_11(source, name).unwrap();
        assert_eq!(words[0], 0x0723_0203);
        assert_eq!(words[1] & 0xffff_0000, 0x0001_0000);
        assert_eq!((words[1] >> 8) & 0xff, 3);
    }
}

#[test]
fn gpu_built_oklrab_table_matches_independent_cpu_bisection() {
    let Some(context) = GpuContext::new() else {
        eprintln!("no Vulkan 1.1 compute adapter; skipping Oklrab table test");
        return;
    };
    let output_space = find_rgb_space("sRGB").unwrap();
    let gpu_table = build_gpu_table(&context, output_space.matrix_xyz_to_rgb);
    let mut actual = vec![0.0; 64 * 720];
    gpu_table.read_f32(&mut actual).unwrap();
    assert!(actual.iter().all(|value| value.is_finite()));
    let expected = build_cpu_table(&output_space.matrix_xyz_to_rgb);
    let max_error = actual
        .iter()
        .zip(&expected)
        .map(|(actual, expected)| (*actual as f64 - expected).abs())
        .fold(0.0, f64::max);
    assert!(max_error <= 1e-5, "Oklrab CMax table max error {max_error}");
    eprintln!("Oklrab CMax table: max_abs={max_error:e}");
}

#[test]
fn output_off_matches_reference() {
    let photo = init_params("kodak_portra_400", "kodak_portra_endura").unwrap();
    let mut spec = photo.io.output_gamut_compress;
    spec.algorithm = "off".to_string();
    check_output(spec, "output off");
}

#[test]
fn oklrab_default_knee_and_lightness_match_reference() {
    let photo = init_params("kodak_portra_400", "kodak_portra_endura").unwrap();
    let mut spec = photo.io.output_gamut_compress;
    spec.algorithm = "oklrab".to_string();
    check_output(spec, "Oklrab default knee/lightness");
}

#[test]
fn oklrab_without_lightness_compression_matches_reference() {
    let photo = init_params("kodak_portra_400", "kodak_portra_endura").unwrap();
    let mut spec = photo.io.output_gamut_compress;
    spec.algorithm = "oklrab".to_string();
    spec.lightness_compression = None;
    check_output(spec, "Oklrab lightness_compression=None");
}
