//! Test-only CAM16-UCS output gamut compression on Vulkan compute.
//!
//! The CPU prepares an immutable viewing-context profile. Every table sample
//! and every source pixel is otherwise transformed by the WGSL kernels.

use super::*;
use spektrafilm::color::cam16::{Cam16Context, MATRIX_16};
use spektrafilm::color::xy_to_xyz;
use spektrafilm::util::gamut_compression::compress_rgb_cam16ucs;

const CAM16_BUILDER_SHADER: &str = concat!(
    include_str!("cam16.wgsl"),
    "\n",
    include_str!("cam16_cmax.wgsl")
);
const CAM16_OUTPUT_SHADER: &str = concat!(
    include_str!("cam16.wgsl"),
    "\n",
    include_str!("cam16_output.wgsl")
);

const TABLE_N_L: usize = 64;
const TABLE_N_H: usize = 720;
const TABLE_N_BISECT: usize = 18;
const CMAX_UPPER: f64 = 150.0;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Cam16Params {
    width: u32,
    height: u32,
    _reserved0: u32,
    _reserved1: u32,
    rgb_to_xyz: [[f32; 4]; 3],
    xyz_to_rgb: [[f32; 4]; 3],
    matrix16: [[f32; 4]; 3],
    inverse16: [[f32; 4]; 3],
    d_rgb: [f32; 4],
    view0: [f32; 4],
    view1: [f32; 4],
    view2: [f32; 4],
    knee: [f32; 4],
    lightness: [f32; 4],
    domain: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<Cam16Params>() == 320);

fn cam16_profile(
    space: &str,
    width: usize,
    height: usize,
    knee: [f64; 3],
    lightness: Option<[f64; 3]>,
) -> Cam16Params {
    let space = find_rgb_space(space).unwrap();
    let white = xy_to_xyz(space.whitepoint);
    let context = Cam16Context::new(white, 64.0, 20.0);
    let jp_white = context.xyz_to_ucs(white)[0];
    let lightness = lightness.map_or([0.0; 4], |value| {
        [value[0] as f32, value[1] as f32, value[2] as f32, 1.0]
    });
    Cam16Params {
        width: width as u32,
        height: height as u32,
        _reserved0: 0,
        _reserved1: 0,
        rgb_to_xyz: shader_matrix(space.matrix_rgb_to_xyz),
        xyz_to_rgb: shader_matrix(space.matrix_xyz_to_rgb),
        matrix16: shader_matrix(MATRIX_16),
        inverse16: shader_matrix(context.inverse_16),
        d_rgb: [
            context.d_rgb[0] as f32,
            context.d_rgb[1] as f32,
            context.d_rgb[2] as f32,
            0.0,
        ],
        view0: [
            context.f_l as f32,
            context.n as f32,
            context.n_bb as f32,
            context.n_cb as f32,
        ],
        view1: [
            context.a_w as f32,
            context.c as f32,
            context.z as f32,
            context.nc as f32,
        ],
        view2: [
            context.f_l.powf(0.25) as f32,
            (1.64 - 0.29_f64.powf(context.n)).powf(0.73) as f32,
            0.007,
            0.0228,
        ],
        knee: [knee[0] as f32, knee[1] as f32, knee[2] as f32, 0.0],
        lightness,
        domain: [1.0, 110.0, CMAX_UPPER as f32, jp_white as f32],
    }
}

fn build_gpu_cmax(context: &GpuContext, space: &str, knee: [f64; 3]) -> std::sync::Arc<GpuBuffer> {
    let builder = Kernel::new_conforming(
        context,
        "reference-cam16-cmax-builder",
        CAM16_BUILDER_SHADER,
        3,
    )
    .unwrap();
    let lower = storage(context, &vec![0.0; TABLE_N_L * TABLE_N_H]);
    let upper = storage(context, &vec![CMAX_UPPER as f32; TABLE_N_L * TABLE_N_H]);
    let profile = params(
        context,
        &cam16_profile(space, TABLE_N_H, TABLE_N_L, knee, None),
    );
    let mut graph = ComputeGraph::new(context, TABLE_N_BISECT).unwrap();
    for _ in 0..TABLE_N_BISECT {
        graph
            .dispatch(&builder, &[&profile, &lower, &upper], TABLE_N_H, TABLE_N_L)
            .unwrap();
    }
    graph.finish().unwrap();
    lower
}

fn build_cpu_cmax(space: &str) -> Vec<f64> {
    let space = find_rgb_space(space).unwrap();
    let white = xy_to_xyz(space.whitepoint);
    let context = Cam16Context::new(white, 64.0, 20.0);
    let mut lower = vec![0.0; TABLE_N_L * TABLE_N_H];
    let mut upper = vec![CMAX_UPPER; TABLE_N_L * TABLE_N_H];
    for _ in 0..TABLE_N_BISECT {
        for lightness_index in 0..TABLE_N_L {
            let lightness = 1.0 + (110.0 - 1.0) * lightness_index as f64 / 63.0;
            for hue_index in 0..TABLE_N_H {
                let index = lightness_index * TABLE_N_H + hue_index;
                let hue = -std::f64::consts::PI
                    + 2.0 * std::f64::consts::PI * hue_index as f64 / TABLE_N_H as f64;
                let midpoint = 0.5 * (lower[index] + upper[index]);
                let xyz =
                    context.ucs_to_xyz([lightness, midpoint * hue.cos(), midpoint * hue.sin()]);
                let rgb = mat_vec(&space.matrix_xyz_to_rgb, &xyz);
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

fn source_image() -> RgbImage {
    RgbImage::new(
        8,
        4,
        vec![
            // Neutral axis, including black, diffuse white and HDR white.
            0.0, 0.0, 0.0, 0.001, 0.001, 0.001, 0.184, 0.184, 0.184, 0.5, 0.5, 0.5, 1.0, 1.0, 1.0,
            2.0, 2.0, 2.0, 4.0, 4.0, 4.0, 0.05, 0.08, 0.12,
            // sRGB primaries, secondaries and exact gamut corners/faces.
            1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0,
            1.0, 1.0, 0.5, 0.0, 0.0, 0.5, 1.0,
            // Source-specific saturated, negative and over-range excursions.
            1.2, -0.1, 0.2, -0.05, 0.3, 0.1, 0.2, 1.4, -0.08, 2.0, 0.4, -0.2, 0.9, 0.02, 0.03, 0.02,
            0.08, 0.8, 0.7, 0.15, 0.025, -0.02, 0.2, 0.3,
            // Near-axis colours exercise achromatic and inverse-hue branches.
            0.18, 0.180001, 0.179999, 0.2, 0.20001, 0.2, 0.2, 0.2, 0.19999, 0.3, 0.1, 0.2, 0.1, 0.2,
            0.3, 0.1, 0.3, 0.2, 0.01, 0.012, 0.02, 0.6, 0.9, 0.1,
        ],
    )
    .unwrap()
}

fn run_output(
    context: &GpuContext,
    table: &std::sync::Arc<GpuBuffer>,
    input: &RgbImage,
    space: &str,
    knee: [f64; 3],
    lightness: Option<[f64; 3]>,
) -> Vec<f32> {
    let kernel =
        Kernel::new_conforming(context, "reference-cam16-output", CAM16_OUTPUT_SHADER, 4).unwrap();
    let input_values: Vec<f32> = input.data.iter().map(|value| *value as f32).collect();
    let input_buffer = storage(context, &input_values);
    let output_buffer = std::sync::Arc::new(
        context
            .buffer(
                input.data.len() as u64 * 4,
                vk::BufferUsageFlags::STORAGE_BUFFER,
            )
            .unwrap(),
    );
    let profile = params(
        context,
        &cam16_profile(space, input.width, input.height, knee, lightness),
    );
    let mut graph = ComputeGraph::new(context, 1).unwrap();
    graph
        .dispatch(
            &kernel,
            &[&profile, &input_buffer, &output_buffer, table],
            input.width,
            input.height,
        )
        .unwrap();
    graph.finish().unwrap();
    let mut actual = vec![0.0; input.data.len()];
    output_buffer.read_f32(&mut actual).unwrap();
    actual
}

#[test]
fn cam16_shaders_compile_as_vulkan_11_spirv() {
    for (name, source) in [
        ("cam16-cmax", CAM16_BUILDER_SHADER),
        ("cam16-output", CAM16_OUTPUT_SHADER),
    ] {
        let words = crate::context::compile_vulkan_11_conforming(source, name).unwrap();
        assert_eq!(words[0], 0x0723_0203);
        assert_eq!(words[1] & 0xffff_0000, 0x0001_0000);
        assert_eq!((words[1] >> 8) & 0xff, 3);
    }
}

#[test]
fn gpu_cmax_and_cam16ucs_output_match_cpu_reference() {
    let Some(context) = GpuContext::new() else {
        eprintln!("no Vulkan 1.1 compute adapter; skipping CAM16-UCS test");
        return;
    };
    let knee = [0.0, 1.0, 6.0];
    let table = build_gpu_cmax(&context, "sRGB", knee);
    let mut gpu_table = vec![0.0; TABLE_N_L * TABLE_N_H];
    table.read_f32(&mut gpu_table).unwrap();
    let cpu_table = build_cpu_cmax("sRGB");
    let quantum = CMAX_UPPER / (1u32 << TABLE_N_BISECT) as f64;
    let mut table_error = 0.0f64;
    for (index, (actual, expected)) in gpu_table.iter().zip(&cpu_table).enumerate() {
        assert!(
            actual.is_finite(),
            "non-finite C_max at table index {index}"
        );
        table_error = table_error.max((*actual as f64 - expected).abs());
    }
    assert!(
        table_error <= 2.0 * quantum,
        "CAM16 C_max table max error {table_error} (two quanta {})",
        2.0 * quantum
    );

    let input = source_image();
    for lightness in [Some([0.7, 1.0, 2.2]), None] {
        let expected: Vec<f64> = input
            .data
            .as_chunks::<3>()
            .0
            .iter()
            .flat_map(|rgb| {
                compress_rgb_cam16ucs(*rgb, "sRGB", knee, lightness)
                    .unwrap()
                    .to_vec()
            })
            .collect();
        let actual = run_output(&context, &table, &input, "sRGB", knee, lightness);
        let mut max_error = 0.0f64;
        for (index, (actual, expected)) in actual.iter().zip(&expected).enumerate() {
            assert!(
                actual.is_finite(),
                "CAM16 lightness={lightness:?}: non-finite output at component {index}"
            );
            assert!(expected.is_finite(), "non-finite CPU fixture at {index}");
            max_error = max_error.max((*actual as f64 - expected).abs());
        }
        assert!(
            max_error <= 2e-4,
            "CAM16-UCS lightness={lightness:?}: max error {max_error}"
        );
    }
}
