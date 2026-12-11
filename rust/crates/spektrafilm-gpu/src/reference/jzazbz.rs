use super::*;

use spektrafilm::color::jzazbz::{
    jzazbz_to_xyz, xyz_to_jzazbz, LMS_P_TO_IZAZBZ, LMS_TO_XYZ, XYZ_TO_LMS,
};
use spektrafilm::color::xy_to_xyz;
use spektrafilm::params::OutputGamutCompressSpec;

const TABLE_N_L: usize = 64;
const TABLE_N_H: usize = 720;
const TABLE_N_BISECT: usize = 18;
const L_MIN: f64 = 0.002;
const L_MAX: f64 = 0.18;
const CHROMA_UPPER: f64 = 0.3;
const PI: f64 = std::f64::consts::PI;
const TAU: f64 = std::f64::consts::TAU;

const CMAX_SHADER: &str = concat!(
    include_str!("jzazbz_common.wgsl"),
    "\n",
    include_str!("jzazbz_cmax.wgsl")
);
const OUTPUT_SHADER: &str = concat!(
    include_str!("jzazbz_common.wgsl"),
    "\n",
    include_str!("jzazbz_accurate.wgsl"),
    "\n",
    include_str!("jzazbz_output.wgsl")
);
const PROBE_SHADER: &str = concat!(
    include_str!("jzazbz_common.wgsl"),
    "\n",
    include_str!("jzazbz_accurate.wgsl"),
    "\n",
    include_str!("jzazbz_probe.wgsl")
);

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct CmaxParams {
    width: u32,
    height: u32,
    chroma_upper: f32,
    _pad: u32,
    grid: [f32; 4],
    xyz_to_rgb: [[f32; 4]; 3],
    lms_to_xyz: [[f32; 4]; 3],
    izazbz_to_lms_p: [[f32; 4]; 3],
}

#[repr(C)]
#[derive(Clone, Copy, Default, bytemuck::Pod, bytemuck::Zeroable)]
struct OutputParams {
    width: u32,
    height: u32,
    flags: u32,
    _pad: u32,
    rgb_to_xyz: [[f32; 4]; 3],
    xyz_to_rgb: [[f32; 4]; 3],
    xyz_to_lms: [[f32; 4]; 3],
    lms_to_xyz: [[f32; 4]; 3],
    izazbz_to_lms_p: [[f32; 4]; 3],
    knee: [f32; 4],
    lightness: [f32; 4],
    grid: [f32; 4],
    rgb_to_xyz_residual: [[f32; 4]; 3],
    xyz_to_rgb_residual: [[f32; 4]; 3],
    xyz_to_lms_residual: [[f32; 4]; 3],
    lms_to_xyz_residual: [[f32; 4]; 3],
    izazbz_to_lms_p_residual: [[f32; 4]; 3],
}

const _: () = assert!(std::mem::size_of::<CmaxParams>() == 176);
const _: () = assert!(std::mem::size_of::<OutputParams>() == 544);

fn shader_matrix_residual(matrix: [[f64; 3]; 3]) -> [[f32; 4]; 3] {
    let mut columns = [[0.0f32; 4]; 3];
    for column in 0..3 {
        for row in 0..3 {
            let high = matrix[row][column] as f32;
            columns[column][row] = (matrix[row][column] - high as f64) as f32;
        }
    }
    columns
}

fn grid() -> [f32; 4] {
    [L_MIN as f32, L_MAX as f32, -PI as f32, TAU as f32]
}

// Independent f64 test oracle for build_output_table("jzazbz", ...).
fn cpu_cmax_table(xyz_to_rgb: &[[f64; 3]; 3]) -> Vec<f64> {
    let mut lower = vec![0.0; TABLE_N_L * TABLE_N_H];
    let mut upper = vec![CHROMA_UPPER; TABLE_N_L * TABLE_N_H];
    for _ in 0..TABLE_N_BISECT {
        for lightness_index in 0..TABLE_N_L {
            let lightness =
                L_MIN + (L_MAX - L_MIN) * lightness_index as f64 / (TABLE_N_L - 1) as f64;
            for hue_index in 0..TABLE_N_H {
                let hue = -PI + TAU * hue_index as f64 / TABLE_N_H as f64;
                let index = lightness_index * TABLE_N_H + hue_index;
                let midpoint = 0.5 * (lower[index] + upper[index]);
                let xyz = jzazbz_to_xyz([lightness, midpoint * hue.cos(), midpoint * hue.sin()]);
                let rgb = mat_vec(xyz_to_rgb, &xyz.map(|value| value / 100.0));
                if rgb
                    .iter()
                    .all(|value| *value >= -1e-6 && *value <= 1.0 + 1e-6)
                {
                    lower[index] = midpoint;
                } else {
                    upper[index] = midpoint;
                }
            }
        }
    }
    lower
}

// The same periodic/bilinear lookup, used only to construct threshold probes.
fn cpu_cmax_lookup(lightness: f64, hue: f64, table: &[f64]) -> f64 {
    let lightness = lightness.clamp(L_MIN, L_MAX);
    let hue_index = (hue + PI) / (TAU / TABLE_N_H as f64);
    let hue_floor = hue_index.floor();
    let hue_lo = (hue_floor as isize).rem_euclid(TABLE_N_H as isize) as usize;
    let hue_hi = (hue_lo + 1) % TABLE_N_H;
    let hue_fraction = hue_index - hue_floor;
    let lightness_index = (lightness - L_MIN) / (L_MAX - L_MIN) * (TABLE_N_L - 1) as f64;
    let lightness_floor = lightness_index.floor();
    let lightness_lo = (lightness_floor as isize).clamp(0, TABLE_N_L as isize - 2) as usize;
    let lightness_hi = lightness_lo + 1;
    let lightness_fraction = lightness_index - lightness_floor;
    let v00 = table[lightness_lo * TABLE_N_H + hue_lo];
    let v01 = table[lightness_lo * TABLE_N_H + hue_hi];
    let v10 = table[lightness_hi * TABLE_N_H + hue_lo];
    let v11 = table[lightness_hi * TABLE_N_H + hue_hi];
    (v00 * (1.0 - lightness_fraction) * (1.0 - hue_fraction)
        + v01 * (1.0 - lightness_fraction) * hue_fraction
        + v10 * lightness_fraction * (1.0 - hue_fraction)
        + v11 * lightness_fraction * hue_fraction)
        .max(1e-9)
}

fn test_image(table: &[f64], xyz_to_rgb: &[[f64; 3]; 3], knee: [f64; 3]) -> RgbImage {
    let mut pixels = vec![
        [0.0, 0.0, 0.0],
        [0.184, 0.184, 0.184],
        [1.0, 1.0, 1.0],
        [0.2, 0.1, 0.3],
        [0.6, 0.9, 0.1],
        [-0.1, 0.2, 0.3],
        [1.2, -0.1, 0.2],
        [0.9, 0.4, 0.05],
        [0.02, 0.08, 0.25],
        [0.7, 0.3, 0.6],
        [-0.25, -0.1, -0.05],
        [2.0, 1.2, 1.5],
        [1.0e-13, -1.0e-13, 1.0e-7],
        [0.01, 0.9, 0.03],
        [0.05, -0.2, 1.4],
        [4.0, 0.001, 3.0],
    ];
    // Probe the knee itself, both ends of hue periodicity, and both clamped
    // ends of the lightness interpolation domain.
    for (lightness, hue, normalized_chroma) in [
        (0.08, -2.4, knee[0]),
        (0.09, PI - 1.0e-4, 1.05),
        (0.09, -PI + 1.0e-4, 1.05),
        (0.001, 2.9, 0.8),
        (0.2, -0.3, 1.3),
    ] {
        let cmax = cpu_cmax_lookup(lightness, hue, table);
        let xyz = jzazbz_to_xyz([
            lightness,
            normalized_chroma * cmax * hue.cos(),
            normalized_chroma * cmax * hue.sin(),
        ]);
        pixels.push(mat_vec(xyz_to_rgb, &xyz.map(|value| value / 100.0)));
    }
    let values: Vec<f32> = pixels
        .into_iter()
        .flat_map(|pixel| pixel.map(|value| value as f32))
        .collect();
    let quantized: Vec<f64> = values.iter().map(|value| *value as f64).collect();
    RgbImage::new(quantized.len() / 3, 1, quantized).unwrap()
}

fn assert_output_matches(label: &str, actual: &[f32], expected: &[f64]) {
    assert!(actual.iter().all(|value| value.is_finite()));
    assert!(expected.iter().all(|value| value.is_finite()));
    let mut max_error = 0.0f64;
    let mut worst = (0usize, 0.0f64, 0.0f64);
    for (index, (actual, expected)) in actual.iter().zip(expected).enumerate() {
        let error = (*actual as f64 - expected).abs();
        if error > max_error {
            max_error = error;
            worst = (index, *actual as f64, *expected);
        }
    }
    eprintln!(
        "{label}: max_abs={max_error:.9} at component {} (expected {:.9}, got {:.9})",
        worst.0, worst.2, worst.1
    );
    assert!(
        max_error <= 2e-4,
        "{label}: component {} expected {:.9}, got {:.9}; max_abs={max_error}",
        worst.0,
        worst.2,
        worst.1,
    );
}

#[test]
fn jzazbz_shaders_compile_as_vulkan_11_spirv() {
    for (name, source) in [
        ("cmax", CMAX_SHADER),
        ("output", OUTPUT_SHADER),
        ("probe", PROBE_SHADER),
    ] {
        let words = crate::context::compile_vulkan_11_conforming(source, name).unwrap();
        assert_eq!(words[0], 0x0723_0203);
        assert_eq!(words[1] & 0xffff_0000, 0x0001_0000);
        assert_eq!((words[1] >> 8) & 0xff, 3);
    }
}

#[test]
fn compensated_forward_and_inverse_pq_match_reference() {
    let Some(context) = GpuContext::new() else {
        eprintln!("no Vulkan 1.1 compute adapter; skipping JzAzBz transform test");
        return;
    };
    let kernel =
        Kernel::new_conforming(&context, "reference-jzazbz-probe", PROBE_SHADER, 5).unwrap();
    let space = find_rgb_space("sRGB").unwrap();
    let forward_values = vec![
        [1.0, 1.0, 1.0],
        [0.184, 0.184, 0.184],
        [0.0, 0.0, 0.0],
        [0.2, 0.1, 0.3],
        [0.6, 0.9, 0.1],
        [-0.1, 0.2, 0.3],
        [2.0, 1.2, 1.5],
        [4.0, 0.001, 3.0],
    ];
    let forward_values: Vec<[f64; 3]> = forward_values
        .into_iter()
        .map(|pixel| pixel.map(|value| value as f32 as f64))
        .collect();
    let mut inverse_values: Vec<[f64; 3]> = forward_values
        .iter()
        .map(|rgb| {
            let xyz = mat_vec(&space.matrix_rgb_to_xyz, rgb);
            xyz_to_jzazbz(xyz.map(|value| value * 100.0))
        })
        .collect();
    inverse_values.extend([[0.002, 0.0, 0.0], [0.18, 0.05, -0.04], [0.08, -0.02, 0.03]]);
    let inverse_values: Vec<[f64; 3]> = inverse_values
        .into_iter()
        .map(|pixel| pixel.map(|value| value as f32 as f64))
        .collect();
    let izazbz_to_lms_p = mat_inv(&LMS_P_TO_IZAZBZ);

    for (inverse, values) in [(false, forward_values), (true, inverse_values)] {
        let expected: Vec<[f64; 3]> = values
            .iter()
            .map(|value| {
                if inverse {
                    jzazbz_to_xyz(*value).map(|component| component / 100.0)
                } else {
                    let xyz = mat_vec(&space.matrix_rgb_to_xyz, value);
                    xyz_to_jzazbz(xyz.map(|component| component * 100.0))
                }
            })
            .collect();
        let raw: Vec<f32> = values
            .iter()
            .flat_map(|pixel| pixel.map(|value| value as f32))
            .collect();
        let input_buffer = storage(&context, &raw);
        let output_buffer = std::sync::Arc::new(
            context
                .buffer(raw.len() as u64 * 4, vk::BufferUsageFlags::STORAGE_BUFFER)
                .unwrap(),
        );
        let scratch = storage(&context, &vec![0.0; values.len()]);
        let parameters = params(
            &context,
            &OutputParams {
                width: values.len() as u32,
                height: 1,
                flags: u32::from(inverse),
                rgb_to_xyz: shader_matrix(space.matrix_rgb_to_xyz),
                xyz_to_lms: shader_matrix(XYZ_TO_LMS),
                lms_to_xyz: shader_matrix(LMS_TO_XYZ),
                izazbz_to_lms_p: shader_matrix(izazbz_to_lms_p),
                rgb_to_xyz_residual: shader_matrix_residual(space.matrix_rgb_to_xyz),
                xyz_to_lms_residual: shader_matrix_residual(XYZ_TO_LMS),
                lms_to_xyz_residual: shader_matrix_residual(LMS_TO_XYZ),
                izazbz_to_lms_p_residual: shader_matrix_residual(izazbz_to_lms_p),
                ..OutputParams::default()
            },
        );
        let mut graph = ComputeGraph::new(&context, 1).unwrap();
        graph
            .dispatch(
                &kernel,
                &[
                    &parameters,
                    &input_buffer,
                    &output_buffer,
                    &input_buffer,
                    &scratch,
                ],
                values.len(),
                1,
            )
            .unwrap();
        graph.finish().unwrap();
        let mut actual = vec![0.0; raw.len()];
        output_buffer.read_f32(&mut actual).unwrap();
        let expected_flat: Vec<f64> = expected.into_iter().flatten().collect();
        let mut max_error = 0.0f64;
        let mut worst = 0usize;
        for (index, (actual, expected)) in actual.iter().zip(&expected_flat).enumerate() {
            let error = (*actual as f64 - expected).abs();
            if error > max_error {
                max_error = error;
                worst = index;
            }
        }
        eprintln!(
            "direct inverse={inverse}: max_abs={max_error:.9}, white actual={:?}, expected={:?}",
            &actual[..3],
            &expected_flat[..3]
        );
        assert!(actual.iter().all(|value| value.is_finite()));
        assert!(
            max_error <= 2e-5,
            "inverse={inverse}, component {worst}: expected {}, got {}",
            expected_flat[worst],
            actual[worst]
        );
    }
}

#[test]
fn gpu_cmax_and_output_match_jzazbz_reference() {
    let Some(context) = GpuContext::new() else {
        eprintln!("no Vulkan 1.1 compute adapter; skipping JzAzBz test");
        return;
    };
    let builder =
        Kernel::new_conforming(&context, "reference-jzazbz-cmax", CMAX_SHADER, 3).unwrap();
    let kernel =
        Kernel::new_conforming(&context, "reference-jzazbz-output", OUTPUT_SHADER, 5).unwrap();
    let space = find_rgb_space("sRGB").unwrap();
    let cpu_table = cpu_cmax_table(&space.matrix_xyz_to_rgb);
    let knee = [0.7, 1.0, 2.2];
    let input = test_image(&cpu_table, &space.matrix_xyz_to_rgb, knee);
    let lightness_cases = [Some([0.7, 1.0, 2.2]), None];
    let expected: Vec<_> = lightness_cases
        .iter()
        .map(|lightness| {
            let spec = OutputGamutCompressSpec {
                algorithm: "jzazbz".to_string(),
                knee,
                lightness_compression: *lightness,
            };
            compress_rgb(&input, &spec, "sRGB").unwrap()
        })
        .collect();

    let lower = storage(&context, &vec![0.0; TABLE_N_L * TABLE_N_H]);
    let upper = storage(&context, &vec![CHROMA_UPPER as f32; TABLE_N_L * TABLE_N_H]);
    let izazbz_to_lms_p = mat_inv(&LMS_P_TO_IZAZBZ);
    let cmax_params = params(
        &context,
        &CmaxParams {
            width: TABLE_N_H as u32,
            height: TABLE_N_L as u32,
            chroma_upper: CHROMA_UPPER as f32,
            _pad: 0,
            grid: grid(),
            xyz_to_rgb: shader_matrix(space.matrix_xyz_to_rgb),
            lms_to_xyz: shader_matrix(LMS_TO_XYZ),
            izazbz_to_lms_p: shader_matrix(izazbz_to_lms_p),
        },
    );
    let input_values: Vec<f32> = input.data.iter().map(|value| *value as f32).collect();
    let input_buffer = storage(&context, &input_values);
    let scratch = storage(&context, &vec![0.0; input.width * input.height]);
    let white_xyz = xy_to_xyz(space.whitepoint);
    let jz_white = xyz_to_jzazbz(white_xyz.map(|value| value * 100.0))[0];
    let output_params: Vec<_> = lightness_cases
        .iter()
        .map(|lightness| {
            let lightness_values = lightness.map_or([0.0, 0.0, 0.0, 1.0], |values| {
                [
                    values[0] as f32,
                    values[1] as f32,
                    values[2] as f32,
                    jz_white as f32,
                ]
            });
            params(
                &context,
                &OutputParams {
                    width: input.width as u32,
                    height: input.height as u32,
                    flags: u32::from(lightness.is_some()),
                    _pad: 0,
                    rgb_to_xyz: shader_matrix(space.matrix_rgb_to_xyz),
                    xyz_to_rgb: shader_matrix(space.matrix_xyz_to_rgb),
                    xyz_to_lms: shader_matrix(XYZ_TO_LMS),
                    lms_to_xyz: shader_matrix(LMS_TO_XYZ),
                    izazbz_to_lms_p: shader_matrix(izazbz_to_lms_p),
                    knee: [knee[0] as f32, knee[1] as f32, knee[2] as f32, 0.0],
                    lightness: lightness_values,
                    grid: grid(),
                    rgb_to_xyz_residual: shader_matrix_residual(space.matrix_rgb_to_xyz),
                    xyz_to_rgb_residual: shader_matrix_residual(space.matrix_xyz_to_rgb),
                    xyz_to_lms_residual: shader_matrix_residual(XYZ_TO_LMS),
                    lms_to_xyz_residual: shader_matrix_residual(LMS_TO_XYZ),
                    izazbz_to_lms_p_residual: shader_matrix_residual(izazbz_to_lms_p),
                },
            )
        })
        .collect();
    let output_buffers: Vec<_> = expected
        .iter()
        .map(|image| {
            std::sync::Arc::new(
                context
                    .buffer(
                        image.data.len() as u64 * 4,
                        vk::BufferUsageFlags::STORAGE_BUFFER,
                    )
                    .unwrap(),
            )
        })
        .collect();

    let mut graph = ComputeGraph::new(&context, TABLE_N_BISECT + lightness_cases.len()).unwrap();
    for _ in 0..TABLE_N_BISECT {
        graph
            .dispatch(
                &builder,
                &[&cmax_params, &lower, &upper],
                TABLE_N_H,
                TABLE_N_L,
            )
            .unwrap();
    }
    for (parameters, output) in output_params.iter().zip(&output_buffers) {
        graph
            .dispatch(
                &kernel,
                &[parameters, &input_buffer, output, &lower, &scratch],
                input.width,
                input.height,
            )
            .unwrap();
    }
    graph.finish().unwrap();

    let mut gpu_table = vec![0.0; TABLE_N_L * TABLE_N_H];
    lower.read_f32(&mut gpu_table).unwrap();
    assert!(gpu_table.iter().all(|value| value.is_finite()));
    let mut table_error = 0.0f64;
    let mut table_worst = 0usize;
    for (index, (actual, expected)) in gpu_table.iter().zip(&cpu_table).enumerate() {
        let error = (*actual as f64 - expected).abs();
        if error > table_error {
            table_error = error;
            table_worst = index;
        }
    }
    eprintln!("Cmax table: max_abs={table_error:.9}");
    // PQ amplification near an in-gamut threshold can select an adjacent f32
    // bisection branch; output is still held to its independent 2e-4 gate.
    assert!(
        table_error <= 1e-4,
        "Cmax table entry {table_worst}: expected {}, got {}; max_abs={table_error}",
        cpu_table[table_worst],
        gpu_table[table_worst],
    );

    for ((label, output), expected) in ["lightness on", "lightness off"]
        .into_iter()
        .zip(&output_buffers)
        .zip(&expected)
    {
        let mut actual = vec![0.0; expected.data.len()];
        output.read_f32(&mut actual).unwrap();
        assert_output_matches(label, &actual, &expected.data);
    }
}
