// Test-only direct forward/inverse probes for the compensated transforms.

struct JzProbeParams {
    width: u32,
    height: u32,
    flags: u32,
    _pad: u32,
    rgb_to_xyz: mat3x3<f32>,
    xyz_to_rgb: mat3x3<f32>,
    xyz_to_lms: mat3x3<f32>,
    lms_to_xyz: mat3x3<f32>,
    izazbz_to_lms_p: mat3x3<f32>,
    knee: vec4<f32>,
    lightness: vec4<f32>,
    grid: vec4<f32>,
    rgb_to_xyz_residual: mat3x3<f32>,
    xyz_to_rgb_residual: mat3x3<f32>,
    xyz_to_lms_residual: mat3x3<f32>,
    lms_to_xyz_residual: mat3x3<f32>,
    izazbz_to_lms_p_residual: mat3x3<f32>,
};

@group(0) @binding(0) var<uniform> params: JzProbeParams;
@group(0) @binding(1) var<storage, read> input_values: array<f32>;
@group(0) @binding(2) var<storage, read_write> output_values: array<f32>;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.width || gid.y >= params.height) {
        return;
    }
    jz_checkpoint_index = gid.y * params.width + gid.x;
    let base = jz_checkpoint_index * 3u;
    let value = vec3<f32>(input_values[base], input_values[base + 1u], input_values[base + 2u]);
    var result = jz_accurate_xyz_to_jab(
        value,
        params.rgb_to_xyz,
        params.rgb_to_xyz_residual,
        params.xyz_to_lms,
        params.xyz_to_lms_residual,
    );
    if ((params.flags & 1u) != 0u) {
        result = jz_accurate_jab_to_xyz_unit(
            value,
            params.lms_to_xyz,
            params.lms_to_xyz_residual,
            params.izazbz_to_lms_p,
            params.izazbz_to_lms_p_residual,
        );
    }
    for (var channel = 0u; channel < 3u; channel += 1u) {
        output_values[base + channel] = result[channel];
    }
}
