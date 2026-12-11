// Compensated JzAzBz C_max bisection for the unified prepared pipeline.
// Transform and interpolation-domain formulas are shared with the validated
// standalone implementation; double-single residual matrices avoid changing
// in-gamut decisions through cancellation around the PQ transfer functions.

struct JzOutputParams {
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

@group(0) @binding(0) var<uniform> params: JzOutputParams;
@group(0) @binding(1) var<storage, read_write> lower: array<f32>;
@group(0) @binding(2) var<storage, read_write> upper: array<f32>;
// The shared accurate library reserves binding 4 for its rounding checkpoints.
// Keep binding 3 explicit so all unified graphs use consecutive descriptors.
@group(0) @binding(3) var<storage, read> jz_cmax_reserved: array<f32>;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.width || gid.y >= params.height) {
        return;
    }
    let index = gid.y * params.width + gid.x;
    jz_checkpoint_index = index;
    let lightness = params.grid.x
        + (params.grid.y - params.grid.x) * f32(gid.y) / f32(params.height - 1u);
    let hue = params.grid.z + params.grid.w * f32(gid.x) / 720.0;
    let midpoint = 0.5 * (lower[index] + upper[index]);
    let jab = vec3<f32>(lightness, midpoint * cos(hue), midpoint * sin(hue));
    let xyz_unit = jz_accurate_jab_to_xyz_unit(
        jab,
        params.lms_to_xyz,
        params.lms_to_xyz_residual,
        params.izazbz_to_lms_p,
        params.izazbz_to_lms_p_residual,
    );
    let rgb = jz_accurate_xyz_to_rgb(xyz_unit, params.xyz_to_rgb, params.xyz_to_rgb_residual);
    let in_gamut = all(rgb >= vec3<f32>(-1e-6)) && all(rgb <= vec3<f32>(1.0 + 1e-6));
    if (in_gamut) {
        lower[index] = midpoint;
    } else {
        upper[index] = midpoint;
    }
}
