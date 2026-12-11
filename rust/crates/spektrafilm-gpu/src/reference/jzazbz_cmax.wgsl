// One bisection step of the 64 x 720 JzAzBz output-gamut C_max table.

struct JzCmaxParams {
    width: u32,
    height: u32,
    chroma_upper: f32,
    _pad: u32,
    grid: vec4<f32>,
    xyz_to_rgb: mat3x3<f32>,
    lms_to_xyz: mat3x3<f32>,
    izazbz_to_lms_p: mat3x3<f32>,
};

@group(0) @binding(0) var<uniform> params: JzCmaxParams;
@group(0) @binding(1) var<storage, read_write> lower: array<f32>;
@group(0) @binding(2) var<storage, read_write> upper: array<f32>;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.width || gid.y >= params.height) {
        return;
    }
    let index = gid.y * params.width + gid.x;
    let lightness = params.grid.x
        + (params.grid.y - params.grid.x) * f32(gid.y) / f32(params.height - 1u);
    let hue = params.grid.z + params.grid.w * f32(gid.x) / 720.0;
    let midpoint = 0.5 * (lower[index] + upper[index]);
    let jab = vec3<f32>(lightness, midpoint * cos(hue), midpoint * sin(hue));
    let xyz_absolute = jz_jab_to_xyz(jab, params.lms_to_xyz, params.izazbz_to_lms_p);
    let rgb = params.xyz_to_rgb * (xyz_absolute / 100.0);
    let in_gamut = all(rgb >= vec3<f32>(-1e-6)) && all(rgb <= vec3<f32>(1.0 + 1e-6));
    if (in_gamut) {
        lower[index] = midpoint;
    } else {
        upper[index] = midpoint;
    }
}
