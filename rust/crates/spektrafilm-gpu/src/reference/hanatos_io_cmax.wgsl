// Build the input-Oklch spectral-locus C_max table with eighteen graph
// dispatches. Include oklab.wgsl before this file. One invocation owns a
// (lightness, hue) cell; lower/upper persist across the bisection passes.

struct HanatosIoParams {
    size: u32,
    algorithm: u32,
    locus_count: u32,
    _pad: u32,
    knee: vec4<f32>,
    reference_xy: vec4<f32>,
    m2_inverse: mat3x3<f32>,
    m1_inverse: mat3x3<f32>,
};

@group(0) @binding(0) var<uniform> io_params: HanatosIoParams;
@group(0) @binding(1) var<storage, read> spectral_locus: array<vec2<f32>>;
@group(0) @binding(2) var<storage, read_write> lower: array<f32>;
@group(0) @binding(3) var<storage, read_write> upper: array<f32>;

const HANATOS_IO_CMAX_PI: f32 = 3.14159265358979323846;

fn hanatos_io_cmax_xyz_to_xy(xyz: vec3<f32>) -> vec2<f32> {
    let total = xyz.x + xyz.y + xyz.z;
    var divisor = total;
    if (abs(total) < 1e-12) {
        divisor = 1e-12;
    }
    return xyz.xy / divisor;
}

fn hanatos_io_inside_locus(point: vec2<f32>) -> bool {
    var inside = false;
    var previous = io_params.locus_count - 1u;
    for (var current = 0u; current < io_params.locus_count; current += 1u) {
        let a = spectral_locus[current];
        let b = spectral_locus[previous];
        if ((a.y > point.y) != (b.y > point.y)
            && point.x < (b.x - a.x) * (point.y - a.y) / (b.y - a.y + 1e-30) + a.x) {
            inside = !inside;
        }
        previous = current;
    }
    return inside;
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= 720u || gid.y >= 64u) {
        return;
    }
    let index = gid.y * 720u + gid.x;
    let lightness = 0.05 + (1.0 - 0.05) * f32(gid.y) / 63.0;
    let hue = -HANATOS_IO_CMAX_PI
        + 2.0 * HANATOS_IO_CMAX_PI * f32(gid.x) / 720.0;
    let midpoint = 0.5 * (lower[index] + upper[index]);
    let lab = vec3<f32>(lightness, midpoint * cos(hue), midpoint * sin(hue));
    let xyz = oklab_to_xyz(lab, io_params.m2_inverse, io_params.m1_inverse);
    if (hanatos_io_inside_locus(hanatos_io_cmax_xyz_to_xy(xyz))) {
        lower[index] = midpoint;
    } else {
        upper[index] = midpoint;
    }
}
