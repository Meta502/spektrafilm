// Remap an arbitrary N x N x 3 Hanatos TC response on the GPU. The source
// response is never read back: new_lut[xy] = old_lut[compress(xy)].
// Include oklab.wgsl before this file. Algorithm 0 is radial xy; algorithm 1
// is Oklch with a 64 x 720 spectral-locus C_max table built on the GPU.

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
@group(0) @binding(1) var<storage, read> source_tc: array<f32>;
@group(0) @binding(2) var<storage, read_write> remapped_tc: array<f32>;
@group(0) @binding(3) var<storage, read> spectral_locus: array<vec2<f32>>;
@group(0) @binding(4) var<storage, read> cmax_table: array<f32>;

const HANATOS_IO_PI: f32 = 3.14159265358979323846;

fn hanatos_io_quad2tri(tc: vec2<f32>) -> vec2<f32> {
    let root = sqrt(tc.x);
    return vec2<f32>(1.0 - root, tc.y * root);
}

fn hanatos_io_tri2quad(xy: vec2<f32>) -> vec2<f32> {
    let one_x = 1.0 - xy.x;
    let y = xy.y / max(one_x, 1e-10);
    return vec2<f32>(clamp(one_x * one_x, 0.0, 1.0), clamp(y, 0.0, 1.0));
}

fn hanatos_io_knee(d: f32) -> f32 {
    let threshold = io_params.knee.x;
    let limit = io_params.knee.y;
    let power = io_params.knee.z;
    if (d > threshold) {
        let scale = limit - threshold;
        let x = (d - threshold) / scale;
        return threshold + scale * x / pow(1.0 + pow(x, power), 1.0 / power);
    }
    return d;
}

fn hanatos_io_ray_locus(origin: vec2<f32>, direction: vec2<f32>) -> f32 {
    var nearest = 3.402823466e38;
    for (var k = 0u; k + 1u < io_params.locus_count; k += 1u) {
        let a = spectral_locus[k];
        let b = spectral_locus[k + 1u];
        let edge = b - a;
        let denominator = direction.x * edge.y - direction.y * edge.x;
        if (abs(denominator) > 1e-12) {
            let offset = origin - a;
            let t = (-offset.x * edge.y + offset.y * edge.x) / denominator;
            let s = (-offset.x * direction.y + offset.y * direction.x) / denominator;
            if (t > 1e-9 && s >= 0.0 && s <= 1.0 && t < nearest) {
                nearest = t;
            }
        }
    }
    return nearest;
}

fn hanatos_io_compress_radial(xy: vec2<f32>) -> vec2<f32> {
    let white = io_params.reference_xy.xy;
    let delta = xy - white;
    let distance = length(delta);
    if (distance < 1e-9) {
        return xy;
    }
    let direction = delta / distance;
    let boundary = max(hanatos_io_ray_locus(white, direction), 1e-12);
    let compressed = hanatos_io_knee(distance / boundary);
    return white + direction * compressed * boundary;
}

fn hanatos_io_xy_to_xyz(xy: vec2<f32>) -> vec3<f32> {
    let y = max(xy.y, 1e-12);
    return vec3<f32>(xy.x / y, 1.0, (1.0 - xy.x - xy.y) / y);
}

fn hanatos_io_xyz_to_xy(xyz: vec3<f32>) -> vec2<f32> {
    let total = xyz.x + xyz.y + xyz.z;
    var divisor = total;
    if (abs(total) < 1e-12) {
        divisor = 1e-12;
    }
    return xyz.xy / divisor;
}

fn hanatos_io_cmax(lightness: f32, hue: f32) -> f32 {
    let l = clamp(lightness, 0.05, 1.0);
    let hue_index = (hue + HANATOS_IO_PI) / (2.0 * HANATOS_IO_PI / 720.0);
    let hue_floor = floor(hue_index);
    let hue_lo = u32((i32(hue_floor) % 720 + 720) % 720);
    let hue_hi = (hue_lo + 1u) % 720u;
    let hue_fraction = hue_index - hue_floor;
    let lightness_index = (l - 0.05) / (1.0 - 0.05) * 63.0;
    let lightness_lo = u32(clamp(i32(floor(lightness_index)), 0, 62));
    let lightness_hi = lightness_lo + 1u;
    let lightness_fraction = lightness_index - f32(lightness_lo);
    let v00 = cmax_table[lightness_lo * 720u + hue_lo];
    let v01 = cmax_table[lightness_lo * 720u + hue_hi];
    let v10 = cmax_table[lightness_hi * 720u + hue_lo];
    let v11 = cmax_table[lightness_hi * 720u + hue_hi];
    return max(
        v00 * (1.0 - lightness_fraction) * (1.0 - hue_fraction)
            + v01 * (1.0 - lightness_fraction) * hue_fraction
            + v10 * lightness_fraction * (1.0 - hue_fraction)
            + v11 * lightness_fraction * hue_fraction,
        1e-9,
    );
}

fn hanatos_io_compress_oklch(xy: vec2<f32>) -> vec2<f32> {
    let lab = xyz_to_oklab(hanatos_io_xy_to_xyz(xy));
    let chroma = length(lab.yz);
    let hue = atan2(lab.z, lab.y);
    let cmax = hanatos_io_cmax(lab.x, hue);
    let compressed = hanatos_io_knee(chroma / cmax) * cmax;
    let xyz = oklab_to_xyz(
        vec3<f32>(lab.x, compressed * cos(hue), compressed * sin(hue)),
        io_params.m2_inverse,
        io_params.m1_inverse,
    );
    return hanatos_io_xyz_to_xy(xyz);
}

fn hanatos_io_sample(tc: vec2<f32>) -> vec3<f32> {
    let upper = f32(io_params.size - 1u);
    let coordinate = clamp(tc * upper, vec2<f32>(0.0), vec2<f32>(upper));
    let i0 = u32(floor(coordinate.x));
    let j0 = u32(floor(coordinate.y));
    let i1 = min(i0 + 1u, io_params.size - 1u);
    let j1 = min(j0 + 1u, io_params.size - 1u);
    let fraction = coordinate - floor(coordinate);
    let base00 = (i0 * io_params.size + j0) * 3u;
    let base10 = (i1 * io_params.size + j0) * 3u;
    let base01 = (i0 * io_params.size + j1) * 3u;
    let base11 = (i1 * io_params.size + j1) * 3u;
    var sampled = vec3<f32>(0.0);
    for (var channel = 0u; channel < 3u; channel += 1u) {
        let top = (1.0 - fraction.x) * source_tc[base00 + channel]
            + fraction.x * source_tc[base10 + channel];
        let bottom = (1.0 - fraction.x) * source_tc[base01 + channel]
            + fraction.x * source_tc[base11 + channel];
        sampled[channel] = (1.0 - fraction.y) * top + fraction.y * bottom;
    }
    return sampled;
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= io_params.size || gid.y >= io_params.size) {
        return;
    }
    let tc = vec2<f32>(
        f32(gid.x) / f32(io_params.size - 1u),
        f32(gid.y) / f32(io_params.size - 1u),
    );
    let xy = hanatos_io_quad2tri(tc);
    var compressed = hanatos_io_compress_radial(xy);
    if (io_params.algorithm == 1u) {
        compressed = hanatos_io_compress_oklch(xy);
    }
    let response = hanatos_io_sample(hanatos_io_tri2quad(compressed));
    let base = (gid.x * io_params.size + gid.y) * 3u;
    remapped_tc[base] = response.x;
    remapped_tc[base + 1u] = response.y;
    remapped_tc[base + 2u] = response.z;
}
