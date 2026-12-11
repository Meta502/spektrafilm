// Sequential per-axis Hermite/PCHIP application of the native enlarger cube.
// This deliberately is not tetrahedral interpolation: X Hermite is followed by
// Y Hermite with X-linear slopes, then Z Hermite with bilinear Z slopes.

struct NativeEnlargerParams {
    width: u32,
    height: u32,
    lut_size: u32,
    flags: u32,
    bounds_min: vec4<f32>,
    bounds_max: vec4<f32>,
    filter_cc: vec4<f32>,
    preflash_cc_exposure: vec4<f32>,
};

@group(0) @binding(0) var<uniform> params: NativeEnlargerParams;
@group(0) @binding(1) var<storage, read> input_rgb: array<f32>;
@group(0) @binding(2) var<storage, read> lut_samples: array<f32>;
@group(0) @binding(3) var<storage, read> slope_x: array<f32>;
@group(0) @binding(4) var<storage, read> slope_y: array<f32>;
@group(0) @binding(5) var<storage, read> slope_z: array<f32>;
@group(0) @binding(6) var<storage, read> cell_min: array<f32>;
@group(0) @binding(7) var<storage, read> cell_max: array<f32>;
@group(0) @binding(8) var<storage, read_write> output_rgb: array<f32>;

fn hermite(y0: f32, y1: f32, m0: f32, m1: f32, t: f32) -> f32 {
    let t2 = t * t;
    let t3 = t2 * t;
    return (2.0 * t3 - 3.0 * t2 + 1.0) * y0
        + (t3 - 2.0 * t2 + t) * m0
        + (-2.0 * t3 + 3.0 * t2) * y1
        + (t3 - t2) * m1;
}

fn linear_mix(a: f32, b: f32, t: f32) -> f32 {
    return a + t * (b - a);
}

fn bilinear_mix(v00: f32, v10: f32, v01: f32, v11: f32, tx: f32, ty: f32) -> f32 {
    return linear_mix(linear_mix(v00, v10, tx), linear_mix(v01, v11, tx), ty);
}

fn base_fraction(coordinate: f32) -> vec2<f32> {
    let upper = f32(params.lut_size - 1u);
    let clamped = clamp(coordinate, 0.0, upper);
    if (clamped >= upper) {
        return vec2<f32>(upper - 1.0, 1.0);
    }
    let base = floor(clamped);
    return vec2<f32>(base, clamped - base);
}

fn lut_index(i: u32, j: u32, k: u32, channel: u32) -> u32 {
    let size = params.lut_size;
    return ((i * size + j) * size + k) * 3u + channel;
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.width || gid.y >= params.height) {
        return;
    }
    let pixel = (gid.y * params.width + gid.x) * 3u;
    let scale = f32(params.lut_size - 1u);
    let normalized = (vec3<f32>(
        input_rgb[pixel],
        input_rgb[pixel + 1u],
        input_rgb[pixel + 2u],
    ) - params.bounds_min.xyz) / (params.bounds_max.xyz - params.bounds_min.xyz);
    let x = base_fraction(normalized.x * scale);
    let y = base_fraction(normalized.y * scale);
    let z = base_fraction(normalized.z * scale);
    let i = u32(x.x);
    let j = u32(y.x);
    let k = u32(z.x);
    let tx = x.y;
    let ty = y.y;
    let tz = z.y;
    let cell_size = params.lut_size - 1u;
    let cell = ((i * cell_size + j) * cell_size + k) * 3u;

    for (var channel = 0u; channel < 3u; channel += 1u) {
        let p000 = lut_index(i, j, k, channel);
        let p100 = lut_index(i + 1u, j, k, channel);
        let p010 = lut_index(i, j + 1u, k, channel);
        let p110 = lut_index(i + 1u, j + 1u, k, channel);
        let p001 = lut_index(i, j, k + 1u, channel);
        let p101 = lut_index(i + 1u, j, k + 1u, channel);
        let p011 = lut_index(i, j + 1u, k + 1u, channel);
        let p111 = lut_index(i + 1u, j + 1u, k + 1u, channel);

        let v000 = hermite(
            lut_samples[p000], lut_samples[p100], slope_x[p000], slope_x[p100], tx,
        );
        let v010 = hermite(
            lut_samples[p010], lut_samples[p110], slope_x[p010], slope_x[p110], tx,
        );
        let v001 = hermite(
            lut_samples[p001], lut_samples[p101], slope_x[p001], slope_x[p101], tx,
        );
        let v011 = hermite(
            lut_samples[p011], lut_samples[p111], slope_x[p011], slope_x[p111], tx,
        );
        let sy00 = linear_mix(slope_y[p000], slope_y[p100], tx);
        let sy10 = linear_mix(slope_y[p010], slope_y[p110], tx);
        let sy01 = linear_mix(slope_y[p001], slope_y[p101], tx);
        let sy11 = linear_mix(slope_y[p011], slope_y[p111], tx);
        let vz0 = hermite(v000, v010, sy00, sy10, ty);
        let vz1 = hermite(v001, v011, sy01, sy11, ty);
        let sz0 = bilinear_mix(
            slope_z[p000], slope_z[p100], slope_z[p010], slope_z[p110], tx, ty,
        );
        let sz1 = bilinear_mix(
            slope_z[p001], slope_z[p101], slope_z[p011], slope_z[p111], tx, ty,
        );
        let value = hermite(vz0, vz1, sz0, sz1, tz);
        output_rgb[pixel + channel] = clamp(value, cell_min[cell + channel], cell_max[cell + channel]);
    }
}
