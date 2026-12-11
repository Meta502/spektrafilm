// Weighted sum of four RGB buffers.  Coefficients are per channel.
//
//   out = a * c0 + b * c1 + c * c2 + d * c3
//
// Unused inputs can be bound to any buffer with a zero coefficient.

struct Params {
    width: u32,
    height: u32,
    _pad0: u32,
    _pad1: u32,
    c0: vec4<f32>,
    c1: vec4<f32>,
    c2: vec4<f32>,
    c3: vec4<f32>,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> a: array<f32>;
@group(0) @binding(2) var<storage, read> b: array<f32>;
@group(0) @binding(3) var<storage, read> c: array<f32>;
@group(0) @binding(4) var<storage, read> d: array<f32>;
@group(0) @binding(5) var<storage, read_write> output_pixels: array<f32>;

fn read_a(idx: u32) -> vec3<f32> {
    return vec3<f32>(a[idx], a[idx + 1u], a[idx + 2u]);
}
fn read_b(idx: u32) -> vec3<f32> {
    return vec3<f32>(b[idx], b[idx + 1u], b[idx + 2u]);
}
fn read_c(idx: u32) -> vec3<f32> {
    return vec3<f32>(c[idx], c[idx + 1u], c[idx + 2u]);
}
fn read_d(idx: u32) -> vec3<f32> {
    return vec3<f32>(d[idx], d[idx + 1u], d[idx + 2u]);
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.width || gid.y >= params.height) {
        return;
    }
    let idx = (gid.y * params.width + gid.x) * 3u;
    let va = read_a(idx);
    let vb = read_b(idx);
    let vc = read_c(idx);
    let vd = read_d(idx);
    let out = va * params.c0.xyz + vb * params.c1.xyz + vc * params.c2.xyz + vd * params.c3.xyz;
    output_pixels[idx] = out.r;
    output_pixels[idx + 1u] = out.g;
    output_pixels[idx + 2u] = out.b;
}
