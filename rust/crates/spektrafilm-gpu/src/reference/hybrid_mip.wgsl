// Throwaway prototype for mip-level camera diffusion only.
//
// HYBRID_MIP is a bounded experiment: weighted box minification followed by
// bilinear reconstruction of the coarse spatial result in the same linear RGB
// domain. This file alone is not a full camera-preview renderer or an indication
// of production-output equivalence.

struct MipParams {
    source: vec4<u32>,
    destination: vec4<u32>,
    direction: vec4<u32>,
};

@group(0) @binding(0) var<uniform> params: MipParams;
@group(0) @binding(1) var<storage, read> source: array<f32>;
@group(0) @binding(2) var<storage, read_write> destination: array<f32>;

fn load(pixel: vec2<u32>) -> vec3<f32> {
    let base = (pixel.y * params.source.x + pixel.x) * 3u;
    return vec3<f32>(source[base], source[base + 1u], source[base + 2u]);
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.destination.x || gid.y >= params.destination.y) {
        return;
    }
    let base = (gid.y * params.destination.x + gid.x) * 3u;
    if (params.direction.x != 0u) {
        // Cover each source pixel exactly once. Inclusive lower bounds and
        // exclusive rounded-up upper bounds keep fractional-ratio extents valid.
        let x0 = gid.x * params.source.x / params.destination.x;
        let y0 = gid.y * params.source.y / params.destination.y;
        let x1 = ((gid.x + 1u) * params.source.x + params.destination.x - 1u)
            / params.destination.x;
        let y1 = ((gid.y + 1u) * params.source.y + params.destination.y - 1u)
            / params.destination.y;
        var total = vec3<f32>(0.0);
        for (var y = y0; y < y1; y += 1u) {
            for (var x = x0; x < x1; x += 1u) {
                total += load(vec2<u32>(x, y));
            }
        }
        let count = f32((x1 - x0) * (y1 - y0));
        let value = total / count;
        destination[base] = value.x;
        destination[base + 1u] = value.y;
        destination[base + 2u] = value.z;
        return;
    }

    // Pixel-center-aligned bilinear reconstruction of the coarse linear RGB.
    let x = (f32(gid.x) + 0.5) * f32(params.source.x) / f32(params.destination.x) - 0.5;
    let y = (f32(gid.y) + 0.5) * f32(params.source.y) / f32(params.destination.y) - 0.5;
    let cx = clamp(x, 0.0, f32(params.source.x - 1u));
    let cy = clamp(y, 0.0, f32(params.source.y - 1u));
    let x0 = u32(floor(cx));
    let y0 = u32(floor(cy));
    let x1 = min(x0 + 1u, params.source.x - 1u);
    let y1 = min(y0 + 1u, params.source.y - 1u);
    let tx = cx - floor(cx);
    let ty = cy - floor(cy);
    let top = mix(load(vec2<u32>(x0, y0)), load(vec2<u32>(x1, y0)), tx);
    let bottom = mix(load(vec2<u32>(x0, y1)), load(vec2<u32>(x1, y1)), tx);
    let value = mix(top, bottom, ty);
    destination[base] = value.x;
    destination[base + 1u] = value.y;
    destination[base + 2u] = value.z;
}
