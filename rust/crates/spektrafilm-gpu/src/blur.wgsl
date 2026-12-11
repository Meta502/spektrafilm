// Separable Gaussian blur.  One dispatch blurs along a single axis; the Rust
// side dispatches horizontal and vertical passes.  Weights are the positive
// half of a symmetric kernel, one set per colour channel.

struct Params {
    width: u32,
    height: u32,
    radius: u32,
    direction: u32, // 0 = horizontal, 1 = vertical
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> input_pixels: array<f32>;
@group(0) @binding(2) var<storage, read> weights: array<f32>;
@group(0) @binding(3) var<storage, read_write> output_pixels: array<f32>;

fn tap(x: i32, y: i32) -> vec3<f32> {
    let xi = clamp(x, 0, i32(params.width) - 1);
    let yi = clamp(y, 0, i32(params.height) - 1);
    let idx = (u32(yi) * params.width + u32(xi)) * 3u;
    return vec3<f32>(
        input_pixels[idx],
        input_pixels[idx + 1u],
        input_pixels[idx + 2u],
    );
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.width || gid.y >= params.height) {
        return;
    }
    let x = i32(gid.x);
    let y = i32(gid.y);
    let r = i32(params.radius);
    let stride = params.radius + 1u;
    let centre = vec3<f32>(
        weights[0u],
        weights[stride],
        weights[2u * stride],
    );
    var acc = tap(x, y) * centre;
    for (var k = 1; k <= r; k = k + 1) {
        let uk = u32(k);
        let w = vec3<f32>(
            weights[uk],
            weights[stride + uk],
            weights[2u * stride + uk],
        );
        if (params.direction == 0u) {
            acc += w * (tap(x - k, y) + tap(x + k, y));
        } else {
            acc += w * (tap(x, y - k) + tap(x, y + k));
        }
    }
    let idx = (gid.y * params.width + gid.x) * 3u;
    output_pixels[idx] = acc.r;
    output_pixels[idx + 1u] = acc.g;
    output_pixels[idx + 2u] = acc.b;
}
