// Tetrahedral interpolation of a baked 3-D colour LUT.
//
// Inputs are linear-light RGB values.  A logarithmic shaper maps the input
// range [0, input_max] onto [0, 1] so the LUT spends most of its samples on the
// shadows, where the output transfer curve amplifies small errors.

struct Params {
    width: u32,
    height: u32,
    lut_size: u32,
    mode: u32,
    input_min: vec4<f32>,
    input_max: vec4<f32>,
    log_max: f32,
    log_pivot: f32,
    _pad0: f32,
    _pad1: f32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> input_pixels: array<f32>;
@group(0) @binding(2) var<storage, read> lut: array<f32>;
@group(0) @binding(3) var<storage, read_write> output_pixels: array<f32>;

fn normalize_component(x: f32, channel: u32) -> f32 {
    if (params.mode == 0u) {
        let denom = log(1.0 + params.log_max / params.log_pivot);
        return clamp(log(1.0 + max(x, 0.0) / params.log_pivot) / denom, 0.0, 1.0);
    }
    let lo = params.input_min[channel];
    let hi = params.input_max[channel];
    return clamp((x - lo) / (hi - lo), 0.0, 1.0);
}

fn lut_value(ir: u32, ig: u32, ib: u32, ch: u32) -> f32 {
    let n = params.lut_size;
    let idx = ((ib * n + ig) * n + ir) * 3u + ch;
    return lut[idx];
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.width || gid.y >= params.height) {
        return;
    }

    let pixel = gid.y * params.width + gid.x;
    let base = pixel * 3u;
    let rgb = vec3<f32>(
        input_pixels[base],
        input_pixels[base + 1u],
        input_pixels[base + 2u],
    );

    let n = params.lut_size;
    let last = f32(n - 1u);
    var p = vec3<f32>(
        normalize_component(rgb.r, 0u),
        normalize_component(rgb.g, 1u),
        normalize_component(rgb.b, 2u),
    ) * last;
    p = min(p, vec3<f32>(last));

    let i0 = min(vec3<u32>(floor(p)), vec3<u32>(n - 2u));
    let f = p - vec3<f32>(i0);
    let fr = f.r;
    let fg = f.g;
    let fb = f.b;
    let r0 = i0.r;
    let g0 = i0.g;
    let b0 = i0.b;

    var out = vec3<f32>(0.0);
    for (var ch = 0u; ch < 3u; ch = ch + 1u) {
        var v = 0.0;
        if (fr > fg) {
            if (fg > fb) {
                v = lut_value(r0, g0, b0, ch) * (1.0 - fr)
                    + lut_value(r0 + 1u, g0, b0, ch) * (fr - fg)
                    + lut_value(r0 + 1u, g0 + 1u, b0, ch) * (fg - fb)
                    + lut_value(r0 + 1u, g0 + 1u, b0 + 1u, ch) * fb;
            } else if (fr > fb) {
                v = lut_value(r0, g0, b0, ch) * (1.0 - fr)
                    + lut_value(r0 + 1u, g0, b0, ch) * (fr - fb)
                    + lut_value(r0 + 1u, g0, b0 + 1u, ch) * (fb - fg)
                    + lut_value(r0 + 1u, g0 + 1u, b0 + 1u, ch) * fg;
            } else {
                v = lut_value(r0, g0, b0, ch) * (1.0 - fb)
                    + lut_value(r0, g0, b0 + 1u, ch) * (fb - fr)
                    + lut_value(r0 + 1u, g0, b0 + 1u, ch) * (fr - fg)
                    + lut_value(r0 + 1u, g0 + 1u, b0 + 1u, ch) * fg;
            }
        } else {
            if (fb > fg) {
                v = lut_value(r0, g0, b0, ch) * (1.0 - fb)
                    + lut_value(r0, g0, b0 + 1u, ch) * (fb - fg)
                    + lut_value(r0, g0 + 1u, b0 + 1u, ch) * (fg - fr)
                    + lut_value(r0 + 1u, g0 + 1u, b0 + 1u, ch) * fr;
            } else if (fb > fr) {
                v = lut_value(r0, g0, b0, ch) * (1.0 - fg)
                    + lut_value(r0, g0 + 1u, b0, ch) * (fg - fb)
                    + lut_value(r0, g0 + 1u, b0 + 1u, ch) * (fb - fr)
                    + lut_value(r0 + 1u, g0 + 1u, b0 + 1u, ch) * fr;
            } else {
                v = lut_value(r0, g0, b0, ch) * (1.0 - fg)
                    + lut_value(r0, g0 + 1u, b0, ch) * (fg - fr)
                    + lut_value(r0 + 1u, g0 + 1u, b0, ch) * (fr - fb)
                    + lut_value(r0 + 1u, g0 + 1u, b0 + 1u, ch) * fb;
            }
        }
        if (ch == 0u) {
            out.r = v;
        } else if (ch == 1u) {
            out.g = v;
        } else {
            out.b = v;
        }
    }

    output_pixels[base] = out.r;
    output_pixels[base + 1u] = out.g;
    output_pixels[base + 2u] = out.b;
}
