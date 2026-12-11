// Pre-film sensor chroma cleanup.
//
// One luma-guided joint bilateral pass. Luma is the guide and is never
// filtered; only the two chroma components are smoothed and blended against
// the untouched input by the requested strength. The stage consumes the
// uploaded scene-linear RGB frame and writes a scene-linear RGB canvas.

struct ChromaDenoiseParams {
    width: u32,
    height: u32,
    strength: f32,
    radius: u32,
    sigma_spatial: f32,
    sigma_luma: f32,
    decode_input: u32,
    transfer_id: u32,
    luma_weights: vec4<f32>,
};

@group(0) @binding(0) var<uniform> params: ChromaDenoiseParams;
@group(0) @binding(1) var<storage, read> input_pixels: array<f32>;
@group(0) @binding(2) var<storage, read_write> output_pixels: array<f32>;
@group(0) @binding(3) var<storage, read> tile_origin: array<u32>;

fn finite_value(value: f32) -> bool {
    return (bitcast<u32>(value) & 0x7f800000u) != 0x7f800000u;
}

fn reflect_index(value: i32, size: i32) -> u32 {
    if (size <= 1) {
        return 0u;
    }
    let period = 2 * size;
    var wrapped = value % period;
    if (wrapped < 0) {
        wrapped += period;
    }
    if (wrapped >= size) {
        wrapped = period - 1 - wrapped;
    }
    return u32(wrapped);
}

fn load_rgb(x: u32, y: u32) -> vec3<f32> {
    let base = (y * params.width + x) * 3u;
    var rgb = vec3<f32>(
        input_pixels[base],
        input_pixels[base + 1u],
        input_pixels[base + 2u],
    );
    if (params.decode_input != 0u) {
        rgb = vec3<f32>(
            decode_component(rgb.x, params.transfer_id),
            decode_component(rgb.y, params.transfer_id),
            decode_component(rgb.z, params.transfer_id),
        );
    }
    return rgb;
}

fn store_rgb(base: u32, rgb: vec3<f32>) {
    var encoded = rgb;
    if (params.decode_input != 0u) {
        encoded = vec3<f32>(
            encode_component(rgb.x, params.transfer_id),
            encode_component(rgb.y, params.transfer_id),
            encode_component(rgb.z, params.transfer_id),
        );
    }
    output_pixels[base] = encoded.x;
    output_pixels[base + 1u] = encoded.y;
    output_pixels[base + 2u] = encoded.z;
}

fn luma(rgb: vec3<f32>) -> f32 {
    return dot(rgb, params.luma_weights.xyz);
}

@compute @workgroup_size(8, 8, 1)
fn main(
    @builtin(workgroup_id) workgroup: vec3<u32>,
    @builtin(local_invocation_id) local: vec3<u32>,
) {
    let absolute = absolute_pixel(workgroup, local, vec2<u32>(tile_origin[0], tile_origin[1]));
    if (absolute.x >= params.width || absolute.y >= params.height) {
        return;
    }
    let base = (absolute.y * params.width + absolute.x) * 3u;
    let center = load_rgb(absolute.x, absolute.y);
    if (!finite_value(center.x) || !finite_value(center.y) || !finite_value(center.z)) {
        store_rgb(base, center);
        return;
    }

    let center_luma = luma(center);
    let center_cb = center.z - center_luma;
    let center_cr = center.x - center_luma;
    if (!finite_value(center_luma) || !finite_value(center_cb) || !finite_value(center_cr)) {
        store_rgb(base, center);
        return;
    }

    let radius = i32(params.radius);
    let spatial_scale = params.sigma_spatial * params.sigma_spatial;
    let luma_scale = params.sigma_luma * params.sigma_luma;
    var chroma_blue = 0.0;
    var chroma_red = 0.0;
    var weight_sum = 0.0;
    for (var dy = -radius; dy <= radius; dy += 1) {
        for (var dx = -radius; dx <= radius; dx += 1) {
            let x = reflect_index(i32(absolute.x) + dx, i32(params.width));
            let y = reflect_index(i32(absolute.y) + dy, i32(params.height));
            let sample = load_rgb(x, y);
            if (!finite_value(sample.x) || !finite_value(sample.y) || !finite_value(sample.z)) {
                continue;
            }
            let sample_luma = luma(sample);
            if (!finite_value(sample_luma)) {
                continue;
            }
            let luma_delta = sample_luma - center_luma;
            let spatial = f32(dx * dx + dy * dy) / spatial_scale;
            let luma_weight = luma_delta * luma_delta / luma_scale;
            let weight = exp(-0.5 * (spatial + luma_weight));
            chroma_blue += weight * (sample.z - sample_luma);
            chroma_red += weight * (sample.x - sample_luma);
            weight_sum += weight;
        }
    }

    var filtered_cb = center_cb;
    var filtered_cr = center_cr;
    if (weight_sum > 0.0 && finite_value(weight_sum)) {
        filtered_cb = chroma_blue / weight_sum;
        filtered_cr = chroma_red / weight_sum;
    }
    let strength = clamp(params.strength, 0.0, 1.0);
    let cb = mix(center_cb, filtered_cb, strength);
    let cr = mix(center_cr, filtered_cr, strength);
    let weights = params.luma_weights.xyz;
    if (!(weights.y > 1.0e-6) || !finite_value(weights.y)) {
        store_rgb(base, center);
        return;
    }
    let rgb = vec3<f32>(
        center_luma + cr,
        center_luma - (weights.x / weights.y) * cr - (weights.z / weights.y) * cb,
        center_luma + cb,
    );
    store_rgb(base, rgb);
}
