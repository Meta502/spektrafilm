struct HalationPassParams {
    width: u32,
    height: u32,
    axis: u32,
    bounce: u32,
    compose: u32,
    pad0: u32,
    kernel_offset: u32,
    pad2: u32,
    scatter_radii: vec4<u32>,
    weights: vec4<f32>,
    amount: vec4<f32>,
    divisor: vec4<f32>,
    identity: vec4<f32>,
};
@group(0) @binding(0) var<uniform> params: HalationPassParams;
@group(0) @binding(1) var<storage, read> source: array<f32>;
@group(0) @binding(2) var<storage, read_write> destination: array<f32>;
@group(0) @binding(3) var<storage, read> fitted_taps: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> compose_source: array<f32>;
@group(0) @binding(5) var<storage, read> accumulation_source: array<f32>;
@group(0) @binding(6) var<storage, read> tile_origin: array<u32>;

const MAX_RADIUS: u32 = 128u;
const AXIS_STRIDE: u32 = 129u;
fn reflect_index(value: i32, size: i32) -> u32 {
    if (size <= 1) { return 0u; }
    let period = 2 * size;
    var wrapped = value % period;
    if (wrapped < 0) { wrapped += period; }
    if (wrapped >= size) { wrapped = period - 1 - wrapped; }
    return u32(wrapped);
}
fn sample(pixel: vec2<u32>, channel: u32) -> f32 {
    let index = (pixel.y * params.width + pixel.x) * 3u + channel;
    return source[index];
}

@compute @workgroup_size(8, 8, 1)
fn main(
    @builtin(workgroup_id) workgroup: vec3<u32>,
    @builtin(local_invocation_id) local: vec3<u32>,
) {
    let absolute = absolute_pixel(workgroup, local, vec2<u32>(tile_origin[0], tile_origin[1]));
    if (absolute.x >= params.width || absolute.y >= params.height) { return; }
    let base = (absolute.y * params.width + absolute.x) * 3u;
    let radii = params.scatter_radii;
    let table_base = params.kernel_offset + params.bounce * AXIS_STRIDE;
    for (var channel = 0u; channel < 3u; channel += 1u) {
        var filtered = fitted_taps[table_base][channel] * sample(absolute, channel);
        for (var offset = 1u; offset <= MAX_RADIUS; offset += 1u) {
            if (offset <= radii[channel]) {
                let delta = i32(offset);
                var low = absolute;
                var high = absolute;
                if (params.axis == 0u) {
                    low.x = reflect_index(i32(absolute.x) - delta, i32(params.width));
                    high.x = reflect_index(i32(absolute.x) + delta, i32(params.width));
                } else {
                    low.y = reflect_index(i32(absolute.y) - delta, i32(params.height));
                    high.y = reflect_index(i32(absolute.y) + delta, i32(params.height));
                }
                let weight = fitted_taps[table_base + offset][channel];
                filtered += weight * (sample(low, channel) + sample(high, channel));
            }
        }
        if (params.pad0 != 0u) {
            filtered *= params.weights[channel];
        }
        if (params.compose == 1u) {
            filtered += accumulation_source[base + channel];
        } else if (params.compose == 2u) {
            filtered += params.identity[channel] * compose_source[base + channel];
        } else if (params.compose == 3u) {
            filtered = (compose_source[base + channel] + params.amount[channel] * filtered)
                / params.divisor[channel];
        } else if (params.compose == 4u) {
            let accumulated = accumulation_source[base + channel] + filtered;
            filtered = (compose_source[base + channel] + params.amount[channel] * accumulated)
                / params.divisor[channel];
        }
        destination[base + channel] = filtered;
    }
}
