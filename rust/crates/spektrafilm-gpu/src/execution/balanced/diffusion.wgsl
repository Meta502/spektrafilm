struct DiffusionPassParams {
    width: u32,
    height: u32,
    source_width: u32,
    source_height: u32,
    operation: u32,
    factor: u32,
    radius: u32,
    kernel_offset: u32,
    chunk_origin: vec2<u32>,
    pad: vec2<u32>,
    scatter: vec4<f32>,
};
@group(0) @binding(0) var<uniform> params: DiffusionPassParams;
@group(0) @binding(1) var<storage, read> source: array<f32>;
@group(0) @binding(2) var<storage, read_write> destination: array<f32>;
@group(0) @binding(3) var<storage, read> fitted_weights: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> auxiliary: array<f32>;
@group(0) @binding(5) var<storage, read> tile_origin: array<u32>;

fn reflect_index(value: i32, size: i32) -> u32 {
    if (size <= 1) { return 0u; }
    let period = 2 * size;
    var wrapped = value % period;
    if (wrapped < 0) { wrapped += period; }
    if (wrapped >= size) { wrapped = period - 1 - wrapped; }
    return u32(wrapped);
}
fn load(pixel: vec2<u32>, channel: u32) -> f32 {
    return source[(pixel.y * params.source_width + pixel.x) * 3u + channel];
}
fn reflected_load(x: i32, y: i32, channel: u32) -> f32 {
    let pixel = vec2<u32>(
        reflect_index(x, i32(params.source_width)),
        reflect_index(y, i32(params.source_height)),
    );
    return load(pixel, channel);
}
fn low_pixel(x: i32, y: i32) -> vec2<u32> {
    return vec2<u32>(
        reflect_index(x, i32(params.source_width)),
        reflect_index(y, i32(params.source_height)),
    );
}

@compute @workgroup_size(8, 8, 1)
fn main(
    @builtin(workgroup_id) workgroup: vec3<u32>,
    @builtin(local_invocation_id) local: vec3<u32>,
) {
    let absolute = absolute_pixel(workgroup, local, vec2<u32>(tile_origin[0], tile_origin[1]));
    if (absolute.x >= params.width || absolute.y >= params.height) { return; }
    let output_base = (absolute.y * params.width + absolute.x) * 3u;
    if (params.operation == 0u) {
        for (var channel = 0u; channel < 3u; channel += 1u) {
            var filtered = 0.0;
            for (var dy = -2; dy <= 2; dy += 1) {
                for (var dx = -2; dx <= 2; dx += 1) {
                    let kernel_index = (dy + 2) * 5 + (dx + 2);
                    filtered += fitted_weights[u32(kernel_index)][channel]
                        * reflected_load(i32(absolute.x) + dx, i32(absolute.y) + dy, channel);
                }
            }
            destination[output_base + channel] = filtered;
        }
        return;
    }
    if (params.operation == 1u || params.operation == 5u) {
        for (var channel = 0u; channel < 3u; channel += 1u) {
            var sum = 0.0;
            for (var dy = 0u; dy < 64u; dy += 1u) {
                let block_y = params.chunk_origin.y + dy;
                if (block_y < params.factor) {
                    let y = absolute.y * params.factor + block_y;
                    if (y < params.source_height) {
                        for (var dx = 0u; dx < 64u; dx += 1u) {
                            let block_x = params.chunk_origin.x + dx;
                            if (block_x < params.factor) {
                                let x = absolute.x * params.factor + block_x;
                                if (x < params.source_width) {
                                    sum += load(vec2<u32>(x, y), channel);
                                }
                            }
                        }
                    }
                }
            }
            if (params.chunk_origin.x == 0u && params.chunk_origin.y == 0u) {
                destination[output_base + channel] = sum;
            } else {
                destination[output_base + channel] += sum;
            }
            if (params.operation == 5u) {
                let block_start_x = absolute.x * params.factor;
                let block_start_y = absolute.y * params.factor;
                let block_end_x = min(block_start_x + params.factor, params.source_width);
                let block_end_y = min(block_start_y + params.factor, params.source_height);
                let area = (block_end_x - block_start_x) * (block_end_y - block_start_y);
                destination[output_base + channel] /= f32(area);
            }
        }
        return;
    }
    if (params.operation == 2u) {
        let stride = 2 * params.radius + 1u;
        for (var channel = 0u; channel < 3u; channel += 1u) {
            var filtered = 0.0;
            for (var dy = -16; dy <= 16; dy += 1) {
                if (u32(abs(dy)) <= params.radius) {
                    for (var dx = -16; dx <= 16; dx += 1) {
                        if (u32(abs(dx)) <= params.radius) {
                            let kernel_index = params.kernel_offset
                                + (u32(dy) + params.radius) * stride + u32(dx) + params.radius;
                            filtered += fitted_weights[kernel_index][channel]
                                * reflected_load(i32(absolute.x) + dx, i32(absolute.y) + dy, channel);
                        }
                    }
                }
            }
            destination[output_base + channel] = filtered;
        }
        return;
    }
    if (params.operation == 3u) {
        let position = (vec2<f32>(f32(absolute.x), f32(absolute.y)) + vec2<f32>(0.5))
            / f32(params.factor) - vec2<f32>(0.5);
        let lower = vec2<i32>(floor(position));
        let fraction = position - vec2<f32>(lower);
        for (var channel = 0u; channel < 3u; channel += 1u) {
            let top_left = load(low_pixel(lower.x, lower.y), channel);
            let top_right = load(low_pixel(lower.x + 1, lower.y), channel);
            let bottom_left = load(low_pixel(lower.x, lower.y + 1), channel);
            let bottom_right = load(low_pixel(lower.x + 1, lower.y + 1), channel);
            let top = top_left + fraction.x * (top_right - top_left);
            let bottom = bottom_left + fraction.x * (bottom_right - bottom_left);
            let reconstructed = top + fraction.y * (bottom - top);
            destination[output_base + channel] += reconstructed;
        }
        return;
    }
    for (var channel = 0u; channel < 3u; channel += 1u) {
        let filtered = source[output_base + channel];
        let original = auxiliary[output_base + channel];
        let scatter = params.scatter.x;
        destination[output_base + channel] = (1.0 - scatter) * original + scatter * filtered;
    }
}
