// Native PCHIP endpoint and harmonic-mean interior slopes, independently
// evaluated along each of the three original CMY cube axes.

@group(0) @binding(0) var<uniform> params: NativeScannerParams;
@group(0) @binding(1) var<storage, read> cube: array<f32>;
@group(0) @binding(2) var<storage, read_write> slope_x: array<f32>;
@group(0) @binding(3) var<storage, read_write> slope_y: array<f32>;
@group(0) @binding(4) var<storage, read_write> slope_z: array<f32>;

fn endpoint_slope(delta: f32, adjacent: f32) -> f32 {
    var slope = 0.5 * (3.0 * delta - adjacent);
    if (slope * delta <= 0.0) {
        return 0.0;
    }
    if (delta * adjacent < 0.0 && abs(slope) > abs(3.0 * delta)) {
        return 3.0 * delta;
    }
    return slope;
}

fn interior_slope(delta_previous: f32, delta_next: f32) -> f32 {
    if (delta_previous == 0.0 || delta_next == 0.0 || delta_previous * delta_next <= 0.0) {
        return 0.0;
    }
    return 2.0 * delta_previous * delta_next / (delta_previous + delta_next);
}

fn shifted_value(
    axis: u32,
    resolution: u32,
    i: u32,
    j: u32,
    k: u32,
    channel: u32,
    offset: i32,
) -> f32 {
    if (axis == 0u) {
        return cube[native_lut_index(resolution, u32(i32(i) + offset), j, k, channel)];
    }
    if (axis == 1u) {
        return cube[native_lut_index(resolution, i, u32(i32(j) + offset), k, channel)];
    }
    return cube[native_lut_index(resolution, i, j, u32(i32(k) + offset), channel)];
}

fn native_slope(
    axis: u32,
    resolution: u32,
    i: u32,
    j: u32,
    k: u32,
    channel: u32,
) -> f32 {
    if (resolution == 1u) {
        return 0.0;
    }
    let coordinate = select(select(k, j, axis == 1u), i, axis == 0u);
    if (resolution == 2u) {
        if (coordinate == 0u) {
            return shifted_value(axis, resolution, i, j, k, channel, 1)
                - shifted_value(axis, resolution, i, j, k, channel, 0);
        }
        return shifted_value(axis, resolution, i, j, k, channel, 0)
            - shifted_value(axis, resolution, i, j, k, channel, -1);
    }
    if (coordinate == 0u) {
        let delta = shifted_value(axis, resolution, i, j, k, channel, 1)
            - shifted_value(axis, resolution, i, j, k, channel, 0);
        let adjacent = shifted_value(axis, resolution, i, j, k, channel, 2)
            - shifted_value(axis, resolution, i, j, k, channel, 1);
        return endpoint_slope(delta, adjacent);
    }
    if (coordinate == resolution - 1u) {
        let delta_previous = shifted_value(axis, resolution, i, j, k, channel, -1)
            - shifted_value(axis, resolution, i, j, k, channel, -2);
        let delta = shifted_value(axis, resolution, i, j, k, channel, 0)
            - shifted_value(axis, resolution, i, j, k, channel, -1);
        return endpoint_slope(delta, delta_previous);
    }
    let delta_previous = shifted_value(axis, resolution, i, j, k, channel, 0)
        - shifted_value(axis, resolution, i, j, k, channel, -1);
    let delta_next = shifted_value(axis, resolution, i, j, k, channel, 1)
        - shifted_value(axis, resolution, i, j, k, channel, 0);
    return interior_slope(delta_previous, delta_next);
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let resolution = params.resolution;
    let node_count = resolution * resolution * resolution;
    let node = gid.y * (resolution * resolution) + gid.x;
    if (node >= node_count) {
        return;
    }
    let k = node % resolution;
    let j = (node / resolution) % resolution;
    let i = node / (resolution * resolution);
    let output_base = node * 3u;
    for (var channel = 0u; channel < 3u; channel += 1u) {
        let output = output_base + channel;
        slope_x[output] = native_slope(0u, resolution, i, j, k, channel);
        slope_y[output] = native_slope(1u, resolution, i, j, k, channel);
        slope_z[output] = native_slope(2u, resolution, i, j, k, channel);
    }
}
