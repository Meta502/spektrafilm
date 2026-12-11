// Device-side PCHIP preparation for the native enlarger cube. Slopes and
// eight-corner cell ranges are derived only from the GPU-generated samples.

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
@group(0) @binding(1) var<storage, read> lut_samples: array<f32>;
@group(0) @binding(2) var<storage, read_write> slope_x: array<f32>;
@group(0) @binding(3) var<storage, read_write> slope_y: array<f32>;
@group(0) @binding(4) var<storage, read_write> slope_z: array<f32>;
@group(0) @binding(5) var<storage, read_write> cell_min: array<f32>;
@group(0) @binding(6) var<storage, read_write> cell_max: array<f32>;

fn lut_index(i: u32, j: u32, k: u32, channel: u32) -> u32 {
    let size = params.lut_size;
    return ((i * size + j) * size + k) * 3u + channel;
}

fn axis_sample(
    i: u32,
    j: u32,
    k: u32,
    channel: u32,
    axis: u32,
    offset: i32,
) -> f32 {
    if (axis == 0u) {
        return lut_samples[lut_index(u32(i32(i) + offset), j, k, channel)];
    } else if (axis == 1u) {
        return lut_samples[lut_index(i, u32(i32(j) + offset), k, channel)];
    }
    return lut_samples[lut_index(i, j, u32(i32(k) + offset), channel)];
}

fn monotone_slope(i: u32, j: u32, k: u32, channel: u32, axis: u32) -> f32 {
    let size = params.lut_size;
    var position = k;
    if (axis == 0u) {
        position = i;
    } else if (axis == 1u) {
        position = j;
    }
    if (size == 1u) {
        return 0.0;
    }

    if (size == 2u) {
        return axis_sample(i, j, k, channel, axis, 1 - i32(position))
            - axis_sample(i, j, k, channel, axis, -i32(position));
    }
    if (position == 0u) {
        let delta = axis_sample(i, j, k, channel, axis, 1)
            - axis_sample(i, j, k, channel, axis, 0);
        let next_delta = axis_sample(i, j, k, channel, axis, 2)
            - axis_sample(i, j, k, channel, axis, 1);
        var slope = 0.5 * (3.0 * delta - next_delta);
        if (slope * delta <= 0.0) {
            slope = 0.0;
        } else if (delta * next_delta < 0.0 && abs(slope) > abs(3.0 * delta)) {
            slope = 3.0 * delta;
        }
        return slope;
    }
    if (position == size - 1u) {
        let delta = axis_sample(i, j, k, channel, axis, 0)
            - axis_sample(i, j, k, channel, axis, -1);
        let previous_delta = axis_sample(i, j, k, channel, axis, -1)
            - axis_sample(i, j, k, channel, axis, -2);
        var slope = 0.5 * (3.0 * delta - previous_delta);
        if (slope * delta <= 0.0) {
            slope = 0.0;
        } else if (delta * previous_delta < 0.0 && abs(slope) > abs(3.0 * delta)) {
            slope = 3.0 * delta;
        }
        return slope;
    }

    let previous_delta = axis_sample(i, j, k, channel, axis, 0)
        - axis_sample(i, j, k, channel, axis, -1);
    let next_delta = axis_sample(i, j, k, channel, axis, 1)
        - axis_sample(i, j, k, channel, axis, 0);
    if (previous_delta == 0.0 || next_delta == 0.0 || previous_delta * next_delta <= 0.0) {
        return 0.0;
    }
    return 2.0 * previous_delta * next_delta / (previous_delta + next_delta);
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let size = params.lut_size;
    if (gid.x >= size || gid.y >= size * size) {
        return;
    }
    let point = gid.y * size + gid.x;
    let i = point / (size * size);
    let remainder = point % (size * size);
    let j = remainder / size;
    let k = remainder % size;

    for (var channel = 0u; channel < 3u; channel += 1u) {
        let index = lut_index(i, j, k, channel);
        slope_x[index] = monotone_slope(i, j, k, channel, 0u);
        slope_y[index] = monotone_slope(i, j, k, channel, 1u);
        slope_z[index] = monotone_slope(i, j, k, channel, 2u);
    }

    if (i >= size - 1u || j >= size - 1u || k >= size - 1u) {
        return;
    }
    let cell_size = size - 1u;
    let cell = ((i * cell_size + j) * cell_size + k) * 3u;
    for (var channel = 0u; channel < 3u; channel += 1u) {
        var minimum = lut_samples[lut_index(i, j, k, channel)];
        var maximum = minimum;
        for (var di = 0u; di < 2u; di += 1u) {
            for (var dj = 0u; dj < 2u; dj += 1u) {
                for (var dk = 0u; dk < 2u; dk += 1u) {
                    let value = lut_samples[lut_index(i + di, j + dj, k + dk, channel)];
                    if (value < minimum) {
                        minimum = value;
                    } else if (value > maximum) {
                        maximum = value;
                    }
                }
            }
        }
        cell_min[cell + channel] = minimum;
        cell_max[cell + channel] = maximum;
    }
}
