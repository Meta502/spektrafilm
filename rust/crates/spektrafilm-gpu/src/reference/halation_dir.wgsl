// DIR coupler reference graph. The characteristic curves are corrected on the
// device, then initial development, donor-silver projection, exact spatial
// inhibitor diffusion (composed by the host with filters.wgsl), exposure
// subtraction and pre-DIR-curve redevelopment run in that order.

struct DirParams {
    width: u32,
    height: u32,
    point_count: u32,
    operation: u32,
    flags: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
    // Donor rows, receiver columns, already multiplied by p.amount on upload.
    matrix_donor_0: vec4<f32>,
    matrix_donor_1: vec4<f32>,
    matrix_donor_2: vec4<f32>,
    // Gaussian sigma, exponential decay, exponential weight, high-exposure shift.
    diffusion: vec4<f32>,
    // inverse characteristic-curve gamma, reserved, reserved, reserved.
    curve: vec4<f32>,
};

@group(0) @binding(0) var<uniform> params: DirParams;
@group(0) @binding(1) var<storage, read> input_values: array<f32>;
@group(0) @binding(2) var<storage, read> axes: array<f32>;
@group(0) @binding(3) var<storage, read> density_curves: array<f32>;
// K channel-major triples followed by the three per-channel density maxima.
@group(0) @binding(4) var<storage, read_write> pre_dir_curves: array<f32>;
// Reserved scratch binding. Initial development is consumed immediately by
// donor projection; redevelopment uses only the correction and original input.
@group(0) @binding(5) var<storage, read_write> initial_density: array<f32>;
@group(0) @binding(6) var<storage, read_write> projected_correction: array<f32>;
@group(0) @binding(7) var<storage, read> gaussian_correction: array<f32>;
@group(0) @binding(8) var<storage, read> exponential_correction: array<f32>;
@group(0) @binding(9) var<storage, read_write> output_density: array<f32>;

const OP_COPY: u32 = 0u;
const OP_CURVE_MAXIMA: u32 = 1u;
const OP_BUILD_PRE_DIR_CURVES: u32 = 2u;
const OP_INITIAL_DEVELOP_AND_PROJECT: u32 = 3u;
const OP_SUBTRACT_AND_REDEVELOP: u32 = 4u;

const FLAG_POSITIVE: u32 = 1u;
const FLAG_DIFFUSION: u32 = 2u;

fn positive() -> bool {
    return (params.flags & FLAG_POSITIVE) != 0u;
}

fn curve_index(row: u32, channel: u32) -> u32 {
    return channel * params.point_count + row;
}

fn matrix_value(donor: u32, receiver: u32) -> f32 {
    if (donor == 0u) {
        return params.matrix_donor_0[receiver];
    }
    if (donor == 1u) {
        return params.matrix_donor_1[receiver];
    }
    return params.matrix_donor_2[receiver];
}

fn density_maximum(channel: u32) -> f32 {
    return pre_dir_curves[params.point_count * 3u + channel];
}

fn donor_silver(row: u32, donor: u32) -> f32 {
    let density = density_curves[curve_index(row, donor)];
    if (positive()) {
        return density_maximum(donor) - density;
    }
    return density;
}

fn shifted_curve_axis(row: u32, receiver: u32) -> f32 {
    var correction = 0.0;
    for (var donor = 0u; donor < 3u; donor += 1u) {
        correction += donor_silver(row, donor) * matrix_value(donor, receiver);
    }
    // compute_density_curves_before_dir_couplers works in unscaled log
    // exposure. Final interpolation uses log_exposure / gamma on both axes.
    return axes[curve_index(row, receiver)] - correction * params.curve.x;
}

fn pre_dir_source_value(row: u32, receiver: u32) -> f32 {
    let density = density_curves[curve_index(row, receiver)];
    if (positive()) {
        return -density;
    }
    return density;
}

fn shifted_curve_interpolation(x: f32, receiver: u32) -> f32 {
    let count = params.point_count;
    var value = 0.0;
    if (x <= shifted_curve_axis(0u, receiver)) {
        value = pre_dir_source_value(0u, receiver);
    } else if (x >= shifted_curve_axis(count - 1u, receiver)) {
        value = pre_dir_source_value(count - 1u, receiver);
    } else {
        // partition_point(|axis| axis <= x), including the reference's index
        // clamp and zero-denominator behavior, on the projected axes.
        var lower = 0u;
        var upper = count;
        loop {
            if (lower >= upper) {
                break;
            }
            let middle = lower + (upper - lower) / 2u;
            if (shifted_curve_axis(middle, receiver) <= x) {
                lower = middle + 1u;
            } else {
                upper = middle;
            }
        }
        let low = max(lower, 1u) - 1u;
        let x0 = shifted_curve_axis(low, receiver);
        let x1 = shifted_curve_axis(low + 1u, receiver);
        let y0 = pre_dir_source_value(low, receiver);
        let y1 = pre_dir_source_value(low + 1u, receiver);
        var t = 0.0;
        if (x1 - x0 != 0.0) {
            t = (x - x0) / (x1 - x0);
        }
        value = y0 + t * (y1 - y0);
    }
    if (positive()) {
        return -value;
    }
    return value;
}

fn curve_interpolation(x: f32, channel: u32, use_pre_dir: bool) -> f32 {
    let count = params.point_count;
    let start = channel * count;
    if (x <= axes[start]) {
        if (use_pre_dir) {
            return pre_dir_curves[start];
        }
        return density_curves[start];
    }
    if (x >= axes[start + count - 1u]) {
        if (use_pre_dir) {
            return pre_dir_curves[start + count - 1u];
        }
        return density_curves[start + count - 1u];
    }

    var lower = 0u;
    var upper = count;
    loop {
        if (lower >= upper) {
            break;
        }
        let middle = lower + (upper - lower) / 2u;
        if (axes[start + middle] <= x) {
            lower = middle + 1u;
        } else {
            upper = middle;
        }
    }
    let low = max(lower, 1u) - 1u;
    let x0 = axes[start + low];
    let x1 = axes[start + low + 1u];
    var y0 = density_curves[start + low];
    var y1 = density_curves[start + low + 1u];
    if (use_pre_dir) {
        y0 = pre_dir_curves[start + low];
        y1 = pre_dir_curves[start + low + 1u];
    }
    var t = 0.0;
    if (x1 - x0 != 0.0) {
        t = (x - x0) / (x1 - x0);
    }
    return y0 + t * (y1 - y0);
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (params.operation == OP_CURVE_MAXIMA) {
        if (gid.x != 0u || gid.y != 0u) {
            return;
        }
        for (var channel = 0u; channel < 3u; channel += 1u) {
            var maximum = -3.402823466e38;
            for (var row = 0u; row < params.point_count; row += 1u) {
                let value = density_curves[curve_index(row, channel)];
                // nanmax_columns ignores NaNs; bundled stock curves are finite,
                // but retaining that rule costs nothing here.
                if (value == value) {
                    maximum = max(maximum, value);
                }
            }
            pre_dir_curves[params.point_count * 3u + channel] = maximum;
        }
        pre_dir_curves[params.point_count * 3u + 3u] = 0.0;
        return;
    }

    if (params.operation == OP_BUILD_PRE_DIR_CURVES) {
        if (gid.x >= params.point_count || gid.y >= 3u) {
            return;
        }
        let channel = gid.y;
        pre_dir_curves[curve_index(gid.x, channel)] = shifted_curve_interpolation(
            axes[curve_index(gid.x, channel)],
            channel,
        );
        return;
    }

    if (gid.x >= params.width || gid.y >= params.height) {
        return;
    }
    let base = (gid.y * params.width + gid.x) * 3u;
    if (params.operation == OP_COPY) {
        // Inactive DIR receives its initial-density input and is bit-exact.
        for (var channel = 0u; channel < 3u; channel += 1u) {
            output_density[base + channel] = input_values[base + channel];
        }
        return;
    }

    if (params.operation == OP_INITIAL_DEVELOP_AND_PROJECT) {
        var silver = vec3<f32>(0.0);
        for (var channel = 0u; channel < 3u; channel += 1u) {
            let density = curve_interpolation(input_values[base + channel], channel, false);
            if (positive()) {
                silver[channel] = density_maximum(channel) - density;
            } else {
                silver[channel] = density;
            }
            // The active apply_density_correction_dir_couplers caller passes
            // zero. Keep the complete donor rule for the exposure primitive.
            silver[channel] += params.diffusion.w * silver[channel] * silver[channel];
        }
        let correction = params.matrix_donor_0.xyz * silver.x
            + params.matrix_donor_1.xyz * silver.y
            + params.matrix_donor_2.xyz * silver.z;
        for (var channel = 0u; channel < 3u; channel += 1u) {
            projected_correction[base + channel] = correction[channel];
        }
        return;
    }

    for (var channel = 0u; channel < 3u; channel += 1u) {
        let index = base + channel;
        var correction = projected_correction[index];
        if ((params.flags & FLAG_DIFFUSION) != 0u) {
            let tail_weight = params.diffusion.z;
            correction = (1.0 - tail_weight) * gaussian_correction[index]
                + tail_weight * exponential_correction[index];
        }
        let corrected_log_exposure = input_values[index] - correction;
        output_density[index] = curve_interpolation(corrected_log_exposure, channel, true);
    }
}
