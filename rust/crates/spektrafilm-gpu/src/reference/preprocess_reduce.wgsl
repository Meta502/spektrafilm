// Deterministic workgroup reductions for every non-order-statistic meter. One
// workgroup owns one scalar cell/ring/weight sum. Each lane accumulates a fixed
// strided subsequence, then an ordered tree merges compensated pairs.

@group(0) @binding(1) var<storage, read> luminance_y: array<f32>;
// Four f32 per job: primary high, primary low, auxiliary count, padding.
@group(0) @binding(2) var<storage, read_write> partial_statistics: array<f32>;

var<workgroup> reduction_high: array<f32, 64>;
var<workgroup> reduction_low: array<f32, 64>;
var<workgroup> reduction_auxiliary: array<f32, 64>;

struct CompensatedSum {
    high: f32,
    low: f32,
};

fn add_compensated(sum: CompensatedSum, value: f32) -> CompensatedSum {
    let high = sum.high + value;
    if (abs(sum.high) >= abs(value)) {
        return CompensatedSum(high, sum.low + ((sum.high - high) + value));
    }
    return CompensatedSum(high, sum.low + ((value - high) + sum.high));
}

fn merge_compensated(a: CompensatedSum, b: CompensatedSum) -> CompensatedSum {
    return add_compensated(CompensatedSum(a.high, a.low + b.low), b.high);
}

fn meter_member(job: u32, pixel: u32, value: f32) -> vec2<f32> {
    let width = params.preview_width;
    let height = params.preview_height;
    let x = pixel % width;
    let y = pixel / width;
    let longest = max(width, height);
    let nx = normalized_meter_coordinate(x, width, longest);
    let ny = normalized_meter_coordinate(y, height, longest);
    let radius_squared = nx * nx + ny * ny;

    if (job == 0u) {
        return vec2<f32>(value, 0.0);
    }
    if (job == 1u) {
        return vec2<f32>(exp(-radius_squared / 0.08), 0.0);
    }
    if (job == 2u) {
        return vec2<f32>(value * exp(-radius_squared / 0.08), 0.0);
    }
    if (job == 3u) {
        if (radius_squared < 0.15 * 0.15) {
            return vec2<f32>(value, 1.0);
        }
        return vec2<f32>(0.0);
    }
    if (job >= 4u && job <= 28u) {
        let cell_width = width / 5u;
        let cell_height = height / 5u;
        if (cell_width == 0u || cell_height == 0u) {
            return vec2<f32>(0.0);
        }
        let row = y / cell_height;
        let column = x / cell_width;
        // Integer cells deliberately omit right/bottom remainders.
        if (row < 5u && column < 5u && row * 5u + column == job - 4u) {
            return vec2<f32>(value, 1.0);
        }
        return vec2<f32>(0.0);
    }
    if (job >= 29u && job <= 31u) {
        let ring = job - 29u;
        var lower = 0.0;
        var upper = 0.05;
        if (ring == 1u) {
            lower = 0.05;
            upper = 0.25;
        } else if (ring == 2u) {
            lower = 0.25;
            upper = 0.50;
        }
        let radius = sqrt(radius_squared);
        if (radius >= lower && radius < upper) {
            return vec2<f32>(value, 1.0);
        }
        return vec2<f32>(0.0);
    }
    if (job == 32u) {
        return vec2<f32>(value * value, 0.0);
    }
    if (job == 33u) {
        return vec2<f32>(value * value * value, 0.0);
    }
    if (is_nan_preprocess(value)) {
        return vec2<f32>(1.0, 0.0);
    }
    return vec2<f32>(0.0);
}

@compute @workgroup_size(8, 8, 1)
fn main(
    @builtin(workgroup_id) workgroup: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    let job = workgroup.x;
    let count = params.preview_width * params.preview_height;
    var sum = CompensatedSum(0.0, 0.0);
    var auxiliary = 0.0;
    for (var pixel = lane; pixel < count; pixel += 64u) {
        let member = meter_member(job, pixel, luminance_y[pixel]);
        sum = add_compensated(sum, member.x);
        auxiliary += member.y;
    }
    reduction_high[lane] = sum.high;
    reduction_low[lane] = sum.low;
    reduction_auxiliary[lane] = auxiliary;
    workgroupBarrier();

    for (var stride = 32u; stride > 0u; stride >>= 1u) {
        if (lane < stride) {
            let merged = merge_compensated(
                CompensatedSum(reduction_high[lane], reduction_low[lane]),
                CompensatedSum(reduction_high[lane + stride], reduction_low[lane + stride]),
            );
            reduction_high[lane] = merged.high;
            reduction_low[lane] = merged.low;
            reduction_auxiliary[lane] += reduction_auxiliary[lane + stride];
        }
        workgroupBarrier();
    }
    if (lane == 0u) {
        let output = job * 4u;
        partial_statistics[output] = reduction_high[0];
        partial_statistics[output + 1u] = reduction_low[0];
        partial_statistics[output + 2u] = reduction_auxiliary[0];
        partial_statistics[output + 3u] = 0.0;
    }
}
