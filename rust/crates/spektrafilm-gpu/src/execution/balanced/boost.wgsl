// Parallel highlight-boost reduction and pointwise reconstruction.
//
// `OP_REDUCE_PASS1` reduces `W * H * 3` samples across up to 256 workgroups of
// 64 threads into `boost_state[8..]`. `OP_REDUCE_PASS2` reduces those partial
// maxima in one 64-thread workgroup and computes the exact boost curve state.
// `OP_APPLY` applies the boost curve pointwise.

struct BoostParams {
    width: u32,
    height: u32,
    operation: u32,
    partial_count: u32,
    // boost_ev, boost_range, protect_ev, midgray
    controls: vec4<f32>,
};

@group(0) @binding(0) var<uniform> params: BoostParams;
@group(0) @binding(1) var<storage, read> raw: array<f32>;
@group(0) @binding(2) var<storage, read_write> boosted: array<f32>;
// [0..6]: max_raw, raw_x0, a, scale, inverse_max, mode
// [8..264]: per-workgroup partial maxima
@group(0) @binding(3) var<storage, read_write> boost_state: array<f32>;

const OP_REDUCE_PASS1: u32 = 0u;
const OP_APPLY: u32 = 1u;
const OP_REDUCE_PASS2: u32 = 2u;

const MODE_COPY: f32 = 0.0;
const MODE_ZERO: f32 = 1.0;
const MODE_THRESHOLD_COPY: f32 = 2.0;
const MODE_CURVE: f32 = 3.0;

var<workgroup> wg_max: array<f32, 64>;

@compute @workgroup_size(8, 8, 1)
fn main(
    @builtin(workgroup_id) workgroup: vec3<u32>,
    @builtin(local_invocation_id) local: vec3<u32>,
    @builtin(local_invocation_index) tid: u32,
    @builtin(num_workgroups) num_groups: vec3<u32>,
) {
    let sample_count = params.width * params.height * 3u;
    if (params.operation == OP_REDUCE_PASS1) {
        let group_index = workgroup.y * num_groups.x + workgroup.x;
        let total_groups = num_groups.x * num_groups.y;
        let stride = total_groups * 64u;
        var local_max = -3.402823466e38;
        var idx = group_index * 64u + tid;
        while (idx < sample_count) {
            local_max = max(local_max, raw[idx]);
            idx += stride;
        }
        wg_max[tid] = local_max;
        for (var offset = 32u; offset > 0u; offset >>= 1u) {
            workgroupBarrier();
            if (tid < offset) {
                wg_max[tid] = max(wg_max[tid], wg_max[tid + offset]);
            }
        }
        if (tid == 0u) {
            boost_state[8u + group_index] = wg_max[0];
        }
        return;
    }

    if (params.operation == OP_REDUCE_PASS2) {
        var local_max = -3.402823466e38;
        var idx = tid;
        while (idx < params.partial_count) {
            local_max = max(local_max, boost_state[8u + idx]);
            idx += 64u;
        }
        wg_max[tid] = local_max;
        for (var offset = 32u; offset > 0u; offset >>= 1u) {
            workgroupBarrier();
            if (tid < offset) {
                wg_max[tid] = max(wg_max[tid], wg_max[tid + offset]);
            }
        }
        if (tid != 0u) {
            return;
        }
        let max_raw = wg_max[0];
        boost_state[0] = max_raw;

        if (params.controls.x == 0.0) {
            boost_state[5] = MODE_COPY;
            return;
        }
        if (max_raw == 0.0) {
            boost_state[5] = MODE_ZERO;
            return;
        }
        let raw_x0 = clamp(
            params.controls.w * exp2(params.controls.z),
            0.0,
            max_raw,
        );
        boost_state[1] = raw_x0;
        if (raw_x0 == max_raw) {
            boost_state[5] = MODE_THRESHOLD_COPY;
            return;
        }

        let a = pow(28.0, 1.0 - params.controls.y);
        let x0 = raw_x0 / max_raw;
        let one_minus_x0 = 1.0 - x0;
        let denominator = exp(a * one_minus_x0) - a * one_minus_x0 - 1.0;
        let k = (exp2(params.controls.x) - 1.0) / denominator;
        boost_state[2] = a;
        boost_state[3] = k * max_raw;
        boost_state[4] = 1.0 / max_raw;
        boost_state[5] = MODE_CURVE;
        return;
    }

    let x = workgroup.x * 8u + local.x;
    let y = workgroup.y * 8u + local.y;
    if (x >= params.width || y >= params.height) {
        return;
    }
    let base = (y * params.width + x) * 3u;
    let mode = boost_state[5];
    for (var channel = 0u; channel < 3u; channel += 1u) {
        let index = base + channel;
        let value = raw[index];
        if (mode == MODE_ZERO) {
            boosted[index] = 0.0;
        } else if (mode == MODE_CURVE && value > boost_state[1]) {
            let dx = (value - boost_state[1]) * boost_state[4];
            let a = boost_state[2];
            boosted[index] = value + boost_state[3] * (exp(a * dx) - a * dx - 1.0);
        } else {
            boosted[index] = value;
        }
    }
}
