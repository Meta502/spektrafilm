// Raw-highlight reduction and highlight reconstruction. The reduction and all
// curve coefficients stay in device memory; the apply pass consumes them
// directly. Tests may download the state only after the final image readback.

struct BoostParams {
    width: u32,
    height: u32,
    operation: u32,
    _padding: u32,
    // boost_ev, boost_range, protect_ev, midgray
    controls: vec4<f32>,
};

@group(0) @binding(0) var<uniform> params: BoostParams;
@group(0) @binding(1) var<storage, read> raw: array<f32>;
@group(0) @binding(2) var<storage, read_write> boosted: array<f32>;
// max_raw, raw_x0, a, scale, inverse_max, mode, reserved, reserved
@group(0) @binding(3) var<storage, read_write> boost_state: array<f32>;

const OP_REDUCE_AND_SETUP: u32 = 0u;
const OP_APPLY: u32 = 1u;

const MODE_COPY: f32 = 0.0;
const MODE_ZERO: f32 = 1.0;
const MODE_THRESHOLD_COPY: f32 = 2.0;
const MODE_CURVE: f32 = 3.0;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let sample_count = params.width * params.height * 3u;
    if (params.operation == OP_REDUCE_AND_SETUP) {
        // A serial correctness reduction is intentional. In particular, no
        // partial scalar is downloaded between reduction and reconstruction.
        if (gid.x != 0u || gid.y != 0u) {
            return;
        }
        var max_raw = -3.402823466e38;
        for (var index = 0u; index < sample_count; index += 1u) {
            max_raw = max(max_raw, raw[index]);
        }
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

    if (gid.x >= params.width || gid.y >= params.height) {
        return;
    }
    let base = (gid.y * params.width + gid.x) * 3u;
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
            // boost_ev == 0 and raw_x0 == max_raw are strict identity paths.
            boosted[index] = value;
        }
    }
}
