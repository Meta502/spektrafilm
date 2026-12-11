// Pointwise composition around the exact reference FIR/YVV spatial filters.
// Every bounce reads the same scattered image; only its independently blurred
// copy is accumulated. There is deliberately no iterative blur feedback.

struct ComposeParams {
    width: u32,
    height: u32,
    operation: u32,
    bounce_index: u32,
    scatter_amount: f32,
    bounce_decay: f32,
    bounce_count: u32,
    flags: u32,
    scatter_tail_weight: vec4<f32>,
    halation_strength: vec4<f32>,
};

@group(0) @binding(0) var<uniform> params: ComposeParams;
@group(0) @binding(1) var<storage, read> base_image: array<f32>;
@group(0) @binding(2) var<storage, read> first_image: array<f32>;
@group(0) @binding(3) var<storage, read> second_image: array<f32>;
@group(0) @binding(4) var<storage, read_write> output_image: array<f32>;

const OP_COPY: u32 = 0u;
const OP_SCATTER: u32 = 1u;
const OP_ACCUMULATE_BOUNCE: u32 = 2u;
const OP_FINAL_HALATION: u32 = 3u;
const FLAG_RENORMALIZE: u32 = 1u;

fn decay_power(exponent: u32) -> f32 {
    if (exponent == 0u) {
        // This explicit case also gives rho=0 the reference's 0^0 == 1.
        return 1.0;
    }
    var value = 1.0;
    for (var index = 0u; index < exponent; index += 1u) {
        value *= params.bounce_decay;
    }
    return value;
}

fn normalized_bounce_weight() -> f32 {
    var total = 0.0;
    for (var index = 0u; index < params.bounce_count; index += 1u) {
        total += decay_power(index);
    }
    return decay_power(params.bounce_index - 1u) / total;
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.width || gid.y >= params.height) {
        return;
    }
    let base = (gid.y * params.width + gid.x) * 3u;
    for (var channel = 0u; channel < 3u; channel += 1u) {
        let index = base + channel;
        if (params.operation == OP_COPY) {
            output_image[index] = base_image[index];
        } else if (params.operation == OP_SCATTER) {
            let tail_weight = params.scatter_tail_weight[channel];
            let scattered = (1.0 - tail_weight) * first_image[index]
                + tail_weight * second_image[index];
            output_image[index] = (1.0 - params.scatter_amount) * base_image[index]
                + params.scatter_amount * scattered;
        } else if (params.operation == OP_ACCUMULATE_BOUNCE) {
            let initial = select(output_image[index], 0.0, params.bounce_index == 1u);
            output_image[index] = initial + normalized_bounce_weight() * first_image[index];
        } else {
            let strength = params.halation_strength[channel];
            var value = base_image[index] + strength * second_image[index];
            if ((params.flags & FLAG_RENORMALIZE) != 0u) {
                value /= 1.0 + strength;
            }
            output_image[index] = value;
        }
    }
}
