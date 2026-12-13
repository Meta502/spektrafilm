// Dedicated unified print-glare field and XYZ-add kernels.
//
// This is deliberately the same stochastic algorithm, bindings, workgroup size
// and diagnostics as stochastic.wgsl's GLARE_FIELD/GLARE_ADD operations. Keeping
// the small operation set in its own pipeline avoids a Mali shader failure in
// the combined grain/statistics dispatcher without changing the frame graph.

struct StochasticParams {
    width: u32,
    height: u32,
    operation: u32,
    mode: u32,
    seed_lo: u32,
    seed_hi: u32,
    channel: u32,
    sublayer: u32,
    point_count: u32,
    n_sub_layers: u32,
    positive_film: u32,
    flags: u32,
    pixel_size_um: f32,
    particle_area_um2: f32,
    dye_blur: f32,
    micro_band_cell0: f32,
    grain_blur: f32,
    micro_band_cell1: f32,
    scalar_a: f32,
    scalar_b: f32,
    micro_band_amp0: f32,
    micro_band_amp1: f32,
    micro_variance: f32,
    micro_log_sigma: f32,
    micro_inv_std: f32,
    micro_pad0: f32,
    micro_pad1: f32,
    micro_pad2: f32,
    density_min: vec4<f32>,
    density_max: vec4<f32>,
    particle_scale: vec4<f32>,
    particle_scale_layers: vec4<f32>,
    uniformity: vec4<f32>,
    illuminant_xyz: vec4<f32>,
    density_max_layers: array<vec4<f32>, 3>,
    distribution: u32,
    watchdog: u32,
    statistics_padding: vec2<u32>,
};

@group(0) @binding(0) var<uniform> params: StochasticParams;
@group(0) @binding(1) var<storage, read> input: array<f32>;
@group(0) @binding(2) var<storage, read_write> work_a: array<f32>;
@group(0) @binding(3) var<storage, read_write> work_b: array<f32>;
@group(0) @binding(4) var<storage, read_write> accumulated: array<f32>;
@group(0) @binding(5) var<storage, read_write> output: array<f32>;
@group(0) @binding(6) var<storage, read> curves: array<f32>;

const OP_GLARE_FIELD: u32 = 10u;
const OP_GLARE_ADD: u32 = 11u;
const EFFECT_GLARE: u32 = 0x474c4152u;
const TWO_PI: f32 = 6.2831853071795864769;
const INV_2_24: f32 = 0.000000059604644775390625;

fn mulhilo(a: u32, b: u32) -> vec2<u32> {
    let a0 = a & 0xffffu;
    let a1 = a >> 16u;
    let b0 = b & 0xffffu;
    let b1 = b >> 16u;
    let p0 = a0 * b0;
    let p1 = a0 * b1;
    let p2 = a1 * b0;
    let p3 = a1 * b1;
    let middle = (p0 >> 16u) + (p1 & 0xffffu) + (p2 & 0xffffu);
    let high = p3 + (p1 >> 16u) + (p2 >> 16u) + (middle >> 16u);
    let low = (middle << 16u) | (p0 & 0xffffu);
    return vec2<u32>(high, low);
}

fn philox4x32_10(counter_in: vec4<u32>, key_in: vec2<u32>) -> vec4<u32> {
    var counter = counter_in;
    var key = key_in;
    for (var round = 0u; round < 10u; round += 1u) {
        let product0 = mulhilo(0xd2511f53u, counter.x);
        let product1 = mulhilo(0xcd9e8d57u, counter.z);
        counter = vec4<u32>(
            product1.x ^ counter.y ^ key.x,
            product1.y,
            product0.x ^ counter.w ^ key.y,
            product0.y,
        );
        key += vec2<u32>(0x9e3779b9u, 0xbb67ae85u);
    }
    return counter;
}

fn random_u32(
    effect: u32,
    channel: u32,
    sublayer: u32,
    pixel: u32,
    draw: u32,
) -> u32 {
    let coordinates = ((channel & 0xffffu) << 16u) | ((sublayer & 0xffffu));
    let counter = vec4<u32>(effect, coordinates, pixel, draw >> 2u);
    let block = philox4x32_10(counter, vec2<u32>(params.seed_lo, params.seed_hi));
    return block[draw & 3u];
}

fn uniform_open(
    effect: u32,
    channel: u32,
    sublayer: u32,
    pixel: u32,
    draw: u32,
) -> f32 {
    let integer = random_u32(effect, channel, sublayer, pixel, draw) >> 8u;
    return (f32(integer) + 0.5) * INV_2_24;
}

fn normal_draw(
    effect: u32,
    channel: u32,
    sublayer: u32,
    pixel: u32,
    draw: u32,
) -> f32 {
    let u1 = uniform_open(effect, channel, sublayer, pixel, draw);
    let u2 = uniform_open(effect, channel, sublayer, pixel, draw + 1u);
    return sqrt(-2.0 * log(u1)) * cos(TWO_PI * u2);
}

fn glare_field(pixel: u32, mean: f32, deviation: f32) -> f32 {
    var mu = 0.0;
    var sigma2 = 0.0;
    if (mean > 0.0) {
        sigma2 = log(1.0 + (deviation * deviation) / (mean * mean));
        mu = log(mean) - 0.5 * sigma2;
    }
    if (sigma2 < 1.0e-12) {
        return exp(mu);
    }
    return exp(mu + sqrt(sigma2) * normal_draw(EFFECT_GLARE, 0u, 0u, pixel, 0u));
}

fn diagnose_nonfinite(value: f32) {
    if (!(value == value && abs(value) <= 3.402823466e38)) {
        if (params.flags != 0u) {
            work_a[0] = 1.0;
        } else {
            work_b[0] = 1.0;
        }
    }
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.width || gid.y >= params.height) {
        return;
    }
    let pixel = gid.y * params.width + gid.x;
    let base = pixel * 3u;
    if (params.operation == OP_GLARE_FIELD) {
        // One scalar draw is replicated onto all three XYZ components.
        let value = glare_field(pixel, params.scalar_a, params.scalar_b * params.scalar_a);
        work_a[base] = value;
        work_a[base + 1u] = value;
        work_a[base + 2u] = value;
        return;
    }
    if (params.operation == OP_GLARE_ADD) {
        for (var channel = 0u; channel < 3u; channel += 1u) {
            var field = 0.0;
            if (params.flags != 0u) {
                field = work_b[base + channel];
            } else {
                field = work_a[base + channel];
            }
            let amount = field / 100.0;
            let result = input[base + channel] + amount * params.illuminant_xyz[channel];
            output[base + channel] = result;
            diagnose_nonfinite(result);
        }
    }
}
