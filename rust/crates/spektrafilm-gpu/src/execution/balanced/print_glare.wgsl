// Balanced revision 1 print glare: one deterministic lognormal field, the
// bounded separable reflect blur, then the illuminant XYZ addition.
//
// This is deliberately a dedicated pipeline, not part of the grain or
// statistics dispatchers: the Mali queue-reset history recorded in AGENTS.md
// applies to the combined stochastic kernel. The operation set, RNG identity
// (EFFECT_GLARE, channel 0, sublayer 0, draw 0, absolute pixel index) and field
// math mirror reference/print_glare.wgsl so the two profiles stay comparable.
//
// Print glare is a printing-only stage. Positive stocks scan film density and
// never reach this shader; the stage planner omits it for scan_film recipes.

struct PrintGlareParams {
    width: u32,
    height: u32,
    radius: u32,
    operation: u32,
    seed_lo: u32,
    seed_hi: u32,
    percent: f32,
    roughness: f32,
    illuminant_xyz: vec4<f32>,
};

@group(0) @binding(0) var<uniform> params: PrintGlareParams;
@group(0) @binding(1) var<storage, read> source: array<f32>;
@group(0) @binding(2) var<storage, read_write> destination: array<f32>;
@group(0) @binding(3) var<storage, read_write> scratch: array<f32>;
@group(0) @binding(4) var<storage, read> kernel_taps: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read> tile_origin: array<u32>;

const OP_FIELD: u32 = 0u;
const OP_VERTICAL: u32 = 1u;
const OP_HORIZONTAL_ADD: u32 = 2u;
const OP_ADD: u32 = 3u;
const EFFECT_GLARE: u32 = 0x474c4152u;
const TWO_PI: f32 = 6.2831853071795864769;
const INV_2_24: f32 = 0.000000059604644775390625;
const LN10: f32 = 2.302585092994046;

fn finite_value(value: f32) -> bool {
    return (bitcast<u32>(value) & 0x7f800000u) != 0x7f800000u;
}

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

fn random_u32(channel: u32, sublayer: u32, pixel: u32, draw: u32) -> u32 {
    let coordinates = ((channel & 0xffffu) << 16u) | (sublayer & 0xffffu);
    let counter = vec4<u32>(EFFECT_GLARE, coordinates, pixel, draw >> 2u);
    let block = philox4x32_10(counter, vec2<u32>(params.seed_lo, params.seed_hi));
    return block[draw & 3u];
}

fn uniform_open(channel: u32, sublayer: u32, pixel: u32, draw: u32) -> f32 {
    let integer = random_u32(channel, sublayer, pixel, draw) >> 8u;
    return (f32(integer) + 0.5) * INV_2_24;
}

fn normal_draw(channel: u32, sublayer: u32, pixel: u32, draw: u32) -> f32 {
    let u1 = uniform_open(channel, sublayer, pixel, draw);
    let u2 = uniform_open(channel, sublayer, pixel, draw + 1u);
    return sqrt(-2.0 * log(u1)) * cos(TWO_PI * u2);
}

// One scalar draw is replicated onto all three XYZ components, exactly as the
// Reference field does. The lognormal is parameterized by its mean and
// deviation so roughness keeps its relative meaning.
fn glare_field(pixel: u32) -> f32 {
    let mean = params.percent;
    let deviation = params.roughness * params.percent;
    var mu = 0.0;
    var sigma2 = 0.0;
    if (mean > 0.0) {
        sigma2 = log(1.0 + (deviation * deviation) / (mean * mean));
        mu = log(mean) - 0.5 * sigma2;
    }
    if (sigma2 < 1.0e-12) {
        return exp(mu);
    }
    return exp(mu + sqrt(sigma2) * normal_draw(0u, 0u, pixel, 0u));
}

// scipy.ndimage mode='reflect', shared with the Reference filter kernel.
fn reflect_index(value: i32, size: i32) -> u32 {
    if (size <= 1) { return 0u; }
    let period = 2 * size;
    var wrapped = value % period;
    if (wrapped < 0) { wrapped += period; }
    if (wrapped >= size) { wrapped = period - 1 - wrapped; }
    return u32(wrapped);
}

fn kernel_weight(tap: u32) -> f32 {
    return kernel_taps[tap >> 2u][tap & 3u];
}

@compute @workgroup_size(8, 8, 1)
fn main(
    @builtin(workgroup_id) workgroup: vec3<u32>,
    @builtin(local_invocation_id) local: vec3<u32>,
) {
    let absolute = absolute_pixel(workgroup, local, vec2<u32>(tile_origin[0], tile_origin[1]));
    if (absolute.x >= params.width || absolute.y >= params.height) { return; }
    let pixel = absolute.y * params.width + absolute.x;
    let base = pixel * 3u;

    if (params.operation == OP_FIELD) {
        let value = glare_field(pixel);
        if (!finite_value(value)) {
            destination[base] = bitcast<f32>(0x7fc00000u);
            destination[base + 1u] = bitcast<f32>(0x7fc00000u);
            destination[base + 2u] = bitcast<f32>(0x7fc00000u);
            return;
        }
        destination[base] = value;
        destination[base + 1u] = value;
        destination[base + 2u] = value;
        return;
    }

    if (params.operation == OP_VERTICAL) {
        for (var channel = 0u; channel < 3u; channel += 1u) {
            var sum = 0.0;
            for (var tap = 0u; tap <= 2u * params.radius; tap += 1u) {
                let y = reflect_index(
                    i32(absolute.y) + i32(tap) - i32(params.radius),
                    i32(params.height),
                );
                sum += source[(y * params.width + absolute.x) * 3u + channel]
                    * kernel_weight(tap);
            }
            destination[base + channel] = sum;
        }
        return;
    }

    if (params.operation == OP_ADD) {
        // IIR branch: destination already holds the blurred field.
        for (var channel = 0u; channel < 3u; channel += 1u) {
            let log_xyz = source[base + channel];
            let field = destination[base + channel];
            if (!finite_value(log_xyz) || !finite_value(field)) {
                destination[base + channel] = bitcast<f32>(0x7fc00000u);
                continue;
            }
            let linear_xyz = exp(log_xyz * LN10);
            let amount = field / 100.0;
            let result = linear_xyz + amount * params.illuminant_xyz[channel];
            if (!finite_value(result)) {
                destination[base + channel] = bitcast<f32>(0x7fc00000u);
                continue;
            }
            destination[base + channel] = log(max(result, 0.0) + 1e-10) / LN10;
        }
        return;
    }

    if (params.operation == OP_HORIZONTAL_ADD) {
        for (var channel = 0u; channel < 3u; channel += 1u) {
            var sum = 0.0;
            for (var tap = 0u; tap <= 2u * params.radius; tap += 1u) {
                let x = reflect_index(
                    i32(absolute.x) + i32(tap) - i32(params.radius),
                    i32(params.width),
                );
                sum += scratch[(absolute.y * params.width + x) * 3u + channel]
                    * kernel_weight(tap);
            }
            let log_xyz = source[base + channel];
            if (!finite_value(log_xyz)) {
                destination[base + channel] = bitcast<f32>(0x7fc00000u);
                continue;
            }
            let linear_xyz = exp(log_xyz * LN10);
            let amount = sum / 100.0;
            let result = linear_xyz + amount * params.illuminant_xyz[channel];
            if (!finite_value(result)) {
                destination[base + channel] = bitcast<f32>(0x7fc00000u);
                continue;
            }
            destination[base + channel] = log(max(result, 0.0) + 1e-10) / LN10;
        }
        return;
    }
}
