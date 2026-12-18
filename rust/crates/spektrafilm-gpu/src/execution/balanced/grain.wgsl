struct GrainParams {
    width: u32,
    height: u32,
    repetitions: u32,
    seed_lo: u32,
    seed_hi: u32,
    channel: u32,
    sublayer: u32,
    draw: u32,
    pixel_size_um: f32,
    particle_area_um2: f32,
    reserved0: f32,
    reserved1: f32,
    density_min: vec4<f32>,
    density_max: vec4<f32>,
    particle_scale: vec4<f32>,
    uniformity: vec4<f32>,
};
@group(0) @binding(0) var<uniform> params: GrainParams;
@group(0) @binding(1) var<storage, read> input: array<f32>;
@group(0) @binding(2) var<storage, read_write> output: array<f32>;
@group(0) @binding(3) var<storage, read> tile_origin: array<u32>;

fn finite_value(value: f32) -> bool {
    return (bitcast<u32>(value) & 0x7f800000u) != 0x7f800000u;
}

const EFFECT_GRAIN: u32 = 0x47524149u;
const MAX_BALANCED_DRAWS: u32 = 128u;
// Largest f32 integer at or below u32::MAX, not the rounded 2^32 value.
const MAX_BALANCED_COUNT: f32 = 4294967040.0;
const TWO_PI: f32 = 6.2831853071795864769;
const INV_2_24: f32 = 0.000000059604644775390625;
fn mulhilo(a: u32, b: u32) -> vec2<u32> {
    let a0 = a & 0xffffu; let a1 = a >> 16u; let b0 = b & 0xffffu; let b1 = b >> 16u;
    let p0 = a0 * b0; let p1 = a0 * b1; let p2 = a1 * b0; let p3 = a1 * b1;
    let middle = (p0 >> 16u) + (p1 & 0xffffu) + (p2 & 0xffffu);
    return vec2<u32>(p3 + (p1 >> 16u) + (p2 >> 16u) + (middle >> 16u), (middle << 16u) | (p0 & 0xffffu));
}
fn philox(counter_in: vec4<u32>, key_in: vec2<u32>) -> vec4<u32> {
    var counter = counter_in;
    var key = key_in;
    for (var round = 0u; round < 10u; round += 1u) {
        let product0 = mulhilo(0xd2511f53u, counter.x);
        let product1 = mulhilo(0xcd9e8d57u, counter.z);
        counter = vec4<u32>(product1.x ^ counter.y ^ key.x, product1.y, product0.x ^ counter.w ^ key.y, product0.y);
        key += vec2<u32>(0x9e3779b9u, 0xbb67ae85u);
    }
    return counter;
}
fn philox_block(channel: u32, sublayer: u32, pixel: u32, block_index: u32) -> vec4<u32> {
    let coordinates = ((channel & 0xffffu) << 16u) | (sublayer & 0xffffu);
    return philox(
        vec4<u32>(EFFECT_GRAIN, coordinates, pixel, block_index),
        vec2<u32>(params.seed_lo, params.seed_hi),
    );
}
fn uniform_from_u32(word: u32) -> f32 {
    return (f32(word >> 8u) + 0.5) * INV_2_24;
}
fn normal_draw_zero(channel: u32, sublayer: u32, pixel: u32) -> f32 {
    let block = philox_block(channel, sublayer, pixel, 0u);
    let u1 = uniform_from_u32(block.x);
    let u2 = uniform_from_u32(block.y);
    return sqrt(-2.0 * log(u1)) * cos(TWO_PI * u2);
}
// Exact Poisson-thinning mean/variance, avoiding the seed-then-binomial pair.
// Small-count inversion has a proof-of-completion cap. Normal synthesis is the
// declared large-count approximation, never a hidden retry or other model.
fn balanced_poisson(lambda: f32, channel: u32, sublayer: u32, pixel: u32, valid: ptr<function, bool>) -> u32 {
    if (!finite_value(lambda)) {
        *valid = false;
        return 0u;
    }
    if (lambda <= 0.0) { return 0u; }
    if (lambda > MAX_BALANCED_COUNT) {
        *valid = false;
        return 0u;
    }
    if (lambda < 30.0) {
        let limit = exp(-lambda);
        var product = 1.0;
        var block = vec4<u32>(0u);
        for (var draw = 0u; draw < MAX_BALANCED_DRAWS; draw += 1u) {
            let lane = draw & 3u;
            if (lane == 0u) {
                block = philox_block(channel, sublayer, pixel, draw >> 2u);
            }
            product *= uniform_from_u32(block[lane]);
            if (product <= limit) { return draw; }
        }
        *valid = false;
        return 0u;
    }
    let z = normal_draw_zero(channel, sublayer, pixel);
    let estimate = max(0.0, lambda + sqrt(lambda) * z);
    if (!finite_value(estimate) || estimate > MAX_BALANCED_COUNT) {
        *valid = false;
        return 0u;
    }
    return u32(round(estimate));
}

@compute @workgroup_size(8, 8, 1)
fn main(
    @builtin(workgroup_id) workgroup: vec3<u32>,
    @builtin(local_invocation_id) local: vec3<u32>,
) {
    let absolute = absolute_pixel(workgroup, local, vec2<u32>(tile_origin[0], tile_origin[1]));
    let limit = tile_limit(params.width, params.height, tile_origin[4], tile_origin[5]);
    if (absolute.x >= limit.x || absolute.y >= limit.y) { return; }
    let pixel = absolute.y * params.width + absolute.x;
    let local_pos = local_pixel(absolute, vec2<u32>(tile_origin[2], tile_origin[3]));
    let base = (local_pos.y * params.width + local_pos.x) * 3u;
    for (var channel = 0u; channel < 3u; channel += 1u) {
        let particles = (params.pixel_size_um * params.pixel_size_um) / (params.particle_area_um2 * params.particle_scale[channel]) / f32(params.repetitions);
        let input_density = input[base + channel];
        if (!finite_value(input_density)) {
            output[base + channel] = bitcast<f32>(0x7fc00000u);
            continue;
        }
        let density = input_density + params.density_min[channel];
        var sum = 0.0;
        var valid = true;
        for (var sublayer = 0u; sublayer < 8u; sublayer += 1u) {
            if (sublayer < params.repetitions) {
                let probability = clamp(density / params.density_max[channel], 1.0e-6, 1.0 - 1.0e-6);
                let saturation = 1.0 - probability * params.uniformity[channel] * (1.0 - 1.0e-6);
                let lambda = particles * probability / saturation;
                let developed = balanced_poisson(lambda, channel, sublayer, pixel, &valid);
                sum += f32(developed) * (params.density_max[channel] / particles) * saturation;
            }
        }
        if (!valid || !(particles > 0.0) || !finite_value(particles) || !(params.density_max[channel] > 0.0) || !finite_value(params.density_max[channel]) || !finite_value(sum)) {
            output[base + channel] = bitcast<f32>(0x7fc00000u);
        } else {
            output[base + channel] = sum / f32(params.repetitions) - params.density_min[channel];
        }
    }
}
