// Shared plumbing for the two-stage pre-film sensor denoise.
//
// The first stage estimates per-channel noise sigma from a deterministic
// subsample of the decoded scene-linear frame using the same Laplacian
// quantile model as the CPU denoise reference. Both denoise stages then read
// that device-resident estimate. No statistics are downloaded or recomputed on
// the host.

struct SensorDenoiseParams {
    width: u32,
    height: u32,
    operation: u32,
    auto_mode: u32,
    strength: f32,
    iso: f32,
    decode_input: u32,
    transfer_id: u32,
    luma_weights: vec4<f32>,
    // x = chroma spatial sigma, y = legacy chroma luma sigma,
    // z = luma guided-window radius, w = reserved.
    filters: vec4<f32>,
    // Camera2 SENSOR_NOISE_PROFILE mapped to linear RGB shot/read pairs:
    // a = [S_r, O_r, S_g, O_g], b = [S_b, O_b, present, reserved].
    noise_profile_a: vec4<f32>,
    noise_profile_b: vec4<f32>,
};

@group(0) @binding(0) var<uniform> params: SensorDenoiseParams;
@group(0) @binding(1) var<storage, read> input_pixels: array<f32>;
@group(0) @binding(2) var<storage, read_write> output_pixels: array<f32>;
@group(0) @binding(3) var<storage, read_write> noise_state: array<f32>;
@group(0) @binding(4) var<storage, read> tile_origin: array<u32>;

const OP_FILTER: u32 = 0u;
const OP_ESTIMATE: u32 = 1u;
const OP_ESTIMATE_INIT: u32 = 2u;
const OP_ESTIMATE_STRIPE: u32 = 3u;
const OP_ESTIMATE_FINALIZE: u32 = 4u;

const HIST_BINS: u32 = 256u;
const HIST_LAPLACIAN_MAX: f32 = 0.25;
const SIGMA_SLOT: u32 = 768u;
const STRENGTH_SLOT: u32 = 771u;
const COUNT_SLOT: u32 = 772u;
const LAPLACIAN_QUANTILE_SCALE: f32 = 1.425;
const MAX_SIGMA: f32 = 0.06;
const DEMOSAIC_CORRELATION: f32 = 1.8;
const RANGE_SIGMA: f32 = 3.5;
const MID_GREY: f32 = 0.18;
const READ_FLOOR: f32 = 1e-3;
const MIN_NOISE_SCALE: f32 = 0.5;
const ISO_ANCHOR: f32 = 100.0;
const ISO_STRENGTH_PER_STOP: f32 = 0.2;
const MIN_AUTO_STRENGTH: f32 = 0.15;
const SIGMA_FULL_STRENGTH: f32 = 0.010;

fn finite_value(value: f32) -> bool {
    return (bitcast<u32>(value) & 0x7f800000u) != 0x7f800000u;
}

fn finite_rgb(rgb: vec3<f32>) -> bool {
    return finite_value(rgb.x) && finite_value(rgb.y) && finite_value(rgb.z);
}

fn reflect_index(value: i32, size: i32) -> u32 {
    if (size <= 1) {
        return 0u;
    }
    let period = 2 * size;
    var wrapped = value % period;
    if (wrapped < 0) {
        wrapped += period;
    }
    if (wrapped >= size) {
        wrapped = period - 1 - wrapped;
    }
    return u32(wrapped);
}

fn load_rgb(x: u32, y: u32) -> vec3<f32> {
    let local_y = y - tile_origin[3];
    let base = (local_y * params.width + x) * 3u;
    var rgb = vec3<f32>(
        input_pixels[base],
        input_pixels[base + 1u],
        input_pixels[base + 2u],
    );
    if (params.decode_input != 0u) {
        rgb = vec3<f32>(
            decode_component(rgb.x, params.transfer_id),
            decode_component(rgb.y, params.transfer_id),
            decode_component(rgb.z, params.transfer_id),
        );
    }
    return rgb;
}

fn store_rgb(base: u32, rgb: vec3<f32>) {
    var encoded = rgb;
    if (params.decode_input != 0u) {
        encoded = vec3<f32>(
            encode_component(rgb.x, params.transfer_id),
            encode_component(rgb.y, params.transfer_id),
            encode_component(rgb.z, params.transfer_id),
        );
    }
    output_pixels[base] = encoded.x;
    output_pixels[base + 1u] = encoded.y;
    output_pixels[base + 2u] = encoded.z;
}

fn luma(rgb: vec3<f32>) -> f32 {
    return dot(rgb, params.luma_weights.xyz);
}

fn histogram_bin(value: f32) -> u32 {
    let scale = f32(HIST_BINS) / HIST_LAPLACIAN_MAX;
    return u32(clamp(floor(value * scale), 0.0, f32(HIST_BINS - 1u)));
}

fn has_noise_profile() -> bool {
    return params.noise_profile_b.z > 0.5;
}

fn profile_coefficients(channel: u32) -> vec2<f32> {
    if (channel == 0u) {
        return vec2<f32>(params.noise_profile_a.x, params.noise_profile_a.y);
    }
    if (channel == 1u) {
        return vec2<f32>(params.noise_profile_a.z, params.noise_profile_a.w);
    }
    return vec2<f32>(params.noise_profile_b.x, params.noise_profile_b.y);
}

fn profile_sigma(channel: u32, signal: f32) -> f32 {
    let coefficients = profile_coefficients(channel);
    let variance = coefficients.x * max(signal, 0.0) + coefficients.y;
    return clamp(sqrt(max(variance, 0.0)), 0.0, MAX_SIGMA);
}

fn profile_luma_sigma(signal: f32) -> f32 {
    let weights = params.luma_weights.xyz;
    let sigma_r = profile_sigma(0u, signal);
    let sigma_g = profile_sigma(1u, signal);
    let sigma_b = profile_sigma(2u, signal);
    let variance = weights.x * weights.x * sigma_r * sigma_r
        + weights.y * weights.y * sigma_g * sigma_g
        + weights.z * weights.z * sigma_b * sigma_b;
    return clamp(sqrt(max(variance, 0.0)), 0.0, MAX_SIGMA);
}

fn profile_midgrey_strength() -> f32 {
    let sigma_r = profile_sigma(0u, MID_GREY);
    let sigma_g = profile_sigma(1u, MID_GREY);
    let sigma_b = profile_sigma(2u, MID_GREY);
    let mean_sigma = (sigma_r + sigma_g + sigma_b) / 3.0;
    return clamp(
        mean_sigma * DEMOSAIC_CORRELATION / SIGMA_FULL_STRENGTH,
        MIN_AUTO_STRENGTH,
        1.0,
    );
}

fn auto_strength() -> f32 {
    if (has_noise_profile()) {
        return profile_midgrey_strength();
    }
    return clamp(noise_state[STRENGTH_SLOT], 0.0, 1.0);
}

fn estimated_sigma(channel: u32) -> f32 {
    return clamp(noise_state[SIGMA_SLOT + channel], 0.0, MAX_SIGMA);
}

fn estimated_luma_sigma() -> f32 {
    let weights = params.luma_weights.xyz;
    return clamp(
        weights.x * estimated_sigma(0u)
            + weights.y * estimated_sigma(1u)
            + weights.z * estimated_sigma(2u),
        0.0,
        MAX_SIGMA,
    );
}

fn pixel_luma_noise_sigma(signal: f32) -> f32 {
    if (has_noise_profile()) {
        return profile_luma_sigma(signal);
    }
    return estimated_luma_sigma() * shot_noise_scale(signal);
}

fn shot_noise_scale(value: f32) -> f32 {
    let scale = sqrt((max(value, 0.0) + READ_FLOOR) / (MID_GREY + READ_FLOOR));
    return max(scale, MIN_NOISE_SCALE);
}
