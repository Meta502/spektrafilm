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

const HIST_BINS: u32 = 256u;
const HIST_LAPLACIAN_MAX: f32 = 0.25;
const SIGMA_SLOT: u32 = 768u;
const STRENGTH_SLOT: u32 = 771u;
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
    let base = (y * params.width + x) * 3u;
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

fn estimate_sensor_noise() {
    for (var index = 0u; index < SIGMA_SLOT; index += 1u) {
        noise_state[index] = 0.0;
    }
    noise_state[SIGMA_SLOT] = 0.0;
    noise_state[SIGMA_SLOT + 1u] = 0.0;
    noise_state[SIGMA_SLOT + 2u] = 0.0;
    noise_state[STRENGTH_SLOT] = MIN_AUTO_STRENGTH;

    let width = params.width;
    let height = params.height;
    if (width < 3u || height < 3u) {
        return;
    }
    let pixels = f32(width) * f32(height);
    var stride = u32(ceil(sqrt(pixels / 32768.0)));
    if (stride < 1u) {
        stride = 1u;
    }
    var count = 0.0;
    var y = 1u;
    while (y + 1u < height) {
        var x = 1u;
        while (x + 1u < width) {
            let center = load_rgb(x, y);
            let left = load_rgb(x - 1u, y);
            let right = load_rgb(x + 1u, y);
            let up = load_rgb(x, y - 1u);
            let down = load_rgb(x, y + 1u);
            if (finite_rgb(center)
                && finite_rgb(left)
                && finite_rgb(right)
                && finite_rgb(up)
                && finite_rgb(down)) {
                let lap_r = abs(left.x + right.x + up.x + down.x - 4.0 * center.x);
                let lap_g = abs(left.y + right.y + up.y + down.y - 4.0 * center.y);
                let lap_b = abs(left.z + right.z + up.z + down.z - 4.0 * center.z);
                let br = histogram_bin(lap_r);
                let bg = histogram_bin(lap_g);
                let bb = histogram_bin(lap_b);
                noise_state[br] = noise_state[br] + 1.0;
                noise_state[HIST_BINS + bg] = noise_state[HIST_BINS + bg] + 1.0;
                noise_state[2u * HIST_BINS + bb] = noise_state[2u * HIST_BINS + bb] + 1.0;
                count = count + 1.0;
            }
            x = x + stride;
        }
        y = y + stride;
    }

    var mean_sigma = 0.0;
    let bin_width = HIST_LAPLACIAN_MAX / f32(HIST_BINS);
    for (var channel = 0u; channel < 3u; channel += 1u) {
        var sigma = 0.0;
        if (count > 0.0) {
            let quantile = (count - 1.0) * 0.25;
            var cumulative = 0.0;
            var chosen = 0u;
            var found = false;
            for (var bin = 0u; bin < HIST_BINS; bin += 1u) {
                if (!found) {
                    let index = channel * HIST_BINS + bin;
                    cumulative = cumulative + noise_state[index];
                    if (cumulative > quantile) {
                        chosen = bin;
                        found = true;
                    }
                }
            }
            let value = (f32(chosen) + 0.5) * bin_width;
            sigma = clamp(value / LAPLACIAN_QUANTILE_SCALE, 0.0, MAX_SIGMA);
        }
        noise_state[SIGMA_SLOT + channel] = sigma;
        mean_sigma = mean_sigma + sigma;
    }
    mean_sigma = mean_sigma / 3.0;

    var strength = MIN_AUTO_STRENGTH;
    if (params.iso > 0.0 && finite_value(params.iso)) {
        let stops = log2(max(params.iso, ISO_ANCHOR) / ISO_ANCHOR);
        strength = clamp(MIN_AUTO_STRENGTH + ISO_STRENGTH_PER_STOP * stops, MIN_AUTO_STRENGTH, 1.0);
    } else {
        strength = clamp(
            mean_sigma * DEMOSAIC_CORRELATION / SIGMA_FULL_STRENGTH,
            MIN_AUTO_STRENGTH,
            1.0,
        );
    }
    noise_state[STRENGTH_SLOT] = strength;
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
