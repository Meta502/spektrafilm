// Direct spectral CMY_FILM -> LOG enlarger exposure. This is the no-LUT sibling
// of native_enlarger_setup/runtime: identical filtering, preflash, normalization
// and log boundary, evaluated at the frame's actual CMY samples.

struct UnifiedEnlargerParams {
    width: u32,
    height: u32,
    lut_size: u32,
    flags: u32,
    bounds_min: vec4<f32>,
    bounds_max: vec4<f32>,
    filter_cc: vec4<f32>,
    preflash_cc_exposure: vec4<f32>,
};

@group(0) @binding(0) var<uniform> enlarger_params: UnifiedEnlargerParams;
@group(0) @binding(1) var<storage, read> enlarger_input_cmy: array<f32>;
@group(0) @binding(2) var<storage, read> enlarger_film_channel_density: array<f32>;
@group(0) @binding(3) var<storage, read> enlarger_film_base_density: array<f32>;
@group(0) @binding(4) var<storage, read> enlarger_print_sensitivity: array<f32>;
@group(0) @binding(5) var<storage, read> enlarger_source_illuminant: array<f32>;
@group(0) @binding(6) var<storage, read> enlarger_dichroic_transmittance: array<f32>;
@group(0) @binding(7) var<storage, read> enlarger_midgray_density: array<f32>;
@group(0) @binding(8) var<storage, read> enlarger_compensated_midgray_density: array<f32>;
@group(0) @binding(9) var<storage, read_write> enlarger_output_log_raw: array<f32>;

const ENLARGER_BANDS: u32 = 81u;
const ENLARGER_LN10: f32 = 2.302585092994046;

fn enlarger_is_nan(value: f32) -> bool {
    let bits = bitcast<u32>(value);
    return (bits & 0x7f800000u) == 0x7f800000u && (bits & 0x007fffffu) != 0u;
}

fn enlarger_transmitted(density: f32, illuminant: f32) -> f32 {
    let value = exp(-density * ENLARGER_LN10) * illuminant;
    return select(value, 0.0, enlarger_is_nan(value));
}

fn enlarger_filtered_illuminant(band: u32, cc: vec3<f32>) -> f32 {
    var result = enlarger_source_illuminant[band];
    for (var channel = 0u; channel < 3u; channel += 1u) {
        let filter_transmittance = pow(10.0, -cc[channel] / 100.0);
        let base = enlarger_dichroic_transmittance[band * 3u + channel];
        let dimmed = 1.0 - (1.0 - base) * (1.0 - filter_transmittance);
        result *= dimmed;
    }
    return result;
}

fn enlarger_exposure_factor(raw: vec3<f32>) -> f32 {
    let safe = max(raw, vec3<f32>(1e-10));
    let geometric_mean = exp((log(safe.x) + log(safe.y) + log(safe.z)) / 3.0);
    return 1.0 / geometric_mean;
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= enlarger_params.width || gid.y >= enlarger_params.height) {
        return;
    }
    let pixel = (gid.y * enlarger_params.width + gid.x) * 3u;
    let cmy = vec3<f32>(
        enlarger_input_cmy[pixel],
        enlarger_input_cmy[pixel + 1u],
        enlarger_input_cmy[pixel + 2u],
    );
    var raw = vec3<f32>(0.0);
    var midgray_raw = vec3<f32>(0.0);
    var compensated_raw = vec3<f32>(0.0);
    var preflash_raw = vec3<f32>(0.0);
    for (var band = 0u; band < ENLARGER_BANDS; band += 1u) {
        let illuminant = enlarger_filtered_illuminant(band, enlarger_params.filter_cc.xyz);
        var density = enlarger_film_base_density[band];
        for (var channel = 0u; channel < 3u; channel += 1u) {
            density += cmy[channel] * enlarger_film_channel_density[band * 3u + channel];
        }
        let film_light = enlarger_transmitted(density, illuminant);
        let midgray_light = enlarger_transmitted(enlarger_midgray_density[band], illuminant);
        let compensated_light = enlarger_transmitted(enlarger_compensated_midgray_density[band], illuminant);
        var preflash_light = 0.0;
        if (enlarger_params.preflash_cc_exposure.w > 0.0) {
            let preflash_illuminant = enlarger_filtered_illuminant(
                band,
                enlarger_params.preflash_cc_exposure.xyz,
            );
            preflash_light = enlarger_transmitted(enlarger_film_base_density[band], preflash_illuminant);
        }
        for (var channel = 0u; channel < 3u; channel += 1u) {
            let sensitivity = enlarger_print_sensitivity[band * 3u + channel];
            raw[channel] += film_light * sensitivity;
            midgray_raw[channel] += midgray_light * sensitivity;
            compensated_raw[channel] += compensated_light * sensitivity;
            preflash_raw[channel] += preflash_light * sensitivity;
        }
    }
    let normalize = (enlarger_params.flags & 1u) != 0u;
    let compensate = (enlarger_params.flags & 2u) != 0u;
    let factor = enlarger_exposure_factor(midgray_raw);
    let compensated_factor = enlarger_exposure_factor(compensated_raw);
    var correction = 1.0;
    if (compensate && !normalize) {
        correction = compensated_factor / factor;
    } else if (compensate && normalize) {
        correction = compensated_factor;
    } else if (normalize) {
        correction = factor;
    }
    raw = raw * correction + preflash_raw * enlarger_params.preflash_cc_exposure.w;
    for (var channel = 0u; channel < 3u; channel += 1u) {
        enlarger_output_log_raw[pixel + channel] = log(max(raw[channel], 0.0) + 1e-10) / ENLARGER_LN10;
    }
}
