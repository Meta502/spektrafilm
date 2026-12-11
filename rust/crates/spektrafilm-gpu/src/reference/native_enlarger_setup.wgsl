// Native Portra/Endura enlarger cube construction. Every invocation evaluates
// one physical CMY-grid sample directly from the spectral profile tables.

struct NativeEnlargerParams {
    width: u32,
    height: u32,
    lut_size: u32,
    flags: u32,
    bounds_min: vec4<f32>,
    bounds_max: vec4<f32>,
    filter_cc: vec4<f32>,
    preflash_cc_exposure: vec4<f32>,
};

@group(0) @binding(0) var<uniform> params: NativeEnlargerParams;
@group(0) @binding(1) var<storage, read> film_channel_density: array<f32>;
@group(0) @binding(2) var<storage, read> film_base_density: array<f32>;
@group(0) @binding(3) var<storage, read> print_sensitivity: array<f32>;
@group(0) @binding(4) var<storage, read> source_illuminant: array<f32>;
@group(0) @binding(5) var<storage, read> dichroic_transmittance: array<f32>;
@group(0) @binding(6) var<storage, read> midgray_density: array<f32>;
@group(0) @binding(7) var<storage, read> compensated_midgray_density: array<f32>;
@group(0) @binding(8) var<storage, read_write> lut_samples: array<f32>;

const BANDS: u32 = 81u;
const LN10: f32 = 2.302585092994046;

fn is_nan_bits(value: f32) -> bool {
    let bits = bitcast<u32>(value);
    return (bits & 0x7f800000u) == 0x7f800000u && (bits & 0x007fffffu) != 0u;
}

fn transmitted(density: f32, illuminant: f32) -> f32 {
    let value = exp(-density * LN10) * illuminant;
    return select(value, 0.0, is_nan_bits(value));
}

fn filtered_illuminant(band: u32, cc: vec3<f32>) -> f32 {
    var result = source_illuminant[band];
    for (var channel = 0u; channel < 3u; channel += 1u) {
        let filter_transmittance = pow(10.0, -cc[channel] / 100.0);
        let base = dichroic_transmittance[band * 3u + channel];
        let dimmed = 1.0 - (1.0 - base) * (1.0 - filter_transmittance);
        result *= dimmed;
    }
    return result;
}

fn exposure_factor(raw: vec3<f32>) -> f32 {
    let safe = max(raw, vec3<f32>(1e-10));
    let geometric_mean = exp((log(safe.x) + log(safe.y) + log(safe.z)) / 3.0);
    return 1.0 / geometric_mean;
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let size = params.lut_size;
    if (gid.x >= size || gid.y >= size * size) {
        return;
    }

    // This is the same [i][j][k][channel] flattening as create_lut_3d.
    let i = gid.y / size;
    let j = gid.y % size;
    let k = gid.x;
    let axis_position = vec3<f32>(f32(i), f32(j), f32(k)) / f32(size - 1u);
    let cmy = params.bounds_min.xyz
        + (params.bounds_max.xyz - params.bounds_min.xyz) * axis_position;

    var raw = vec3<f32>(0.0);
    var midgray_raw = vec3<f32>(0.0);
    var compensated_raw = vec3<f32>(0.0);
    var preflash_raw = vec3<f32>(0.0);
    for (var band = 0u; band < BANDS; band += 1u) {
        let illuminant = filtered_illuminant(band, params.filter_cc.xyz);
        var density = film_base_density[band];
        for (var channel = 0u; channel < 3u; channel += 1u) {
            density += cmy[channel] * film_channel_density[band * 3u + channel];
        }
        let film_light = transmitted(density, illuminant);
        let midgray_light = transmitted(midgray_density[band], illuminant);
        let compensated_light = transmitted(compensated_midgray_density[band], illuminant);

        var preflash_light = 0.0;
        if (params.preflash_cc_exposure.w > 0.0) {
            let preflash_illuminant = filtered_illuminant(band, params.preflash_cc_exposure.xyz);
            preflash_light = transmitted(film_base_density[band], preflash_illuminant);
        }
        for (var channel = 0u; channel < 3u; channel += 1u) {
            let sensitivity = print_sensitivity[band * 3u + channel];
            raw[channel] += film_light * sensitivity;
            midgray_raw[channel] += midgray_light * sensitivity;
            compensated_raw[channel] += compensated_light * sensitivity;
            preflash_raw[channel] += preflash_light * sensitivity;
        }
    }

    let normalize = (params.flags & 1u) != 0u;
    let compensate = (params.flags & 2u) != 0u;
    let factor = exposure_factor(midgray_raw);
    let compensated_factor = exposure_factor(compensated_raw);
    var correction = 1.0;
    if (compensate && !normalize) {
        correction = compensated_factor / factor;
    } else if (compensate && normalize) {
        correction = compensated_factor;
    } else if (normalize) {
        correction = factor;
    }

    raw = raw * correction + preflash_raw * params.preflash_cc_exposure.w;
    let output = (gid.y * size + gid.x) * 3u;
    for (var channel = 0u; channel < 3u; channel += 1u) {
        lut_samples[output + channel] = log(max(raw[channel], 0.0) + 1e-10) / LN10;
    }
}
