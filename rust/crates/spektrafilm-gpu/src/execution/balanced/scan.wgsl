struct SpectrumParams {
    width: u32,
    height: u32,
    bands: u32,
    log_output: u32,
    normalization: f32,
    correction_m: f32,
    correction_q: f32,
    correction_flags: u32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
    pad3: u32,
};
@group(0) @binding(0) var<uniform> params: SpectrumParams;
@group(0) @binding(1) var<storage, read> input_rgb: array<f32>;
@group(0) @binding(2) var<storage, read> channel_density: array<f32>;
@group(0) @binding(3) var<storage, read> base_density: array<f32>;
@group(0) @binding(4) var<storage, read> illuminant: array<f32>;
@group(0) @binding(5) var<storage, read> response_weights: array<f32>;
@group(0) @binding(6) var<storage, read_write> output_xyz: array<f32>;
@group(0) @binding(7) var<storage, read> tile_origin: array<u32>;

const LOG10: f32 = 2.302585092994046;

var<workgroup> wg_base: array<f32, 81>;
var<workgroup> wg_illum: array<f32, 81>;
var<workgroup> wg_chan: array<f32, 243>;
var<workgroup> wg_resp: array<f32, 243>;

fn is_nan(value: f32) -> bool {
    let bits = bitcast<u32>(value);
    return (bits & 0x7f800000u) == 0x7f800000u && (bits & 0x007fffffu) != 0u;
}
fn finite(value: f32) -> bool { return (bitcast<u32>(value) & 0x7f800000u) != 0x7f800000u; }
fn reject_pixel(base: u32) {
    let qnan = bitcast<f32>(0x7fc00000u);
    output_xyz[base] = qnan;
    output_xyz[base + 1u] = qnan;
    output_xyz[base + 2u] = qnan;
}

fn kahan_add(sum: f32, value: f32, compensation: f32) -> vec2<f32> {
    let corrected = value - compensation;
    let next = sum + corrected;
    return vec2<f32>(next, (next - sum) - corrected);
}

@compute @workgroup_size(8, 8, 1)
fn main(
    @builtin(workgroup_id) workgroup: vec3<u32>,
    @builtin(local_invocation_id) local: vec3<u32>,
    @builtin(local_invocation_index) tid: u32,
) {
    let cached = params.bands <= 81u;
    if (cached) {
        let bands = params.bands;
        let bands3 = bands * 3u;
        for (var i = tid; i < bands; i += 64u) {
            wg_base[i] = base_density[i];
            wg_illum[i] = illuminant[i];
        }
        for (var i = tid; i < bands3; i += 64u) {
            wg_chan[i] = channel_density[i];
            wg_resp[i] = response_weights[i];
        }
        workgroupBarrier();
    }

    let absolute = absolute_pixel(workgroup, local, vec2<u32>(tile_origin[0], tile_origin[1]));
    let limit = tile_limit(params.width, params.height, tile_origin[4], tile_origin[5]);
    if (absolute.x >= limit.x || absolute.y >= limit.y) { return; }
    let local_pos = local_pixel(absolute, vec2<u32>(tile_origin[2], tile_origin[3]));
    let base = (local_pos.y * params.width + local_pos.x) * 3u;
    let cmy = vec3<f32>(input_rgb[base], input_rgb[base + 1u], input_rgb[base + 2u]);
    if (!finite(cmy.x) || !finite(cmy.y) || !finite(cmy.z)) {
        reject_pixel(base);
        return;
    }
    var integrated = vec3<f32>(0.0);
    var compensation = vec3<f32>(0.0);
    if (cached) {
        for (var band = 0u; band < params.bands; band += 1u) {
            let b3 = band * 3u;
            var density = wg_base[band];
            var density_compensation = 0.0;
            for (var channel = 0u; channel < 3u; channel += 1u) {
                let contribution = kahan_add(density, cmy[channel] * wg_chan[b3 + channel], density_compensation);
                density = contribution.x;
                density_compensation = contribution.y;
            }
            let raw_transmitted = exp(-density * LOG10) * wg_illum[band];
            let transmitted = select(raw_transmitted, 0.0, is_nan(raw_transmitted));
            for (var channel = 0u; channel < 3u; channel += 1u) {
                let contribution = kahan_add(integrated[channel], transmitted * wg_resp[b3 + channel], compensation[channel]);
                integrated[channel] = contribution.x;
                compensation[channel] = contribution.y;
            }
        }
    } else {
        for (var band = 0u; band < params.bands; band += 1u) {
            let b3 = band * 3u;
            var density = base_density[band];
            var density_compensation = 0.0;
            for (var channel = 0u; channel < 3u; channel += 1u) {
                let contribution = kahan_add(density, cmy[channel] * channel_density[b3 + channel], density_compensation);
                density = contribution.x;
                density_compensation = contribution.y;
            }
            let raw_transmitted = exp(-density * LOG10) * illuminant[band];
            let transmitted = select(raw_transmitted, 0.0, is_nan(raw_transmitted));
            for (var channel = 0u; channel < 3u; channel += 1u) {
                let contribution = kahan_add(integrated[channel], transmitted * response_weights[b3 + channel], compensation[channel]);
                integrated[channel] = contribution.x;
                compensation[channel] = contribution.y;
            }
        }
    }
    var output_linear = vec3<f32>(0.0);
    for (var channel = 0u; channel < 3u; channel += 1u) {
        let response = integrated[channel] * params.normalization;
        if (!finite(response)) {
            reject_pixel(base);
            return;
        }
        // The scalar scan exponentiates log XYZ with a +1e-10 floor before
        // applying the black/white Y correction. Keep that same linear value.
        output_linear[channel] = max(response, 0.0) + 1e-10;
    }
    if (params.correction_flags != 0u) {
        let y = output_linear[1];
        let corrected = clamp(params.correction_m * y + params.correction_q, 0.0, 1.0);
        let scale = corrected / (y + 1e-10);
        output_linear[0] *= scale;
        output_linear[1] = corrected;
        output_linear[2] *= scale;
    }
    for (var channel = 0u; channel < 3u; channel += 1u) {
        let linear = output_linear[channel];
        if (!finite(linear)) {
            reject_pixel(base);
            return;
        }
        if (params.log_output == 1u) {
            output_xyz[base + channel] = log(max(linear, 0.0) + 1e-10) / LOG10;
        } else {
            output_xyz[base + channel] = linear;
        }
    }
}
