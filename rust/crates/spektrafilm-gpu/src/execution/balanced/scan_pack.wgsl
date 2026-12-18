// Fused Balanced scan + output transform + RGBA8 pack kernel.
//
// Used when `scan -> transform -> output` are contiguous (no `print_glare` and
// no `scanner_lens_blur` / `scanner_unsharp`). Eliminates 4 full-frame DRAM
// transfers, 2 barriers, 3 log()/exp() pairs per pixel, and 1 mat3x3 multiply
// per pixel while preserving Kahan spectral integration (NoContraction) and
// workgroup-reduced coverage/finiteness status validation.

struct ScanPackParams {
    width: u32,
    height: u32,
    bands: u32,
    correction_flags: u32,
    normalization: f32,
    correction_m: f32,
    correction_q: f32,
    cctf_bits: u32,
    // Pre-multiplied output_matrix * (cat_matrix if flags&1 else I).
    final_matrix: mat3x3<f32>,
};
@group(0) @binding(0) var<uniform> params: ScanPackParams;
@group(0) @binding(1) var<storage, read> input_rgb: array<f32>;
@group(0) @binding(2) var<storage, read> channel_density: array<f32>;
@group(0) @binding(3) var<storage, read> base_density: array<f32>;
@group(0) @binding(4) var<storage, read> illuminant: array<f32>;
@group(0) @binding(5) var<storage, read> response_weights: array<f32>;
@group(0) @binding(6) var<storage, read_write> output_words: array<u32>;
@group(0) @binding(7) var<storage, read_write> output_status: array<atomic<u32>>;
@group(0) @binding(8) var<storage, read> tile_origin: array<u32>;

const LOG10: f32 = 2.302585092994046;

var<workgroup> wg_base: array<f32, 81>;
var<workgroup> wg_illum: array<f32, 81>;
var<workgroup> wg_chan: array<f32, 243>;
var<workgroup> wg_resp: array<f32, 243>;
var<workgroup> wg_status: array<atomic<u32>, 4>;

fn is_nan(value: f32) -> bool {
    let bits = bitcast<u32>(value);
    return (bits & 0x7f800000u) == 0x7f800000u && (bits & 0x007fffffu) != 0u;
}
fn finite(value: f32) -> bool { return (bitcast<u32>(value) & 0x7f800000u) != 0x7f800000u; }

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
    if (tid < 4u) {
        atomicStore(&wg_status[tid], 0u);
    }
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
    }
    workgroupBarrier();

    let absolute = absolute_pixel(workgroup, local, vec2<u32>(tile_origin[0], tile_origin[1]));
    let limit = tile_limit(params.width, params.height, tile_origin[4], tile_origin[5]);
    if (absolute.x < limit.x && absolute.y < limit.y) {
        let pixel = absolute.y * params.width + absolute.x;
        let local_pos = local_pixel(absolute, vec2<u32>(tile_origin[2], tile_origin[3]));
        let base = (local_pos.y * params.width + local_pos.x) * 3u;
        let cmy = vec3<f32>(input_rgb[base], input_rgb[base + 1u], input_rgb[base + 2u]);
        var valid = finite(cmy.x) && finite(cmy.y) && finite(cmy.z);
        var output_linear = vec3<f32>(0.0);

        if (valid) {
            var integrated = vec3<f32>(0.0);
            var compensation = vec3<f32>(0.0);
            if (cached) {
                for (var band = 0u; band < params.bands; band += 1u) {
                    let b3 = band * 3u;
                    var density = wg_base[band];
                    var density_compensation = 0.0;
                    for (var channel = 0u; channel < 3u; channel += 1u) {
                        let contribution = kahan_add(
                            density,
                            cmy[channel] * wg_chan[b3 + channel],
                            density_compensation,
                        );
                        density = contribution.x;
                        density_compensation = contribution.y;
                    }
                    let raw_transmitted = exp(-density * LOG10) * wg_illum[band];
                    let transmitted = select(raw_transmitted, 0.0, is_nan(raw_transmitted));
                    for (var channel = 0u; channel < 3u; channel += 1u) {
                        let contribution = kahan_add(
                            integrated[channel],
                            transmitted * wg_resp[b3 + channel],
                            compensation[channel],
                        );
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
                        let contribution = kahan_add(
                            density,
                            cmy[channel] * channel_density[b3 + channel],
                            density_compensation,
                        );
                        density = contribution.x;
                        density_compensation = contribution.y;
                    }
                    let raw_transmitted = exp(-density * LOG10) * illuminant[band];
                    let transmitted = select(raw_transmitted, 0.0, is_nan(raw_transmitted));
                    for (var channel = 0u; channel < 3u; channel += 1u) {
                        let contribution = kahan_add(
                            integrated[channel],
                            transmitted * response_weights[b3 + channel],
                            compensation[channel],
                        );
                        integrated[channel] = contribution.x;
                        compensation[channel] = contribution.y;
                    }
                }
            }

            for (var channel = 0u; channel < 3u; channel += 1u) {
                let response = integrated[channel] * params.normalization;
                if (!finite(response)) {
                    valid = false;
                } else {
                    output_linear[channel] = max(response, 0.0) + 1e-10;
                }
            }
            if (valid && params.correction_flags != 0u) {
                let y = output_linear[1];
                let corrected = clamp(params.correction_m * y + params.correction_q, 0.0, 1.0);
                let scale = corrected / (y + 1e-10);
                output_linear[0] *= scale;
                output_linear[1] = corrected;
                output_linear[2] *= scale;
            }
            valid = valid
                && finite(output_linear.x)
                && finite(output_linear.y)
                && finite(output_linear.z);
        }

        if (!valid) {
            output_words[pixel] = 0xffffffffu;
            atomicOr(&wg_status[3], 1u);
        } else {
            // Preserve scan's +1e-10 floor that preceded log10->exp10.
            let xyz = max(output_linear, vec3<f32>(0.0)) + vec3<f32>(1e-10);
            let result = params.final_matrix * xyz;
            var packed = 0xff000000u;
            var invalid = false;
            for (var channel = 0u; channel < 3u; channel += 1u) {
                let encoded = encode_component(result[channel], params.cctf_bits);
                if (finite(encoded)) {
                    packed |= u32(round(clamp(encoded, 0.0, 1.0) * 255.0)) << (channel * 8u);
                    atomicAdd(&wg_status[channel], 1u);
                } else {
                    packed |= 0xffu << (channel * 8u);
                    invalid = true;
                }
            }
            if (invalid) {
                atomicOr(&wg_status[3], 1u);
            }
            output_words[pixel] = packed;
        }
    }

    workgroupBarrier();
    if (tid < 3u) {
        let count = atomicLoad(&wg_status[tid]);
        if (count != 0u) {
            atomicAdd(&output_status[tid], count);
        }
    } else if (tid == 3u) {
        let flags = atomicLoad(&wg_status[3]);
        if (flags != 0u) {
            atomicOr(&output_status[3], flags);
        }
    }
}
