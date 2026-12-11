// Fused CMY density -> 81-band transmission -> weighted response integration.
// No full-frame spectral image is materialized.

struct SpectrumParams {
    width: u32,
    height: u32,
    bands: u32,
    log_output: u32,
    normalization: f32,
    _pad0: f32,
    _pad1: f32,
    _pad2: f32,
};

@group(0) @binding(0) var<uniform> params: SpectrumParams;
@group(0) @binding(1) var<storage, read> input_rgb: array<f32>;
@group(0) @binding(2) var<storage, read> channel_density: array<f32>;
@group(0) @binding(3) var<storage, read> base_density: array<f32>;
@group(0) @binding(4) var<storage, read> illuminant: array<f32>;
@group(0) @binding(5) var<storage, read> response_weights: array<f32>;
@group(0) @binding(6) var<storage, read_write> output_xyz: array<f32>;

const LOG10: f32 = 2.302585092994046;

@compute @workgroup_size(8, 8, 1)
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_index) thread_index: u32,
) {
    ds_thread_index = thread_index;
    if (gid.x >= params.width || gid.y >= params.height) {
        return;
    }
    let pixel = gid.y * params.width + gid.x;
    let base = pixel * 3u;
    let cmy = vec3<f32>(input_rgb[base], input_rgb[base + 1u], input_rgb[base + 2u]);
    var integrated = array<Ds, 3>(ds_value(0.0), ds_value(0.0), ds_value(0.0));
    for (var band = 0u; band < params.bands; band += 1u) {
        var density = ds_value(base_density[band]);
        for (var channel = 0u; channel < 3u; channel += 1u) {
            density = ds_add(
                density,
                ds_mul(
                    ds_value(cmy[channel]),
                    ds_value(channel_density[band * 3u + channel]),
                ),
            );
        }
        let raw_transmitted = exp(-density.hi * LOG10) * illuminant[band];
        // match density_to_light: invalid profile coverage contributes zero.
        let transmitted = select(raw_transmitted, 0.0, is_nan_bits(raw_transmitted));
        for (var channel = 0u; channel < 3u; channel += 1u) {
            integrated[channel] = ds_add(
                integrated[channel],
                ds_mul(
                    ds_value(transmitted),
                    ds_value(response_weights[band * 3u + channel]),
                ),
            );
        }
    }
    for (var channel = 0u; channel < 3u; channel += 1u) {
        let response = integrated[channel].hi * params.normalization;
        if (params.log_output == 1u) {
            output_xyz[base + channel] = log(max(response, 0.0) + 1e-10) / LOG10;
        } else {
            output_xyz[base + channel] = response;
        }
    }
}
