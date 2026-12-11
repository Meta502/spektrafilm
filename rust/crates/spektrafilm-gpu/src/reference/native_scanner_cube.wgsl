// Generate the native CMY cube directly from the selected film or print
// spectral profile. No host-evaluated spectral samples enter this path.

@group(0) @binding(0) var<uniform> params: NativeScannerParams;
@group(0) @binding(1) var<storage, read> channel_density: array<f32>;
@group(0) @binding(2) var<storage, read> base_density: array<f32>;
@group(0) @binding(3) var<storage, read> illuminant: array<f32>;
@group(0) @binding(4) var<storage, read> response_weights: array<f32>;
@group(0) @binding(5) var<storage, read_write> cube: array<f32>;

const NATIVE_LOG10: f32 = 2.302585092994046;

@compute @workgroup_size(8, 8, 1)
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_index) thread_index: u32,
) {
    ds_thread_index = thread_index;
    let resolution = params.resolution;
    let node_count = resolution * resolution * resolution;
    let node = gid.y * (resolution * resolution) + gid.x;
    if (node >= node_count) {
        return;
    }

    let k = node % resolution;
    let j = (node / resolution) % resolution;
    let i = node / (resolution * resolution);
    let axis = vec3<f32>(f32(i), f32(j), f32(k)) / f32(resolution - 1u);
    let cmy = params.data_min.xyz + axis * (params.data_max.xyz - params.data_min.xyz);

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
        let raw_transmitted = exp(-density.hi * NATIVE_LOG10) * illuminant[band];
        // Match density_to_light: invalid profile coverage contributes zero.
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

    let output_base = node * 3u;
    for (var channel = 0u; channel < 3u; channel += 1u) {
        let response = integrated[channel].hi * params.normalization;
        cube[output_base + channel] = log(max(response, 0.0) + 1e-10) / NATIVE_LOG10;
    }
}
