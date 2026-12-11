// Resolve film sensitivity and the reference-illuminant-compensated erf4
// adaptation window on the GPU. One invocation owns one wavelength.

@group(0) @binding(1) var<storage, read> sensitivity: array<f32>;
@group(0) @binding(2) var<storage, read> illuminant: array<f32>;
@group(0) @binding(3) var<storage, read_write> prepared_sensitivity: array<f32>;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.bands || gid.y != 0u) {
        return;
    }
    let band = gid.x;
    for (var channel = 0u; channel < 3u; channel += 1u) {
        let sensor = sensitivity[band * 3u + channel];
        if (params.apply_window == 0u) {
            prepared_sensitivity[band * 3u + channel] = sensor;
            continue;
        }
        var numerator = 0.0;
        var denominator = 0.0;
        for (var l = 0u; l < params.bands; l += 1u) {
            let weighted = sensitivity[l * 3u + channel] * illuminant[l];
            numerator += weighted * hanatos_window(l, params.window_uv);
            denominator += weighted;
        }
        var compensation = 1.0;
        if (denominator != 0.0) {
            compensation = numerator / denominator;
        }
        let window = hanatos_window(band, params.window_uv) / compensation;
        prepared_sensitivity[band * 3u + channel] = sensor * window;
    }
}
