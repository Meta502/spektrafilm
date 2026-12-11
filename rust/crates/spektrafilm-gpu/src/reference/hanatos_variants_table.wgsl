// Contract the optionally blurred source spectra on-device, then apply the
// GPU-generated direct/warped surface as an exposure multiplier.

@group(0) @binding(1) var<storage, read> source_spectra: array<f32>;
@group(0) @binding(2) var<storage, read> prepared_sensitivity: array<f32>;
@group(0) @binding(3) var<storage, read> surface_correction: array<f32>;
@group(0) @binding(4) var<storage, read_write> tc_response: array<f32>;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.size || gid.y >= params.size) {
        return;
    }
    let pixel = gid.x * params.size + gid.y;
    let source_base = pixel * params.bands;
    let output_base = pixel * 3u;
    var sums = array<vec3<f32>, 4>(
        vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0),
    );
    for (var band = 0u; band < params.bands; band += 1u) {
        let spectrum = source_spectra[source_base + band];
        let sensor = vec3<f32>(
            prepared_sensitivity[band * 3u],
            prepared_sensitivity[band * 3u + 1u],
            prepared_sensitivity[band * 3u + 2u],
        );
        sums[band % 4u] += vec3<f32>(spectrum) * sensor;
    }
    var response = (sums[0] + sums[1]) + (sums[2] + sums[3]);
    if (params.surface_model != 0u) {
        for (var channel = 0u; channel < 3u; channel += 1u) {
            response[channel] *= pow(2.0, surface_correction[output_base + channel]);
        }
    }
    tc_response[output_base] = response.x;
    tc_response[output_base + 1u] = response.y;
    tc_response[output_base + 2u] = response.z;
}
