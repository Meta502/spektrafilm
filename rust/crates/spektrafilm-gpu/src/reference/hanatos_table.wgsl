// Contract the immutable 192x192x81 irradiance spectra with film sensitivity
// into the 192x192x3 Hanatos TC response. No host-generated response is used.

@group(0) @binding(1) var<storage, read> source_spectra: array<f32>;
@group(0) @binding(2) var<storage, read> prepared_sensitivity: array<f32>;
@group(0) @binding(3) var<storage, read_write> tc_response: array<f32>;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.size || gid.y >= params.size) {
        return;
    }
    let pixel = gid.x * params.size + gid.y;
    let source_base = pixel * params.bands;
    let output_base = pixel * 3u;

    // Four independently accumulated lanes bound f32 summation error while
    // preserving the source contract and avoiding a host-side TC table.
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

    if (params.apply_surface != 0u) {
        let tc = vec2<f32>(
            f32(gid.x) / f32(params.size - 1u),
            f32(gid.y) / f32(params.size - 1u),
        );
        for (var channel = 0u; channel < 3u; channel += 1u) {
            let correction = hanatos_poly4(tc, params.surface_center.xy, channel);
            response[channel] *= pow(2.0, correction);
        }
    }
    tc_response[output_base] = response.x;
    tc_response[output_base + 1u] = response.y;
    tc_response[output_base + 2u] = response.z;
}
