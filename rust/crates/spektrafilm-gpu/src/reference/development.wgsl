// Initial film development and pointwise DIR redevelopment. Spatial DIR
// diffusion is composed separately when enabled, preserving this exact order.

@compute @workgroup_size(8, 8, 1)
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_index) thread_index: u32,
) {
    ds_thread_index = thread_index;
    if (gid.x >= params.width || gid.y >= params.height) {
        return;
    }
    let base = (gid.y * params.width + gid.x) * 3u;
    var silver = vec3<f32>(0.0);
    for (var channel = 0u; channel < 3u; channel += 1u) {
        let log_raw = input_rgb[base + channel];
        let density = interp_reference(log_raw, channel);
        if ((params.flags & 1u) == 0u) {
            output_rgb[base + channel] = density;
            silver[channel] = 0.0;
        } else if ((params.flags & 2u) != 0u) {
            silver[channel] = params.density_max[channel] - density;
        } else {
            silver[channel] = density;
        }
    }
    if ((params.flags & 1u) == 0u) {
        return;
    }

    let correction = params.matrix_donor_0.xyz * silver.x
        + params.matrix_donor_1.xyz * silver.y
        + params.matrix_donor_2.xyz * silver.z;
    for (var channel = 0u; channel < 3u; channel += 1u) {
        let log_corrected = input_rgb[base + channel] - correction[channel];
        output_rgb[base + channel] = interp_reference_table(
            log_corrected,
            channel,
            0u,
            true,
        );
    }
}
