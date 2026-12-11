// Differential-test entry point for shared characteristic-curve interpolation.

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
    for (var channel = 0u; channel < 3u; channel += 1u) {
        output_rgb[base + channel] = interp_reference(input_rgb[base + channel], channel);
    }
}
