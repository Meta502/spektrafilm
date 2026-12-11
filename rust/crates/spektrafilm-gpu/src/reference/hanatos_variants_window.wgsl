// Direct final-assertion export for the locked logistic differential test.
// The integrated Hanatos graph never uses or reads this kernel.

@group(0) @binding(1) var<storage, read_write> window_values: array<f32>;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.bands || gid.y != 0u) {
        return;
    }
    for (var channel = 0u; channel < 3u; channel += 1u) {
        window_values[gid.x * 3u + channel] = hanatos_variant_window(gid.x, channel);
    }
}
