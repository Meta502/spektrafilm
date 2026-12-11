// Exact order-0 small-preview sampling. Geometry mirrors small_preview: a
// 256-pixel longest edge, round-to-nearest output dimensions, half-pixel source
// coordinates and clamped edge indices.

@group(0) @binding(1) var<storage, read> original_rgb: array<f32>;
@group(0) @binding(2) var<storage, read_write> preview_rgb: array<f32>;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.preview_width || gid.y >= params.preview_height) {
        return;
    }
    let source_x = order_zero_source_index(gid.x, params.input_width, params.preview_width);
    let source_y = order_zero_source_index(gid.y, params.input_height, params.preview_height);
    let source = (source_y * params.input_width + source_x) * 3u;
    let destination = (gid.y * params.preview_width + gid.x) * 3u;
    for (var channel = 0u; channel < 3u; channel += 1u) {
        preview_rgb[destination + channel] = original_rgb[source + channel];
    }
}
