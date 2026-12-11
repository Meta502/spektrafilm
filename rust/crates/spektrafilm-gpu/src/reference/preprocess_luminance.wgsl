// Conditional input CCTF decoding followed by RGB -> XYZ. Auto-exposure is a
// decoded-linear-light decision only; it never replaces original_rgb downstream.

@group(0) @binding(1) var<storage, read> preview_rgb: array<f32>;
@group(0) @binding(2) var<storage, read_write> luminance_y: array<f32>;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.preview_width || gid.y >= params.preview_height) {
        return;
    }
    let pixel = gid.y * params.preview_width + gid.x;
    let base = pixel * 3u;
    var rgb = vec3<f32>(preview_rgb[base], preview_rgb[base + 1u], preview_rgb[base + 2u]);
    if ((params.flags & FLAG_CCTF_DECODE) != 0u) {
        rgb = vec3<f32>(
            decode_component(rgb.x, params.cctf_id),
            decode_component(rgb.y, params.cctf_id),
            decode_component(rgb.z, params.cctf_id),
        );
    }
    luminance_y[pixel] = dot(rgb, params.luminance_weights.xyz);
}
