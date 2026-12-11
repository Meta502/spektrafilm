// Evaluate direct poly4 or the active xy-warped poly4 log-exposure correction.
// One invocation owns one TC cell; all three channel surfaces are independent.

@group(0) @binding(1) var<storage, read_write> surface_correction: array<f32>;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.size || gid.y >= params.size) {
        return;
    }
    let tc = vec2<f32>(
        f32(gid.x) / f32(params.size - 1u),
        f32(gid.y) / f32(params.size - 1u),
    );
    let base = (gid.x * params.size + gid.y) * 3u;
    for (var channel = 0u; channel < 3u; channel += 1u) {
        surface_correction[base + channel] = hanatos_variant_surface(tc, channel);
    }
}
