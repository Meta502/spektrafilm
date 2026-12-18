struct TransformParams {
    width: u32,
    height: u32,
    flags: u32,
    pad: u32,
    output_matrix: mat3x3<f32>,
    cat_matrix: mat3x3<f32>,
    knee: vec4<f32>,
    cctf: vec4<f32>,
    rgb_to_xyz: mat3x3<f32>,
    oklab_m2_inverse: mat3x3<f32>,
    oklab_m1_inverse: mat3x3<f32>,
    lightness: vec4<f32>,
};
@group(0) @binding(0) var<uniform> params: TransformParams;
@group(0) @binding(1) var<storage, read> input_log_xyz: array<f32>;
@group(0) @binding(2) var<storage, read_write> output_rgb: array<f32>;
@group(0) @binding(3) var<storage, read> absent_gamut_table: array<f32>;
@group(0) @binding(4) var<storage, read> tile_origin: array<u32>;

const LOG10: f32 = 2.302585092994046;

// Balanced revision 1 admits only the already-validated no-gamut-output
// path. Other algorithms never reach this shader because Recipe planning
// rejects them explicitly; no alternate quality or gamut fallback is selected.
@compute @workgroup_size(8, 8, 1)
fn main(
    @builtin(workgroup_id) workgroup: vec3<u32>,
    @builtin(local_invocation_id) local: vec3<u32>,
) {
    let absolute = absolute_pixel(workgroup, local, vec2<u32>(tile_origin[0], tile_origin[1]));
    let limit = tile_limit(params.width, params.height, tile_origin[4], tile_origin[5]);
    if (absolute.x >= limit.x || absolute.y >= limit.y) { return; }
    let local_pos = local_pixel(absolute, vec2<u32>(tile_origin[2], tile_origin[3]));
    let base = (local_pos.y * params.width + local_pos.x) * 3u;
    var xyz = vec3<f32>(
        exp(input_log_xyz[base] * LOG10),
        exp(input_log_xyz[base + 1u] * LOG10),
        exp(input_log_xyz[base + 2u] * LOG10),
    );
    if ((params.flags & 1u) != 0u) { xyz = params.cat_matrix * xyz; }
    let result = params.output_matrix * xyz;
    let cctf = bitcast<u32>(params.cctf.x);
    for (var channel = 0u; channel < 3u; channel += 1u) {
        output_rgb[base + channel] = encode_component(result[channel], cctf);
    }
}
