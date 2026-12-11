// Input grade, RGB->sRGB CAT02 transform, and resolved Mallett response.

struct MallettParams {
    width: u32,
    height: u32,
    decode_adjust: u32,
    decode_transform: u32,
    grade: vec4<f32>, // saturation, contrast, brightness multiplier, CCTF id bits
    luminance_weights: vec4<f32>,
    input_matrix: mat3x3<f32>,
    adaptation_matrix: mat3x3<f32>,
    output_matrix: mat3x3<f32>,
    mallett_matrix: mat3x3<f32>,
    midgray_divisor: vec4<f32>,
};

@group(0) @binding(0) var<uniform> params: MallettParams;
@group(0) @binding(1) var<storage, read> input_rgb: array<f32>;
@group(0) @binding(2) var<storage, read_write> output_raw: array<f32>;

fn decode_rgb(rgb: vec3<f32>) -> vec3<f32> {
    let id = bitcast<u32>(params.grade.w);
    return vec3<f32>(
        decode_component(rgb.x, id),
        decode_component(rgb.y, id),
        decode_component(rgb.z, id),
    );
}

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
    var rgb = vec3<f32>(input_rgb[base], input_rgb[base + 1u], input_rgb[base + 2u]);
    if (params.decode_adjust != 0u) {
        rgb = decode_rgb(rgb);
    }
    let saturation = params.grade.x;
    let contrast = params.grade.y;
    let brightness = params.grade.z;
    if (saturation != 1.0) {
        let luminance = dot(rgb, params.luminance_weights.xyz);
        rgb = max(luminance + saturation * (rgb - vec3<f32>(luminance)), vec3<f32>(0.0));
    }
    if (contrast != 1.0) {
        rgb = 0.184 * pow(max(rgb, vec3<f32>(0.0)) / 0.184, vec3<f32>(contrast));
    }
    rgb *= brightness;
    if (params.decode_transform != 0u) {
        rgb = decode_rgb(rgb);
    }
    let xyz = params.input_matrix * rgb;
    let adapted = params.adaptation_matrix * xyz;
    let linear_srgb = params.output_matrix * adapted;
    for (var channel = 0u; channel < 3u; channel += 1u) {
        let response = dot(linear_srgb, params.mallett_matrix[channel]);
        if (is_nan_bits(response)) {
            output_raw[base + channel] = 0.0;
        } else {
            output_raw[base + channel] = response / params.midgray_divisor.x;
        }
    }
}
