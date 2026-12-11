struct PackParams {
    width: u32,
    height: u32,
    pad0: u32,
    pad1: u32,
    cctf: vec4<f32>,
};
@group(0) @binding(0) var<uniform> params: PackParams;
@group(0) @binding(1) var<storage, read> input_rgb: array<f32>;
@group(0) @binding(2) var<storage, read_write> output_words: array<u32>;
@group(0) @binding(3) var<storage, read_write> output_status: array<atomic<u32>>;
@group(0) @binding(4) var<storage, read> tile_origin: array<u32>;

fn finite(value: f32) -> bool { return (bitcast<u32>(value) & 0x7f800000u) != 0x7f800000u; }

@compute @workgroup_size(8, 8, 1)
fn main(
    @builtin(workgroup_id) workgroup: vec3<u32>,
    @builtin(local_invocation_id) local: vec3<u32>,
) {
    let absolute = absolute_pixel(workgroup, local, vec2<u32>(tile_origin[0], tile_origin[1]));
    if (absolute.x >= params.width || absolute.y >= params.height) { return; }
    let pixel = absolute.y * params.width + absolute.x;
    let base = pixel * 3u;
    var packed = 0xff000000u;
    let cctf = bitcast<u32>(params.cctf.x);
    for (var channel = 0u; channel < 3u; channel += 1u) {
        let encoded = encode_component(input_rgb[base + channel], cctf);
        if (finite(encoded)) {
            packed |= u32(round(clamp(encoded, 0.0, 1.0) * 255.0)) << (channel * 8u);
            atomicAdd(&output_status[channel], 1u);
        } else {
            packed |= 0xffu << (channel * 8u);
            atomicOr(&output_status[3], 1u);
        }
    }
    output_words[pixel] = packed;
}
