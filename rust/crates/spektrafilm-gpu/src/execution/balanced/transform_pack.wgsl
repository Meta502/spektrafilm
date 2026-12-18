// Fused Balanced output transform + RGBA8 pack kernel.
//
// Used when `transform -> output` are contiguous (e.g. `print_glare` active
// without `scanner_lens_blur` / `scanner_unsharp`). Eliminates 2 full-frame
// DRAM transfers, 1 barrier, and 1 mat3x3 multiply per pixel.

struct TransformPackParams {
    width: u32,
    height: u32,
    cctf_bits: u32,
    pad0: u32,
    // Pre-multiplied output_matrix * (cat_matrix if flags&1 else I).
    final_matrix: mat3x3<f32>,
};
@group(0) @binding(0) var<uniform> params: TransformPackParams;
@group(0) @binding(1) var<storage, read> input_log_xyz: array<f32>;
@group(0) @binding(2) var<storage, read_write> output_words: array<u32>;
@group(0) @binding(3) var<storage, read_write> output_status: array<atomic<u32>>;
@group(0) @binding(4) var<storage, read> tile_origin: array<u32>;

const LOG10: f32 = 2.302585092994046;

var<workgroup> wg_status: array<atomic<u32>, 4>;

fn finite(value: f32) -> bool { return (bitcast<u32>(value) & 0x7f800000u) != 0x7f800000u; }

@compute @workgroup_size(8, 8, 1)
fn main(
    @builtin(workgroup_id) workgroup: vec3<u32>,
    @builtin(local_invocation_id) local: vec3<u32>,
    @builtin(local_invocation_index) tid: u32,
) {
    if (tid < 4u) {
        atomicStore(&wg_status[tid], 0u);
    }
    workgroupBarrier();

    let absolute = absolute_pixel(workgroup, local, vec2<u32>(tile_origin[0], tile_origin[1]));
    let limit = tile_limit(params.width, params.height, tile_origin[4], tile_origin[5]);
    if (absolute.x < limit.x && absolute.y < limit.y) {
        let pixel = absolute.y * params.width + absolute.x;
        let local_pos = local_pixel(absolute, vec2<u32>(tile_origin[2], tile_origin[3]));
        let base = (local_pos.y * params.width + local_pos.x) * 3u;
        let xyz = vec3<f32>(
            exp(input_log_xyz[base] * LOG10),
            exp(input_log_xyz[base + 1u] * LOG10),
            exp(input_log_xyz[base + 2u] * LOG10),
        );
        let result = params.final_matrix * xyz;
        var packed = 0xff000000u;
        var invalid = false;
        for (var channel = 0u; channel < 3u; channel += 1u) {
            let encoded = encode_component(result[channel], params.cctf_bits);
            if (finite(encoded)) {
                packed |= u32(round(clamp(encoded, 0.0, 1.0) * 255.0)) << (channel * 8u);
                atomicAdd(&wg_status[channel], 1u);
            } else {
                packed |= 0xffu << (channel * 8u);
                invalid = true;
            }
        }
        if (invalid) {
            atomicOr(&wg_status[3], 1u);
        }
        output_words[pixel] = packed;
    }

    workgroupBarrier();
    if (tid < 3u) {
        let count = atomicLoad(&wg_status[tid]);
        if (count != 0u) {
            atomicAdd(&output_status[tid], count);
        }
    } else if (tid == 3u) {
        let flags = atomicLoad(&wg_status[3]);
        if (flags != 0u) {
            atomicOr(&output_status[3], flags);
        }
    }
}
