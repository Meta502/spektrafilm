// Apply a micro-structure clumping field to density:
//   out = (density + density_min) * field - density_min

struct Params {
    width: u32,
    height: u32,
    _pad0: u32,
    _pad1: u32,
    density_min: vec4<f32>,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> density: array<f32>;
@group(0) @binding(2) var<storage, read> field: array<f32>;
@group(0) @binding(3) var<storage, read_write> output_pixels: array<f32>;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.width || gid.y >= params.height) {
        return;
    }
    let idx = (gid.y * params.width + gid.x) * 3u;
    for (var ch = 0u; ch < 3u; ch = ch + 1u) {
        let d = density[idx + ch] + params.density_min[ch];
        output_pixels[idx + ch] = d * field[idx + ch] - params.density_min[ch];
    }
}
