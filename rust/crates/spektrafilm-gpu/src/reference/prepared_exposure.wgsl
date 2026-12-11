// Camera exposure followed by the reference film log-encoding boundary.
// The input and output remain device-resident between the Mallett and
// characteristic-curve kernels.

struct PreparedExposureParams {
    width: u32,
    height: u32,
    _pad0: u32,
    _pad1: u32,
    exposure: vec4<f32>,
};

@group(0) @binding(0) var<uniform> params: PreparedExposureParams;
@group(0) @binding(1) var<storage, read> input_raw: array<f32>;
@group(0) @binding(2) var<storage, read_write> output_log_film: array<f32>;

const LOG10: f32 = 2.302585092994046;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.width || gid.y >= params.height) {
        return;
    }
    let base = (gid.y * params.width + gid.x) * 3u;
    for (var channel = 0u; channel < 3u; channel += 1u) {
        let exposed = input_raw[base + channel] * params.exposure.x;
        output_log_film[base + channel] = log(max(exposed, 0.0) + 1e-10) / LOG10;
    }
}
