// Decode the enlarger's logarithmic print exposure, apply the enlarger exposure
// setting, and cross the print-development log boundary. Black/white exposure
// correction is intentionally absent: the host contract requires it disabled.

struct PrintingExposureParams {
    width: u32,
    height: u32,
    _pad0: u32,
    _pad1: u32,
    exposure: vec4<f32>,
};

@group(0) @binding(0) var<uniform> params: PrintingExposureParams;
@group(0) @binding(1) var<storage, read> input_log_raw: array<f32>;
@group(0) @binding(2) var<storage, read_write> output_log_raw: array<f32>;

const PRINT_LN10: f32 = 2.302585092994046;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.width || gid.y >= params.height) {
        return;
    }
    let base = (gid.y * params.width + gid.x) * 3u;
    for (var channel = 0u; channel < 3u; channel += 1u) {
        let raw = exp(input_log_raw[base + channel] * PRINT_LN10) * params.exposure.x;
        output_log_raw[base + channel] = log(max(raw, 0.0) + 1e-10) / PRINT_LN10;
    }
}
