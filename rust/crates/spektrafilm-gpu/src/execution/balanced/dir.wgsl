// Balanced DIR coupler pointwise stages.
//
// `dir_correction` projects the initial normalized film density through the
// donor-major coupler matrix in place. `develop_final`
// re-evaluates the host-baked pre-DIR curves at `log10(exposure) - correction`,
// blending the Gaussian and exponential-tail diffusion planes when enabled.

struct DirParams {
    width: u32,
    height: u32,
    point_count: u32,
    operation: u32,
    flags: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
    // Donor rows, receiver columns, already multiplied by p.amount.
    matrix_donor_0: vec4<f32>,
    matrix_donor_1: vec4<f32>,
    matrix_donor_2: vec4<f32>,
    // Normalized density maxima (r, g, b) and the exponential tail weight.
    constants: vec4<f32>,
};

@group(0) @binding(0) var<uniform> params: DirParams;
@group(0) @binding(1) var<storage, read> input_a: array<f32>;
@group(0) @binding(2) var<storage, read> table: array<f32>;
@group(0) @binding(3) var<storage, read> pre_dir_curves: array<f32>;
@group(0) @binding(4) var<storage, read_write> correction: array<f32>;
@group(0) @binding(5) var<storage, read_write> output_density: array<f32>;
// Raw projected correction. It can alias `correction` or `output_density`;
// pointwise invocations only read and write their own pixel.
@group(0) @binding(6) var<storage, read> raw_correction: array<f32>;
@group(0) @binding(7) var<storage, read> tile_origin: array<u32>;

const OP_CORRECTION: u32 = 0u;
const OP_FINAL: u32 = 1u;

const FLAG_POSITIVE: u32 = 1u;
const FLAG_DIFFUSION: u32 = 2u;
// No finite tail plane was planned: the exponential identity contributes the
// raw correction with the tail weight, read from the destination before it is
// overwritten in place.
const FLAG_TAIL_IDENTITY: u32 = 4u;

const LN10: f32 = 2.302585092994046;

// Film axes are table slot 0 (`log_exposure / gamma`), which starts at zero in
// the shared film table. The pre-DIR values are channel-major.
fn curve_value(x: f32, channel: u32) -> f32 {
    let count = params.point_count;
    let start = channel * count;
    if (x <= table[start]) { return pre_dir_curves[start]; }
    if (x >= table[start + count - 1u]) { return pre_dir_curves[start + count - 1u]; }
    var lower = 0u;
    var upper = count;
    for (var iteration = 0u; iteration < 8u; iteration += 1u) {
        if (lower < upper) {
            let middle = lower + (upper - lower) / 2u;
            if (table[start + middle] <= x) { lower = middle + 1u; } else { upper = middle; }
        }
    }
    let index = max(lower, 1u) - 1u;
    let x0 = table[start + index];
    let x1 = table[start + index + 1u];
    let y0 = pre_dir_curves[start + index];
    let y1 = pre_dir_curves[start + index + 1u];
    if (x1 == x0) { return y0; }
    return y0 + (x - x0) / (x1 - x0) * (y1 - y0);
}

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

    if (params.operation == OP_CORRECTION) {
        var silver = vec3<f32>(0.0);
        for (var channel = 0u; channel < 3u; channel += 1u) {
            let density = input_a[base + channel];
            if ((params.flags & FLAG_POSITIVE) != 0u) {
                silver[channel] = params.constants[channel] - density;
            } else {
                silver[channel] = density;
            }
        }
        let value = params.matrix_donor_0.xyz * silver.x
            + params.matrix_donor_1.xyz * silver.y
            + params.matrix_donor_2.xyz * silver.z;
        for (var channel = 0u; channel < 3u; channel += 1u) {
            correction[base + channel] = value[channel];
        }
        return;
    }

    if (params.operation == OP_FINAL) {
        let diffusion = (params.flags & FLAG_DIFFUSION) != 0u;
        let tail_identity = (params.flags & FLAG_TAIL_IDENTITY) != 0u;
        for (var channel = 0u; channel < 3u; channel += 1u) {
            let index = base + channel;
            // With a finite tail, `correction` already holds the combined
            // `(1 - w) * Gaussian + w * exponential` plane. Without diffusion
            // the raw correction is used directly; a zero-length tail adds its
            // identity term with the tail weight.
            let raw = raw_correction[index];
            var value = raw;
            if (diffusion) {
                value = correction[index];
                if (tail_identity) {
                    value += params.constants.w * raw;
                }
            }
            let log_exposure = log(max(input_a[index], 0.0) + 1e-10) / LN10;
            output_density[index] = curve_value(log_exposure - value, channel);
        }
    }
}
