// Optional raw-highlight prepass for unified exposure. It consumes the raw
// buffer after spectral conversion and camera EV, before diffusion/boost. The
// resulting maximum is another device binding, never a host scalar round-trip.

@group(0) @binding(1) var<storage, read> raw_rgb: array<f32>;
@group(0) @binding(2) var<storage, read_write> highlight_state: array<f32>;

var<workgroup> raw_maxima: array<f32, 64>;

@compute @workgroup_size(8, 8, 1)
fn main(
    @builtin(workgroup_id) workgroup: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    if (workgroup.x != 0u || workgroup.y != 0u) {
        return;
    }
    let count = params.output_width * params.output_height * 3u;
    var maximum = bitcast<f32>(0xff800000u);
    for (var index = lane; index < count; index += 64u) {
        let value = raw_rgb[index];
        // f64::max, used by boost_highlights_with_max, ignores a NaN when its
        // other operand is numeric.
        if (!is_nan_preprocess(value) && value > maximum) {
            maximum = value;
        }
    }
    raw_maxima[lane] = maximum;
    workgroupBarrier();
    for (var stride = 32u; stride > 0u; stride >>= 1u) {
        if (lane < stride) {
            raw_maxima[lane] = max(raw_maxima[lane], raw_maxima[lane + stride]);
        }
        workgroupBarrier();
    }
    if (lane == 0u) {
        highlight_state[0] = raw_maxima[0];
    }
}
