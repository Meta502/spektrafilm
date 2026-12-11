// Shared frame geometry for GPU preprocessing. The host computes dimensions
// only; source pixels, metering and the exposure multiplier remain device data.

struct PreprocessParams {
    input_width: u32,
    input_height: u32,
    preview_width: u32,
    preview_height: u32,
    crop_x: u32,
    crop_y: u32,
    crop_width: u32,
    crop_height: u32,
    output_width: u32,
    output_height: u32,
    flags: u32,
    metering_mode: u32,
    rescale_mode: u32,
    cctf_id: u32,
    _reserved0: u32,
    _reserved1: u32,
    // Green row of the input colour space's RGB -> XYZ matrix.
    luminance_weights: vec4<f32>,
};

@group(0) @binding(0) var<uniform> params: PreprocessParams;

const FLAG_AUTO_EXPOSURE: u32 = 1u;
const FLAG_CCTF_DECODE: u32 = 2u;
const FLAG_RESCALE: u32 = 4u;

fn is_nan_preprocess(value: f32) -> bool {
    let bits = bitcast<u32>(value);
    return (bits & 0x7f800000u) == 0x7f800000u && (bits & 0x007fffffu) != 0u;
}

fn is_finite_preprocess(value: f32) -> bool {
    return (bitcast<u32>(value) & 0x7f800000u) != 0x7f800000u;
}

fn normalized_meter_coordinate(pixel: u32, extent: u32, longest: u32) -> f32 {
    return (f32(pixel) / f32(extent) - 0.5) * f32(extent) / f32(longest);
}

fn order_zero_source_index(output_index: u32, input_extent: u32, output_extent: u32) -> u32 {
    // floor((i+0.5)*input/output - 0.5), evaluated as an exact rational.
    // A negative result is always -1 here and therefore clamps to source zero.
    // The plan preflights this u32 numerator instead of accepting f32 edge drift.
    let scaled = (2u * output_index + 1u) * input_extent;
    if (scaled < output_extent) {
        return 0u;
    }
    return min((scaled - output_extent) / (2u * output_extent), input_extent - 1u);
}

fn preprocessing_cubic_kernel(value: f32) -> f32 {
    // Keys cubic (a=-0.5), also used by crop_resize.rs and skimage order=3.
    let x = abs(value);
    if (x < 1.0) {
        return 1.5 * x * x * x - 2.5 * x * x + 1.0;
    }
    if (x < 2.0) {
        return -0.5 * x * x * x + 2.5 * x * x - 4.0 * x + 2.0;
    }
    return 0.0;
}
