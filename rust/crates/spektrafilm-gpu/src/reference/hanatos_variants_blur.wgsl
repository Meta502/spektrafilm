// Blur only the final (wavelength) axis of the irradiance LUT, before any
// sensitivity/window contraction. gid.x is a flattened TC cell, gid.y a band.

@group(0) @binding(1) var<storage, read> source_spectra: array<f32>;
@group(0) @binding(2) var<storage, read> gaussian_kernel: array<f32>;
@group(0) @binding(3) var<storage, read_write> blurred_spectra: array<f32>;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let pixels = params.size * params.size;
    if (gid.x >= pixels || gid.y >= params.bands) {
        return;
    }
    let band = i32(gid.y);
    let count = i32(params.bands);
    let radius = i32(params.blur_radius);
    var sum = 0.0;
    for (var tap = 0u; tap < 2u * params.blur_radius + 1u; tap += 1u) {
        let source_band = hanatos_variant_reflect_band(band + i32(tap) - radius, count);
        sum += source_spectra[(gid.x * params.bands) + source_band] * gaussian_kernel[tap];
    }
    blurred_spectra[gid.x * params.bands + gid.y] = sum;
}
