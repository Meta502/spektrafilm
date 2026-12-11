// Crop and rescale directly from the original RGB upload. Every source tap is
// multiplied by the device exposure factor before cubic reconstruction, which
// preserves the reference order: original RGB * 2^EV -> crop -> order-3 rescale.

@group(0) @binding(1) var<storage, read> original_rgb: array<f32>;
@group(0) @binding(2) var<storage, read> exposure_state: array<f32>;
@group(0) @binding(3) var<storage, read_write> output_rgb: array<f32>;

fn exposed_original_pixel(x: u32, y: u32) -> vec3<f32> {
    let base = (y * params.input_width + x) * 3u;
    var rgb = vec3<f32>(original_rgb[base], original_rgb[base + 1u], original_rgb[base + 2u]);
    if ((params.flags & FLAG_AUTO_EXPOSURE) != 0u) {
        rgb *= exposure_state[1];
    }
    return rgb;
}

fn cropped_pixel(x: i32, y: i32) -> vec3<f32> {
    let clamped_x = u32(clamp(x, 0, i32(params.crop_width - 1u))) + params.crop_x;
    let clamped_y = u32(clamp(y, 0, i32(params.crop_height - 1u))) + params.crop_y;
    return exposed_original_pixel(clamped_x, clamped_y);
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.output_width || gid.y >= params.output_height) {
        return;
    }
    let sx = f32(params.crop_width) / f32(params.output_width);
    let sy = f32(params.crop_height) / f32(params.output_height);
    let fx = (f32(gid.x) + 0.5) * sx - 0.5;
    let fy = (f32(gid.y) + 0.5) * sy - 0.5;
    let x0 = i32(floor(fx));
    let y0 = i32(floor(fy));
    var rgb = vec3<f32>(0.0);
    if ((params.flags & FLAG_RESCALE) == 0u) {
        // Crop-only/identity is a real copy, not a 16-tap cubic with zero
        // coefficients: this preserves nonfinite samples and exact no-op bits.
        rgb = cropped_pixel(i32(gid.x), i32(gid.y));
    } else if (params.rescale_mode == 0u) {
        rgb = cropped_pixel(
            i32(order_zero_source_index(gid.x, params.crop_width, params.output_width)),
            i32(order_zero_source_index(gid.y, params.crop_height, params.output_height)),
        );
    } else {
        var total = 0.0;
        for (var ky = -1; ky <= 2; ky += 1) {
            let wy = preprocessing_cubic_kernel(fy - f32(y0 + ky));
            for (var kx = -1; kx <= 2; kx += 1) {
                let wx = preprocessing_cubic_kernel(fx - f32(x0 + kx));
                let weight = wx * wy;
                rgb += cropped_pixel(x0 + kx, y0 + ky) * weight;
                total += weight;
            }
        }
        if (total != 0.0) {
            rgb /= total;
        }
    }
    let destination = (gid.y * params.output_width + gid.x) * 3u;
    output_rgb[destination] = rgb.x;
    output_rgb[destination + 1u] = rgb.y;
    output_rgb[destination + 2u] = rgb.z;
}
