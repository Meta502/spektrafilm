// Construct and normalize the one-dimensional source-spectrum Gaussian kernel
// on the GPU. scipy.ndimage uses truncate=4 and band-unit sigma here.

@group(0) @binding(1) var<storage, read_write> gaussian_kernel: array<f32>;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let count = 2u * params.blur_radius + 1u;
    if (gid.x >= count || gid.y != 0u) {
        return;
    }
    var total = 0.0;
    for (var index = 0u; index < count; index += 1u) {
        let x = f32(index) - f32(params.blur_radius);
        total += exp(-0.5 * (x / params.blur.x) * (x / params.blur.x));
    }
    let x = f32(gid.x) - f32(params.blur_radius);
    let weight = exp(-0.5 * (x / params.blur.x) * (x / params.blur.x));
    gaussian_kernel[gid.x] = weight / total;
}
