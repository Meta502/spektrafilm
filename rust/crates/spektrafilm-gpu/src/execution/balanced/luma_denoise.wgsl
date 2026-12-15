// Pre-film luma cleanup: one small luma-guided self-guided filter.
//
// The guide is scene-linear luma. Local mean and variance are measured in a
// reflected window and regularised by the estimated luma noise sigma and shot
// noise at the pixel, so flat noisy areas smooth while edges keep their
// contrast. The filtered luma residual is blended at low strength and added
// uniformly to RGB, preserving chroma differences from the previous stage.

@compute @workgroup_size(8, 8, 1)
fn main(
    @builtin(workgroup_id) workgroup: vec3<u32>,
    @builtin(local_invocation_id) local: vec3<u32>,
) {
    if (params.operation == OP_ESTIMATE) {
        if (workgroup.x == 0u && workgroup.y == 0u && local.x == 0u && local.y == 0u) {
            estimate_sensor_noise();
        }
        return;
    }

    let absolute = absolute_pixel(workgroup, local, vec2<u32>(tile_origin[0], tile_origin[1]));
    if (absolute.x >= params.width || absolute.y >= params.height) {
        return;
    }
    let base = (absolute.y * params.width + absolute.x) * 3u;
    let center = load_rgb(absolute.x, absolute.y);
    if (!finite_rgb(center)) {
        store_rgb(base, center);
        return;
    }
    let center_luma = luma(center);
    if (!finite_value(center_luma)) {
        store_rgb(base, center);
        return;
    }

    let strength = auto_strength();
    let sigma = estimated_luma_sigma();
    let noise = max(
        strength * 2.2 * sigma * shot_noise_scale(center_luma),
        1.0e-6,
    );
    let epsilon = noise * noise;
    let radius = i32(params.filters.z);
    var sum = 0.0;
    var sum_squared = 0.0;
    var count = 0.0;
    for (var dy = -radius; dy <= radius; dy += 1) {
        for (var dx = -radius; dx <= radius; dx += 1) {
            let x = reflect_index(i32(absolute.x) + dx, i32(params.width));
            let y = reflect_index(i32(absolute.y) + dy, i32(params.height));
            let sample = load_rgb(x, y);
            if (!finite_rgb(sample)) {
                continue;
            }
            let sample_luma = luma(sample);
            if (!finite_value(sample_luma)) {
                continue;
            }
            sum += sample_luma;
            sum_squared += sample_luma * sample_luma;
            count += 1.0;
        }
    }
    if (!(count > 0.0) || !finite_value(count)) {
        store_rgb(base, center);
        return;
    }
    let mean = sum / count;
    let variance = max(sum_squared / count - mean * mean, 0.0);
    let a = variance / (variance + epsilon);
    let filtered_luma = a * center_luma + (1.0 - a) * mean;
    let blend = clamp(0.20 + 0.20 * strength, 0.0, 0.45);
    let residual = (filtered_luma - center_luma) * blend;
    let rgb = center + vec3<f32>(residual);
    store_rgb(base, rgb);
}
