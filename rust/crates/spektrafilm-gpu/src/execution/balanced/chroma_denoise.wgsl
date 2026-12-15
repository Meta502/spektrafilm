// Pre-film sensor chroma cleanup.
//
// One luma-guided joint bilateral pass. Luma is the guide and is never
// filtered; only the two chroma components are smoothed and blended against
// the untouched input. The shared common file estimates the per-channel noise
// sigma for automatic mode; the scene-linear RGB contract is unchanged.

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
    let center_cb = center.z - center_luma;
    let center_cr = center.x - center_luma;
    if (!finite_value(center_luma) || !finite_value(center_cb) || !finite_value(center_cr)) {
        store_rgb(base, center);
        return;
    }

    let auto_mode = params.auto_mode != 0u;
    let strength = clamp(select(params.strength, auto_strength(), auto_mode), 0.0, 1.0);
    let spatial_scale = params.filters.x * params.filters.x;
    var luma_scale = params.filters.y * params.filters.y;
    var blend = strength;
    if (auto_mode) {
        let sigma = estimated_luma_sigma();
        let gate = max(
            strength * RANGE_SIGMA * sigma * DEMOSAIC_CORRELATION * shot_noise_scale(center_luma),
            1.0e-5,
        );
        luma_scale = gate * gate;
        blend = clamp(0.25 + 0.30 * strength, 0.0, 0.7);
    }

    let radius = 3;
    var chroma_blue = 0.0;
    var chroma_red = 0.0;
    var weight_sum = 0.0;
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
            let luma_delta = sample_luma - center_luma;
            let spatial = f32(dx * dx + dy * dy) / spatial_scale;
            let luma_weight = luma_delta * luma_delta / luma_scale;
            let weight = exp(-0.5 * (spatial + luma_weight));
            chroma_blue += weight * (sample.z - sample_luma);
            chroma_red += weight * (sample.x - sample_luma);
            weight_sum += weight;
        }
    }

    var filtered_cb = center_cb;
    var filtered_cr = center_cr;
    if (weight_sum > 0.0 && finite_value(weight_sum)) {
        filtered_cb = chroma_blue / weight_sum;
        filtered_cr = chroma_red / weight_sum;
    }
    let cb = mix(center_cb, filtered_cb, blend);
    let cr = mix(center_cr, filtered_cr, blend);
    let weights = params.luma_weights.xyz;
    if (!(weights.y > 1.0e-6) || !finite_value(weights.y)) {
        store_rgb(base, center);
        return;
    }
    let rgb = vec3<f32>(
        center_luma + cr,
        center_luma - (weights.x / weights.y) * cr - (weights.z / weights.y) * cb,
        center_luma + cb,
    );
    store_rgb(base, rgb);
}
