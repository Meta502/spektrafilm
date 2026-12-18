// Pre-film sensor chroma cleanup.
//
// One luma-guided joint bilateral pass. Luma is the guide and is never
// filtered; only the two chroma components are smoothed and blended against
// the untouched input. Each 8x8 workgroup cooperatively loads its 14x14
// reflected halo tile (3,136 B) into shared memory once so decoding, luma
// projection, and global loads execute ~3.06x per pixel instead of 49x.

const CHROMA_RADIUS: i32 = 3;
const CHROMA_TILE_DIM: u32 = 14u; // 8 + 2 * 3
const CHROMA_TILE_PIXELS: u32 = 196u;

// Per tile pixel: (luma, cb, cr, valid_flag).
var<workgroup> wg_chroma_tile: array<vec4<f32>, 196>;

@compute @workgroup_size(8, 8, 1)
fn main(
    @builtin(workgroup_id) workgroup: vec3<u32>,
    @builtin(local_invocation_id) local: vec3<u32>,
    @builtin(local_invocation_index) tid: u32,
) {
    let origin = vec2<u32>(tile_origin[0], tile_origin[1]);
    let storage_origin = vec2<u32>(tile_origin[2], tile_origin[3]);
    let limit = tile_limit(params.width, params.height, tile_origin[4], tile_origin[5]);
    let tile_base = vec2<i32>(
        i32(origin.x + workgroup.x * 8u) - CHROMA_RADIUS,
        i32(origin.y + workgroup.y * 8u) - CHROMA_RADIUS,
    );
    let w = i32(params.width);
    let h = i32(params.height);

    // Cooperative load of the 14x14 tile (uniform control flow for barrier).
    for (var idx = tid; idx < CHROMA_TILE_PIXELS; idx += 64u) {
        let tx = i32(idx % CHROMA_TILE_DIM);
        let ty = i32(idx / CHROMA_TILE_DIM);
        let raw_y = tile_base.y + ty;
        if (raw_y >= i32(origin.y) - CHROMA_RADIUS && raw_y < i32(limit.y) + CHROMA_RADIUS) {
            let x = reflect_index(tile_base.x + tx, w);
            let y = reflect_index(raw_y, h) - storage_origin.y;
            let sample = load_rgb(x, y);
            if (finite_rgb(sample)) {
                let sample_luma = luma(sample);
                if (finite_value(sample_luma)) {
                    wg_chroma_tile[idx] = vec4<f32>(
                        sample_luma,
                        sample.z - sample_luma,
                        sample.x - sample_luma,
                        1.0,
                    );
                } else {
                    wg_chroma_tile[idx] = vec4<f32>(0.0);
                }
            } else {
                wg_chroma_tile[idx] = vec4<f32>(0.0);
            }
        } else {
            wg_chroma_tile[idx] = vec4<f32>(0.0);
        }
    }
    workgroupBarrier();

    let absolute = absolute_pixel(workgroup, local, origin);
    if (absolute.x >= limit.x || absolute.y >= limit.y) {
        return;
    }
    let local_pos = local_pixel(absolute, storage_origin);
    let base = (local_pos.y * params.width + local_pos.x) * 3u;
    let center = load_rgb(local_pos.x, local_pos.y);
    if (!finite_rgb(center)) {
        store_rgb(base, center);
        return;
    }

    let cx = local.x + u32(CHROMA_RADIUS);
    let cy = local.y + u32(CHROMA_RADIUS);
    let center_packed = wg_chroma_tile[cy * CHROMA_TILE_DIM + cx];
    let center_luma = center_packed.x;
    let center_cb = center_packed.y;
    let center_cr = center_packed.z;
    if (center_packed.w == 0.0 || !finite_value(center_cb) || !finite_value(center_cr)) {
        store_rgb(base, center);
        return;
    }

    let auto_mode = params.auto_mode != 0u;
    let strength = clamp(select(params.strength, auto_strength(), auto_mode), 0.0, 1.0);
    let spatial_scale = params.filters.x * params.filters.x;
    var luma_scale = params.filters.y * params.filters.y;
    var blend = strength;
    if (auto_mode) {
        let sigma = pixel_luma_noise_sigma(center_luma);
        let gate = max(
            strength * RANGE_SIGMA * sigma * DEMOSAIC_CORRELATION,
            1.0e-5,
        );
        luma_scale = gate * gate;
        blend = clamp(0.25 + 0.30 * strength, 0.0, 0.7);
    }

    var chroma_blue = 0.0;
    var chroma_red = 0.0;
    var weight_sum = 0.0;
    for (var dy = -CHROMA_RADIUS; dy <= CHROMA_RADIUS; dy += 1) {
        let row_offset = u32(i32(cy) + dy) * CHROMA_TILE_DIM;
        let dy2 = dy * dy;
        for (var dx = -CHROMA_RADIUS; dx <= CHROMA_RADIUS; dx += 1) {
            let entry = wg_chroma_tile[row_offset + u32(i32(cx) + dx)];
            if (entry.w == 0.0) {
                continue;
            }
            let luma_delta = entry.x - center_luma;
            let spatial = f32(dx * dx + dy2) / spatial_scale;
            let luma_weight = luma_delta * luma_delta / luma_scale;
            let weight = exp(-0.5 * (spatial + luma_weight));
            chroma_blue += weight * entry.y;
            chroma_red += weight * entry.z;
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
