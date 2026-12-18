// Pre-film luma cleanup: one small luma-guided self-guided filter.
//
// The guide is scene-linear luma. Local mean and variance are measured in a
// reflected window and regularised by the estimated luma noise sigma and shot
// noise at the pixel, so flat noisy areas smooth while edges keep their
// contrast. The filtered luma residual is blended at low strength and added
// uniformly to RGB, preserving chroma differences from the previous stage.
// For radius <= 2, each 8x8 workgroup cooperatively caches its reflected luma
// tile (<= 12x12 = 144 floats, 1,152 B shared memory).

const LUMA_MAX_TILED_RADIUS: i32 = 2;
const LUMA_TILE_MAX: u32 = 144u; // (8 + 2 * 2)^2

var<workgroup> wg_luma_val: array<f32, 144>;
var<workgroup> wg_luma_valid: array<u32, 144>;

@compute @workgroup_size(8, 8, 1)
fn main(
    @builtin(workgroup_id) workgroup: vec3<u32>,
    @builtin(local_invocation_id) local: vec3<u32>,
    @builtin(local_invocation_index) tid: u32,
) {
    let origin = vec2<u32>(tile_origin[0], tile_origin[1]);
    let storage_origin = vec2<u32>(tile_origin[2], tile_origin[3]);
    let limit = tile_limit(params.width, params.height, tile_origin[4], tile_origin[5]);
    let radius = i32(params.filters.z);
    let tiled = radius >= 0 && radius <= LUMA_MAX_TILED_RADIUS;
    let tile_dim = 8u + u32(max(radius, 0)) * 2u;

    if (tiled) {
        let tile_base = vec2<i32>(
            i32(origin.x + workgroup.x * 8u) - radius,
            i32(origin.y + workgroup.y * 8u) - radius,
        );
        let w = i32(params.width);
        let h = i32(params.height);
        let tile_pixels = tile_dim * tile_dim;
        for (var idx = tid; idx < tile_pixels; idx += 64u) {
            let tx = i32(idx % tile_dim);
            let ty = i32(idx / tile_dim);
            let raw_y = tile_base.y + ty;
            if (raw_y >= i32(origin.y) - radius && raw_y < i32(limit.y) + radius) {
                let x = reflect_index(tile_base.x + tx, w);
                let y = reflect_index(raw_y, h) - storage_origin.y;
                let sample = load_rgb(x, y);
                if (finite_rgb(sample)) {
                    let sample_luma = luma(sample);
                    if (finite_value(sample_luma)) {
                        wg_luma_val[idx] = sample_luma;
                        wg_luma_valid[idx] = 1u;
                    } else {
                        wg_luma_val[idx] = 0.0;
                        wg_luma_valid[idx] = 0u;
                    }
                } else {
                    wg_luma_val[idx] = 0.0;
                    wg_luma_valid[idx] = 0u;
                }
            } else {
                wg_luma_val[idx] = 0.0;
                wg_luma_valid[idx] = 0u;
            }
        }
        workgroupBarrier();
    }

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
    let center_luma = luma(center);
    if (!finite_value(center_luma)) {
        store_rgb(base, center);
        return;
    }

    let strength = auto_strength();
    let sigma = pixel_luma_noise_sigma(center_luma);
    let noise = max(strength * 2.2 * sigma, 1.0e-6);
    let epsilon = noise * noise;
    var sum = 0.0;
    var sum_squared = 0.0;
    var count = 0.0;
    if (tiled) {
        let cx = i32(local.x) + radius;
        let cy = i32(local.y) + radius;
        for (var dy = -radius; dy <= radius; dy += 1) {
            let row_offset = u32(cy + dy) * tile_dim;
            for (var dx = -radius; dx <= radius; dx += 1) {
                let idx = row_offset + u32(cx + dx);
                if (wg_luma_valid[idx] == 0u) {
                    continue;
                }
                let sample_luma = wg_luma_val[idx];
                sum += sample_luma;
                sum_squared += sample_luma * sample_luma;
                count += 1.0;
            }
        }
    } else {
        for (var dy = -radius; dy <= radius; dy += 1) {
            for (var dx = -radius; dx <= radius; dx += 1) {
                let x = reflect_index(i32(absolute.x) + dx, i32(params.width));
                let y = reflect_index(i32(absolute.y) + dy, i32(params.height)) - storage_origin.y;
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
