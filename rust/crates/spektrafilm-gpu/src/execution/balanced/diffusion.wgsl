// Balanced fitted residual + multiscale low-frequency diffusion.
//
// Operations:
//   0: 5x5 full-resolution core residual (12x12 shared-memory tiled)
//   1/5: direct chunked area minification from full resolution
//   2: coarse-level 2D convolution (shared-memory tiled for radius <= 4)
//   3: reflected bilinear reconstruction accumulated into destination
//   4: final scatter mix
//   6: hierarchical exact area-weighted minification from previous level
//   7: FUSED 5x5 residual (12x12 shared-memory tiled) + up to 4 coarse-level
//      reflected bilinear reconstructions from one contiguous slab (`auxiliary`)
//      + final scatter mix — 1 full-res pass instead of 6.

struct DiffusionPassParams {
    width: u32,
    height: u32,
    source_width: u32,
    source_height: u32,
    operation: u32,
    factor: u32,
    radius: u32,
    kernel_offset: u32,
    chunk_origin: vec2<u32>,
    pad: vec2<u32>,
    scatter: vec4<f32>,
    // Fused op == 7 metadata for up to 4 coarse levels stored in `auxiliary`.
    level_factors: vec4<u32>,
    level_widths: vec4<u32>,
    level_heights: vec4<u32>,
    level_float_offsets: vec4<u32>,
};
@group(0) @binding(0) var<uniform> params: DiffusionPassParams;
@group(0) @binding(1) var<storage, read> source: array<f32>;
@group(0) @binding(2) var<storage, read_write> destination: array<f32>;
@group(0) @binding(3) var<storage, read> fitted_weights: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> auxiliary: array<f32>;
@group(0) @binding(5) var<storage, read> tile_origin: array<u32>;

// 4,096 B tile (up to 16x16 = 256 RGB pixels) + 400 B 5x5 weights = 4,496 B.
var<workgroup> wg_tile: array<vec4<f32>, 256>;
var<workgroup> wg_residual_weights: array<vec4<f32>, 25>;

fn reflect_index(value: i32, size: i32) -> u32 {
    if (value >= 0 && value < size) { return u32(value); }
    if (size <= 1) { return 0u; }
    let period = 2 * size;
    var wrapped = value % period;
    if (wrapped < 0) { wrapped += period; }
    if (wrapped >= size) { wrapped = period - 1 - wrapped; }
    return u32(wrapped);
}

fn load_rgb(pixel: vec2<u32>) -> vec3<f32> {
    let base = (pixel.y * params.source_width + pixel.x) * 3u;
    return vec3<f32>(source[base], source[base + 1u], source[base + 2u]);
}

fn load_slab_rgb(float_offset: u32, width: u32, x: u32, y: u32) -> vec3<f32> {
    let base = float_offset + (y * width + x) * 3u;
    return vec3<f32>(auxiliary[base], auxiliary[base + 1u], auxiliary[base + 2u]);
}

fn low_pixel(x: i32, y: i32) -> vec2<u32> {
    return vec2<u32>(
        reflect_index(x, i32(params.source_width)),
        reflect_index(y, i32(params.source_height)),
    );
}

fn store_rgb(base: u32, value: vec3<f32>) {
    destination[base] = value.x;
    destination[base + 1u] = value.y;
    destination[base + 2u] = value.z;
}

@compute @workgroup_size(8, 8, 1)
fn main(
    @builtin(workgroup_id) workgroup: vec3<u32>,
    @builtin(local_invocation_id) local: vec3<u32>,
    @builtin(local_invocation_index) tid: u32,
) {
    let origin = vec2<u32>(tile_origin[0], tile_origin[1]);
    let storage_origin = vec2<u32>(tile_origin[2], tile_origin[3]);

    // 5x5 full-resolution core residual (op 0) or fused residual + all coarse
    // reconstructions + final scatter mix (op 7).
    if (params.operation == 0u || params.operation == 7u) {
        let limit = tile_limit(params.width, params.height, tile_origin[4], tile_origin[5]);
        let tile_dim = 12u; // 8 + 2 * 2
        let tile_pixels = 144u;
        let base_x = i32(origin.x + workgroup.x * 8u) - 2;
        let base_y = i32(origin.y + workgroup.y * 8u) - 2;
        let sw = i32(params.source_width);
        let sh = i32(params.source_height);
        for (var idx = tid; idx < tile_pixels; idx += 64u) {
            let tx = i32(idx % tile_dim);
            let ty = i32(idx / tile_dim);
            let sx = reflect_index(base_x + tx, sw);
            let sy = reflect_index(base_y + ty, sh);
            // The partial workgroup can load rows beyond its last output's
            // residual support. Only load rows that can contribute.
            wg_tile[idx] = vec4<f32>(0.0);
            if (sy >= storage_origin.y && base_y + ty < i32(limit.y) + 2) {
                wg_tile[idx] = vec4<f32>(
                    load_rgb(local_pixel(vec2<u32>(sx, sy), storage_origin)), 0.0,
                );
            }
        }
        if (tid < 25u) {
            wg_residual_weights[tid] = fitted_weights[tid];
        }
        workgroupBarrier();

        let absolute = absolute_pixel(workgroup, local, origin);
        if (any(absolute >= limit)) { return; }
        let output_pixel = local_pixel(absolute, storage_origin);
        let output_base = (output_pixel.y * params.width + output_pixel.x) * 3u;

        let cx = local.x + 2u;
        let cy = local.y + 2u;
        var filtered = vec3<f32>(0.0);
        for (var dy = 0u; dy < 5u; dy += 1u) {
            let tile_row = (cy + dy - 2u) * tile_dim + (cx - 2u);
            let weight_row = dy * 5u;
            for (var dx = 0u; dx < 5u; dx += 1u) {
                filtered += wg_residual_weights[weight_row + dx].xyz * wg_tile[tile_row + dx].xyz;
            }
        }

        if (params.operation == 0u) {
            store_rgb(output_base, filtered);
            return;
        }

        // Accumulate all active coarse levels in exact level order.
        let level_count = params.pad.x;
        let pixel_center = vec2<f32>(f32(absolute.x), f32(absolute.y)) + vec2<f32>(0.5);
        for (var lvl = 0u; lvl < level_count; lvl += 1u) {
            let factor = params.level_factors[lvl];
            let lw = params.level_widths[lvl];
            let lh = params.level_heights[lvl];
            let off = params.level_float_offsets[lvl];
            let position = pixel_center / f32(factor) - vec2<f32>(0.5);
            let lower = vec2<i32>(floor(position));
            let fraction = position - vec2<f32>(lower);
            let x0 = reflect_index(lower.x, i32(lw));
            let x1 = reflect_index(lower.x + 1, i32(lw));
            let y0 = reflect_index(lower.y, i32(lh));
            let y1 = reflect_index(lower.y + 1, i32(lh));
            let tl = load_slab_rgb(off, lw, x0, y0);
            let tr = load_slab_rgb(off, lw, x1, y0);
            let bl = load_slab_rgb(off, lw, x0, y1);
            let br = load_slab_rgb(off, lw, x1, y1);
            let top = tl + fraction.x * (tr - tl);
            let bottom = bl + fraction.x * (br - bl);
            filtered += top + fraction.y * (bottom - top);
        }

        let original = wg_tile[cy * tile_dim + cx].xyz;
        let scatter = params.scatter.x;
        store_rgb(output_base, (1.0 - scatter) * original + scatter * filtered);
        return;
    }

    // Coarse-level 2D convolution (shared-memory tiled when radius <= 4).
    if (params.operation == 2u) {
        let r = i32(params.radius);
        let tiled = params.radius <= 4u;
        let tile_dim = 8u + 2u * params.radius;
        if (tiled) {
            let tile_pixels = tile_dim * tile_dim;
            let base_x = i32(origin.x + workgroup.x * 8u) - r;
            let base_y = i32(origin.y + workgroup.y * 8u) - r;
            let sw = i32(params.source_width);
            let sh = i32(params.source_height);
            for (var idx = tid; idx < tile_pixels; idx += 64u) {
                let tx = i32(idx % tile_dim);
                let ty = i32(idx / tile_dim);
                let sx = reflect_index(base_x + tx, sw);
                let sy = reflect_index(base_y + ty, sh);
                wg_tile[idx] = vec4<f32>(load_rgb(vec2<u32>(sx, sy)), 0.0);
            }
            workgroupBarrier();
        }

        let absolute = absolute_pixel(workgroup, local, origin);
        if (absolute.x >= params.width || absolute.y >= params.height) { return; }
        let output_base = (absolute.y * params.width + absolute.x) * 3u;
        let stride = 2u * params.radius + 1u;
        var filtered = vec3<f32>(0.0);
        if (tiled) {
            let cx = local.x + params.radius;
            let cy = local.y + params.radius;
            for (var dy = 0u; dy < stride; dy += 1u) {
                let tile_row = (cy + dy - params.radius) * tile_dim + (cx - params.radius);
                let weight_row = params.kernel_offset + dy * stride;
                for (var dx = 0u; dx < stride; dx += 1u) {
                    filtered += fitted_weights[weight_row + dx].xyz * wg_tile[tile_row + dx].xyz;
                }
            }
        } else {
            for (var dy = -r; dy <= r; dy += 1) {
                let sy = reflect_index(i32(absolute.y) + dy, i32(params.source_height));
                let row_offset = params.kernel_offset + u32(dy + r) * stride;
                for (var dx = -r; dx <= r; dx += 1) {
                    let sx = reflect_index(i32(absolute.x) + dx, i32(params.source_width));
                    let kernel_index = row_offset + u32(dx + r);
                    filtered += fitted_weights[kernel_index].xyz * load_rgb(vec2<u32>(sx, sy));
                }
            }
        }
        store_rgb(output_base, filtered);
        return;
    }

    var absolute = absolute_pixel(workgroup, local, origin);
    if ((params.operation == 1u || params.operation == 5u) && params.pad.y != 0u) {
        // The origin/limit identify the stripe's native core rows. Map them
        // to coarse rows whose chunk starts here. Empty chunks in the final
        // clipped block belong to the last stripe and still merge/finalize.
        let first = max(origin.y, params.chunk_origin.y) - params.chunk_origin.y;
        absolute.y = (first + params.factor - 1u) / params.factor
            + workgroup.y * 8u + local.y;
        let chunk_y = absolute.y * params.factor + params.chunk_origin.y;
        if (min(chunk_y, params.source_height - 1u) >= tile_origin[5]) { return; }
    }
    if (absolute.x >= params.width || absolute.y >= params.height) { return; }
    let output_base = (absolute.y * params.width + absolute.x) * 3u;

    // Direct area minification from full resolution (chunked in 64x64 blocks
    // when factor > 64; op 5 finalizes by dividing by the exact clipped area).
    if (params.operation == 1u || params.operation == 5u) {
        let block_start_x = absolute.x * params.factor;
        let block_start_y = absolute.y * params.factor;
        let y_start = block_start_y + params.chunk_origin.y;
        let y_end = min(
            min(y_start + 64u, block_start_y + params.factor),
            params.source_height,
        );
        let x_start = block_start_x + params.chunk_origin.x;
        let x_end = min(
            min(x_start + 64u, block_start_x + params.factor),
            params.source_width,
        );
        var sum = vec3<f32>(0.0);
        for (var y = y_start; y < y_end; y += 1u) {
            for (var x = x_start; x < x_end; x += 1u) {
                sum += load_rgb(local_pixel(vec2<u32>(x, y), storage_origin));
            }
        }
        var total = sum;
        if (params.chunk_origin.x != 0u || params.chunk_origin.y != 0u) {
            total += vec3<f32>(
                destination[output_base],
                destination[output_base + 1u],
                destination[output_base + 2u],
            );
        }
        if (params.operation == 5u) {
            let block_end_x = min(block_start_x + params.factor, params.source_width);
            let block_end_y = min(block_start_y + params.factor, params.source_height);
            let area = (block_end_x - block_start_x) * (block_end_y - block_start_y);
            total /= f32(area);
        }
        store_rgb(output_base, total);
        return;
    }

    // Hierarchical exact area-weighted minification from the previous pyramid
    // level (`prev_factor = params.radius`, `ratio = params.pad.x`, full frame
    // dimensions in `params.chunk_origin`).
    if (params.operation == 6u) {
        let prev_factor = params.radius;
        let ratio = params.pad.x;
        let full_w = params.chunk_origin.x;
        let full_h = params.chunk_origin.y;
        let py_start = absolute.y * ratio;
        let py_end = min(py_start + ratio, params.source_height);
        let px_start = absolute.x * ratio;
        let px_end = min(px_start + ratio, params.source_width);
        var sum = vec3<f32>(0.0);
        var total_area = 0.0;
        for (var py = py_start; py < py_end; py += 1u) {
            let y0 = py * prev_factor;
            let y1 = min(y0 + prev_factor, full_h);
            let hy = f32(y1 - y0);
            for (var px = px_start; px < px_end; px += 1u) {
                let x0 = px * prev_factor;
                let x1 = min(x0 + prev_factor, full_w);
                let cell_area = f32(x1 - x0) * hy;
                sum += load_rgb(vec2<u32>(px, py)) * cell_area;
                total_area += cell_area;
            }
        }
        store_rgb(output_base, sum / total_area);
        return;
    }

    // Reflected bilinear reconstruction accumulated into destination.
    if (params.operation == 3u) {
        let position = (vec2<f32>(f32(absolute.x), f32(absolute.y)) + vec2<f32>(0.5))
            / f32(params.factor) - vec2<f32>(0.5);
        let lower = vec2<i32>(floor(position));
        let fraction = position - vec2<f32>(lower);
        let tl = load_rgb(low_pixel(lower.x, lower.y));
        let tr = load_rgb(low_pixel(lower.x + 1, lower.y));
        let bl = load_rgb(low_pixel(lower.x, lower.y + 1));
        let br = load_rgb(low_pixel(lower.x + 1, lower.y + 1));
        let top = tl + fraction.x * (tr - tl);
        let bottom = bl + fraction.x * (br - bl);
        let reconstructed = top + fraction.y * (bottom - top);
        let existing = vec3<f32>(
            destination[output_base],
            destination[output_base + 1u],
            destination[output_base + 2u],
        );
        store_rgb(output_base, existing + reconstructed);
        return;
    }

    // Final scatter mix.
    let filtered = vec3<f32>(
        source[output_base],
        source[output_base + 1u],
        source[output_base + 2u],
    );
    let original = vec3<f32>(
        auxiliary[output_base],
        auxiliary[output_base + 1u],
        auxiliary[output_base + 2u],
    );
    let scatter = params.scatter.x;
    store_rgb(output_base, (1.0 - scatter) * original + scatter * filtered);
}
