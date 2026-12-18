// Parallel workgroup Laplacian-quantile sensor noise estimator.
//
// Runs one 64-thread workgroup with a 3 KiB shared-memory atomic histogram,
// eliminating the single-thread scan and global read-modify-write histogram
// traffic while producing bit-identical bin counts and quantiles.

var<workgroup> wg_hist: array<atomic<u32>, 768>;
var<workgroup> wg_count: atomic<u32>;

fn finalize_estimate(count: f32) {
    var mean_sigma = 0.0;
    let bin_width = HIST_LAPLACIAN_MAX / f32(HIST_BINS);
    for (var channel = 0u; channel < 3u; channel += 1u) {
        var sigma = 0.0;
        if (count > 0.0) {
            let quantile = (count - 1.0) * 0.25;
            var cumulative = 0.0;
            var chosen = 0u;
            var found = false;
            for (var bin = 0u; bin < HIST_BINS; bin += 1u) {
                if (!found) {
                    let index = channel * HIST_BINS + bin;
                    cumulative = cumulative + f32(atomicLoad(&wg_hist[index]));
                    if (cumulative > quantile) {
                        chosen = bin;
                        found = true;
                    }
                }
            }
            let value = (f32(chosen) + 0.5) * bin_width;
            sigma = clamp(value / LAPLACIAN_QUANTILE_SCALE, 0.0, MAX_SIGMA);
        }
        noise_state[SIGMA_SLOT + channel] = sigma;
        mean_sigma = mean_sigma + sigma;
    }
    mean_sigma = mean_sigma / 3.0;

    var strength = MIN_AUTO_STRENGTH;
    if (params.iso > 0.0 && finite_value(params.iso)) {
        let stops = log2(max(params.iso, ISO_ANCHOR) / ISO_ANCHOR);
        strength = clamp(MIN_AUTO_STRENGTH + ISO_STRENGTH_PER_STOP * stops, MIN_AUTO_STRENGTH, 1.0);
    } else {
        strength = clamp(
            mean_sigma * DEMOSAIC_CORRELATION / SIGMA_FULL_STRENGTH,
            MIN_AUTO_STRENGTH,
            1.0,
        );
    }
    noise_state[STRENGTH_SLOT] = strength;
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(local_invocation_index) tid: u32) {
    if (params.operation == OP_ESTIMATE_INIT) {
        for (var i = tid; i < 773u; i += 64u) {
            noise_state[i] = 0.0;
        }
        if (tid == 0u) {
            noise_state[STRENGTH_SLOT] = MIN_AUTO_STRENGTH;
        }
        return;
    }

    if (params.operation == OP_ESTIMATE_FINALIZE) {
        for (var i = tid; i < 768u; i += 64u) {
            atomicStore(&wg_hist[i], bitcast<u32>(noise_state[i]));
        }
        workgroupBarrier();
        if (tid != 0u) {
            return;
        }
        let count = f32(bitcast<u32>(noise_state[COUNT_SLOT]));
        finalize_estimate(count);
        return;
    }

    for (var i = tid; i < 768u; i += 64u) {
        atomicStore(&wg_hist[i], 0u);
    }
    if (tid == 0u) {
        atomicStore(&wg_count, 0u);
        if (params.operation == OP_ESTIMATE) {
            noise_state[SIGMA_SLOT] = 0.0;
            noise_state[SIGMA_SLOT + 1u] = 0.0;
            noise_state[SIGMA_SLOT + 2u] = 0.0;
            noise_state[STRENGTH_SLOT] = MIN_AUTO_STRENGTH;
        }
    }
    workgroupBarrier();

    let width = params.width;
    let height = params.height;
    if (width >= 3u && height >= 3u) {
        let pixels = f32(width) * f32(height);
        let stride = max(1u, u32(ceil(sqrt(pixels / 32768.0))));
        let nx = (width - 2u + stride - 1u) / stride;
        let ny = (height - 2u + stride - 1u) / stride;
        let is_stripe = params.operation == OP_ESTIMATE_STRIPE;
        let limit = tile_limit(width, height, tile_origin[4], tile_origin[5]);
        let y0 = select(0u, tile_origin[1], is_stripe);
        let y1 = select(height, limit.y, is_stripe);
        let gy_start = select(0u, (y0 - 1u + stride - 1u) / stride, y0 > 1u);
        let gy_end = select(0u, min(ny, (y1 - 1u + stride - 1u) / stride), y1 > 1u);
        let active_ny = select(0u, gy_end - gy_start, gy_end > gy_start);
        let total_samples = nx * active_ny;
        var local_count = 0u;
        for (var idx = tid; idx < total_samples; idx += 64u) {
            let gx = idx % nx;
            let gy = gy_start + idx / nx;
            let x = 1u + gx * stride;
            let y = 1u + gy * stride;
            let center = load_rgb(x, y);
            let left = load_rgb(x - 1u, y);
            let right = load_rgb(x + 1u, y);
            let up = load_rgb(x, y - 1u);
            let down = load_rgb(x, y + 1u);
            if (finite_rgb(center)
                && finite_rgb(left)
                && finite_rgb(right)
                && finite_rgb(up)
                && finite_rgb(down)) {
                let lap_r = abs(left.x + right.x + up.x + down.x - 4.0 * center.x);
                let lap_g = abs(left.y + right.y + up.y + down.y - 4.0 * center.y);
                let lap_b = abs(left.z + right.z + up.z + down.z - 4.0 * center.z);
                atomicAdd(&wg_hist[histogram_bin(lap_r)], 1u);
                atomicAdd(&wg_hist[HIST_BINS + histogram_bin(lap_g)], 1u);
                atomicAdd(&wg_hist[2u * HIST_BINS + histogram_bin(lap_b)], 1u);
                local_count += 1u;
            }
        }
        if (local_count != 0u) {
            atomicAdd(&wg_count, local_count);
        }
    }
    workgroupBarrier();

    if (params.operation == OP_ESTIMATE_STRIPE) {
        for (var i = tid; i < 768u; i += 64u) {
            let merged = bitcast<u32>(noise_state[i]) + atomicLoad(&wg_hist[i]);
            noise_state[i] = bitcast<f32>(merged);
        }
        if (tid == 0u) {
            let merged_count = bitcast<u32>(noise_state[COUNT_SLOT]) + atomicLoad(&wg_count);
            noise_state[COUNT_SLOT] = bitcast<f32>(merged_count);
        }
        return;
    }

    if (tid != 0u) {
        return;
    }

    let count = f32(atomicLoad(&wg_count));
    finalize_estimate(count);
}
