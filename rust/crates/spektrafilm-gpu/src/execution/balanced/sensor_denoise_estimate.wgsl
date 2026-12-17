// Parallel workgroup Laplacian-quantile sensor noise estimator.
//
// Runs one 64-thread workgroup with a 3 KiB shared-memory atomic histogram,
// eliminating the single-thread scan and global read-modify-write histogram
// traffic while producing bit-identical bin counts and quantiles.

var<workgroup> wg_hist: array<atomic<u32>, 768>;
var<workgroup> wg_count: atomic<u32>;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(local_invocation_index) tid: u32) {
    for (var i = tid; i < 768u; i += 64u) {
        atomicStore(&wg_hist[i], 0u);
    }
    if (tid == 0u) {
        atomicStore(&wg_count, 0u);
        noise_state[SIGMA_SLOT] = 0.0;
        noise_state[SIGMA_SLOT + 1u] = 0.0;
        noise_state[SIGMA_SLOT + 2u] = 0.0;
        noise_state[STRENGTH_SLOT] = MIN_AUTO_STRENGTH;
    }
    workgroupBarrier();

    let width = params.width;
    let height = params.height;
    if (width >= 3u && height >= 3u) {
        let pixels = f32(width) * f32(height);
        let stride = max(1u, u32(ceil(sqrt(pixels / 32768.0))));
        let nx = (width - 2u + stride - 1u) / stride;
        let ny = (height - 2u + stride - 1u) / stride;
        let total_samples = nx * ny;
        var local_count = 0u;
        for (var idx = tid; idx < total_samples; idx += 64u) {
            let gx = idx % nx;
            let gy = idx / nx;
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

    if (tid != 0u) {
        return;
    }

    let count = f32(atomicLoad(&wg_count));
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
