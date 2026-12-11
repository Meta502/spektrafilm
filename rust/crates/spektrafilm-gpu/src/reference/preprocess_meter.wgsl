// Final device-side metering and EV conversion. Median uses a four-pass MSD
// radix select independently for the central odd value or even central pair.

@group(0) @binding(1) var<storage, read> luminance_y: array<f32>;
@group(0) @binding(2) var<storage, read> partial_statistics: array<f32>;
// EV, 2^EV, exposure, finite/fallback diagnostic. No value is read by the host
// before preprocess_output.wgsl consumes this storage buffer.
@group(0) @binding(3) var<storage, read_write> exposure_state: array<f32>;

var<workgroup> radix_histogram: array<u32, 256>;

fn statistic_sum(job: u32) -> f32 {
    return partial_statistics[job * 4u] + partial_statistics[job * 4u + 1u];
}

fn statistic_count(job: u32) -> f32 {
    return partial_statistics[job * 4u + 2u];
}

fn average_exposure() -> f32 {
    let count = params.preview_width * params.preview_height;
    return statistic_sum(0u) / f32(count) / 0.184;
}

fn ordered_float_key(value: f32) -> u32 {
    if (is_nan_preprocess(value)) {
        // NaNs have no numeric rank. Give every payload one stable upper key;
        // the separate NaN count below preserves the reference's zero-EV guard.
        return 0xffffffffu;
    }
    let bits = bitcast<u32>(value);
    if ((bits & 0x80000000u) != 0u) {
        return ~bits;
    }
    return bits | 0x80000000u;
}

fn key_to_float(key: u32) -> f32 {
    if ((key & 0x80000000u) != 0u) {
        return bitcast<f32>(key & 0x7fffffffu);
    }
    return bitcast<f32>(~key);
}

fn radix_select(rank: u32) -> f32 {
    let count = params.preview_width * params.preview_height;
    var prefix = 0u;
    var mask = 0u;
    var remaining_rank = rank;
    for (var radix_pass = 0u; radix_pass < 4u; radix_pass += 1u) {
        let shift = 24u - radix_pass * 8u;
        for (var bucket = 0u; bucket < 256u; bucket += 1u) {
            radix_histogram[bucket] = 0u;
        }
        for (var index = 0u; index < count; index += 1u) {
            let key = ordered_float_key(luminance_y[index]);
            if ((key & mask) == prefix) {
                let bucket = (key >> shift) & 0xffu;
                radix_histogram[bucket] += 1u;
            }
        }
        var below = 0u;
        var selected = 0u;
        var selected_below = 0u;
        var found = false;
        for (var bucket = 0u; bucket < 256u; bucket += 1u) {
            let bucket_count = radix_histogram[bucket];
            if (!found && remaining_rank >= below && remaining_rank < below + bucket_count) {
                selected = bucket;
                selected_below = below;
                found = true;
            }
            below += bucket_count;
        }
        remaining_rank -= selected_below;
        prefix |= selected << shift;
        mask |= 0xffu << shift;
    }
    return key_to_float(prefix);
}

fn median_exposure() -> f32 {
    let count = params.preview_width * params.preview_height;
    if (statistic_sum(34u) > 0.0) {
        // NumPy propagates NaN through median. The Rust scalar wrapper then
        // applies the same nonfinite-EV -> zero rule used below.
        return bitcast<f32>(0x7fc00000u) / 0.184;
    }
    var median = radix_select(count / 2u);
    if ((count & 1u) == 0u) {
        median = 0.5 * (radix_select(count / 2u - 1u) + median);
    }
    return median / 0.184;
}

fn matrix_exposure() -> f32 {
    var weighted = 0.0;
    var total_weight = 0.0;
    for (var row = 0u; row < 5u; row += 1u) {
        for (var column = 0u; column < 5u; column += 1u) {
            let job = 4u + row * 5u + column;
            let count = statistic_count(job);
            if (count > 0.0) {
                let mean = statistic_sum(job) / count;
                let dx = (f32(column) - 2.0) / 2.0;
                let dy = (f32(row) - 2.0) / 2.0;
                let distance = sqrt(dx * dx + dy * dy) / sqrt(2.0);
                let weight = 0.5 * (1.0 + cos(3.14159265358979323846 * distance));
                weighted += mean * weight;
                total_weight += weight;
            }
        }
    }
    return weighted / total_weight / 0.184;
}

fn multi_zone_exposure() -> f32 {
    var weighted = 0.0;
    var total_weight = 0.0;
    for (var ring = 0u; ring < 3u; ring += 1u) {
        let job = 29u + ring;
        let count = statistic_count(job);
        if (count > 0.0) {
            var weight = 0.5;
            if (ring == 1u) {
                weight = 0.3;
            } else if (ring == 2u) {
                weight = 0.2;
            }
            weighted += weight * statistic_sum(job) / count;
            total_weight += weight;
        }
    }
    if (total_weight > 0.0) {
        return weighted / total_weight / 0.184;
    }
    return average_exposure();
}

@compute @workgroup_size(8, 8, 1)
fn main(
    @builtin(workgroup_id) workgroup: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    if (workgroup.x != 0u || workgroup.y != 0u || lane != 0u) {
        return;
    }
    var exposure = 1.0;
    switch params.metering_mode {
        case 0u: { exposure = average_exposure(); }
        case 1u: { exposure = median_exposure(); }
        case 2u: {
            exposure = statistic_sum(2u) / statistic_sum(1u) / 0.184;
        }
        case 3u: {
            if (statistic_count(3u) == 0.0) {
                exposure = average_exposure();
            } else {
                exposure = statistic_sum(3u) / statistic_count(3u) / 0.184;
            }
        }
        case 4u: { exposure = matrix_exposure(); }
        case 5u: { exposure = multi_zone_exposure(); }
        case 6u: {
            var total = statistic_sum(32u);
            var weighted = statistic_sum(33u);
            if (total < 1e-12) {
                total = f32(params.preview_width * params.preview_height);
                weighted = statistic_sum(0u);
            }
            exposure = weighted / total / 0.184;
        }
        default: { exposure = 1.0; }
    }
    var ev = -log2(exposure);
    var fallback = 0.0;
    if (!is_finite_preprocess(ev)) {
        ev = 0.0;
        fallback = 1.0;
    }
    exposure_state[0] = ev;
    exposure_state[1] = exp2(ev);
    exposure_state[2] = exposure;
    exposure_state[3] = fallback;
}
