// Device scanner black/white calibration for negative paper and positive film.
//
// Negative-paper setup splits around the existing unified spectrum dispatch:
// 1x1 log-raw RGB refs -> original measured curves -> CMY -> log XYZ -> pack.
// Positive-film setup starts with its direct maximum/zero CMY references.
// Both frame paths consume the pack without any host scalar readback.

struct ScannerCalibrationParams {
    width: u32,
    height: u32,
    operation: u32,
    point_count: u32,
    flags: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
    controls: vec4<f32>,
};

@group(0) @binding(0) var<uniform> calibration_params: ScannerCalibrationParams;
@group(0) @binding(1) var<storage, read> print_log_exposure: array<f32>;
@group(0) @binding(2) var<storage, read> print_density_curves: array<f32>;
@group(0) @binding(3) var<storage, read> print_base_density: array<f32>;
@group(0) @binding(4) var<storage, read_write> calibration_pack: array<f32>;
@group(0) @binding(5) var<storage, read> calibration_input: array<f32>;
@group(0) @binding(6) var<storage, read_write> calibration_output: array<f32>;

const CALIBRATION_DEVELOP_REFERENCES: u32 = 0u;
const CALIBRATION_FINALIZE: u32 = 1u;
const CALIBRATION_PRINT_EXPOSURE: u32 = 2u;
const CALIBRATION_XYZ_CORRECTION: u32 = 3u;
const CALIBRATION_FILM_EXPOSURE: u32 = 4u;
const CALIBRATION_POSITIVE_FILM: u32 = 4u;
const CALIBRATION_LN10: f32 = 2.302585092994046;
const CALIBRATION_BANDS: u32 = 81u;

fn measured_density(point: u32, channel: u32) -> f32 {
    return print_density_curves[point * 3u + channel];
}

// Original measured curves, gamma=1. This is intentionally not the fitted or
// creative-morph table used to develop the actual paper frame.
fn develop_reference(log_raw: f32, channel: u32) -> f32 {
    let count = calibration_params.point_count;
    if (log_raw <= print_log_exposure[0]) {
        return measured_density(0u, channel);
    }
    if (log_raw >= print_log_exposure[count - 1u]) {
        return measured_density(count - 1u, channel);
    }
    var lower = 0u;
    var upper = count;
    loop {
        if (lower >= upper) {
            break;
        }
        let middle = lower + (upper - lower) / 2u;
        if (print_log_exposure[middle] <= log_raw) {
            lower = middle + 1u;
        } else {
            upper = middle;
        }
    }
    let index = max(lower, 1u) - 1u;
    // This dispatch has only two active lanes. Do not use double-single
    // checkpoints here: their workgroup barriers would diverge from the six
    // inactive lanes on strict mobile drivers. Scalar linear interpolation is
    // the same operation and needs no cross-lane synchronization.
    let x0 = print_log_exposure[index];
    let delta = print_log_exposure[index + 1u] - x0;
    var t = 0.0;
    if (delta != 0.0) {
        t = (log_raw - x0) / delta;
    }
    let y0 = measured_density(index, channel);
    let y1 = measured_density(index + 1u, channel);
    return y0 + t * (y1 - y0);
}

fn curve_average(index: u32) -> f32 {
    let sum = ds_add(
        ds_add(
            ds_value(measured_density(index, 0u)),
            ds_value(measured_density(index, 1u)),
        ),
        ds_value(measured_density(index, 2u)),
    );
    return ds_div(sum, ds_value(3.0)).hi;
}

fn exposure_curve_average(index: u32) -> f32 {
    let average = curve_average(index);
    if ((calibration_params.flags & CALIBRATION_POSITIVE_FILM) != 0u) {
        return -average;
    }
    return average;
}

// Inverse characteristic-curve lookup, with the same right-biased interval
// partition and endpoint clamping as runtime/model/density_curves.rs. Positive
// film negates the curve and query, then the caller negates the exposure.
fn exposure_at_density(density: f32) -> f32 {
    let count = calibration_params.point_count;
    if (density <= exposure_curve_average(0u)) {
        return print_log_exposure[0];
    }
    if (density >= exposure_curve_average(count - 1u)) {
        return print_log_exposure[count - 1u];
    }
    var lower = 0u;
    var upper = count;
    loop {
        if (lower >= upper) {
            break;
        }
        let middle = lower + (upper - lower) / 2u;
        if (exposure_curve_average(middle) <= density) {
            lower = middle + 1u;
        } else {
            upper = middle;
        }
    }
    let index = max(lower, 1u) - 1u;
    let x0 = ds_value(exposure_curve_average(index));
    let delta = ds_sub(ds_value(exposure_curve_average(index + 1u)), x0);
    var t = ds_value(0.0);
    if (delta.hi != 0.0) {
        t = ds_div(ds_sub(ds_value(density), x0), delta);
    }
    let y0 = ds_value(print_log_exposure[index]);
    let y1 = ds_value(print_log_exposure[index + 1u]);
    return ds_add(y0, ds_mul(t, ds_sub(y1, y0))).hi;
}

fn finalize_references(write_result: bool) {
    // The preceding spectrum invocation used width=2: black occupies XYZ
    // [0..3], white [3..6], and only Y is consumed by the reference service.
    let y_black = exp(calibration_input[1] * CALIBRATION_LN10);
    let y_white = exp(calibration_input[4] * CALIBRATION_LN10);
    var black = decode_component(calibration_controls_black(), 1u);
    var white = decode_component(calibration_controls_white(), 1u);
    let correct_black = (calibration_params.flags & 1u) != 0u;
    let correct_white = (calibration_params.flags & 2u) != 0u;
    if (correct_black && !correct_white) {
        white = y_white;
    }
    if (correct_white && !correct_black) {
        black = y_black;
    }
    let m = (white - black) / (y_white - y_black + 1e-10);
    let q = black - m * y_black;
    let midgray_corrected = (0.184 - q) / m;
    let density_midgray = -log(0.184) / CALIBRATION_LN10;
    let density_midgray_corrected = -log(midgray_corrected) / CALIBRATION_LN10;

    // Fixed-order compensated 81-band sum corresponds to mean(base_density).
    var base_sum = ds_value(0.0);
    for (var band = 0u; band < CALIBRATION_BANDS; band += 1u) {
        base_sum = ds_add(base_sum, ds_value(print_base_density[band]));
    }
    let density_min_av = ds_div(base_sum, ds_value(81.0)).hi;
    var le_mid_corrected = exposure_at_density(density_midgray_corrected - density_min_av);
    var le_mid = exposure_at_density(density_midgray - density_min_av);
    var exposure_correction = exp((le_mid_corrected - le_mid) * CALIBRATION_LN10);
    if ((calibration_params.flags & CALIBRATION_POSITIVE_FILM) != 0u) {
        le_mid_corrected = -exposure_at_density(
            -(density_midgray_corrected - density_min_av),
        );
        le_mid = -exposure_at_density(-(density_midgray - density_min_av));
        exposure_correction = 1.0 / exp((le_mid_corrected - le_mid) * CALIBRATION_LN10);
    }

    // Every lane has now executed exactly the same checkpointed operations.
    // Only the first lane stores, after all workgroup synchronization is done.
    if (write_result) {
        calibration_pack[0] = y_black;
        calibration_pack[1] = y_white;
        calibration_pack[2] = m;
        calibration_pack[3] = q;
        calibration_pack[4] = exposure_correction;
        calibration_pack[5] = density_midgray;
        calibration_pack[6] = density_midgray_corrected;
        calibration_pack[7] = density_min_av;
        calibration_pack[8] = le_mid_corrected;
        calibration_pack[9] = le_mid;
        calibration_pack[10] = black;
        calibration_pack[11] = white;
        calibration_pack[12] = midgray_corrected;
        calibration_pack[13] = 0.0;
        calibration_pack[14] = 0.0;
        calibration_pack[15] = 0.0;
    }
}

fn calibration_controls_black() -> f32 {
    return calibration_params.controls.y;
}

fn calibration_controls_white() -> f32 {
    return calibration_params.controls.z;
}

@compute @workgroup_size(8, 8, 1)
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_index) thread_index: u32,
) {
    ds_thread_index = thread_index;
    let operation = calibration_params.operation;
    if (operation == CALIBRATION_FINALIZE) {
        // The 1×1 logical dispatch still launches a full 8×8 workgroup. Every
        // lane must reach every checkpointed barrier on Mali; only lane zero
        // stores the result after those barriers have completed.
        finalize_references(gid.x == 0u && gid.y == 0u);
        return;
    }
    if (gid.x >= calibration_params.width || gid.y >= calibration_params.height) {
        return;
    }
    let base = (gid.y * calibration_params.width + gid.x) * 3u;
    if (operation == CALIBRATION_DEVELOP_REFERENCES) {
        for (var channel = 0u; channel < 3u; channel += 1u) {
            calibration_output[base + channel] = develop_reference(
                calibration_input[base + channel],
                channel,
            );
        }
        return;
    }

    var rgb = vec3<f32>(0.0);
    if (operation == CALIBRATION_FILM_EXPOSURE) {
        rgb = vec3<f32>(
            calibration_input[base],
            calibration_input[base + 1u],
            calibration_input[base + 2u],
        );
        rgb *= calibration_pack[4];
    } else {
        rgb = vec3<f32>(
            exp(calibration_input[base] * CALIBRATION_LN10),
            exp(calibration_input[base + 1u] * CALIBRATION_LN10),
            exp(calibration_input[base + 2u] * CALIBRATION_LN10),
        );
    }
    if (operation == CALIBRATION_PRINT_EXPOSURE) {
        // Match raw=10**log; raw*=print_exposure; raw*=correction exactly once.
        rgb *= calibration_params.controls.x;
        rgb *= calibration_pack[4];
    } else if (operation == CALIBRATION_XYZ_CORRECTION) {
        let y = rgb.y;
        let corrected = clamp(calibration_pack[2] * y + calibration_pack[3], 0.0, 1.0);
        let scale = corrected / (y + 1e-10);
        rgb = vec3<f32>(rgb.x * scale, corrected, rgb.z * scale);
    }
    calibration_output[base] = rgb.x;
    calibration_output[base + 1u] = rgb.y;
    calibration_output[base + 2u] = rgb.z;
}
