// Shared characteristic-curve resources and reference linear interpolation.
// `table_offset` selects a packed K×3 curve table for DIR redevelopment.

struct CurveParams {
    width: u32,
    height: u32,
    point_count: u32,
    flags: u32,
    matrix_donor_0: vec4<f32>,
    matrix_donor_1: vec4<f32>,
    matrix_donor_2: vec4<f32>,
    density_max: vec4<f32>,
};

@group(0) @binding(0) var<uniform> params: CurveParams;
@group(0) @binding(1) var<storage, read> input_rgb: array<f32>;
@group(0) @binding(2) var<storage, read> axes: array<f32>;
@group(0) @binding(3) var<storage, read> curve_values: array<f32>;
@group(0) @binding(4) var<storage, read_write> output_rgb: array<f32>;
@group(0) @binding(5) var<storage, read> dir_curve_values: array<f32>;

fn interp_reference_table(
    x: f32,
    channel: u32,
    table_offset: u32,
    use_dir_curves: bool,
) -> f32 {
    let k = params.point_count;
    let axis_start = channel * k;
    if (x <= axes[axis_start]) {
        if (use_dir_curves) {
            return dir_curve_values[table_offset + axis_start];
        }
        return curve_values[table_offset + axis_start];
    }
    if (x >= axes[axis_start + k - 1u]) {
        if (use_dir_curves) {
            return dir_curve_values[table_offset + axis_start + k - 1u];
        }
        return curve_values[table_offset + axis_start + k - 1u];
    }

    // partition_point(|value| value <= x), matching the Numba/Rust helper.
    var lower = 0u;
    var upper = k;
    loop {
        if (lower >= upper) {
            break;
        }
        let middle = lower + (upper - lower) / 2u;
        if (axes[axis_start + middle] <= x) {
            lower = middle + 1u;
        } else {
            upper = middle;
        }
    }
    let index = max(lower, 1u) - 1u;
    let x0 = ds_value(axes[axis_start + index]);
    let x1 = ds_value(axes[axis_start + index + 1u]);
    var y0: Ds;
    var y1: Ds;
    if (use_dir_curves) {
        y0 = ds_value(dir_curve_values[table_offset + axis_start + index]);
        y1 = ds_value(dir_curve_values[table_offset + axis_start + index + 1u]);
    } else {
        y0 = ds_value(curve_values[table_offset + axis_start + index]);
        y1 = ds_value(curve_values[table_offset + axis_start + index + 1u]);
    }
    let delta = ds_sub(x1, x0);
    var t = ds_value(0.0);
    if (delta.hi != 0.0) {
        t = ds_div(ds_sub(ds_value(x), x0), delta);
    }
    return ds_add(y0, ds_mul(t, ds_sub(y1, y0))).hi;
}

fn interp_reference(x: f32, channel: u32) -> f32 {
    return interp_reference_table(x, channel, 0u, false);
}
