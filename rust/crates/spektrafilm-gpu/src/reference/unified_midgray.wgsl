// Device preparation of the two immutable one-pixel midgray density spectra
// consumed by print exposure normalization/compensation. The preceding spectral
// recovery dispatch supplies linear raw RGB for gray and exposure-compensated
// gray; this kernel performs only the reference log/curve/density operations.

struct UnifiedMidgrayParams {
    width: u32,
    height: u32,
    point_count: u32,
    _pad: u32,
    curve: vec4<f32>,
};

@group(0) @binding(0) var<uniform> midgray_params: UnifiedMidgrayParams;
@group(0) @binding(1) var<storage, read> midgray_raw: array<f32>;
@group(0) @binding(2) var<storage, read> midgray_axes: array<f32>;
@group(0) @binding(3) var<storage, read> midgray_curves: array<f32>;
@group(0) @binding(4) var<storage, read> midgray_channel_density: array<f32>;
@group(0) @binding(5) var<storage, read> midgray_base_density: array<f32>;
@group(0) @binding(6) var<storage, read_write> midgray_output: array<f32>;
@group(0) @binding(7) var<storage, read_write> compensated_midgray_output: array<f32>;

const MIDGRAY_LN10: f32 = 2.302585092994046;
const MIDGRAY_BANDS: u32 = 81u;

fn midgray_interp(x: f32, channel: u32) -> f32 {
    let count = midgray_params.point_count;
    let start = channel * count;
    if (x <= midgray_axes[start]) {
        return midgray_curves[start];
    }
    if (x >= midgray_axes[start + count - 1u]) {
        return midgray_curves[start + count - 1u];
    }
    var lower = 0u;
    var upper = count;
    loop {
        if (lower >= upper) { break; }
        let middle = lower + (upper - lower) / 2u;
        if (midgray_axes[start + middle] <= x) {
            lower = middle + 1u;
        } else {
            upper = middle;
        }
    }
    let index = max(lower, 1u) - 1u;
    let x0 = ds_value(midgray_axes[start + index]);
    let x1 = ds_value(midgray_axes[start + index + 1u]);
    let y0 = ds_value(midgray_curves[start + index]);
    let y1 = ds_value(midgray_curves[start + index + 1u]);
    let delta = ds_sub(x1, x0);
    var t = ds_value(0.0);
    if (delta.hi != 0.0) {
        t = ds_div(ds_sub(ds_value(x), x0), delta);
    }
    return ds_add(y0, ds_mul(t, ds_sub(y1, y0))).hi;
}

@compute @workgroup_size(8, 8, 1)
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_index) thread_index: u32,
) {
    ds_thread_index = thread_index;
    if (gid.x >= midgray_params.width || gid.y != 0u) {
        return;
    }
    let pixel = gid.x;
    var cmy = vec3<f32>(0.0);
    for (var channel = 0u; channel < 3u; channel += 1u) {
        let raw = midgray_raw[pixel * 3u + channel];
        let log_exposure = log(max(raw, 0.0) + 1e-10) / MIDGRAY_LN10;
        cmy[channel] = midgray_interp(log_exposure, channel);
    }
    for (var band = 0u; band < MIDGRAY_BANDS; band += 1u) {
        var density = ds_value(midgray_base_density[band]);
        for (var channel = 0u; channel < 3u; channel += 1u) {
            density = ds_add(
                density,
                ds_mul(ds_value(cmy[channel]), ds_value(midgray_channel_density[band * 3u + channel])),
            );
        }
        if (pixel == 0u) {
            midgray_output[band] = density.hi;
        } else {
            compensated_midgray_output[band] = density.hi;
        }
    }
}
