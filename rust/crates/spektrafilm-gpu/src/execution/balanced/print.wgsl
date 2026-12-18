// Dedicated Balanced print shader (`print`, `print_expose`, `print_develop`).
//
// Consumes the frame-constant `filtered_illuminant[81]`, `correction`, and
// `preflash_offset` computed once by `midgray.wgsl`, caching the 81-band
// spectral tables in workgroup shared memory (2,592 bytes) to avoid per-pixel
// `pow()` and repeated SSBO table reads.

struct TableLayout { offsets: array<vec4<u32>, 4>, };
struct OutputParams {
    width: u32,
    height: u32,
    film_point_count: u32,
    print_point_count: u32,
    curve_search: u32,
    mode: u32,
    curve_search_pad1: u32,
    curve_search_pad2: u32,
    filter_cc: vec4<f32>,
    preflash_cc_exposure: vec4<f32>,
    print_exposure: vec4<f32>,
    output_matrix: mat3x3<f32>,
    cat_matrix: mat3x3<f32>,
    controls: vec4<f32>,
    table_layout: TableLayout,
};
@group(0) @binding(0) var<uniform> params: OutputParams;
@group(0) @binding(1) var<storage, read> input_cmy: array<f32>;
@group(0) @binding(2) var<storage, read> tables: array<f32>;
@group(0) @binding(3) var<storage, read> midgray: array<f32>;
@group(0) @binding(4) var<storage, read_write> output_rgb: array<f32>;
@group(0) @binding(5) var<storage, read_write> output_status: array<atomic<u32>>;
@group(0) @binding(6) var<storage, read> tile_origin: array<u32>;

const MODE_PRINT: u32 = 0u;
const MODE_PRINT_EXPOSE: u32 = 1u;
const MODE_PRINT_DEVELOP: u32 = 2u;
const LN10: f32 = 2.302585092994046;

var<workgroup> wg_illum: array<f32, 81>;
var<workgroup> wg_base: array<f32, 81>;
var<workgroup> wg_chan: array<f32, 243>;
var<workgroup> wg_sens: array<f32, 243>;

fn table_offset(slot: u32) -> u32 { return params.table_layout.offsets[slot / 4u][slot % 4u]; }
fn is_nan(value: f32) -> bool {
    let bits = bitcast<u32>(value);
    return (bits & 0x7f800000u) == 0x7f800000u && (bits & 0x007fffffu) != 0u;
}
fn transmitted(density: f32, illuminant: f32) -> f32 {
    let value = exp(-density * LN10) * illuminant;
    return select(value, 0.0, is_nan(value));
}
fn print_curve(axis: f32, channel: u32) -> f32 {
    let count = params.print_point_count;
    let start = channel * count;
    let axes = table_offset(8u);
    let curves = table_offset(9u);
    if (params.curve_search != 0u) {
        if (axis <= tables[axes]) { return tables[curves + start]; }
        if (axis >= tables[axes + count - 1u]) { return tables[curves + start + count - 1u]; }
        var lower = 0u;
        var upper = count;
        for (var iteration = 0u; iteration < 8u; iteration += 1u) {
            if (lower < upper) {
                let middle = lower + (upper - lower) / 2u;
                if (tables[axes + middle] <= axis) { lower = middle + 1u; } else { upper = middle; }
            }
        }
        let index = max(lower, 1u) - 1u;
        let x0 = tables[axes + index];
        let x1 = tables[axes + index + 1u];
        let y0 = tables[curves + start + index];
        let y1 = tables[curves + start + index + 1u];
        if (x1 == x0) { return y0; }
        return y0 + (axis - x0) / (x1 - x0) * (y1 - y0);
    }
    let first = tables[axes];
    let last = tables[axes + count - 1u];
    let position = clamp((axis - first) / (last - first) * f32(count - 1u), 0.0, f32(count - 1u));
    let lower = min(u32(floor(position)), count - 2u);
    let fraction = position - f32(lower);
    let y0 = tables[curves + start + lower];
    let y1 = tables[curves + start + lower + 1u];
    return y0 + fraction * (y1 - y0);
}
fn finite(value: f32) -> bool { return (bitcast<u32>(value) & 0x7f800000u) != 0x7f800000u; }
fn finite3(value: vec3<f32>) -> bool {
    return finite(value.x) && finite(value.y) && finite(value.z);
}
fn reject_pixel(base: u32, reason: u32) {
    let qnan = bitcast<f32>(0x7fc00000u);
    output_rgb[base] = qnan;
    output_rgb[base + 1u] = qnan;
    output_rgb[base + 2u] = qnan;
    atomicOr(&output_status[3], reason);
}

@compute @workgroup_size(8, 8, 1)
fn main(
    @builtin(workgroup_id) workgroup: vec3<u32>,
    @builtin(local_invocation_id) local: vec3<u32>,
    @builtin(local_invocation_index) tid: u32,
) {
    if (params.mode != MODE_PRINT_DEVELOP) {
        let base_off = table_offset(4u);
        let chan_off = table_offset(3u);
        let sens_off = table_offset(5u);
        for (var i = tid; i < 81u; i += 64u) {
            wg_illum[i] = midgray[i];
            wg_base[i] = tables[base_off + i];
        }
        for (var i = tid; i < 243u; i += 64u) {
            wg_chan[i] = tables[chan_off + i];
            wg_sens[i] = tables[sens_off + i];
        }
        workgroupBarrier();
    }

    let absolute = absolute_pixel(workgroup, local, vec2<u32>(tile_origin[0], tile_origin[1]));
    let limit = tile_limit(params.width, params.height, tile_origin[4], tile_origin[5]);
    if (absolute.x >= limit.x || absolute.y >= limit.y) { return; }
    let local_pos = local_pixel(absolute, vec2<u32>(tile_origin[2], tile_origin[3]));
    let base = (local_pos.y * params.width + local_pos.x) * 3u;
    let cmy = vec3<f32>(input_cmy[base], input_cmy[base + 1u], input_cmy[base + 2u]);
    if (!finite3(cmy)) {
        reject_pixel(base, 1u);
        return;
    }

    if (params.mode == MODE_PRINT_DEVELOP) {
        var out = vec3<f32>(0.0);
        for (var channel = 0u; channel < 3u; channel += 1u) {
            let log_print = log(max(cmy[channel], 0.0) + 1e-10) / LN10;
            out[channel] = print_curve(log_print, channel);
        }
        if (!finite3(out)) {
            reject_pixel(base, 8u);
            return;
        }
        output_rgb[base] = out.x;
        output_rgb[base + 1u] = out.y;
        output_rgb[base + 2u] = out.z;
        return;
    }

    var raw = vec3<f32>(0.0);
    for (var band = 0u; band < 81u; band += 1u) {
        let b3 = band * 3u;
        let film_density = wg_base[band]
            + cmy.x * wg_chan[b3]
            + cmy.y * wg_chan[b3 + 1u]
            + cmy.z * wg_chan[b3 + 2u];
        let film_light = transmitted(film_density, wg_illum[band]);
        raw.x += film_light * wg_sens[b3];
        raw.y += film_light * wg_sens[b3 + 1u];
        raw.z += film_light * wg_sens[b3 + 2u];
    }
    if (midgray[85u] == 0.0 || !finite3(raw)) {
        reject_pixel(base, 2u);
        return;
    }
    let correction = midgray[81u];
    let preflash_offset = vec3<f32>(midgray[82u], midgray[83u], midgray[84u]);
    raw = raw * correction + preflash_offset;
    if (!finite3(raw)) {
        reject_pixel(base, 4u);
        return;
    }

    if (params.mode == MODE_PRINT_EXPOSE) {
        for (var channel = 0u; channel < 3u; channel += 1u) {
            let log_enlarger = log(max(raw[channel], 0.0) + 1e-10) / LN10;
            output_rgb[base + channel] = exp(log_enlarger * LN10) * params.print_exposure.x;
        }
        return;
    }

    var print_cmy = vec3<f32>(0.0);
    for (var channel = 0u; channel < 3u; channel += 1u) {
        let log_enlarger = log(max(raw[channel], 0.0) + 1e-10) / LN10;
        let linear_enlarger = exp(log_enlarger * LN10) * params.print_exposure.x;
        let log_print = log(max(linear_enlarger, 0.0) + 1e-10) / LN10;
        print_cmy[channel] = print_curve(log_print, channel);
    }
    if (!finite3(print_cmy)) {
        reject_pixel(base, 8u);
        return;
    }
    output_rgb[base] = print_cmy.x;
    output_rgb[base + 1u] = print_cmy.y;
    output_rgb[base + 2u] = print_cmy.z;
}
