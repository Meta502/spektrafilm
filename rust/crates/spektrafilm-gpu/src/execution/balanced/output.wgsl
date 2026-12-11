struct TableLayout { offsets: array<vec4<u32>, 4>, };
struct OutputParams {
    width: u32,
    height: u32,
    film_point_count: u32,
    print_point_count: u32,
    curve_search: u32,
    curve_search_pad0: u32,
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
@group(0) @binding(4) var<storage, read_write> output_bytes: array<u32>;
@group(0) @binding(5) var<storage, read_write> output_status: array<atomic<u32>>;
@group(0) @binding(6) var<storage, read> tile_origin: array<u32>;

const LN10: f32 = 2.302585092994046;
fn table_offset(slot: u32) -> u32 { return params.table_layout.offsets[slot / 4u][slot % 4u]; }
fn filtered_illuminant(band: u32, cc: vec3<f32>) -> f32 {
    var result = tables[table_offset(6u) + band];
    for (var channel = 0u; channel < 3u; channel += 1u) {
        let filter_transmittance = pow(10.0, -cc[channel] / 100.0);
        let base = tables[table_offset(7u) + band * 3u + channel];
        result *= 1.0 - (1.0 - base) * (1.0 - filter_transmittance);
    }
    return result;
}
fn is_nan(value: f32) -> bool {
    let bits = bitcast<u32>(value);
    return (bits & 0x7f800000u) == 0x7f800000u && (bits & 0x007fffffu) != 0u;
}
fn transmitted(density: f32, illuminant: f32) -> f32 {
    let value = exp(-density * LN10) * illuminant;
    return select(value, 0.0, is_nan(value));
}
fn exposure_factor(raw: vec3<f32>) -> f32 {
    let safe = max(raw, vec3<f32>(1e-10));
    return 1.0 / exp((log(safe.x) + log(safe.y) + log(safe.z)) / 3.0);
}
fn print_curve(axis: f32, channel: u32) -> f32 {
    let count = params.print_point_count;
    let start = channel * count;
    let axes = table_offset(8u);
    let curves = table_offset(9u);
    if (params.curve_search != 0u) {
        // Exact interpolation against the stored (possibly non-uniform) axes,
        // matching the scalar `interp_value` search. Used by `norm_cdfs` papers
        // whose rounded log-exposure axes are not an exact uniform lattice.
        // Eight halvings cover the validated 2..=256 curve-point bound.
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
fn reject_pixel(pixel: u32, reason: u32) {
    let base = pixel * 3u;
    for (var channel = 0u; channel < 3u; channel += 1u) {
        output_bytes[base + channel] = bitcast<u32>(0x7fc00000u);
    }
    atomicOr(&output_status[3], reason);
}

@compute @workgroup_size(8, 8, 1)
fn main(
    @builtin(workgroup_id) workgroup: vec3<u32>,
    @builtin(local_invocation_id) local: vec3<u32>,
    @builtin(local_invocation_index) thread_index: u32,
) {
    ds_thread_index = thread_index;
    let absolute = absolute_pixel(workgroup, local, vec2<u32>(tile_origin[0], tile_origin[1]));
    if (absolute.x >= params.width || absolute.y >= params.height) { return; }
    let pixel = absolute.y * params.width + absolute.x;
    let base = pixel * 3u;
    let cmy = vec3<f32>(input_cmy[base], input_cmy[base + 1u], input_cmy[base + 2u]);
    if (!finite3(cmy)) {
        reject_pixel(pixel, 1u);
        return;
    }
    var raw = vec3<f32>(0.0);
    var midgray_raw = vec3<f32>(0.0);
    var compensated_raw = vec3<f32>(0.0);
    var preflash_raw = vec3<f32>(0.0);
    for (var band = 0u; band < 81u; band += 1u) {
        let illuminant = filtered_illuminant(band, params.filter_cc.xyz);
        var film_density = tables[table_offset(4u) + band];
        for (var channel = 0u; channel < 3u; channel += 1u) {
            film_density += cmy[channel] * tables[table_offset(3u) + band * 3u + channel];
        }
        let film_light = transmitted(film_density, illuminant);
        let midgray_light = transmitted(midgray[band], illuminant);
        let compensated_light = transmitted(midgray[81u + band], illuminant);
        var preflash_light = 0.0;
        if (params.preflash_cc_exposure.w > 0.0) {
            let preflash_illuminant = filtered_illuminant(band, params.preflash_cc_exposure.xyz);
            preflash_light = transmitted(tables[table_offset(4u) + band], preflash_illuminant);
        }
        for (var channel = 0u; channel < 3u; channel += 1u) {
            let sensitivity = tables[table_offset(5u) + band * 3u + channel];
            raw[channel] += film_light * sensitivity;
            midgray_raw[channel] += midgray_light * sensitivity;
            compensated_raw[channel] += compensated_light * sensitivity;
            preflash_raw[channel] += preflash_light * sensitivity;
        }
    }
    if (!finite3(raw) || !finite3(midgray_raw) || !finite3(compensated_raw) || !finite3(preflash_raw)) {
        reject_pixel(pixel, 2u);
        return;
    }
    let normalize = params.print_exposure.y != 0.0;
    let compensate = params.print_exposure.z != 0.0;
    let factor = exposure_factor(midgray_raw);
    let compensated_factor = exposure_factor(compensated_raw);
    var correction = 1.0;
    if (compensate && !normalize) { correction = compensated_factor / factor; }
    if (compensate && normalize) { correction = compensated_factor; }
    if (!compensate && normalize) { correction = factor; }
    raw = raw * correction + preflash_raw * params.preflash_cc_exposure.w;
    if (!finite3(raw)) {
        reject_pixel(pixel, 4u);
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
        reject_pixel(pixel, 8u);
        return;
    }
    var integrated = array<Ds, 3>(ds_value(0.0), ds_value(0.0), ds_value(0.0));
    for (var band = 0u; band < 81u; band += 1u) {
        var density = ds_value(tables[table_offset(11u) + band]);
        for (var channel = 0u; channel < 3u; channel += 1u) {
            density = ds_add(density, ds_mul(ds_value(print_cmy[channel]), ds_value(tables[table_offset(10u) + band * 3u + channel])));
        }
        let transmitted_light = transmitted(density.hi, tables[table_offset(12u) + band]);
        for (var channel = 0u; channel < 3u; channel += 1u) {
            integrated[channel] = ds_add(integrated[channel], ds_mul(ds_value(transmitted_light), ds_value(tables[table_offset(13u) + band * 3u + channel])));
        }
    }
    var log_xyz = vec3<f32>(integrated[0].hi, integrated[1].hi, integrated[2].hi);
    var xyz = vec3<f32>(0.0);
    for (var channel = 0u; channel < 3u; channel += 1u) {
        let response = log_xyz[channel] * params.controls.x;
        let logged = log(max(response, 0.0) + 1e-10) / LN10;
        xyz[channel] = exp(logged * LN10);
    }
    if (params.controls.y != 0.0) { xyz = params.cat_matrix * xyz; }
    let rgb = params.output_matrix * xyz;
    let cctf = bitcast<u32>(params.print_exposure.w);
    var packed = 0xff000000u;
    for (var channel = 0u; channel < 3u; channel += 1u) {
        let encoded = encode_component(rgb[channel], cctf);
        if (finite(encoded)) {
            packed |= u32(round(clamp(encoded, 0.0, 1.0) * 255.0)) << (channel * 8u);
            atomicAdd(&output_status[channel], 1u);
        } else {
            packed |= 0xffu << (channel * 8u);
            atomicOr(&output_status[3], 1u);
        }
    }
    output_bytes[pixel] = packed;
}
