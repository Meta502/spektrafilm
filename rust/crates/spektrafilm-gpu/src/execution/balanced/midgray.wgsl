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
@group(0) @binding(1) var<storage, read> input_raw: array<f32>;
@group(0) @binding(2) var<storage, read> tables: array<f32>;
// Output layout (86 floats):
//   [0..81]  precomputed filtered_illuminant[band]
//   [81]     print exposure correction scalar
//   [82..85] preflash_raw * preflash_exposure (RGB)
//   [85]     1.0 when midgray/compensated/preflash/correction are finite, else 0.0
@group(0) @binding(3) var<storage, read_write> prepared: array<f32>;

const LN10: f32 = 2.302585092994046;

fn table_offset(slot: u32) -> u32 { return params.table_layout.offsets[slot / 4u][slot % 4u]; }
fn is_nan(value: f32) -> bool {
    let bits = bitcast<u32>(value);
    return (bits & 0x7f800000u) == 0x7f800000u && (bits & 0x007fffffu) != 0u;
}
fn finite(value: f32) -> bool { return (bitcast<u32>(value) & 0x7f800000u) != 0x7f800000u; }
fn finite3(value: vec3<f32>) -> bool {
    return finite(value.x) && finite(value.y) && finite(value.z);
}
fn filtered_illuminant(band: u32, cc: vec3<f32>) -> f32 {
    var result = tables[table_offset(6u) + band];
    for (var channel = 0u; channel < 3u; channel += 1u) {
        let filter_transmittance = pow(10.0, -cc[channel] / 100.0);
        let base = tables[table_offset(7u) + band * 3u + channel];
        result *= 1.0 - (1.0 - base) * (1.0 - filter_transmittance);
    }
    return result;
}
fn transmitted(density: f32, illuminant: f32) -> f32 {
    let value = exp(-density * LN10) * illuminant;
    return select(value, 0.0, is_nan(value));
}
fn exposure_factor(raw: vec3<f32>) -> f32 {
    let safe = max(raw, vec3<f32>(1e-10));
    return 1.0 / exp((log(safe.x) + log(safe.y) + log(safe.z)) / 3.0);
}
fn curve_value(axis: f32, channel: u32) -> f32 {
    let count = params.film_point_count;
    let start = channel * count;
    let axes = table_offset(0u);
    let curves = table_offset(2u);
    let first = axes + start;
    if (axis <= tables[first]) { return tables[curves + start]; }
    if (axis >= tables[first + count - 1u]) { return tables[curves + start + count - 1u]; }
    var lower = 0u;
    var upper = count;
    for (var iteration = 0u; iteration < 8u; iteration += 1u) {
        if (lower < upper) {
            let middle = lower + (upper - lower) / 2u;
            if (tables[first + middle] <= axis) { lower = middle + 1u; } else { upper = middle; }
        }
    }
    let index = max(lower, 1u) - 1u;
    let x0 = tables[first + index];
    let x1 = tables[first + index + 1u];
    let y0 = tables[curves + start + index];
    let y1 = tables[curves + start + index + 1u];
    if (x1 == x0) { return y0; }
    return y0 + (axis - x0) / (x1 - x0) * (y1 - y0);
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x != 0u || gid.y != 0u) { return; }
    var cmy0 = vec3<f32>(0.0);
    var cmy1 = vec3<f32>(0.0);
    for (var channel = 0u; channel < 3u; channel += 1u) {
        let log0 = log(max(input_raw[channel], 0.0) + 1e-10) / LN10;
        let log1 = log(max(input_raw[3u + channel], 0.0) + 1e-10) / LN10;
        cmy0[channel] = curve_value(log0, channel);
        cmy1[channel] = curve_value(log1, channel);
    }
    var midgray_raw = vec3<f32>(0.0);
    var compensated_raw = vec3<f32>(0.0);
    var preflash_raw = vec3<f32>(0.0);
    let base_offset = table_offset(4u);
    let chan_offset = table_offset(3u);
    let sens_offset = table_offset(5u);
    for (var band = 0u; band < 81u; band += 1u) {
        let illuminant = filtered_illuminant(band, params.filter_cc.xyz);
        prepared[band] = illuminant;
        let base_d = tables[base_offset + band];
        var d0 = base_d;
        var d1 = base_d;
        for (var channel = 0u; channel < 3u; channel += 1u) {
            let cd = tables[chan_offset + band * 3u + channel];
            d0 += cmy0[channel] * cd;
            d1 += cmy1[channel] * cd;
        }
        let midgray_light = transmitted(d0, illuminant);
        let compensated_light = transmitted(d1, illuminant);
        var preflash_light = 0.0;
        if (params.preflash_cc_exposure.w > 0.0) {
            let preflash_illuminant = filtered_illuminant(band, params.preflash_cc_exposure.xyz);
            preflash_light = transmitted(base_d, preflash_illuminant);
        }
        for (var channel = 0u; channel < 3u; channel += 1u) {
            let sensitivity = tables[sens_offset + band * 3u + channel];
            midgray_raw[channel] += midgray_light * sensitivity;
            compensated_raw[channel] += compensated_light * sensitivity;
            preflash_raw[channel] += preflash_light * sensitivity;
        }
    }
    let normalize = params.print_exposure.y != 0.0;
    let compensate = params.print_exposure.z != 0.0;
    let factor = exposure_factor(midgray_raw);
    let compensated_factor = exposure_factor(compensated_raw);
    var correction = 1.0;
    if (compensate && !normalize) { correction = compensated_factor / factor; }
    if (compensate && normalize) { correction = compensated_factor; }
    if (!compensate && normalize) { correction = factor; }
    let preflash_offset = preflash_raw * params.preflash_cc_exposure.w;
    let valid = finite3(midgray_raw)
        && finite3(compensated_raw)
        && finite3(preflash_raw)
        && finite(correction)
        && finite3(preflash_offset);
    prepared[81u] = correction;
    prepared[82u] = preflash_offset.x;
    prepared[83u] = preflash_offset.y;
    prepared[84u] = preflash_offset.z;
    prepared[85u] = select(0.0, 1.0, valid);
}
