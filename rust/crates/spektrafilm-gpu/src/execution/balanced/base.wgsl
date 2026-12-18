struct TableLayout { offsets: array<vec4<u32>, 4>, };
struct BaseParams {
    width: u32,
    height: u32,
    point_count: u32,
    operation: u32,
    grade: vec4<f32>,
    luminance_weights: vec4<f32>,
    exposure: vec4<f32>,
    input_matrix: mat3x3<f32>,
    adaptation_matrix: mat3x3<f32>,
    output_matrix: mat3x3<f32>,
    mallett_matrix: mat3x3<f32>,
    midgray_divisor: vec4<f32>,
    table_layout: TableLayout,
};
@group(0) @binding(0) var<uniform> params: BaseParams;
@group(0) @binding(1) var<storage, read> input_rgb: array<f32>;
@group(0) @binding(2) var<storage, read> tables: array<f32>;
@group(0) @binding(3) var<storage, read_write> output_rgb: array<f32>;
@group(0) @binding(4) var<storage, read> tile_origin: array<u32>;

fn table_offset(slot: u32) -> u32 { return params.table_layout.offsets[slot / 4u][slot % 4u]; }
fn table_value(offset: u32) -> f32 { return tables[offset]; }
fn curve_value(axis: f32, channel: u32) -> f32 {
    let count = params.point_count;
    let start = channel * count;
    let axes = table_offset(0u);
    let curves = table_offset(select(1u, 2u, params.operation == 1u));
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
fn finite_value(value: f32) -> bool {
    return (bitcast<u32>(value) & 0x7f800000u) != 0x7f800000u;
}
fn decode_rgb(rgb: vec3<f32>) -> vec3<f32> {
    let id = bitcast<u32>(params.grade.w);
    return vec3<f32>(decode_component(rgb.x, id), decode_component(rgb.y, id), decode_component(rgb.z, id));
}

@compute @workgroup_size(8, 8, 1)
fn main(
    @builtin(workgroup_id) workgroup: vec3<u32>,
    @builtin(local_invocation_id) local: vec3<u32>,
) {
    let absolute = absolute_pixel(workgroup, local, vec2<u32>(tile_origin[0], tile_origin[1]));
    let limit = tile_limit(params.width, params.height, tile_origin[4], tile_origin[5]);
    if (absolute.x >= limit.x || absolute.y >= limit.y) { return; }
    let local_pos = local_pixel(absolute, vec2<u32>(tile_origin[2], tile_origin[3]));
    let base = (local_pos.y * params.width + local_pos.x) * 3u;
    var rgb = vec3<f32>(input_rgb[base], input_rgb[base + 1u], input_rgb[base + 2u]);
    if (params.operation == 3u) {
        for (var channel = 0u; channel < 3u; channel += 1u) {
            if (!finite_value(rgb[channel])) {
                output_rgb[base + channel] = bitcast<f32>(0x7fc00000u);
            } else {
                let log_exposure = log(max(rgb[channel], 0.0) + 1e-10) / 2.302585092994046;
                output_rgb[base + channel] = curve_value(log_exposure, channel);
            }
        }
        return;
    }
    if (params.exposure.y != 0.0) { rgb = decode_rgb(rgb); }
    let saturation = params.grade.x;
    if (saturation != 1.0) {
        let luminance = dot(rgb, params.luminance_weights.xyz);
        rgb = max(luminance + saturation * (rgb - vec3<f32>(luminance)), vec3<f32>(0.0));
    }
    let contrast = params.grade.y;
    if (contrast != 1.0) { rgb = 0.184 * pow(max(rgb, vec3<f32>(0.0)) / 0.184, vec3<f32>(contrast)); }
    rgb *= params.grade.z;
    if (params.exposure.z != 0.0) { rgb = decode_rgb(rgb); }
    // `input_matrix` carries the host-premultiplied `output * adaptation * input`
    // transform in f64 precision, avoiding two extra per-pixel 3x3 matmuls.
    let linear_srgb = params.input_matrix * rgb;
    for (var channel = 0u; channel < 3u; channel += 1u) {
        var raw = dot(linear_srgb, params.mallett_matrix[channel]) / params.midgray_divisor.x;
        if (!finite_value(raw)) {
            output_rgb[base + channel] = bitcast<f32>(0x7fc00000u);
        } else if (params.operation == 0u || params.operation == 2u) {
            raw *= params.exposure.x;
            if (!finite_value(raw)) {
                output_rgb[base + channel] = bitcast<f32>(0x7fc00000u);
            } else if (params.operation == 2u) {
                output_rgb[base + channel] = raw;
            } else {
                let log_exposure = log(max(raw, 0.0) + 1e-10) / 2.302585092994046;
                output_rgb[base + channel] = curve_value(log_exposure, channel);
            }
        } else {
            output_rgb[base + channel] = raw;
        }
    }
}
