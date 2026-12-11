struct TableLayout { offsets: array<vec4<u32>, 4>, };
struct MidgrayParams {
    width: u32,
    height: u32,
    point_count: u32,
    flags: u32,
    table_layout: TableLayout,
};
@group(0) @binding(0) var<uniform> params: MidgrayParams;
@group(0) @binding(1) var<storage, read> input_raw: array<f32>;
@group(0) @binding(2) var<storage, read> tables: array<f32>;
@group(0) @binding(3) var<storage, read_write> density: array<f32>;

fn table_offset(slot: u32) -> u32 { return params.table_layout.offsets[slot / 4u][slot % 4u]; }
fn curve_value(axis: f32, channel: u32) -> f32 {
    let count = params.point_count;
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
    if (gid.x >= params.width || gid.y != 0u) { return; }
    var cmy = vec3<f32>(0.0);
    for (var channel = 0u; channel < 3u; channel += 1u) {
        let raw = input_raw[gid.x * 3u + channel];
        let log_exposure = log(max(raw, 0.0) + 1e-10) / 2.302585092994046;
        cmy[channel] = curve_value(log_exposure, channel);
    }
    for (var band = 0u; band < 81u; band += 1u) {
        var value = tables[table_offset(4u) + band];
        for (var channel = 0u; channel < 3u; channel += 1u) {
            value += cmy[channel] * tables[table_offset(3u) + band * 3u + channel];
        }
        density[gid.x * 81u + band] = value;
    }
}
