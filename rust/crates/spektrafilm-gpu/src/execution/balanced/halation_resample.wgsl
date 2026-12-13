// Canonical halation resampling and residual composition.
//
// mode 0: area-minify native source -> canonical destination by `factor`
// mode 1: bilinear-upsample canonical source -> native destination
// mode 2: native destination = source - auxiliary (high-pass residual)
// mode 3: native destination = source + auxiliary (base + detail)

struct HalationResampleParams {
    width: u32,
    height: u32,
    source_width: u32,
    source_height: u32,
    factor: u32,
    mode: u32,
    pad0: u32,
    pad1: u32,
};
@group(0) @binding(0) var<uniform> params: HalationResampleParams;
@group(0) @binding(1) var<storage, read> source: array<f32>;
@group(0) @binding(2) var<storage, read_write> destination: array<f32>;
@group(0) @binding(3) var<storage, read> auxiliary: array<f32>;

fn reflect_index(value: i32, size: i32) -> u32 {
    if (size <= 1) { return 0u; }
    let period = 2 * size;
    var wrapped = value % period;
    if (wrapped < 0) { wrapped += period; }
    if (wrapped >= size) { wrapped = period - 1 - wrapped; }
    return u32(wrapped);
}

fn load_source(x: u32, y: u32, channel: u32) -> f32 {
    let cx = min(x, params.source_width - 1u);
    let cy = min(y, params.source_height - 1u);
    return source[(cy * params.source_width + cx) * 3u + channel];
}

fn load_auxiliary(x: u32, y: u32, channel: u32) -> f32 {
    return auxiliary[(y * params.width + x) * 3u + channel];
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let x = gid.x;
    let y = gid.y;
    if (x >= params.width || y >= params.height) { return; }
    let base = (y * params.width + x) * 3u;
    if (params.mode == 0u) {
        let factor = params.factor;
        let start_x = x * factor;
        let start_y = y * factor;
        let end_x = min(start_x + factor, params.source_width);
        let end_y = min(start_y + factor, params.source_height);
        let area = f32((end_x - start_x) * (end_y - start_y));
        for (var channel = 0u; channel < 3u; channel += 1u) {
            var total = 0.0;
            for (var dy = 0u; dy < factor; dy += 1u) {
                let sy = start_y + dy;
                if (sy < end_y) {
                    for (var dx = 0u; dx < factor; dx += 1u) {
                        let sx = start_x + dx;
                        if (sx < end_x) {
                            total += load_source(sx, sy, channel);
                        }
                    }
                }
            }
            destination[base + channel] = total / area;
        }
        return;
    }
    if (params.mode == 1u) {
        let position = (vec2<f32>(f32(x), f32(y)) + vec2<f32>(0.5))
            / f32(params.factor) - vec2<f32>(0.5);
        let lower = vec2<i32>(floor(position));
        let fraction = position - vec2<f32>(lower);
        for (var channel = 0u; channel < 3u; channel += 1u) {
            let x0 = reflect_index(lower.x, i32(params.source_width));
            let x1 = reflect_index(lower.x + 1, i32(params.source_width));
            let y0 = reflect_index(lower.y, i32(params.source_height));
            let y1 = reflect_index(lower.y + 1, i32(params.source_height));
            let top = mix(load_source(x0, y0, channel), load_source(x1, y0, channel), fraction.x);
            let bottom = mix(load_source(x0, y1, channel), load_source(x1, y1, channel), fraction.x);
            destination[base + channel] = mix(top, bottom, fraction.y);
        }
        return;
    }
    for (var channel = 0u; channel < 3u; channel += 1u) {
        let first = source[base + channel];
        let second = load_auxiliary(x, y, channel);
        if (params.mode == 2u) {
            destination[base + channel] = first - second;
        } else {
            destination[base + channel] = first + second;
        }
    }
}
