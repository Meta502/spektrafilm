// Canonical halation resampling and residual composition.
//
// mode 0: area-minify native source -> canonical destination
// mode 1: bilinear-upsample canonical source -> native destination
// mode 2: native destination = source - auxiliary (high-pass residual)
// mode 3: native destination = source + auxiliary (base + detail)
// mode 4: fused high-pass: destination = auxiliary - bilinear_upsample(source)
// mode 5: fused compose:   destination = auxiliary + bilinear_upsample(source)

struct HalationResampleParams {
    width: u32,
    height: u32,
    source_width: u32,
    source_height: u32,
    mode: u32,
    destination_y0: u32,
    destination_y1: u32,
    source_y0: u32,
};
@group(0) @binding(0) var<uniform> params: HalationResampleParams;
@group(0) @binding(1) var<storage, read> source: array<f32>;
@group(0) @binding(2) var<storage, read_write> destination: array<f32>;
@group(0) @binding(3) var<storage, read> auxiliary: array<f32>;
@group(0) @binding(4) var<storage, read> tile_origin: array<u32>;

fn reflect_index(value: i32, size: i32) -> u32 {
    if (size <= 1) { return 0u; }
    let period = 2 * size;
    var wrapped = value % period;
    if (wrapped < 0) { wrapped += period; }
    if (wrapped >= size) { wrapped = period - 1 - wrapped; }
    return u32(wrapped);
}

fn load_source_rgb(x: u32, y: u32) -> vec3<f32> {
    let cx = min(x, params.source_width - 1u);
    let cy = min(y, params.source_height - 1u);
    let idx = ((cy - params.source_y0) * params.source_width + cx) * 3u;
    return vec3<f32>(source[idx], source[idx + 1u], source[idx + 2u]);
}

fn load_auxiliary_rgb(base: u32) -> vec3<f32> {
    return vec3<f32>(auxiliary[base], auxiliary[base + 1u], auxiliary[base + 2u]);
}

fn store_rgb(base: u32, value: vec3<f32>) {
    destination[base] = value.x;
    destination[base + 1u] = value.y;
    destination[base + 2u] = value.z;
}

fn sample_upsampled(x: u32, y: u32) -> vec3<f32> {
    let scale_x = f32(params.source_width) / f32(params.width);
    let scale_y = f32(params.source_height) / f32(params.height);
    let position = (vec2<f32>(f32(x), f32(y)) + vec2<f32>(0.5))
        * vec2<f32>(scale_x, scale_y) - vec2<f32>(0.5);
    let lower = vec2<i32>(floor(position));
    let fraction = position - vec2<f32>(lower);
    let x0 = reflect_index(lower.x, i32(params.source_width));
    let x1 = reflect_index(lower.x + 1, i32(params.source_width));
    let y0 = reflect_index(lower.y, i32(params.source_height));
    let y1 = reflect_index(lower.y + 1, i32(params.source_height));
    let top = mix(load_source_rgb(x0, y0), load_source_rgb(x1, y0), fraction.x);
    let bottom = mix(load_source_rgb(x0, y1), load_source_rgb(x1, y1), fraction.x);
    return mix(top, bottom, fraction.y);
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let x = gid.x;
    let minify = params.mode == 0u;
    let y = gid.y + select(tile_origin[1], params.destination_y0, minify);
    let end_y = select(tile_origin[5], params.destination_y1, minify);
    if (x >= params.width || y >= params.height || (end_y != 0u && y >= end_y)) { return; }
    let storage_y0 = select(tile_origin[3], 0u, minify);
    let base = ((y - storage_y0) * params.width + x) * 3u;
    if (params.mode == 0u) {
        // Fractional area minification onto the exact 2048-equivalent grid.
        let scale_x = f32(params.width) / f32(params.source_width);
        let scale_y = f32(params.height) / f32(params.source_height);
        let x0 = f32(x) / scale_x;
        let x1 = f32(x + 1u) / scale_x;
        let y0 = f32(y) / scale_y;
        let y1 = f32(y + 1u) / scale_y;
        let ix0 = i32(floor(x0));
        let ix1 = i32(ceil(x1));
        let iy0 = i32(floor(y0));
        let iy1 = i32(ceil(y1));
        var total = vec3<f32>(0.0);
        var weight = 0.0;
        let max_sx = params.source_width - 1u;
        let max_sy = params.source_height - 1u;
        for (var sy = iy0; sy < iy1; sy += 1) {
            let wy = min(f32(sy + 1), y1) - max(f32(sy), y0);
            if (wy <= 0.0) { continue; }
            let cy = clamp(u32(sy), 0u, max_sy);
            for (var sx = ix0; sx < ix1; sx += 1) {
                let wx = min(f32(sx + 1), x1) - max(f32(sx), x0);
                if (wx <= 0.0) { continue; }
                let w = wx * wy;
                let cx = clamp(u32(sx), 0u, max_sx);
                total += load_source_rgb(cx, cy) * w;
                weight += w;
            }
        }
        store_rgb(base, total / max(weight, 1.0e-12));
        return;
    }
    if (params.mode == 1u) {
        store_rgb(base, sample_upsampled(x, y));
        return;
    }
    if (params.mode == 4u) {
        store_rgb(base, load_auxiliary_rgb(base) - sample_upsampled(x, y));
        return;
    }
    if (params.mode == 5u) {
        store_rgb(base, load_auxiliary_rgb(base) + sample_upsampled(x, y));
        return;
    }
    let first = vec3<f32>(source[base], source[base + 1u], source[base + 2u]);
    let second = load_auxiliary_rgb(base);
    if (params.mode == 2u) {
        store_rgb(base, first - second);
    } else {
        store_rgb(base, first + second);
    }
}
