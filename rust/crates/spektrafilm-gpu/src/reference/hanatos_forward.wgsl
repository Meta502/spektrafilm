// RGB -> CAT16-adapted XYZ -> B/tri2quad TC -> reflected Mitchell response.

struct HanatosForwardParams {
    width: u32,
    height: u32,
    cctf_id: u32,
    _pad: u32,
    rgb_to_xyz: mat3x3<f32>,
    cat16: mat3x3<f32>,
};

@group(0) @binding(0) var<uniform> forward_params: HanatosForwardParams;
@group(0) @binding(1) var<storage, read> input_rgb: array<f32>;
@group(0) @binding(2) var<storage, read> tc_response: array<f32>;
@group(0) @binding(3) var<storage, read_write> output_raw: array<f32>;

fn hanatos_forward_tri2quad(tc: vec2<f32>) -> vec2<f32> {
    let one_x = 1.0 - tc.x;
    return vec2<f32>(
        clamp(one_x * one_x, 0.0, 1.0),
        clamp(tc.y / max(one_x, 1e-10), 0.0, 1.0),
    );
}

fn hanatos_mitchell(value: f32) -> f32 {
    let b = 1.0 / 3.0;
    let c = 1.0 / 3.0;
    let x = abs(value);
    let x2 = x * x;
    let x3 = x2 * x;
    if (x < 1.0) {
        return (1.0 / 6.0) * ((12.0 - 9.0 * b - 6.0 * c) * x3
            + (-18.0 + 12.0 * b + 6.0 * c) * x2 + (6.0 - 2.0 * b));
    }
    if (x < 2.0) {
        return (1.0 / 6.0) * ((-b - 6.0 * c) * x3
            + (6.0 * b + 30.0 * c) * x2
            + (-12.0 * b - 48.0 * c) * x + (8.0 * b + 24.0 * c));
    }
    return 0.0;
}

fn hanatos_safe_index(index: i32, size: i32) -> u32 {
    if (index < 0) {
        return u32(-index);
    }
    if (index >= size) {
        return u32(2 * (size - 1) - index);
    }
    return u32(index);
}

fn hanatos_cubic_base(coordinate: f32, size: i32, fraction: ptr<function, f32>) -> i32 {
    let upper = f32(size - 1);
    let clamped = clamp(coordinate, 0.0, upper);
    if (clamped >= upper) {
        *fraction = 1.0;
        return size - 2;
    }
    let base = i32(floor(clamped));
    *fraction = clamped - f32(base);
    return base;
}

fn hanatos_sample(tc: vec2<f32>) -> vec3<f32> {
    let size = 192;
    var x_fraction = 0.0;
    var y_fraction = 0.0;
    let x_base = hanatos_cubic_base(tc.x * f32(size - 1), size, &x_fraction);
    let y_base = hanatos_cubic_base(tc.y * f32(size - 1), size, &y_fraction);
    let wx = array<f32, 4>(
        hanatos_mitchell(x_fraction + 1.0), hanatos_mitchell(x_fraction),
        hanatos_mitchell(x_fraction - 1.0), hanatos_mitchell(x_fraction - 2.0),
    );
    let wy = array<f32, 4>(
        hanatos_mitchell(y_fraction + 1.0), hanatos_mitchell(y_fraction),
        hanatos_mitchell(y_fraction - 1.0), hanatos_mitchell(y_fraction - 2.0),
    );
    var accumulated = vec3<f32>(0.0);
    var weight_sum = 0.0;
    for (var i = 0; i < 4; i += 1) {
        let x = hanatos_safe_index(x_base - 1 + i, size);
        for (var j = 0; j < 4; j += 1) {
            let y = hanatos_safe_index(y_base - 1 + j, size);
            let weight = wx[i] * wy[j];
            let base = (x * u32(size) + y) * 3u;
            accumulated += weight * vec3<f32>(
                tc_response[base], tc_response[base + 1u], tc_response[base + 2u],
            );
            weight_sum += weight;
        }
    }
    if (weight_sum != 0.0) {
        accumulated /= weight_sum;
    }
    return accumulated;
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= forward_params.width || gid.y >= forward_params.height) {
        return;
    }
    let base = (gid.y * forward_params.width + gid.x) * 3u;
    let encoded = vec3<f32>(input_rgb[base], input_rgb[base + 1u], input_rgb[base + 2u]);
    let decoded = vec3<f32>(
        decode_component(encoded.x, forward_params.cctf_id),
        decode_component(encoded.y, forward_params.cctf_id),
        decode_component(encoded.z, forward_params.cctf_id),
    );
    let xyz = forward_params.cat16 * (forward_params.rgb_to_xyz * decoded);
    var b = xyz.x + xyz.y + xyz.z;
    if (is_nan_bits(b)) {
        b = 0.0;
    }
    let safe_b = max(b, 1e-10);
    var xy = xyz.xy / safe_b;
    if (is_nan_bits(xy.x)) { xy.x = 0.0; }
    if (is_nan_bits(xy.y)) { xy.y = 0.0; }
    var tc = hanatos_forward_tri2quad(xy);
    if (is_nan_bits(tc.x)) { tc.x = 0.0; }
    if (is_nan_bits(tc.y)) { tc.y = 0.0; }
    let raw = hanatos_sample(tc) * b;
    for (var channel = 0u; channel < 3u; channel += 1u) {
        output_raw[base + channel] = select(raw[channel], 0.0, is_nan_bits(raw[channel]));
    }
}
