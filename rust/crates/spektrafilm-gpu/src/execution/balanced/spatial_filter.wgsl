// Balanced shared separable reflected Gaussian.
//
// One kernel serves the camera and scanner lens blurs, the grain-density blur
// and the large-sigma print-glare branch. The FIR path is the same normalized
// reflect kernel as reference/filters.wgsl for sigma < 3; sigma >= 3 switches
// to the Reference Young-van Vliet forward/backward recurrence. Each IIR
// invocation owns one complete row or column, so no cross-invocation state is
// needed and no CPU convolution is involved.

struct SpatialFilterParams {
    width: u32,
    height: u32,
    radius: u32,
    operation: u32,
    sigma: f32,
    amount: f32,
    pad0: u32,
    pad1: u32,
};

@group(0) @binding(0) var<uniform> params: SpatialFilterParams;
@group(0) @binding(1) var<storage, read> source: array<f32>;
@group(0) @binding(2) var<storage, read_write> scratch: array<f32>;
@group(0) @binding(3) var<storage, read_write> destination: array<f32>;
@group(0) @binding(4) var<storage, read> taps: array<f32>;
@group(0) @binding(5) var<storage, read> tile_origin: array<u32>;

const OP_FIR_VERTICAL: u32 = 0u;
const OP_FIR_HORIZONTAL: u32 = 1u;
const OP_IIR_HORIZONTAL: u32 = 2u;
const OP_IIR_VERTICAL: u32 = 3u;
const OP_UNSHARP: u32 = 4u;
// Accumulating variants for the exponential-tail mixture. `amount` is the
// mixture amplitude and `pad0 == 1` selects the first component, which
// overwrites the destination instead of adding to it.
const OP_IIR_VERTICAL_ACCUMULATE: u32 = 6u;
const OP_FIR_HORIZONTAL_ACCUMULATE: u32 = 7u;

// scipy.ndimage mode='reflect', shared with the Reference filter kernel.
fn reflect_index(value: i32, size: i32) -> u32 {
    if (size <= 1) { return 0u; }
    let period = 2 * size;
    var wrapped = value % period;
    if (wrapped < 0) { wrapped += period; }
    if (wrapped >= size) { wrapped = period - 1 - wrapped; }
    return u32(wrapped);
}

fn load_pixel(pixel: u32) -> vec3<f32> {
    let base = pixel * 3u;
    return vec3<f32>(source[base], source[base + 1u], source[base + 2u]);
}

fn load_scratch(pixel: u32) -> vec3<f32> {
    let base = pixel * 3u;
    return vec3<f32>(scratch[base], scratch[base + 1u], scratch[base + 2u]);
}

fn store_scratch(pixel: u32, value: vec3<f32>) {
    let base = pixel * 3u;
    scratch[base] = value.x;
    scratch[base + 1u] = value.y;
    scratch[base + 2u] = value.z;
}

fn store_destination(pixel: u32, value: vec3<f32>) {
    let base = pixel * 3u;
    destination[base] = value.x;
    destination[base + 1u] = value.y;
    destination[base + 2u] = value.z;
}

fn load_destination(pixel: u32) -> vec3<f32> {
    let base = pixel * 3u;
    return vec3<f32>(destination[base], destination[base + 1u], destination[base + 2u]);
}

fn recurrence() -> vec4<f32> {
    let sigma = params.sigma;
    let q = 0.98711 * sigma - 0.96330;
    let q2 = q * q;
    let q3 = q2 * q;
    let b0 = 1.57825 + 2.44413 * q + 1.4281 * q2 + 0.422205 * q3;
    let b1 = 2.44413 * q + 2.85619 * q2 + 1.26661 * q3;
    let b2 = -(1.4281 * q2 + 1.26661 * q3);
    let b3 = 0.422205 * q3;
    let b = 1.0 - (b1 + b2 + b3) / b0;
    return vec4<f32>(b, b1 / b0, b2 / b0, b3 / b0);
}

@compute @workgroup_size(8, 8, 1)
fn main(
    @builtin(workgroup_id) workgroup: vec3<u32>,
    @builtin(local_invocation_id) local: vec3<u32>,
    @builtin(global_invocation_id) global: vec3<u32>,
    @builtin(num_workgroups) group_count: vec3<u32>,
) {
    if (params.operation == OP_FIR_VERTICAL) {
        let absolute = absolute_pixel(workgroup, local, vec2<u32>(tile_origin[0], tile_origin[1]));
        if (absolute.x >= params.width || absolute.y >= params.height) { return; }
        let pixel = absolute.y * params.width + absolute.x;
        for (var channel = 0u; channel < 3u; channel += 1u) {
            var sum = 0.0;
            for (var tap = 0u; tap <= 2u * params.radius; tap += 1u) {
                let y = reflect_index(
                    i32(absolute.y) + i32(tap) - i32(params.radius),
                    i32(params.height),
                );
                sum += source[(y * params.width + absolute.x) * 3u + channel] * taps[tap];
            }
            scratch[pixel * 3u + channel] = sum;
        }
        return;
    }

    if (params.operation == OP_FIR_HORIZONTAL
        || params.operation == OP_FIR_HORIZONTAL_ACCUMULATE) {
        let absolute = absolute_pixel(workgroup, local, vec2<u32>(tile_origin[0], tile_origin[1]));
        if (absolute.x >= params.width || absolute.y >= params.height) { return; }
        let pixel = absolute.y * params.width + absolute.x;
        for (var channel = 0u; channel < 3u; channel += 1u) {
            var sum = 0.0;
            for (var tap = 0u; tap <= 2u * params.radius; tap += 1u) {
                let x = reflect_index(
                    i32(absolute.x) + i32(tap) - i32(params.radius),
                    i32(params.width),
                );
                sum += scratch[(absolute.y * params.width + x) * 3u + channel] * taps[tap];
            }
            if (params.operation == OP_FIR_HORIZONTAL_ACCUMULATE) {
                let index = pixel * 3u + channel;
                let initial = select(destination[index], 0.0, params.pad0 == 1u);
                destination[index] = initial + params.amount * sum;
            } else {
                destination[pixel * 3u + channel] = sum;
            }
        }
        return;
    }

    if (params.operation == OP_IIR_HORIZONTAL) {
        // Linearize the actual launch grid; a (1, H) launch covers each row
        // exactly once and every invocation owns both dependent sweeps.
        let row = global.y * group_count.x * 8u + global.x;
        if (row >= params.height) { return; }
        let coefficients = recurrence();
        let b = coefficients.x;
        let b1 = coefficients.y;
        let b2 = coefficients.z;
        let b3 = coefficients.w;
        var w1 = load_pixel(row * params.width);
        var w2 = w1;
        var w3 = w1;
        for (var x = 0u; x < params.width; x += 1u) {
            let w = b * load_pixel(row * params.width + x) + b1 * w1 + b2 * w2 + b3 * w3;
            store_scratch(row * params.width + x, w);
            w3 = w2;
            w2 = w1;
            w1 = w;
        }
        let last = row * params.width + params.width - 1u;
        let tail = load_scratch(last);
        w1 = tail;
        w2 = tail;
        w3 = tail;
        var x = params.width;
        while (x > 0u) {
            x -= 1u;
            let pixel = row * params.width + x;
            let w = b * load_scratch(pixel) + b1 * w1 + b2 * w2 + b3 * w3;
            store_scratch(pixel, w);
            w3 = w2;
            w2 = w1;
            w1 = w;
        }
        return;
    }

    if (params.operation == OP_IIR_VERTICAL
        || params.operation == OP_IIR_VERTICAL_ACCUMULATE) {
        let accumulate = params.operation == OP_IIR_VERTICAL_ACCUMULATE;
        let column = global.y * group_count.x * 8u + global.x;
        if (column >= params.width) { return; }
        let coefficients = recurrence();
        let b = coefficients.x;
        let b1 = coefficients.y;
        let b2 = coefficients.z;
        let b3 = coefficients.w;
        var w1 = load_scratch(column);
        var w2 = w1;
        var w3 = w1;
        for (var y = 0u; y < params.height; y += 1u) {
            let pixel = y * params.width + column;
            let w = b * load_scratch(pixel) + b1 * w1 + b2 * w2 + b3 * w3;
            // The accumulating path must keep the destination's previous
            // mixture value, so its forward sweep overwrites the horizontal
            // scratch in place (each pixel is read before it is written).
            if (accumulate) {
                store_scratch(pixel, w);
            } else {
                store_destination(pixel, w);
            }
            w3 = w2;
            w2 = w1;
            w1 = w;
        }
        let last = (params.height - 1u) * params.width + column;
        let tail = select(load_destination(last), load_scratch(last), accumulate);
        w1 = tail;
        w2 = tail;
        w3 = tail;
        var y = params.height;
        while (y > 0u) {
            y -= 1u;
            let pixel = y * params.width + column;
            let w = select(
                b * load_destination(pixel) + b1 * w1 + b2 * w2 + b3 * w3,
                b * load_scratch(pixel) + b1 * w1 + b2 * w2 + b3 * w3,
                accumulate,
            );
            if (accumulate) {
                for (var channel = 0u; channel < 3u; channel += 1u) {
                    let index = pixel * 3u + channel;
                    let initial = select(destination[index], 0.0, params.pad0 == 1u);
                    destination[index] = initial + params.amount * w[channel];
                }
            } else {
                store_destination(pixel, w);
            }
            w3 = w2;
            w2 = w1;
            w1 = w;
        }
        return;
    }

    if (params.operation == OP_UNSHARP) {
        let absolute = absolute_pixel(workgroup, local, vec2<u32>(tile_origin[0], tile_origin[1]));
        if (absolute.x >= params.width || absolute.y >= params.height) { return; }
        let pixel = absolute.y * params.width + absolute.x;
        let base = pixel * 3u;
        // destination already holds the blurred copy; write the combined value
        // per pixel so the in-place update is race-free.
        for (var channel = 0u; channel < 3u; channel += 1u) {
            let original = source[base + channel];
            let blurred = destination[base + channel];
            destination[base + channel] = original + params.amount * (original - blurred);
        }
        return;
    }
}
