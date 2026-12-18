// Balanced shared separable reflected Gaussian.
//
// One continuous area-integrated kernel serves the camera and scanner lens
// blurs, the grain-density blur and the scanner unsharp mask. The recursive
// branch is retained for DIR couplers and legacy Print-glare. Setting
// `params.scalar == 1u` selects single-channel scalar storage (`pixels` floats)
// instead of interleaved RGB (`pixels * 3` floats), cutting bandwidth and
// compute by 3x for layered grain dye clouds and Print glare.
//
// Shared memory is kept to 512 B (tap cache only) so mobile GPUs maintain full
// wave occupancy across both FIR and IIR passes, while interior pixels take a
// modulo-free stride fast path.

struct SpatialFilterParams {
    width: u32,
    height: u32,
    radius: u32,
    operation: u32,
    sigma: f32,
    amount: f32,
    pad0: u32,
    // 0 = interleaved RGB (3 floats/pixel), 1 = scalar (1 float/pixel)
    scalar: u32,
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

const OP_IIR_STRIPE_HORIZONTAL: u32 = 8u;
const OP_IIR_STRIPE_FORWARD: u32 = 9u;
const OP_IIR_STRIPE_REVERSE: u32 = 10u;
const OP_IIR_STRIPE_REVERSE_ACCUMULATE: u32 = 11u;

const MAX_CACHED_TAPS: u32 = 128u;
var<workgroup> wg_taps: array<f32, 128>;

// scipy.ndimage mode='reflect', shared with the Reference filter kernel.
fn reflect_index(value: i32, size: i32) -> u32 {
    if (value >= 0 && value < size) { return u32(value); }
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
    @builtin(local_invocation_index) tid: u32,
    @builtin(num_workgroups) group_count: vec3<u32>,
) {
    if (params.operation == OP_FIR_VERTICAL) {
        let tap_count = 2u * params.radius + 1u;
        let cache_taps = tap_count <= MAX_CACHED_TAPS;
        if (cache_taps) {
            for (var i = tid; i < tap_count; i += 64u) {
                wg_taps[i] = taps[i];
            }
            workgroupBarrier();
        }
        let absolute = absolute_pixel(workgroup, local, vec2<u32>(tile_origin[0], tile_origin[1]));
        let limit = tile_limit(params.width, params.height, tile_origin[4], tile_origin[5]);
        if (absolute.x >= limit.x || absolute.y >= limit.y) { return; }
        let storage_origin = vec2<u32>(tile_origin[2], tile_origin[3]);
        let local_pos = local_pixel(absolute, storage_origin);
        let pixel = local_pos.y * params.width + local_pos.x;
        let radius = i32(params.radius);
        let h = i32(params.height);
        let interior = absolute.y >= params.radius && absolute.y + params.radius < params.height;
        if (params.scalar != 0u) {
            var sum = 0.0;
            if (interior) {
                var idx = (absolute.y - params.radius - storage_origin.y) * params.width + local_pos.x;
                if (cache_taps) {
                    for (var tap = 0u; tap < tap_count; tap += 1u) {
                        sum += source[idx] * wg_taps[tap];
                        idx += params.width;
                    }
                } else {
                    for (var tap = 0u; tap < tap_count; tap += 1u) {
                        sum += source[idx] * taps[tap];
                        idx += params.width;
                    }
                }
            } else if (cache_taps) {
                for (var tap = 0u; tap < tap_count; tap += 1u) {
                    let y = reflect_index(i32(absolute.y) + i32(tap) - radius, h) - storage_origin.y;
                    sum += source[y * params.width + local_pos.x] * wg_taps[tap];
                }
            } else {
                for (var tap = 0u; tap < tap_count; tap += 1u) {
                    let y = reflect_index(i32(absolute.y) + i32(tap) - radius, h) - storage_origin.y;
                    sum += source[y * params.width + local_pos.x] * taps[tap];
                }
            }
            scratch[pixel] = sum;
            return;
        }
        var sum = vec3<f32>(0.0);
        if (interior) {
            var idx = (absolute.y - params.radius - storage_origin.y) * params.width + local_pos.x;
            if (cache_taps) {
                for (var tap = 0u; tap < tap_count; tap += 1u) {
                    sum += load_pixel(idx) * wg_taps[tap];
                    idx += params.width;
                }
            } else {
                for (var tap = 0u; tap < tap_count; tap += 1u) {
                    sum += load_pixel(idx) * taps[tap];
                    idx += params.width;
                }
            }
        } else if (cache_taps) {
            for (var tap = 0u; tap < tap_count; tap += 1u) {
                let y = reflect_index(i32(absolute.y) + i32(tap) - radius, h) - storage_origin.y;
                sum += load_pixel(y * params.width + local_pos.x) * wg_taps[tap];
            }
        } else {
            for (var tap = 0u; tap < tap_count; tap += 1u) {
                let y = reflect_index(i32(absolute.y) + i32(tap) - radius, h) - storage_origin.y;
                sum += load_pixel(y * params.width + local_pos.x) * taps[tap];
            }
        }
        store_scratch(pixel, sum);
        return;
    }

    if (params.operation == OP_FIR_HORIZONTAL
        || params.operation == OP_FIR_HORIZONTAL_ACCUMULATE) {
        let tap_count = 2u * params.radius + 1u;
        let cache_taps = tap_count <= MAX_CACHED_TAPS;
        if (cache_taps) {
            for (var i = tid; i < tap_count; i += 64u) {
                wg_taps[i] = taps[i];
            }
            workgroupBarrier();
        }
        let absolute = absolute_pixel(workgroup, local, vec2<u32>(tile_origin[0], tile_origin[1]));
        let limit = tile_limit(params.width, params.height, tile_origin[4], tile_origin[5]);
        if (absolute.x >= limit.x || absolute.y >= limit.y) { return; }
        let local_pos = local_pixel(absolute, vec2<u32>(tile_origin[2], tile_origin[3]));
        let pixel = local_pos.y * params.width + local_pos.x;
        let radius = i32(params.radius);
        let w = i32(params.width);
        let row_base = local_pos.y * params.width;
        let interior = absolute.x >= params.radius && absolute.x + params.radius < params.width;
        if (params.scalar != 0u) {
            var sum = 0.0;
            if (interior) {
                let start = row_base + local_pos.x - params.radius;
                if (cache_taps) {
                    for (var tap = 0u; tap < tap_count; tap += 1u) {
                        sum += scratch[start + tap] * wg_taps[tap];
                    }
                } else {
                    for (var tap = 0u; tap < tap_count; tap += 1u) {
                        sum += scratch[start + tap] * taps[tap];
                    }
                }
            } else if (cache_taps) {
                for (var tap = 0u; tap < tap_count; tap += 1u) {
                    let x = reflect_index(i32(absolute.x) + i32(tap) - radius, w);
                    sum += scratch[row_base + x] * wg_taps[tap];
                }
            } else {
                for (var tap = 0u; tap < tap_count; tap += 1u) {
                    let x = reflect_index(i32(absolute.x) + i32(tap) - radius, w);
                    sum += scratch[row_base + x] * taps[tap];
                }
            }
            if (params.operation == OP_FIR_HORIZONTAL_ACCUMULATE) {
                let initial = select(destination[pixel], 0.0, params.pad0 == 1u);
                destination[pixel] = initial + params.amount * sum;
            } else {
                destination[pixel] = sum;
            }
            return;
        }
        var sum = vec3<f32>(0.0);
        if (interior) {
            let start = row_base + local_pos.x - params.radius;
            if (cache_taps) {
                for (var tap = 0u; tap < tap_count; tap += 1u) {
                    sum += load_scratch(start + tap) * wg_taps[tap];
                }
            } else {
                for (var tap = 0u; tap < tap_count; tap += 1u) {
                    sum += load_scratch(start + tap) * taps[tap];
                }
            }
        } else if (cache_taps) {
            for (var tap = 0u; tap < tap_count; tap += 1u) {
                let x = reflect_index(i32(absolute.x) + i32(tap) - radius, w);
                sum += load_scratch(row_base + x) * wg_taps[tap];
            }
        } else {
            for (var tap = 0u; tap < tap_count; tap += 1u) {
                let x = reflect_index(i32(absolute.x) + i32(tap) - radius, w);
                sum += load_scratch(row_base + x) * taps[tap];
            }
        }
        if (params.operation == OP_FIR_HORIZONTAL_ACCUMULATE) {
            let initial = select(load_destination(pixel), vec3<f32>(0.0), params.pad0 == 1u);
            store_destination(pixel, initial + params.amount * sum);
        } else {
            store_destination(pixel, sum);
        }
        return;
    }

    if (params.operation == OP_IIR_HORIZONTAL || params.operation == OP_IIR_STRIPE_HORIZONTAL) {
        // Pack 64 rows per 8x8 workgroup so zero workgroups are wasted.
        var row = (workgroup.y * group_count.x + workgroup.x) * 64u + tid;
        if (params.operation == OP_IIR_STRIPE_HORIZONTAL) {
            row += tile_origin[1];
            if (row >= tile_origin[5]) { return; }
            row -= tile_origin[3];
        } else if (row >= params.height) { return; }
        let coefficients = recurrence();
        let b = coefficients.x;
        let b1 = coefficients.y;
        let b2 = coefficients.z;
        let b3 = coefficients.w;
        let row_base = row * params.width;
        if (params.scalar != 0u) {
            var w1 = source[row_base];
            var w2 = w1;
            var w3 = w1;
            for (var x = 0u; x < params.width; x += 1u) {
                let w = b * source[row_base + x] + b1 * w1 + b2 * w2 + b3 * w3;
                scratch[row_base + x] = w;
                w3 = w2;
                w2 = w1;
                w1 = w;
            }
            let tail = scratch[row_base + params.width - 1u];
            w1 = tail;
            w2 = tail;
            w3 = tail;
            var x = params.width;
            while (x > 0u) {
                x -= 1u;
                let pixel = row_base + x;
                let w = b * scratch[pixel] + b1 * w1 + b2 * w2 + b3 * w3;
                scratch[pixel] = w;
                w3 = w2;
                w2 = w1;
                w1 = w;
            }
            return;
        }
        var w1 = load_pixel(row_base);
        var w2 = w1;
        var w3 = w1;
        for (var x = 0u; x < params.width; x += 1u) {
            let w = b * load_pixel(row_base + x) + b1 * w1 + b2 * w2 + b3 * w3;
            store_scratch(row_base + x, w);
            w3 = w2;
            w2 = w1;
            w1 = w;
        }
        let last = row_base + params.width - 1u;
        let tail = load_scratch(last);
        w1 = tail;
        w2 = tail;
        w3 = tail;
        var x = params.width;
        while (x > 0u) {
            x -= 1u;
            let pixel = row_base + x;
            let w = b * load_scratch(pixel) + b1 * w1 + b2 * w2 + b3 * w3;
            store_scratch(pixel, w);
            w3 = w2;
            w2 = w1;
            w1 = w;
        }
        return;
    }

    if (params.operation == OP_IIR_VERTICAL
        || params.operation == OP_IIR_VERTICAL_ACCUMULATE
        || params.operation >= OP_IIR_STRIPE_FORWARD) {
        let streamed = params.operation >= OP_IIR_STRIPE_FORWARD;
        let forward = params.operation == OP_IIR_STRIPE_FORWARD;
        let accumulate = params.operation == OP_IIR_VERTICAL_ACCUMULATE
            || params.operation == OP_IIR_STRIPE_REVERSE_ACCUMULATE;
        let in_place = accumulate || streamed;
        let column = (workgroup.y * group_count.x + workgroup.x) * 64u + tid;
        if (column >= params.width) { return; }
        let coefficients = recurrence();
        let b = coefficients.x;
        let b1 = coefficients.y;
        let b2 = coefficients.z;
        let b3 = coefficients.w;
        let y0 = select(0u, tile_origin[1], streamed);
        let y1 = select(params.height, tile_origin[5], streamed);
        // The final three rows of the sweep buffer store the carried samples.
        // At the real image edges both passes replicate the original endpoint.
        let state = params.height * params.width + column;
        let stride = params.width;
        let last = (y1 - 1u) * stride + column;
        if (params.scalar != 0u) {
            var w1: f32;
            var w2: f32;
            var w3: f32;
            if (!streamed || forward) {
                if (y0 == 0u) {
                    w1 = scratch[column];
                    w2 = w1;
                    w3 = w1;
                } else {
                    w1 = scratch[state];
                    w2 = scratch[state + stride];
                    w3 = scratch[state + 2u * stride];
                }
                for (var y = y0; y < y1; y += 1u) {
                    let pixel = y * stride + column;
                    let w = b * scratch[pixel] + b1 * w1 + b2 * w2 + b3 * w3;
                    if (in_place) {
                        scratch[pixel] = w;
                    } else {
                        destination[pixel] = w;
                    }
                    w3 = w2;
                    w2 = w1;
                    w1 = w;
                }
                if (streamed) {
                    scratch[state] = w1;
                    scratch[state + stride] = w2;
                    scratch[state + 2u * stride] = w3;
                    return;
                }
            }
            if (y1 == params.height) {
                // This endpoint now holds the last output of the forward pass.
                if (in_place) {
                    w1 = scratch[last];
                } else {
                    w1 = destination[last];
                }
                w2 = w1;
                w3 = w1;
            } else {
                w1 = scratch[state];
                w2 = scratch[state + stride];
                w3 = scratch[state + 2u * stride];
            }
            var y = y1;
            while (y > y0) {
                y -= 1u;
                let pixel = y * stride + column;
                var src_val: f32;
                if (in_place) {
                    src_val = scratch[pixel];
                } else {
                    src_val = destination[pixel];
                }
                let w = b * src_val + b1 * w1 + b2 * w2 + b3 * w3;
                if (accumulate) {
                    let initial = select(destination[pixel], 0.0, params.pad0 == 1u);
                    destination[pixel] = initial + params.amount * w;
                } else if (streamed) {
                    scratch[pixel] = w;
                } else {
                    destination[pixel] = w;
                }
                w3 = w2;
                w2 = w1;
                w1 = w;
            }
            if (streamed) {
                scratch[state] = w1;
                scratch[state + stride] = w2;
                scratch[state + 2u * stride] = w3;
            }
            return;
        }
        var w1: vec3<f32>;
        var w2: vec3<f32>;
        var w3: vec3<f32>;
        if (!streamed || forward) {
            if (y0 == 0u) {
                w1 = load_scratch(column);
                w2 = w1;
                w3 = w1;
            } else {
                w1 = load_scratch(state);
                w2 = load_scratch(state + stride);
                w3 = load_scratch(state + 2u * stride);
            }
            for (var y = y0; y < y1; y += 1u) {
                let pixel = y * stride + column;
                let w = b * load_scratch(pixel) + b1 * w1 + b2 * w2 + b3 * w3;
                if (in_place) {
                    store_scratch(pixel, w);
                } else {
                    store_destination(pixel, w);
                }
                w3 = w2;
                w2 = w1;
                w1 = w;
            }
            if (streamed) {
                store_scratch(state, w1);
                store_scratch(state + stride, w2);
                store_scratch(state + 2u * stride, w3);
                return;
            }
        }
        if (y1 == params.height) {
            if (in_place) {
                w1 = load_scratch(last);
            } else {
                w1 = load_destination(last);
            }
            w2 = w1;
            w3 = w1;
        } else {
            w1 = load_scratch(state);
            w2 = load_scratch(state + stride);
            w3 = load_scratch(state + 2u * stride);
        }
        var y = y1;
        while (y > y0) {
            y -= 1u;
            let pixel = y * stride + column;
            var w: vec3<f32>;
            if (in_place) {
                w = b * load_scratch(pixel) + b1 * w1 + b2 * w2 + b3 * w3;
            } else {
                w = b * load_destination(pixel) + b1 * w1 + b2 * w2 + b3 * w3;
            }
            if (accumulate) {
                let initial = select(load_destination(pixel), vec3<f32>(0.0), params.pad0 == 1u);
                store_destination(pixel, initial + params.amount * w);
            } else if (streamed) {
                store_scratch(pixel, w);
            } else {
                store_destination(pixel, w);
            }
            w3 = w2;
            w2 = w1;
            w1 = w;
        }
        if (streamed) {
            store_scratch(state, w1);
            store_scratch(state + stride, w2);
            store_scratch(state + 2u * stride, w3);
        }
        return;
    }

    if (params.operation == OP_UNSHARP) {
        let absolute = absolute_pixel(workgroup, local, vec2<u32>(tile_origin[0], tile_origin[1]));
        let limit = tile_limit(params.width, params.height, tile_origin[4], tile_origin[5]);
        if (absolute.x >= limit.x || absolute.y >= limit.y) { return; }
        let local_pos = local_pixel(absolute, vec2<u32>(tile_origin[2], tile_origin[3]));
        let pixel = local_pos.y * params.width + local_pos.x;
        let original = load_pixel(pixel);
        let blurred = load_destination(pixel);
        store_destination(pixel, original + params.amount * (original - blurred));
        return;
    }
}
