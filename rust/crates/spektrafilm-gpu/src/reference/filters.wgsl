// One continuous area-integrated Gaussian reference spatial filter.
//
// Every active channel uses normalized FIR taps obtained by integrating the
// continuous Gaussian over each pixel footprint (fixed 4.5-sigma support,
// reflect boundaries). The recursive Young-van Vliet branch is no longer
// selected, so the former 3-px dispatch cannot change the photographic
// response. Each FIR invocation is independent; ComputeGraph sequences the
// vertical and horizontal passes.

struct FilterParams {
    width: u32,
    height: u32,
    operation: u32,
    component: u32,
    // RGB sigma (or exponential decay) and FIR truncation. Only transport
    // parameters live here; all filter coefficients are built on the device.
    sigma: vec4<f32>,
};

struct FilterCoefficients {
    sigma: vec4<f32>,
    recurrence: array<vec4<f32>, 3>,
    radii: vec4<u32>,
    // 193 area-integrated taps per channel cover sigma up to 21 at the shared
    // 4.5-sigma support. The recursive branch is no longer selected, so the
    // pixel-domain 3-px switch cannot change the photographic response.
    taps: array<f32, 579>,
};

@group(0) @binding(0) var<uniform> params: FilterParams;
@group(0) @binding(1) var<storage, read> source: array<f32>;
@group(0) @binding(2) var<storage, read_write> scratch: array<f32>;
@group(0) @binding(3) var<storage, read_write> destination: array<f32>;
@group(0) @binding(4) var<storage, read_write> coefficients: FilterCoefficients;
@group(0) @binding(5) var<storage, read_write> accumulator: array<f32>;

const OP_SETUP: u32 = 0u;
const OP_FIR_VERTICAL: u32 = 1u;
const OP_FIR_HORIZONTAL: u32 = 2u;
const OP_IIR_HORIZONTAL: u32 = 3u;
const OP_IIR_VERTICAL: u32 = 4u;
const OP_ACCUMULATE: u32 = 5u;
const OP_IIR_VERTICAL_ACCUMULATE: u32 = 6u;
const OP_FIR_HORIZONTAL_ACCUMULATE: u32 = 7u;

fn mixture_ratio(component: u32) -> f32 {
    if (component == 0u) {
        return 0.5360;
    }
    if (component == 1u) {
        return 1.5236;
    }
    if (component == 2u) {
        return 2.7684;
    }
    return 1.0;
}

fn mixture_amplitude(component: u32) -> f32 {
    if (component == 0u) {
        return 0.1633;
    }
    if (component == 1u) {
        return 0.6496;
    }
    // The standalone Gaussian path does not dispatch ACCUMULATE.
    return 0.1870;
}

const TAPS_PER_CHANNEL: u32 = 193u;

fn legacy_selection() -> bool {
    // The deferred DIR operator (#57) encodes its pre-#53 FIR/IIR selection
    // with a negative truncate. Every revised filter uses the continuous
    // area-integrated FIR.
    return params.sigma.w < 0.0;
}

fn is_fir(channel: u32) -> bool {
    let sigma = coefficients.sigma[channel];
    if (legacy_selection()) {
        return sigma > 0.0 && sigma < 3.0;
    }
    return sigma > 0.0;
}

fn is_iir(channel: u32) -> bool {
    return legacy_selection() && coefficients.sigma[channel] >= 3.0;
}

// Abramowitz & Stegun 7.1.26, |error| < 1.5e-7. Used only for the area
// integral of the Gaussian over each pixel footprint.
fn erf_approx(x: f32) -> f32 {
    let sign = select(-1.0, 1.0, x >= 0.0);
    let ax = abs(x);
    let t = 1.0 / (1.0 + 0.3275911 * ax);
    let poly = ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t
        - 0.284496736) * t + 0.254829592) * t;
    return sign * (1.0 - poly * exp(-ax * ax));
}

// scipy.ndimage mode='reflect': (d c b a | a b c d | d c b a).
// The period reduction is required even for tiny one- and two-pixel images.
fn reflect_sample(index: i32, count: i32) -> u32 {
    let period = 2 * count;
    var folded = index % period;
    if (folded < 0) {
        folded += period;
    }
    if (folded >= count) {
        folded = period - 1 - folded;
    }
    return u32(folded);
}

fn load_source(pixel: u32) -> vec3<f32> {
    let index = pixel * 3u;
    return vec3<f32>(source[index], source[index + 1u], source[index + 2u]);
}

fn load_scratch(pixel: u32) -> vec3<f32> {
    let index = pixel * 3u;
    return vec3<f32>(scratch[index], scratch[index + 1u], scratch[index + 2u]);
}

fn store_scratch(pixel: u32, value: vec3<f32>) {
    let index = pixel * 3u;
    scratch[index] = value.x;
    scratch[index + 1u] = value.y;
    scratch[index + 2u] = value.z;
}

fn setup_channel(channel: u32) {
    let sigma = params.sigma[channel] * mixture_ratio(params.component);
    coefficients.sigma[channel] = sigma;
    coefficients.radii[channel] = 0u;
    coefficients.recurrence[channel] = vec4<f32>(0.0);
    let base = channel * TAPS_PER_CHANNEL;
    for (var tap = 0u; tap < TAPS_PER_CHANNEL; tap += 1u) {
        coefficients.taps[base + tap] = 0.0;
    }
    if (sigma <= 0.0) {
        return;
    }
    if (legacy_selection() && sigma >= 3.0) {
        let q = 0.98711 * sigma - 0.96330;
        let q2 = q * q;
        let q3 = q2 * q;
        let b0 = 1.57825 + 2.44413 * q + 1.4281 * q2 + 0.422205 * q3;
        let b1 = 2.44413 * q + 2.85619 * q2 + 1.26661 * q3;
        let b2 = -(1.4281 * q2 + 1.26661 * q3);
        let b3 = 0.422205 * q3;
        let b = 1.0 - (b1 + b2 + b3) / b0;
        coefficients.recurrence[channel] = vec4<f32>(b, b1 / b0, b2 / b0, b3 / b0);
        return;
    }
    var radius: u32;
    if (legacy_selection()) {
        // Pre-#53 point-sampled 3-sigma kernel.
        radius = u32(3.0 * sigma + 0.5);
        radius = min(radius, TAPS_PER_CHANNEL - 1u);
        coefficients.radii[channel] = radius;
        var total = 0.0;
        for (var tap = 0u; tap <= 2u * radius; tap += 1u) {
            let x = f32(tap) - f32(radius);
            let scaled = x / sigma;
            let weight = exp(-0.5 * scaled * scaled);
            coefficients.taps[base + tap] = weight;
            total += weight;
        }
        if (total > 0.0) {
            for (var tap = 0u; tap <= 2u * radius; tap += 1u) {
                coefficients.taps[base + tap] /= total;
            }
        }
        return;
    }
    var support = max(params.sigma.w, 4.5);
    radius = u32(support * sigma + 0.5);
    radius = min(radius, TAPS_PER_CHANNEL - 1u);
    coefficients.radii[channel] = radius;
    let inv = 1.0 / (sigma * 1.41421356237);
    var total = 0.0;
    for (var tap = 0u; tap <= 2u * radius; tap += 1u) {
        let x = f32(tap) - f32(radius);
        let hi = 0.5 * (1.0 + erf_approx((x + 0.5) * inv));
        let lo = 0.5 * (1.0 + erf_approx((x - 0.5) * inv));
        let weight = max(hi - lo, 0.0);
        coefficients.taps[base + tap] = weight;
        total += weight;
    }
    if (total > 0.0) {
        for (var tap = 0u; tap <= 2u * radius; tap += 1u) {
            coefficients.taps[base + tap] /= total;
        }
    }
}

fn recurrence_coefficients() -> mat3x3<f32> {
    // Columns hold (B, B1, B2); B3 is loaded separately by each sweep.
    return mat3x3<f32>(
        vec3<f32>(coefficients.recurrence[0].x, coefficients.recurrence[1].x, coefficients.recurrence[2].x),
        vec3<f32>(coefficients.recurrence[0].y, coefficients.recurrence[1].y, coefficients.recurrence[2].y),
        vec3<f32>(coefficients.recurrence[0].z, coefficients.recurrence[1].z, coefficients.recurrence[2].z),
    );
}

fn b3_coefficients() -> vec3<f32> {
    return vec3<f32>(coefficients.recurrence[0].w, coefficients.recurrence[1].w, coefficients.recurrence[2].w);
}

@compute @workgroup_size(8, 8, 1)
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) group_count: vec3<u32>,
) {
    if (params.operation == OP_SETUP) {
        if (gid.x < 3u && gid.y == 0u) {
            setup_channel(gid.x);
        }
        return;
    }

    if (params.operation == OP_FIR_VERTICAL) {
        if (gid.x >= params.width || gid.y >= params.height) {
            return;
        }
        let pixel = gid.y * params.width + gid.x;
        for (var channel = 0u; channel < 3u; channel += 1u) {
            if (is_fir(channel)) {
                let radius = coefficients.radii[channel];
                var sum = 0.0;
                for (var tap = 0u; tap <= 2u * radius; tap += 1u) {
                    let y = reflect_sample(
                        i32(gid.y) + i32(tap) - i32(radius),
                        i32(params.height),
                    );
                    sum += source[(y * params.width + gid.x) * 3u + channel]
                        * coefficients.taps[channel * TAPS_PER_CHANNEL + tap];
                }
                scratch[pixel * 3u + channel] = sum;
            } else {
                scratch[pixel * 3u + channel] = source[pixel * 3u + channel];
            }
        }
        return;
    }

    if (params.operation == OP_FIR_HORIZONTAL
        || params.operation == OP_FIR_HORIZONTAL_ACCUMULATE) {
        if (gid.x >= params.width || gid.y >= params.height) {
            return;
        }
        let pixel = gid.y * params.width + gid.x;
        for (var channel = 0u; channel < 3u; channel += 1u) {
            if (is_fir(channel)) {
                let radius = coefficients.radii[channel];
                var sum = 0.0;
                for (var tap = 0u; tap <= 2u * radius; tap += 1u) {
                    let x = reflect_sample(
                        i32(gid.x) + i32(tap) - i32(radius),
                        i32(params.width),
                    );
                    sum += scratch[(gid.y * params.width + x) * 3u + channel]
                        * coefficients.taps[channel * TAPS_PER_CHANNEL + tap];
                }
                destination[pixel * 3u + channel] = sum;
            } else {
                // Preserve exact bypass samples and initialize space for the
                // independent large-sigma sweeps without moving small results.
                destination[pixel * 3u + channel] = source[pixel * 3u + channel];
            }
        }
        if (params.operation == OP_FIR_HORIZONTAL_ACCUMULATE) {
            // No IIR channel exists in this launch mode. This is the same
            // finalized destination and per-pixel addition that the later
            // vertical accumulation path performs when that path is retained.
            for (var channel = 0u; channel < 3u; channel += 1u) {
                let index = pixel * 3u + channel;
                let initial = select(accumulator[index], 0.0, params.component == 0u);
                accumulator[index] = initial
                    + mixture_amplitude(params.component) * destination[index];
            }
        }
        return;
    }

    if (params.operation == OP_IIR_HORIZONTAL) {
        // Linearize the actual launch grid. Legacy (1,H) and optimized
        // (64,ceil(H/64)*8) launches both cover each row exactly once; every
        // in-range invocation owns the complete pair of dependent sweeps.
        let row = gid.y * group_count.x * 8u + gid.x;
        if (row >= params.height) {
            return;
        }
        let b = recurrence_coefficients()[0];
        let b1 = recurrence_coefficients()[1];
        let b2 = recurrence_coefficients()[2];
        let b3 = b3_coefficients();
        let first = load_source(row * params.width);
        var w1 = first;
        var w2 = first;
        var w3 = first;
        for (var x = 0u; x < params.width; x += 1u) {
            let w = b * load_source(row * params.width + x)
                + b1 * w1 + b2 * w2 + b3 * w3;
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
        // The same launch-grid linearization gives each column private scratch
        // and destination pixels. FIR/bypass channels need no workgroup sync.
        let column = gid.y * group_count.x * 8u + gid.x;
        if (column >= params.width) {
            return;
        }
        let b = recurrence_coefficients()[0];
        let b1 = recurrence_coefficients()[1];
        let b2 = recurrence_coefficients()[2];
        let b3 = b3_coefficients();
        let first = load_scratch(column);
        var w1 = first;
        var w2 = first;
        var w3 = first;
        for (var y = 0u; y < params.height; y += 1u) {
            let pixel = y * params.width + column;
            let w = b * load_scratch(pixel) + b1 * w1 + b2 * w2 + b3 * w3;
            store_scratch(pixel, w);
            w3 = w2;
            w2 = w1;
            w1 = w;
        }
        let last = (params.height - 1u) * params.width + column;
        let tail = load_scratch(last);
        w1 = tail;
        w2 = tail;
        w3 = tail;
        var y = params.height;
        while (y > 0u) {
            y -= 1u;
            let pixel = y * params.width + column;
            let w = b * load_scratch(pixel) + b1 * w1 + b2 * w2 + b3 * w3;
            for (var channel = 0u; channel < 3u; channel += 1u) {
                let index = pixel * 3u + channel;
                destination[index] = select(destination[index], w[channel], is_iir(channel));
                if (params.operation == OP_IIR_VERTICAL_ACCUMULATE) {
                    let initial = select(accumulator[index], 0.0, params.component == 0u);
                accumulator[index] = initial
                    + mixture_amplitude(params.component) * destination[index];
                }
            }
            w3 = w2;
            w2 = w1;
            w1 = w;
        }
        return;
    }

    if (params.operation == OP_ACCUMULATE) {
        if (gid.x >= params.width || gid.y >= params.height) {
            return;
        }
        let amplitude = mixture_amplitude(params.component);
        let pixel = gid.y * params.width + gid.x;
        for (var channel = 0u; channel < 3u; channel += 1u) {
            let index = pixel * 3u + channel;
            accumulator[index] += amplitude * destination[index];
        }
    }
}
