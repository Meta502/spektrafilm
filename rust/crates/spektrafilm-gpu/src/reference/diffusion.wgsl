// Device-built diffusion-filter PSF and reflected radix-2 Stockham convolution.
//
// The PSF is the literal normalized, truncated sum of radial exponentials from
// model/diffusion.rs. There is no Gaussian approximation and no host-built
// kernel. FFT lengths are the least powers of two that hold a complete linear
// convolution of the reflected image and the odd discrete PSF. Stockham needs
// no non-power-of-two fallback: the zero padding, not a rounded filter radius,
// absorbs that rounding. Twiddles are generated with device sin/cos in every
// butterfly. ComputeGraph's inter-dispatch barriers order all dependent passes.

struct DiffusionParams {
    // Original width, original height, PSF radius, operation.
    image: vec4<u32>,
    // FFT width, FFT height, Stockham half-span, current ping-pong side.
    fft: vec4<u32>,
    // Inverse flag, family id, transform-PSF flag, reserved.
    control: vec4<u32>,
    // Pixel size (um), spatial scale, scatter fraction, user halo warmth.
    scales: vec4<f32>,
    // Core/halo/bloom intensity multipliers and core size multiplier.
    knobs0: vec4<f32>,
    // Halo/bloom size multipliers and two reserved slots.
    knobs1: vec4<f32>,
};

struct Group {
    lambda_um: f32,
    spread: f32,
    n_components: u32,
    alpha: f32,
};

struct Family {
    core: Group,
    halo: Group,
    bloom: Group,
    weights: vec3<f32>,
    warmth_base: f32,
};

@group(0) @binding(0) var<uniform> params: DiffusionParams;
@group(0) @binding(1) var<storage, read> source: array<f32>;
@group(0) @binding(2) var<storage, read_write> output: array<f32>;
@group(0) @binding(3) var<storage, read_write> signal_a: array<vec2<f32>>;
@group(0) @binding(4) var<storage, read_write> signal_b: array<vec2<f32>>;
@group(0) @binding(5) var<storage, read_write> psf_a: array<vec2<f32>>;
@group(0) @binding(6) var<storage, read_write> psf_b: array<vec2<f32>>;

const OP_SETUP: u32 = 0u;
const OP_FFT_ROWS: u32 = 1u;
const OP_FFT_COLUMNS: u32 = 2u;
const OP_MULTIPLY: u32 = 3u;
const OP_CROP: u32 = 4u;
const OP_DIRECT: u32 = 5u;
const PI: f32 = 3.14159265358979323846;

fn family_config(id: u32) -> Family {
    if (id == 0u) {
        return Family(
            Group(10.0, 1.5, 2u, 3.0),
            Group(50.0, 2.0, 3u, 3.0),
            Group(260.0, 2.5, 4u, 3.2),
            vec3<f32>(0.60, 0.30, 0.10),
            0.0,
        );
    }
    if (id == 1u) {
        return Family(
            Group(16.0, 1.5, 2u, 3.0),
            Group(95.0, 2.0, 3u, 3.0),
            Group(380.0, 2.5, 4u, 3.5),
            vec3<f32>(0.40, 0.47, 0.13),
            0.65,
        );
    }
    if (id == 2u) {
        return Family(
            Group(14.0, 1.5, 2u, 3.0),
            Group(150.0, 2.0, 3u, 3.0),
            Group(650.0, 2.5, 4u, 2.9),
            vec3<f32>(0.28, 0.42, 0.30),
            0.40,
        );
    }
    // The host rejects unknown names before creating a pipeline.
    return Family(
        Group(20.0, 1.5, 2u, 3.0),
        Group(200.0, 2.0, 3u, 3.0),
        Group(1000.0, 2.5, 4u, 2.5),
        vec3<f32>(0.22, 0.30, 0.48),
        0.85,
    );
}

fn resolved_family() -> Family {
    var f = family_config(params.control.y);
    let multipliers = max(params.knobs0.xyz, vec3<f32>(0.0));
    let total = dot(f.weights, multipliers);
    if (total > 0.0) {
        f.weights = f.weights * multipliers / total;
    }
    // Rust's zero-total fallback retains family weights while still applying
    // size overrides. This is deliberately not a Gaussian-group fallback.
    f.core.lambda_um *= max(params.knobs0.w, 0.000001);
    f.halo.lambda_um *= max(params.knobs1.x, 0.000001);
    f.bloom.lambda_um *= max(params.knobs1.y, 0.000001);
    return f;
}

fn component_lambda(group: Group, component: u32) -> f32 {
    if (group.n_components == 1u || group.spread <= 1.0) {
        return group.lambda_um;
    }
    let log_lo = log(group.lambda_um / group.spread);
    let log_hi = log(group.lambda_um * group.spread);
    let t = f32(component) / f32(group.n_components - 1u);
    return exp(log_lo + t * (log_hi - log_lo));
}

fn component_weight(group: Group, component: u32, is_bloom: bool) -> f32 {
    if (group.n_components == 1u || group.spread <= 1.0) {
        return 1.0;
    }
    var total = 0.0;
    for (var k = 0u; k < group.n_components; k += 1u) {
        if (is_bloom) {
            total += pow(component_lambda(group, k), 2.0 - group.alpha);
        } else {
            total += 1.0;
        }
    }
    if (is_bloom) {
        return pow(component_lambda(group, component), 2.0 - group.alpha) / total;
    }
    return 1.0 / total;
}

fn warmth_axis(channel: u32) -> f32 {
    if (channel == 0u) {
        return 1.30;
    }
    if (channel == 1u) {
        return 0.15;
    }
    return -1.45;
}

fn halo_gradient(group: Group, component: u32) -> f32 {
    var average = 0.0;
    var target_total = 0.0;
    for (var k = 0u; k < group.n_components; k += 1u) {
        let weight = component_weight(group, k, false);
        let gradient = -1.0 + 2.0 * f32(k) / f32(group.n_components - 1u);
        average += weight * gradient;
        target_total += weight;
    }
    average /= target_total;
    return -1.0 + 2.0 * f32(component) / f32(group.n_components - 1u) - average;
}

fn halo_weight(group: Group, component: u32, channel: u32, warmth: f32) -> f32 {
    if (group.n_components < 2u) {
        return component_weight(group, component, false);
    }
    let clipped_warmth = clamp(warmth, -1.5, 1.5);
    let base = component_weight(group, component, false);
    let gradient = halo_gradient(group, component);
    let raw = max(base * (1.0 + clipped_warmth * warmth_axis(channel) * gradient), 0.0);
    var sum = 0.0;
    var target_total = 0.0;
    for (var k = 0u; k < group.n_components; k += 1u) {
        let weight = component_weight(group, k, false);
        let g = halo_gradient(group, k);
        sum += max(weight * (1.0 + clipped_warmth * warmth_axis(channel) * g), 0.0);
        target_total += weight;
    }
    if (sum > 0.0) {
        return raw * target_total / sum;
    }
    return base;
}

fn exponential_sum(
    radius: f32,
    group: Group,
    is_bloom: bool,
    is_halo: bool,
    channel: u32,
    warmth: f32,
) -> f32 {
    var total = 0.0;
    for (var k = 0u; k < group.n_components; k += 1u) {
        let lambda_px = max(
            component_lambda(group, k) * max(params.scales.y, 0.000001) / params.scales.x,
            0.000001,
        );
        var weight = component_weight(group, k, is_bloom);
        if (is_halo) {
            weight = halo_weight(group, k, channel, warmth);
        }
        total += weight * exp(-radius / lambda_px) / (2.0 * PI * lambda_px * lambda_px);
    }
    return total;
}

fn radial_psf(f: Family, x: u32, y: u32, channel: u32) -> f32 {
    let dx = f32(x) - f32(params.image.z);
    let dy = f32(y) - f32(params.image.z);
    let radius = sqrt(dx * dx + dy * dy);
    let warmth = f.warmth_base + params.scales.w;
    let core = f.weights.x * exponential_sum(radius, f.core, false, false, 0u, warmth);
    let halo = f.weights.y * exponential_sum(radius, f.halo, false, true, channel, warmth);
    let bloom = f.weights.z * exponential_sum(radius, f.bloom, true, false, 0u, warmth);
    return core + halo + bloom;
}

// scipy mode='reflect': (d c b a | a b c d | d c b a). The modulo reduction
// is necessary when a tiny image is reflected many times by a wide PSF.
fn reflect_sample(index: i32, count: i32) -> u32 {
    if (count <= 1) {
        return 0u;
    }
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

fn positive_mod(index: i32, modulus: i32) -> u32 {
    var value = index % modulus;
    if (value < 0) {
        value += modulus;
    }
    return u32(value);
}

fn plane_index(channel: u32, x: u32, y: u32) -> u32 {
    return channel * params.fft.x * params.fft.y + y * params.fft.x + x;
}

fn setup_channel(channel: u32) {
    let plane_size = params.fft.x * params.fft.y;
    let base = channel * plane_size;
    let padded_width = params.image.x + 2u * params.image.z;
    let padded_height = params.image.y + 2u * params.image.z;
    let radius = i32(params.image.z);

    // Initialize complete linear-convolution planes and reflect-pad the input.
    for (var y = 0u; y < params.fft.y; y += 1u) {
        for (var x = 0u; x < params.fft.x; x += 1u) {
            let index = base + y * params.fft.x + x;
            psf_a[index] = vec2<f32>(0.0);
            if (x < padded_width && y < padded_height) {
                let sx = reflect_sample(i32(x) - radius, i32(params.image.x));
                let sy = reflect_sample(i32(y) - radius, i32(params.image.y));
                let sample = source[(sy * params.image.x + sx) * 3u + channel];
                signal_a[index] = vec2<f32>(sample, 0.0);
            } else {
                signal_a[index] = vec2<f32>(0.0);
            }
        }
    }

    // Construct the discrete radial kernel with its centre at circular index
    // zero. The second pass normalizes each channel's truncated grid to one.
    let f = resolved_family();
    let kernel_size = 2u * params.image.z + 1u;
    var sum = 0.0;
    for (var y = 0u; y < kernel_size; y += 1u) {
        for (var x = 0u; x < kernel_size; x += 1u) {
            let xx = positive_mod(i32(x) - radius, i32(params.fft.x));
            let yy = positive_mod(i32(y) - radius, i32(params.fft.y));
            let value = radial_psf(f, x, y, channel);
            psf_a[plane_index(channel, xx, yy)] = vec2<f32>(value, 0.0);
            sum += value;
        }
    }
    for (var y = 0u; y < kernel_size; y += 1u) {
        for (var x = 0u; x < kernel_size; x += 1u) {
            let xx = positive_mod(i32(x) - radius, i32(params.fft.x));
            let yy = positive_mod(i32(y) - radius, i32(params.fft.y));
            let index = plane_index(channel, xx, yy);
            psf_a[index].x /= sum;
        }
    }
}

fn load_complex(which: u32, index: u32) -> vec2<f32> {
    if (which == 0u) {
        return signal_a[index];
    }
    if (which == 1u) {
        return signal_b[index];
    }
    if (which == 2u) {
        return psf_a[index];
    }
    return psf_b[index];
}

fn store_complex(which: u32, index: u32, value: vec2<f32>) {
    if (which == 0u) {
        signal_a[index] = value;
    } else if (which == 1u) {
        signal_b[index] = value;
    } else if (which == 2u) {
        psf_a[index] = value;
    } else {
        psf_b[index] = value;
    }
}

fn complex_multiply(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    return vec2<f32>(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}

fn stockham_butterfly(
    which: u32,
    a_index: u32,
    b_index: u32,
    sum_index: u32,
    difference_index: u32,
    j: u32,
) {
    let a = load_complex(which, a_index);
    let b = load_complex(which, b_index);
    let sign = select(-1.0, 1.0, params.control.x != 0u);
    let angle = sign * PI * f32(j) / f32(params.fft.z);
    let twiddle = vec2<f32>(cos(angle), sin(angle));
    let destination = which ^ 1u;
    store_complex(destination, sum_index, a + b);
    store_complex(destination, difference_index, complex_multiply(a - b, twiddle));
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (params.image.w == OP_SETUP) {
        if (gid.x < 3u && gid.y == 0u) {
            setup_channel(gid.x);
        }
        return;
    }

    if (params.image.w == OP_FFT_ROWS || params.image.w == OP_FFT_COLUMNS) {
        let rows = params.image.w == OP_FFT_ROWS;
        let n = select(params.fft.y, params.fft.x, rows);
        let line_count = select(params.fft.x, params.fft.y, rows);
        if (gid.x >= n / 2u || gid.y >= line_count * 3u) {
            return;
        }
        let line = gid.y % line_count;
        let channel = gid.y / line_count;
        let half_span = params.fft.z;
        let block = n / (2u * half_span);
        let j = gid.x / block;
        let k = gid.x % block;
        let a_local = k + block * j;
        let b_local = k + block * (j + half_span);
        let sum_local = k + 2u * block * j;
        let difference_local = k + block * (2u * j + 1u);
        var a_index = 0u;
        var b_index = 0u;
        var sum_index = 0u;
        var difference_index = 0u;
        if (rows) {
            let base = channel * params.fft.x * params.fft.y + line * params.fft.x;
            a_index = base + a_local;
            b_index = base + b_local;
            sum_index = base + sum_local;
            difference_index = base + difference_local;
        } else {
            let base = channel * params.fft.x * params.fft.y + line;
            a_index = base + a_local * params.fft.x;
            b_index = base + b_local * params.fft.x;
            sum_index = base + sum_local * params.fft.x;
            difference_index = base + difference_local * params.fft.x;
        }
        let signal_side = params.fft.w;
        stockham_butterfly(signal_side, a_index, b_index, sum_index, difference_index, j);
        if (params.control.z != 0u) {
            stockham_butterfly(signal_side + 2u, a_index, b_index, sum_index, difference_index, j);
        }
        return;
    }

    if (params.image.w == OP_MULTIPLY) {
        if (gid.x >= params.fft.x || gid.y >= params.fft.y) {
            return;
        }
        for (var channel = 0u; channel < 3u; channel += 1u) {
            let index = plane_index(channel, gid.x, gid.y);
            let value = complex_multiply(
                load_complex(params.fft.w, index),
                load_complex(params.fft.w + 2u, index),
            );
            store_complex(params.fft.w, index, value);
        }
        return;
    }

    if (gid.x >= params.image.x || gid.y >= params.image.y) {
        return;
    }
    let radius = i32(params.image.z);
    let kernel_size = 2u * params.image.z + 1u;
    let normalization = 1.0 / f32(params.fft.x * params.fft.y);
    for (var channel = 0u; channel < 3u; channel += 1u) {
        var blurred = 0.0;
        if (params.image.w == OP_DIRECT) {
            // Independent full discrete convolution oracle. It reads the same
            // device-built PSF but no FFT intermediate and is never selected by
            // the normal FFT driver.
            for (var ky = 0u; ky < kernel_size; ky += 1u) {
                for (var kx = 0u; kx < kernel_size; kx += 1u) {
                    let sx = reflect_sample(i32(gid.x) + radius - i32(kx), i32(params.image.x));
                    let sy = reflect_sample(i32(gid.y) + radius - i32(ky), i32(params.image.y));
                    let xx = positive_mod(i32(kx) - radius, i32(params.fft.x));
                    let yy = positive_mod(i32(ky) - radius, i32(params.fft.y));
                    blurred += source[(sy * params.image.x + sx) * 3u + channel]
                        * psf_a[plane_index(channel, xx, yy)].x;
                }
            }
        } else {
            let index = plane_index(
                channel,
                gid.x + params.image.z,
                gid.y + params.image.z,
            );
            blurred = load_complex(params.fft.w, index).x * normalization;
        }
        let index = (gid.y * params.image.x + gid.x) * 3u + channel;
        let scatter = params.scales.z;
        output[index] = (1.0 - scatter) * source[index] + scatter * blurred;
    }
}
