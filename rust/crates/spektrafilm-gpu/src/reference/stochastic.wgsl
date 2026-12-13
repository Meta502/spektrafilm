// Strict stochastic reference kernels for grain, microstructure and print glare.
//
// Philox4x32-10 is keyed by effect/channel/sublayer/pixel/draw/seed. This is a
// portable counter stream, not NumPy's stream. Spatial filtering is deliberately
// kept in filters.wgsl and sequenced by the Rust differential harness.

struct StochasticParams {
    width: u32,
    height: u32,
    operation: u32,
    mode: u32,

    seed_lo: u32,
    seed_hi: u32,
    channel: u32,
    sublayer: u32,

    point_count: u32,
    n_sub_layers: u32,
    positive_film: u32,
    flags: u32,

    pixel_size_um: f32,
    particle_area_um2: f32,
    dye_blur: f32,
    micro_band_cell0: f32,

    grain_blur: f32,
    micro_band_cell1: f32,
    scalar_a: f32,
    scalar_b: f32,

    micro_band_amp0: f32,
    micro_band_amp1: f32,
    micro_variance: f32,
    micro_log_sigma: f32,

    micro_inv_std: f32,
    micro_pad0: f32,
    micro_pad1: f32,
    micro_pad2: f32,

    density_min: vec4<f32>,
    density_max: vec4<f32>,
    particle_scale: vec4<f32>,
    particle_scale_layers: vec4<f32>,
    uniformity: vec4<f32>,
    illuminant_xyz: vec4<f32>,
    density_max_layers: array<vec4<f32>, 3>,
    distribution: u32,
    watchdog: u32,
    statistics_padding: vec2<u32>,
};

@group(0) @binding(0) var<uniform> params: StochasticParams;
@group(0) @binding(1) var<storage, read> input: array<f32>;
@group(0) @binding(2) var<storage, read_write> work_a: array<f32>;
@group(0) @binding(3) var<storage, read_write> work_b: array<f32>;
@group(0) @binding(4) var<storage, read_write> accumulated: array<f32>;
@group(0) @binding(5) var<storage, read_write> output: array<f32>;
// Four scalars per point/channel: interpolation axis and three sublayer values.
@group(0) @binding(6) var<storage, read> curves: array<f32>;

const OP_RNG: u32 = 0u;
const OP_NORMAL: u32 = 1u;
const OP_LOGNORMAL: u32 = 2u;
const OP_POISSON: u32 = 3u;
const OP_BINOMIAL: u32 = 4u;
const OP_SINGLE_GRAIN: u32 = 5u;
const OP_LAYER_GENERATE: u32 = 6u;
const OP_LAYER_ACCUMULATE: u32 = 7u;
const OP_MICRO: u32 = 8u;
const OP_LAYER_FINISH: u32 = 9u;
const OP_GLARE_FIELD: u32 = 10u;
const OP_GLARE_ADD: u32 = 11u;
const OP_COPY: u32 = 12u;
const OP_CLEAR: u32 = 13u;
const OP_VALIDATE: u32 = 14u;

const EFFECT_TEST_RNG: u32 = 0x54455354u;
const EFFECT_TEST_NORMAL: u32 = 0x4e4f524du;
const EFFECT_TEST_LOGNORMAL: u32 = 0x4c4f474eu;
const EFFECT_GRAIN_POISSON: u32 = 0x4752504fu;
const EFFECT_GRAIN_BINOMIAL_DIRECT: u32 = 0x47524244u;
const EFFECT_GRAIN_BINOMIAL_NORMAL: u32 = 0x4752424eu;
const EFFECT_GRAIN_BINOMIAL_INVERSION: u32 = 0x47524249u;
const EFFECT_MICRO: u32 = 0x4d494352u;
const EFFECT_GLARE: u32 = 0x474c4152u;
const EFFECT_GRAIN_BINOMIAL: u32 = 0x4c475042u;
const EFFECT_BETA: u32 = 0x42455441u;
const EFFECT_SEED_GAMMA: u32 = 0x53454544u;

const MAX_EXACT_N: u32 = 16777215u;
const MAX_LAMBDA: f32 = 16777215.0;
const MIN_SHAPE: f32 = 0.000001;
const MAX_SHAPE: f32 = 1000000.0;

const TWO_PI: f32 = 6.2831853071795864769;
const INV_2_24: f32 = 0.000000059604644775390625;

fn effect_for_test(flag: u32) -> u32 {
    if (flag == 1u) {
        return EFFECT_MICRO;
    }
    if (flag == 2u) {
        return EFFECT_GLARE;
    }
    if (flag == 3u) {
        return EFFECT_GRAIN_POISSON;
    }
    return EFFECT_TEST_RNG;
}

// Return (high, low) halves of a full 32x32->64 product without integer64.
fn mulhilo(a: u32, b: u32) -> vec2<u32> {
    let a0 = a & 0xffffu;
    let a1 = a >> 16u;
    let b0 = b & 0xffffu;
    let b1 = b >> 16u;
    let p0 = a0 * b0;
    let p1 = a0 * b1;
    let p2 = a1 * b0;
    let p3 = a1 * b1;
    let middle = (p0 >> 16u) + (p1 & 0xffffu) + (p2 & 0xffffu);
    let high = p3 + (p1 >> 16u) + (p2 >> 16u) + (middle >> 16u);
    let low = (middle << 16u) | (p0 & 0xffffu);
    return vec2<u32>(high, low);
}

fn philox4x32_10(counter_in: vec4<u32>, key_in: vec2<u32>) -> vec4<u32> {
    var counter = counter_in;
    var key = key_in;
    for (var round = 0u; round < 10u; round += 1u) {
        let product0 = mulhilo(0xd2511f53u, counter.x);
        let product1 = mulhilo(0xcd9e8d57u, counter.z);
        counter = vec4<u32>(
            product1.x ^ counter.y ^ key.x,
            product1.y,
            product0.x ^ counter.w ^ key.y,
            product0.y,
        );
        key += vec2<u32>(0x9e3779b9u, 0xbb67ae85u);
    }
    return counter;
}

fn random_u32(
    effect: u32,
    channel: u32,
    sublayer: u32,
    pixel: u32,
    draw: u32,
) -> u32 {
    // One Philox block supplies four consecutively numbered draws. Channel and
    // sublayer have explicit, non-overlapping fields; effect has an entire word.
    let coordinates = ((channel & 0xffffu) << 16u) | ((sublayer & 0xffffu));
    let counter = vec4<u32>(effect, coordinates, pixel, draw >> 2u);
    let block = philox4x32_10(counter, vec2<u32>(params.seed_lo, params.seed_hi));
    return block[draw & 3u];
}

fn uniform_open(
    effect: u32,
    channel: u32,
    sublayer: u32,
    pixel: u32,
    draw: u32,
) -> f32 {
    // Exactly 24 random bits plus one half-ulp. Both 0 and 1 are excluded, so
    // logarithms and inverse CDF recurrences never receive invalid endpoints.
    let integer = random_u32(effect, channel, sublayer, pixel, draw) >> 8u;
    return (f32(integer) + 0.5) * INV_2_24;
}

fn normal_draw(
    effect: u32,
    channel: u32,
    sublayer: u32,
    pixel: u32,
    draw: u32,
) -> f32 {
    let u1 = uniform_open(effect, channel, sublayer, pixel, draw);
    let u2 = uniform_open(effect, channel, sublayer, pixel, draw + 1u);
    return sqrt(-2.0 * log(u1)) * cos(TWO_PI * u2);
}

fn lognormal_from_mean_std(
    effect: u32,
    channel: u32,
    sublayer: u32,
    pixel: u32,
    mean: f32,
    deviation: f32,
) -> f32 {
    var mu = 0.0;
    var sigma2 = 0.0;
    if (mean > 0.0) {
        sigma2 = log(1.0 + (deviation * deviation) / (mean * mean));
        mu = log(mean) - 0.5 * sigma2;
    }
    // This includes the reference's m<=0 -> exp(0)=1 behavior and its tiny-sigma
    // fast_lognormal branch. Non-positive means are not used by grain or glare.
    if (sigma2 < 1.0e-12) {
        return exp(mu);
    }
    return exp(mu + sqrt(sigma2) * normal_draw(effect, channel, sublayer, pixel, 0u));
}

fn fast_poisson(lambda: f32, channel: u32, sublayer: u32, pixel: u32) -> u32 {
    if (lambda <= 0.0) {
        return 0u;
    }
    if (lambda < 30.0) {
        let limit = exp(-lambda);
        var product = 1.0;
        var k = 0u;
        var draw = 0u;
        // Exact Numba Knuth branch: no fixed iteration cap and no pseudo-Poisson
        // fallback. Every trial has its own deterministic counter draw.
        loop {
            if (product <= limit) {
                break;
            }
            product *= uniform_open(
                EFFECT_GRAIN_POISSON, channel, sublayer, pixel, draw,
            );
            draw += 1u;
            k += 1u;
        }
        return k - 1u;
    }
    // The requested *fast* model deliberately uses its normal approximation at
    // and above lambda=30, including its non-negative rounding semantics.
    let z = normal_draw(EFFECT_GRAIN_POISSON, channel, sublayer, pixel, 0u);
    return u32(round(max(0.0, lambda + sqrt(lambda) * z)));
}

fn fast_binomial(n: u32, probability: f32, channel: u32, sublayer: u32, pixel: u32) -> u32 {
    if (probability <= 0.0) {
        return 0u;
    }
    if (probability >= 1.0) {
        return n;
    }
    if (n < 25u) {
        var count = 0u;
        for (var trial = 0u; trial < n; trial += 1u) {
            if (uniform_open(
                EFFECT_GRAIN_BINOMIAL_DIRECT, channel, sublayer, pixel, trial,
            ) < probability) {
                count += 1u;
            }
        }
        return count;
    }
    let nf = f32(n);
    let mean = nf * probability;
    let variance = mean * (1.0 - probability);
    if (variance > 10.0) {
        let z = normal_draw(EFFECT_GRAIN_BINOMIAL_NORMAL, channel, sublayer, pixel, 0u);
        return u32(round(clamp(mean + sqrt(variance) * z, 0.0, nf)));
    }

    let uniform = uniform_open(EFFECT_GRAIN_BINOMIAL_INVERSION, channel, sublayer, pixel, 0u);
    var cdf = 0.0;
    var probability_k = exp(nf * log(1.0 - probability));
    var k = 0u;
    // Literal finite n+1 inversion domain, not a capped approximation. The
    // recurrence is the fast reference recurrence for its n>=25,var<=10 branch.
    loop {
        if (!(cdf < uniform && k <= n)) {
            break;
        }
        cdf += probability_k;
        if (k < n) {
            probability_k *= ((nf - f32(k)) / (f32(k) + 1.0))
                * (probability / (1.0 - probability));
        }
        k += 1u;
    }
    return k - 1u;
}

fn particle_density(
    density: f32,
    density_max: f32,
    particles_per_pixel: f32,
    grain_uniformity: f32,
    channel: u32,
    sublayer: u32,
    pixel: u32,
) -> f32 {
    if (params.distribution == 1u) {
      return legacy_poisson_binomial_grain(
        density / density_max, particles_per_pixel, grain_uniformity, density_max, channel, pixel,
      );
    }
    if (params.distribution == 2u) {
      return gamma_beta_grain(
        density / density_max, particles_per_pixel, grain_uniformity, density_max, channel, pixel,
      );
    }
    let probability = clamp(density / density_max, 1.0e-6, 1.0 - 1.0e-6);
    let od_particle = density_max / particles_per_pixel;
    let saturation = 1.0 - probability * grain_uniformity * (1.0 - 1.0e-6);
    let seeds = fast_poisson(particles_per_pixel / saturation, channel, sublayer, pixel);
    let developed = fast_binomial(seeds, probability, channel, sublayer, pixel);
    return f32(developed) * od_particle * saturation;
}

fn interp_sublayer(pixel: u32, channel: u32, sublayer: u32) -> f32 {
    let density = input[pixel * 3u + channel];
    let x = select(density, -density, params.positive_film != 0u);
    let first_base = channel * 4u;
    let last_base = ((params.point_count - 1u) * 3u + channel) * 4u;
    let first_axis = select(curves[first_base], -curves[first_base], params.positive_film != 0u);
    if (x <= first_axis) {
        return curves[first_base + 1u + sublayer];
    }
    let last_axis = select(curves[last_base], -curves[last_base], params.positive_film != 0u);
    if (x >= last_axis) {
        return curves[last_base + 1u + sublayer];
    }

    // Right-biased interval selection matches fast_interp/interp_value.
    for (var point = 1u; point < params.point_count; point += 1u) {
        let high_base = (point * 3u + channel) * 4u;
        let high_axis = select(curves[high_base], -curves[high_base], params.positive_film != 0u);
        if (x <= high_axis) {
            let low_base = ((point - 1u) * 3u + channel) * 4u;
            let low_axis = select(curves[low_base], -curves[low_base], params.positive_film != 0u);
            let fraction = select(0.0, (x - low_axis) / (high_axis - low_axis), high_axis != low_axis);
            let low_value = curves[low_base + 1u + sublayer];
            let high_value = curves[high_base + 1u + sublayer];
            return low_value + fraction * (high_value - low_value);
        }
    }
    return curves[last_base + 1u + sublayer];
}

// One shared scalar physical-band Microstructure field. Lattice cells use the
// full-frame sample; the unified Reference admits no crop/upscale, so this is
// the absolute film coordinate.
fn micro_cell_normal(ix: i32, iy: i32, band: u32) -> f32 {
    let key = (bitcast<u32>(ix) * 0x9E3779B1u)
        ^ (bitcast<u32>(iy) * 0x85EBCA77u)
        ^ (band * 0x27D4EB2Du);
    return normal_draw(EFFECT_MICRO, band, 0u, key, 0u);
}

fn micro_value_noise(x_um: f32, y_um: f32, cell_um: f32, band: u32) -> f32 {
    let cx = x_um / cell_um;
    let cy = y_um / cell_um;
    let ix = i32(floor(cx));
    let iy = i32(floor(cy));
    let fx = cx - f32(ix);
    let fy = cy - f32(iy);
    let n00 = micro_cell_normal(ix, iy, band);
    let n10 = micro_cell_normal(ix + 1, iy, band);
    let n01 = micro_cell_normal(ix, iy + 1, band);
    let n11 = micro_cell_normal(ix + 1, iy + 1, band);
    let top = n00 + fx * (n10 - n00);
    let bottom = n01 + fx * (n11 - n01);
    return top + fy * (bottom - top);
}

fn micro_factor(gid: vec3<u32>) -> f32 {
    if (!(params.micro_variance > 0.0)) {
        return 1.0;
    }
    let x_um = (f32(gid.x) + 0.5) * params.pixel_size_um;
    let y_um = (f32(gid.y) + 0.5) * params.pixel_size_um;
    var z = params.micro_band_amp0 * micro_value_noise(x_um, y_um, params.micro_band_cell0, 0u);
    z += params.micro_band_amp1 * micro_value_noise(x_um, y_um, params.micro_band_cell1, 1u);
    let log_sigma = params.micro_log_sigma;
    return exp(-0.5 * log_sigma * log_sigma + log_sigma * params.micro_inv_std * z);
}

fn write_rgb(index: u32, value: vec3<f32>) {
    output[index * 3u] = value.x;
    output[index * 3u + 1u] = value.y;
    output[index * 3u + 2u] = value.z;
}

fn diagnose_nonfinite(value: f32) {
    if (!(value == value && abs(value) <= 3.402823466e38)) {
        // Final producers bind the semantically unused work plane to the tiny
        // frame diagnostics resource. flags=1 selects work_b as live data;
        // flags=0 selects work_a, so the other plane is always private status.
        if (params.flags != 0u) {
            work_a[0] = 1.0;
        } else {
            work_b[0] = 1.0;
        }
    }
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.width || gid.y >= params.height) {
        return;
    }
    let pixel = gid.y * params.width + gid.x;
    let base = pixel * 3u;

    if (params.operation == OP_RNG) {
        let effect = effect_for_test(params.flags);
        write_rgb(pixel, vec3<f32>(
            bitcast<f32>(random_u32(effect, 0u, params.sublayer, pixel, params.mode)),
            bitcast<f32>(random_u32(effect, 1u, params.sublayer, pixel, params.mode)),
            bitcast<f32>(random_u32(effect, 2u, params.sublayer, pixel, params.mode)),
        ));
        return;
    }

    if (params.operation == OP_NORMAL) {
        write_rgb(pixel, vec3<f32>(
            params.scalar_a + params.scalar_b * normal_draw(EFFECT_TEST_NORMAL, 0u, params.sublayer, pixel, 0u),
            params.scalar_a + params.scalar_b * normal_draw(EFFECT_TEST_NORMAL, 1u, params.sublayer, pixel, 0u),
            params.scalar_a + params.scalar_b * normal_draw(EFFECT_TEST_NORMAL, 2u, params.sublayer, pixel, 0u),
        ));
        return;
    }

    if (params.operation == OP_LOGNORMAL) {
        write_rgb(pixel, vec3<f32>(
            lognormal_from_mean_std(EFFECT_TEST_LOGNORMAL, 0u, params.sublayer, pixel, params.scalar_a, params.scalar_b),
            lognormal_from_mean_std(EFFECT_TEST_LOGNORMAL, 1u, params.sublayer, pixel, params.scalar_a, params.scalar_b),
            lognormal_from_mean_std(EFFECT_TEST_LOGNORMAL, 2u, params.sublayer, pixel, params.scalar_a, params.scalar_b),
        ));
        return;
    }

    if (params.operation == OP_POISSON) {
        write_rgb(pixel, vec3<f32>(
            f32(fast_poisson(params.scalar_a, 0u, params.sublayer, pixel)),
            f32(fast_poisson(params.scalar_a, 1u, params.sublayer, pixel)),
            f32(fast_poisson(params.scalar_a, 2u, params.sublayer, pixel)),
        ));
        return;
    }

    if (params.operation == OP_BINOMIAL) {
        let n = u32(max(params.scalar_a, 0.0));
        write_rgb(pixel, vec3<f32>(
            f32(fast_binomial(n, params.scalar_b, 0u, params.sublayer, pixel)),
            f32(fast_binomial(n, params.scalar_b, 1u, params.sublayer, pixel)),
            f32(fast_binomial(n, params.scalar_b, 2u, params.sublayer, pixel)),
        ));
        return;
    }

    if (params.operation == OP_SINGLE_GRAIN) {
        let repetitions = max(params.n_sub_layers, 1u);
        for (var channel = 0u; channel < 3u; channel += 1u) {
            let particles = (params.pixel_size_um * params.pixel_size_um)
                / (params.particle_area_um2 * params.particle_scale[channel])
                / f32(repetitions);
            let density = input[base + channel] + params.density_min[channel];
            var sum = 0.0;
            for (var sublayer = 0u; sublayer < repetitions; sublayer += 1u) {
                sum += particle_density(
                    density,
                    params.density_max[channel],
                    particles,
                    params.uniformity[channel],
                    channel,
                    sublayer,
                    pixel,
                );
            }
            let result = sum / f32(repetitions) - params.density_min[channel];
            output[base + channel] = result;
            diagnose_nonfinite(result);
        }
        return;
    }

    if (params.operation == OP_LAYER_GENERATE) {
        let channel = params.channel;
        let sublayer = params.sublayer;
        var total_max = 0.0;
        for (var layer = 0u; layer < 3u; layer += 1u) {
            total_max += params.density_max_layers[layer][channel];
        }
        let fraction = params.density_max_layers[sublayer][channel] / total_max;
        let minimum = fraction * params.density_min[channel];
        let maximum = params.density_max_layers[sublayer][channel] + minimum;
        let particles = params.pixel_size_um * params.pixel_size_um * fraction
            / (params.particle_area_um2 * params.particle_scale[channel]
                * params.particle_scale_layers[sublayer]);
        let density = interp_sublayer(pixel, channel, sublayer) + minimum;
        let value = particle_density(
            density, maximum, particles, params.uniformity[channel], channel, sublayer, pixel,
        );
        if (params.flags != 0u) {
            // No dye filter follows this generation. Accumulate in the same
            // channel/sublayer order without a full-frame temporary round trip.
            accumulated[base + channel] += value;
        } else {
            // A scalar plane replicated to RGB lets the exact three-channel
            // filter be reused without inventing a second spatial implementation.
            work_a[base] = value;
            work_a[base + 1u] = value;
            work_a[base + 2u] = value;
        }
        return;
    }

    if (params.operation == OP_LAYER_ACCUMULATE) {
        let source = select(work_a[base], work_b[base], params.flags != 0u);
        accumulated[base + params.channel] += source;
        return;
    }

    if (params.operation == OP_MICRO) {
        let value = micro_factor(gid);
        work_a[base] = value;
        work_a[base + 1u] = value;
        work_a[base + 2u] = value;
        return;
    }

    if (params.operation == OP_LAYER_FINISH) {
        let micro_enabled = params.micro_variance > 0.0;
        for (var channel = 0u; channel < 3u; channel += 1u) {
            var value = accumulated[base + channel];
            if (micro_enabled) {
                value *= work_a[base + channel];
            }
            let result = value - params.density_min[channel];
            output[base + channel] = result;
            diagnose_nonfinite(result);
        }
        return;
    }

    if (params.operation == OP_GLARE_FIELD) {
        // Deliberately one scalar draw for all three RGB/XYZ components.
        let value = lognormal_from_mean_std(
            EFFECT_GLARE, 0u, 0u, pixel, params.scalar_a, params.scalar_b * params.scalar_a,
        );
        work_a[base] = value;
        work_a[base + 1u] = value;
        work_a[base + 2u] = value;
        return;
    }

    if (params.operation == OP_GLARE_ADD) {
        for (var channel = 0u; channel < 3u; channel += 1u) {
            // Glare percent is divided only after spatial filtering, matching
            // add_glare: amount * illuminant_xyz while still in XYZ.
            var field = 0.0;
            if (params.flags != 0u) {
                field = work_b[base + channel];
            } else {
                field = work_a[base + channel];
            }
            let amount = field / 100.0;
            let result = input[base + channel] + amount * params.illuminant_xyz[channel];
            output[base + channel] = result;
            diagnose_nonfinite(result);
        }
        return;
    }

    if (params.operation == OP_VALIDATE) {
        // Every invocation writes the same failure value only when its input
        // is non-finite. Later log/spectral stages cannot conceal this error.
        for (var channel = 0u; channel < 3u; channel += 1u) {
            let value = input[base + channel];
            if (!(value == value && abs(value) <= 3.402823466e38)) {
                work_a[0] = 1.0;
            }
        }
        return;
    }

    if (params.operation == OP_CLEAR) {
        accumulated[base] = 0.0;
        accumulated[base + 1u] = 0.0;
        accumulated[base + 2u] = 0.0;
        return;
    }

    if (params.operation == OP_COPY) {
        write_rgb(pixel, vec3<f32>(input[base], input[base + 1u], input[base + 2u]));
    }
}
