// Build Portra Endura's three-layer fitted print-density curves on the device.
// The active morph follows the CPU model exactly: stable center ordering selects
// the fast layer (middle and slow layers share the slow gain), channel gains
// narrow the corresponding sigmas, and a Gumbel/developer-exhaustion mix is
// re-centered by a deterministic root solve.

struct PrintingCurveParams {
    point_count: u32,
    layer_count: u32,
    morph_active: u32,
    positive: u32,
    gamma: vec4<f32>,          // overall, fast, slow, developer exhaustion
    channel_gamma: vec4<f32>,  // red, green, blue, unused
};

@group(0) @binding(0) var<uniform> params: PrintingCurveParams;
@group(0) @binding(1) var<storage, read> model_centers: array<f32>;
@group(0) @binding(2) var<storage, read> model_amplitudes: array<f32>;
@group(0) @binding(3) var<storage, read> model_sigmas: array<f32>;
@group(0) @binding(4) var<storage, read> model_log_exposure: array<f32>;
@group(0) @binding(5) var<storage, read_write> output_axes: array<f32>;
@group(0) @binding(6) var<storage, read_write> output_curves: array<f32>;

const PRINT_SQRT_2: f32 = 1.4142135623730951;
const SIGMA_FLOOR: f32 = 0.05;
const GUMBEL_LOCATION: f32 = 0.36651292058166435;
const GUMBEL_WIDTH: f32 = 0.8687311606361591;

// Abramowitz--Stegun 7.1.26, with absolute error below 1.5e-7.
fn printing_erf(value: f32) -> f32 {
    let negative = value < 0.0;
    let x = min(abs(value), 16.0);
    let t = 1.0 / (1.0 + 0.3275911 * x);
    let polynomial = (((((1.061405429 * t - 1.453152027) * t
        + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t);
    let magnitude = 1.0 - polynomial * exp(-x * x);
    if (negative) {
        return -magnitude;
    }
    return magnitude;
}

fn normal_cdf(z: f32) -> f32 {
    return 0.5 * (1.0 + printing_erf(z / PRINT_SQRT_2));
}

fn gumbel_matched_cdf(z: f32) -> f32 {
    return exp(-exp(-(z / GUMBEL_WIDTH + GUMBEL_LOCATION)));
}

fn layer_cdf(z_input: f32, gumbel_mix: f32) -> f32 {
    var z = z_input;
    if (params.positive != 0u) {
        z = -z;
    }
    let cdf = normal_cdf(z);
    if (gumbel_mix > 0.0) {
        return (1.0 - gumbel_mix) * cdf + gumbel_mix * gumbel_matched_cdf(z);
    }
    return cdf;
}

fn model_index(channel: u32, layer: u32) -> u32 {
    return channel * params.layer_count + layer;
}

// Reproduce sort_by(partial_cmp(...).unwrap_or(Equal)) for the finite, bundled
// three-layer models. Equal centers retain their original layer order.
fn speed_index(channel: u32, wanted_rank: u32) -> u32 {
    for (var candidate = 0u; candidate < params.layer_count; candidate += 1u) {
        var rank = 0u;
        let candidate_center = model_centers[model_index(channel, candidate)];
        for (var other = 0u; other < params.layer_count; other += 1u) {
            let other_center = model_centers[model_index(channel, other)];
            if (other_center < candidate_center
                || (other_center == candidate_center && other < candidate)) {
                rank += 1u;
            }
        }
        if (rank == wanted_rank) {
            return candidate;
        }
    }
    return 0u;
}

struct PrintLayers {
    centers: array<f32, 3>,
    amplitudes: array<f32, 3>,
    sigmas: array<f32, 3>,
};

fn evaluate_curve(
    x: f32,
    layers: PrintLayers,
    gumbel_mix: f32,
    center_offset: f32,
) -> f32 {
    var total = ds_value(0.0);
    for (var layer = 0u; layer < 3u; layer += 1u) {
        let z = (x - layers.centers[layer] - center_offset) / layers.sigmas[layer];
        let contribution = layers.amplitudes[layer] * layer_cdf(z, gumbel_mix);
        total = ds_add(total, ds_value(contribution));
    }
    return total.hi;
}

fn residual_at_zero(
    offset: f32,
    target_value: f32,
    layers: PrintLayers,
    gumbel_mix: f32,
) -> f32 {
    return evaluate_curve(0.0, layers, gumbel_mix, offset) - target_value;
}

fn developer_exhaustion_center_offset(layers: PrintLayers, gumbel_mix: f32) -> f32 {
    if (gumbel_mix == 0.0) {
        return 0.0;
    }
    let target_value = evaluate_curve(0.0, layers, 0.0, 0.0);
    let zero_residual = residual_at_zero(0.0, target_value, layers, gumbel_mix);
    if (abs(zero_residual) <= 1e-12) {
        return 0.0;
    }

    var lo = -0.25;
    var hi = 0.25;
    var r_lo = residual_at_zero(lo, target_value, layers, gumbel_mix);
    var r_hi = residual_at_zero(hi, target_value, layers, gumbel_mix);
    for (var expansion = 0u; expansion < 12u; expansion += 1u) {
        if (r_lo == 0.0) {
            return lo;
        }
        if (r_hi == 0.0) {
            return hi;
        }
        if (r_lo * r_hi < 0.0) {
            var a = lo;
            var b = hi;
            var fa = r_lo;
            for (var iteration = 0u; iteration < 80u; iteration += 1u) {
                let midpoint = 0.5 * (a + b);
                let fm = residual_at_zero(midpoint, target_value, layers, gumbel_mix);
                if (fm == 0.0) {
                    return midpoint;
                }
                if (fa * fm < 0.0) {
                    b = midpoint;
                } else {
                    a = midpoint;
                    fa = fm;
                }
            }
            return 0.5 * (a + b);
        }
        lo *= 2.0;
        hi *= 2.0;
        r_lo = residual_at_zero(lo, target_value, layers, gumbel_mix);
        r_hi = residual_at_zero(hi, target_value, layers, gumbel_mix);
    }
    return 0.0;
}

@compute @workgroup_size(8, 8, 1)
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_index) thread_index: u32,
) {
    ds_thread_index = thread_index;
    let point = gid.x;
    let channel = gid.y;
    if (point >= params.point_count || channel >= 3u) {
        return;
    }

    let morph_enabled = params.morph_active != 0u;
    let fast = speed_index(channel, 0u);
    let channel_gain = params.channel_gamma[channel];
    var layers: PrintLayers;
    for (var layer = 0u; layer < 3u; layer += 1u) {
        let index = model_index(channel, layer);
        var gain = 1.0;
        if (morph_enabled) {
            gain = params.gamma.x * channel_gain * params.gamma.z;
            if (layer == fast) {
                gain = params.gamma.x * channel_gain * params.gamma.y;
            }
        }
        layers.centers[layer] = model_centers[index] / gain;
        layers.amplitudes[layer] = model_amplitudes[index];
        layers.sigmas[layer] = model_sigmas[index];
        if (morph_enabled) {
            layers.sigmas[layer] = max(layers.sigmas[layer] / gain, SIGMA_FLOOR);
        }
    }
    // Every non-fast layer deliberately uses gamma_factor_slow. This covers
    // both the selected middle and slow layers without changing their order.

    let exhaustion = select(0.0, params.gamma.w, morph_enabled);
    let offset = developer_exhaustion_center_offset(layers, exhaustion);
    let output = channel * params.point_count + point;
    output_axes[output] = model_log_exposure[point];
    output_curves[output] = evaluate_curve(
        model_log_exposure[point],
        layers,
        exhaustion,
        offset,
    );
}
