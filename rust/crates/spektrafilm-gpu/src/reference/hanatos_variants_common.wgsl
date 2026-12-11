// GPU-side Hanatos adaptation variants: erf4/logiflex8 windows, optional
// spectral-domain Gaussian filtering, and direct/warped degree-4 surfaces.

struct HanatosVariantBuildParams {
    size: u32,
    bands: u32,
    apply_window: u32,
    window_model: u32, // 0 = erf4, 1 = logiflex8
    surface_model: u32, // 0 = off, 1 = poly4, 2 = poly4_warp_xy
    blur_radius: u32,
    _reserved: vec2<u32>,
    window_uv: vec4<f32>, // c_uv, sigma_uv, c_ir, sigma_ir
    window_flex: vec4<f32>, // c_uv_b, c_ir_r, nu_uv, nu_ir
    surface_center: vec4<f32>, // center TC xy, reference illuminant xy
    blur: vec4<f32>, // sigma in source-table band units (5 nm here)
    // Three channel-major rows of 15 polynomial coefficients plus warp alpha.
    surface_coefficients: array<vec4<f32>, 12>,
};

@group(0) @binding(0) var<uniform> params: HanatosVariantBuildParams;

const HANATOS_VARIANT_SQRT_2: f32 = 1.4142135623730951;
const HANATOS_VARIANT_SQRT_2PI: f32 = 2.5066282746310002;
const HANATOS_VARIANT_LN_2: f32 = 0.6931471805599453;

fn hanatos_variant_tri2quad(tc: vec2<f32>) -> vec2<f32> {
    let one_x = 1.0 - tc.x;
    let y = tc.y / max(one_x, 1e-10);
    return vec2<f32>(clamp(one_x * one_x, 0.0, 1.0), clamp(y, 0.0, 1.0));
}

fn hanatos_variant_quad2tri(tc: vec2<f32>) -> vec2<f32> {
    let root = sqrt(tc.x);
    return vec2<f32>(1.0 - root, tc.y * root);
}

// Same approximation as the established Hanatos erf4 implementation.
fn hanatos_variant_erf(value: f32) -> f32 {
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

// Stable 1-exp(-x), including the small-nu limit of locked logistic tails.
fn hanatos_variant_one_minus_exp_neg(x: f32) -> f32 {
    if (abs(x) < 1e-3) {
        return x * (1.0 - x * (0.5 - x * (1.0 / 6.0 - x / 24.0)));
    }
    return 1.0 - exp(-x);
}

fn hanatos_variant_expm1(x: f32) -> f32 {
    if (abs(x) < 1e-3) {
        return x * (1.0 + x * (0.5 + x * (1.0 / 6.0 + x / 24.0)));
    }
    return exp(x) - 1.0;
}

fn hanatos_variant_locked_logistic(
    wavelength: f32,
    mu: f32,
    sigma: f32,
    nu_input: f32,
) -> f32 {
    let nu = max(nu_input, 1e-5);
    let slope = 1.0 / (sigma * HANATOS_VARIANT_SQRT_2PI);
    let nu_log2 = nu * HANATOS_VARIANT_LN_2;
    let k = 2.0 * nu * slope / hanatos_variant_one_minus_exp_neg(nu_log2);
    let exponent = clamp(-k * (wavelength - mu), -500.0, 500.0);
    var log_q = 0.0;
    if (nu_log2 > 50.0) {
        log_q = nu_log2 + log(1.0 - exp(-nu_log2));
    } else {
        log_q = log(hanatos_variant_one_minus_exp_neg(nu_log2));
    }
    let z = log_q + exponent;
    if (abs(z) < 50.0 && abs(nu_log2) < 80.0 && abs(exponent) < 80.0) {
        // Evaluate 1 + (2^nu-1) exp(exponent) directly. Besides avoiding a
        // redundant log/exp round trip, expm1 preserves the small-nu lock.
        let q = hanatos_variant_expm1(nu_log2);
        return pow(1.0 + q * exp(exponent), -1.0 / nu);
    }
    let m = max(0.0, z);
    let log_denom = m + log(exp(-m) + exp(z - m));
    return exp(-log_denom / nu);
}

fn hanatos_variant_window(band: u32, channel: u32) -> f32 {
    let wavelength = 380.0 + 5.0 * f32(band);
    if (params.window_model == 1u) {
        var c_uv = params.window_uv.x;
        var c_ir = params.window_uv.z;
        if (channel == 2u) {
            c_uv = params.window_flex.x;
        }
        if (channel == 0u) {
            c_ir = params.window_flex.y;
        }
        let edge_uv = hanatos_variant_locked_logistic(
            wavelength, c_uv, params.window_uv.y, params.window_flex.z,
        );
        let edge_ir = 1.0 - hanatos_variant_locked_logistic(
            wavelength, c_ir, params.window_uv.w, params.window_flex.w,
        );
        return edge_uv * edge_ir;
    }
    // model 0 is decoded by Rust before shader creation. Unknown model IDs are
    // rejected there rather than falling through to this erf4 implementation.
    let edge_uv = 0.5 * (1.0 + hanatos_variant_erf(
        (wavelength - params.window_uv.x) / (params.window_uv.y * HANATOS_VARIANT_SQRT_2),
    ));
    let edge_ir = 0.5 * (1.0 - hanatos_variant_erf(
        (wavelength - params.window_uv.z) / (params.window_uv.w * HANATOS_VARIANT_SQRT_2),
    ));
    return edge_uv * edge_ir;
}

fn hanatos_variant_surface_coefficient(channel: u32, index: u32) -> f32 {
    let flat = channel * 16u + index;
    return params.surface_coefficients[flat / 4u][flat % 4u];
}

fn hanatos_variant_poly4(tc: vec2<f32>, channel: u32) -> f32 {
    let delta = tc - params.surface_center.xy;
    let x = delta.x;
    let y = delta.y;
    let x2 = x * x;
    let y2 = y * y;
    let xy = x * y;
    let x3 = x2 * x;
    let y3 = y2 * y;
    return hanatos_variant_surface_coefficient(channel, 1u) * x
        + hanatos_variant_surface_coefficient(channel, 2u) * y
        + hanatos_variant_surface_coefficient(channel, 3u) * x2
        + hanatos_variant_surface_coefficient(channel, 4u) * y2
        + hanatos_variant_surface_coefficient(channel, 5u) * xy
        + hanatos_variant_surface_coefficient(channel, 6u) * x3
        + hanatos_variant_surface_coefficient(channel, 7u) * y3
        + hanatos_variant_surface_coefficient(channel, 8u) * (x2 * y)
        + hanatos_variant_surface_coefficient(channel, 9u) * (x * y2)
        + hanatos_variant_surface_coefficient(channel, 10u) * (x2 * x2)
        + hanatos_variant_surface_coefficient(channel, 11u) * (y2 * y2)
        + hanatos_variant_surface_coefficient(channel, 12u) * (x3 * y)
        + hanatos_variant_surface_coefficient(channel, 13u) * (x2 * y2)
        + hanatos_variant_surface_coefficient(channel, 14u) * (x * y3);
}

fn hanatos_variant_surface(tc: vec2<f32>, channel: u32) -> f32 {
    var surface_tc = tc;
    if (params.surface_model == 2u) {
        // This is the active Python helper's xy radial Mobius warp followed by
        // tri2quad, not the unwarped Rust poly4-only fallback.
        let xy = hanatos_variant_quad2tri(tc);
        let reference_xy = params.surface_center.zw;
        let delta = xy - reference_xy;
        let distance = length(delta);
        let alpha = hanatos_variant_surface_coefficient(channel, 15u);
        let warped_xy = reference_xy + delta / (1.0 + alpha * distance);
        surface_tc = hanatos_variant_tri2quad(warped_xy);
    }
    let raw = hanatos_variant_poly4(surface_tc, channel);
    return raw / sqrt(1.0 + (raw / 2.0) * (raw / 2.0));
}

// scipy.ndimage's default half-sample-symmetric `reflect`, matching the
// recursive CPU reference. This is spectral-axis reflection, never xy padding.
fn hanatos_variant_reflect_band(index_input: i32, count: i32) -> u32 {
    if (count <= 1) {
        return 0u;
    }
    var index = index_input;
    loop {
        if (index >= 0 && index < count) {
            return u32(index);
        }
        if (index < 0) {
            index = -index - 1;
        } else {
            index = 2 * count - 1 - index;
        }
    }
    return 0u;
}
