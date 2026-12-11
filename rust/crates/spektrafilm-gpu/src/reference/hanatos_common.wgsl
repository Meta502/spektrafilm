// Shared Hanatos setup parameters and the fitted adaptation functions.
// Only the stock erf4 window and direct poly4 surface are in this B1 slice.

struct HanatosBuildParams {
    size: u32,
    bands: u32,
    apply_window: u32,
    apply_surface: u32,
    window_uv: vec4<f32>,       // c_uv, sigma_uv, c_ir, sigma_ir
    surface_center: vec4<f32>,  // tri2quad(reference illuminant xy)
    // Three channel-major polynomials, fifteen coefficients per channel.
    // vec4 storage gives the required 16-byte uniform-array stride.
    surface_coefficients: array<vec4<f32>, 12>,
};

@group(0) @binding(0) var<uniform> params: HanatosBuildParams;

const HANATOS_SQRT_2: f32 = 1.4142135623730951;

// Abramowitz--Stegun 7.1.26. Its absolute error is below 1.5e-7, well
// below the f32 transport precision of the immutable source spectra.
fn hanatos_erf(value: f32) -> f32 {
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

fn hanatos_tri2quad(tc: vec2<f32>) -> vec2<f32> {
    let one_x = 1.0 - tc.x;
    let y = tc.y / max(one_x, 1e-10);
    return vec2<f32>(clamp(one_x * one_x, 0.0, 1.0), clamp(y, 0.0, 1.0));
}

fn hanatos_window(band: u32, window: vec4<f32>) -> f32 {
    let wavelength = 380.0 + 5.0 * f32(band);
    // The bundled stocks all use erf4. c0/sigma defaults are packed by Rust
    // for sparse profiles, exactly as eval_erf4_window does on the CPU.
    let edge_uv = 0.5 * (1.0 + hanatos_erf(
        (wavelength - window.x) / (window.y * HANATOS_SQRT_2),
    ));
    let edge_ir = 0.5 * (1.0 - hanatos_erf(
        (wavelength - window.z) / (window.w * HANATOS_SQRT_2),
    ));
    return edge_uv * edge_ir;
}

fn hanatos_surface_coefficient(channel: u32, index: u32) -> f32 {
    let flat = channel * 15u + index;
    return params.surface_coefficients[flat / 4u][flat % 4u];
}

fn hanatos_poly4(tc: vec2<f32>, center: vec2<f32>, channel: u32) -> f32 {
    let delta = tc - center;
    let x = delta.x;
    let y = delta.y;
    let x2 = x * x;
    let y2 = y * y;
    let xy = x * y;
    let x3 = x2 * x;
    let y3 = y2 * y;
    // Coefficient zero is deliberately omitted: the fitted surface has zero
    // correction at the reference illuminant.
    let raw = hanatos_surface_coefficient(channel, 1u) * x
        + hanatos_surface_coefficient(channel, 2u) * y
        + hanatos_surface_coefficient(channel, 3u) * x2
        + hanatos_surface_coefficient(channel, 4u) * y2
        + hanatos_surface_coefficient(channel, 5u) * xy
        + hanatos_surface_coefficient(channel, 6u) * x3
        + hanatos_surface_coefficient(channel, 7u) * y3
        + hanatos_surface_coefficient(channel, 8u) * (x2 * y)
        + hanatos_surface_coefficient(channel, 9u) * (x * y2)
        + hanatos_surface_coefficient(channel, 10u) * (x2 * x2)
        + hanatos_surface_coefficient(channel, 11u) * (y2 * y2)
        + hanatos_surface_coefficient(channel, 12u) * (x3 * y)
        + hanatos_surface_coefficient(channel, 13u) * (x2 * y2)
        + hanatos_surface_coefficient(channel, 14u) * (x * y3);
    return raw / sqrt(1.0 + (raw / 2.0) * (raw / 2.0));
}
