// CAM16-UCS forward/inverse colour appearance transforms.
// All viewing-context state and RGB/XYZ matrices reside in this immutable profile.

struct Cam16Params {
    width: u32,
    height: u32,
    _reserved0: u32,
    _reserved1: u32,
    rgb_to_xyz: mat3x3<f32>,
    xyz_to_rgb: mat3x3<f32>,
    matrix16: mat3x3<f32>,
    inverse16: mat3x3<f32>,
    d_rgb: vec4<f32>,
    // F_L, n, N_bb, N_cb.
    view0: vec4<f32>,
    // A_w, c, z, N_c.
    view1: vec4<f32>,
    // F_L^0.25, (1.64 - 0.29^n)^0.73, C1, C2.
    view2: vec4<f32>,
    knee: vec4<f32>,
    // Lightness knee in xyz; w enables it.
    lightness: vec4<f32>,
    // J' table minimum/maximum, chroma upper bound, white J'.
    domain: vec4<f32>,
};

@group(0) @binding(0) var<uniform> params: Cam16Params;

const CAM16_PI: f32 = 3.14159265358979323846;
const CAM16_EPSILON: f32 = 2.220446049250313e-16;

fn cam16_signed_pow(value: f32, exponent: f32) -> f32 {
    return sign(value) * pow(abs(value), exponent);
}

fn cam16_hue_degrees(a: f32, b: f32) -> f32 {
    var hue = (atan2(b, a) * 180.0 / CAM16_PI) % 360.0;
    if (hue < 0.0) {
        hue = hue + 360.0;
    }
    return hue;
}

fn cam16_eccentricity(hue_degrees: f32) -> f32 {
    return cos(2.0 + hue_degrees * CAM16_PI / 180.0) * 0.25 + 0.95;
}

fn cam16_post_forward(rgb: vec3<f32>) -> vec3<f32> {
    let x = pow(params.view0.x * abs(rgb) / 100.0, vec3<f32>(0.42));
    return 400.0 * sign(rgb) * x / (vec3<f32>(27.13) + x) + vec3<f32>(0.1);
}

fn cam16_post_inverse(rgb: vec3<f32>) -> vec3<f32> {
    let value = rgb - vec3<f32>(0.1);
    let magnitude = pow(
        27.13 * abs(value) / (vec3<f32>(400.0) - abs(value)),
        vec3<f32>(1.0 / 0.42),
    );
    return sign(value) * (100.0 / params.view0.x) * magnitude;
}

fn cam16_achromatic(rgb: vec3<f32>) -> f32 {
    return (2.0 * rgb.x + rgb.y + rgb.z / 20.0 - 0.305) * params.view0.z;
}

fn cam16_xyz_to_jmh(xyz_unit: vec3<f32>) -> vec3<f32> {
    let rgb = params.matrix16 * (xyz_unit * 100.0);
    let rgb_c = rgb * params.d_rgb.xyz;
    let rgb_a = cam16_post_forward(rgb_c);
    let a = rgb_a.x - 12.0 * rgb_a.y / 11.0 + rgb_a.z / 11.0;
    let b = (rgb_a.x + rgb_a.y - 2.0 * rgb_a.z) / 9.0;
    let hue = cam16_hue_degrees(a, b);
    let eccentricity = cam16_eccentricity(hue);
    let achromatic = cam16_achromatic(rgb_a);
    let j = 100.0 * cam16_signed_pow(
        achromatic / params.view1.x,
        params.view1.y * params.view1.z,
    );
    let denominator = rgb_a.x + rgb_a.y + 21.0 * rgb_a.z / 20.0;
    let t = (50000.0 / 13.0) * params.view1.w * params.view0.w
        * (eccentricity * sqrt(a * a + b * b) / denominator);
    let chroma = cam16_signed_pow(t, 0.9)
        * cam16_signed_pow(j / 100.0, 0.5)
        * params.view2.y;
    let m = chroma * params.view2.x;
    return vec3<f32>(j, m, hue);
}

fn cam16_jmh_to_xyz(jmh: vec3<f32>) -> vec3<f32> {
    let j = jmh.x;
    let m = jmh.y;
    let hue = jmh.z;
    let chroma = m / params.view2.x;
    let j_safe = max(j, CAM16_EPSILON);
    let t = cam16_signed_pow(
        chroma / (sqrt(j_safe / 100.0) * params.view2.y),
        1.0 / 0.9,
    );
    let eccentricity = cam16_eccentricity(hue);
    let achromatic = params.view1.x * cam16_signed_pow(
        j / 100.0,
        1.0 / (params.view1.y * params.view1.z),
    );
    let p1 = (50000.0 / 13.0) * params.view1.w * params.view0.w * eccentricity / t;
    let p2 = achromatic / params.view0.z + 0.305;
    let p3 = 21.0 / 20.0;

    let hue_radians = hue * CAM16_PI / 180.0;
    let sin_hue = sin(hue_radians);
    let cos_hue = cos(hue_radians);
    var a = 0.0;
    var b = 0.0;
    if (abs(sin_hue) >= abs(cos_hue)) {
        let cos_sin = cos_hue / sin_hue;
        b = (p2 * (2.0 + p3) * (460.0 / 1403.0))
            / (p1 / sin_hue + (2.0 + p3) * (220.0 / 1403.0) * cos_sin
                - (27.0 / 1403.0) + p3 * (6300.0 / 1403.0));
        a = b * cos_sin;
    } else {
        let sin_cos = sin_hue / cos_hue;
        a = (p2 * (2.0 + p3) * (460.0 / 1403.0))
            / (p1 / cos_hue + (2.0 + p3) * (220.0 / 1403.0)
                - ((27.0 / 1403.0) - p3 * (6300.0 / 1403.0)) * sin_cos);
        b = a * sin_cos;
    }
    if (t == 0.0) {
        a = 0.0;
        b = 0.0;
    }
    let rgb_a = vec3<f32>(
        (460.0 * p2 + 451.0 * a + 288.0 * b) / 1403.0,
        (460.0 * p2 - 891.0 * a - 261.0 * b) / 1403.0,
        (460.0 * p2 - 220.0 * a - 6300.0 * b) / 1403.0,
    );
    let rgb_c = cam16_post_inverse(rgb_a);
    let rgb = rgb_c / params.d_rgb.xyz;
    return params.inverse16 * rgb / 100.0;
}

fn cam16_xyz_to_ucs(xyz: vec3<f32>) -> vec3<f32> {
    let jmh = cam16_xyz_to_jmh(xyz);
    let c1 = params.view2.z;
    let c2 = params.view2.w;
    let jp = (1.0 + 100.0 * c1) * jmh.x / (1.0 + c1 * jmh.x);
    let mp = log(1.0 + c2 * jmh.y) / c2;
    let hue_radians = jmh.z * CAM16_PI / 180.0;
    return vec3<f32>(jp, mp * cos(hue_radians), mp * sin(hue_radians));
}

fn cam16_ucs_to_xyz(jab: vec3<f32>) -> vec3<f32> {
    let c1 = params.view2.z;
    let c2 = params.view2.w;
    let jp = jab.x;
    let j = -jp / (c1 * jp - 1.0 - 100.0 * c1);
    let mp = sqrt(jab.y * jab.y + jab.z * jab.z);
    let hue = cam16_hue_degrees(jab.y, jab.z);
    let m = (exp(mp * c2) - 1.0) / c2;
    return cam16_jmh_to_xyz(vec3<f32>(j, m, hue));
}

fn cam16_reinhard(d: f32, threshold: f32, limit: f32, power: f32) -> f32 {
    if (d > threshold) {
        let scale = limit - threshold;
        let x = (d - threshold) / scale;
        return threshold + scale * x / pow(1.0 + pow(x, power), 1.0 / power);
    }
    return d;
}
