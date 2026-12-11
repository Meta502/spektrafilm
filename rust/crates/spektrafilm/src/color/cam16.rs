//! CAM16 / CAM16-UCS, matching `colour.appearance.cam16`.

use crate::color::{mat_inv, mat_vec, Mat3, Vec3};

pub const MATRIX_16: Mat3 = [
    [0.401288, 0.650173, -0.051461],
    [-0.250268, 1.204414, 0.045854],
    [-0.002079, 0.048952, 0.953127],
];

const C1: f64 = 0.007;
const C2: f64 = 0.0228;

const F_SURROUND: f64 = 1.0;
const C_SURROUND: f64 = 0.69;
const NC_SURROUND: f64 = 1.0;

#[inline]
fn signed_pow(v: f64, p: f64) -> f64 {
    if v < 0.0 {
        -((-v).powf(p))
    } else {
        v.powf(p)
    }
}

#[inline]
fn post_forward(rgb: Vec3, f_l: f64) -> Vec3 {
    let mut out = [0.0; 3];
    for i in 0..3 {
        let x = (f_l * rgb[i].abs() / 100.0).powf(0.42);
        out[i] = 400.0 * rgb[i].signum() * x / (27.13 + x) + 0.1;
    }
    out
}

#[inline]
fn post_inverse(rgb: Vec3, f_l: f64) -> Vec3 {
    let mut out = [0.0; 3];
    for i in 0..3 {
        let v = rgb[i] - 0.1;
        out[i] =
            v.signum() * 100.0 / f_l * ((27.13 * v.abs()) / (400.0 - v.abs())).powf(1.0 / 0.42);
    }
    out
}

#[inline]
fn achromatic(rgb: Vec3, n_bb: f64) -> f64 {
    (2.0 * rgb[0] + rgb[1] + rgb[2] / 20.0 - 0.305) * n_bb
}

#[inline]
fn eccentricity(h_deg: f64) -> f64 {
    (2.0 + h_deg * std::f64::consts::PI / 180.0).cos() * 0.25 + 0.95
}

#[inline]
fn hue_angle(a: f64, b: f64) -> f64 {
    let h = b.atan2(a).to_degrees() % 360.0;
    if h < 0.0 {
        h + 360.0
    } else {
        h
    }
}

#[derive(Clone, Debug)]
pub struct Cam16Context {
    pub xyz_w: Vec3,
    pub rgb_w: Vec3,
    pub d_rgb: Vec3,
    pub f_l: f64,
    pub n: f64,
    pub n_bb: f64,
    pub n_cb: f64,
    pub z: f64,
    pub a_w: f64,
    pub c: f64,
    pub nc: f64,
    pub l_a: f64,
    pub y_b: f64,
    pub inverse_16: Mat3,
}

impl Cam16Context {
    /// `xyz_w` is in the 0..1 domain used by the rest of the runtime.
    pub fn new(xyz_w_rel: Vec3, l_a: f64, y_b: f64) -> Self {
        let xyz_w = [
            xyz_w_rel[0] * 100.0,
            xyz_w_rel[1] * 100.0,
            xyz_w_rel[2] * 100.0,
        ];
        let y_w = xyz_w[1];
        let rgb_w = mat_vec(&MATRIX_16, &xyz_w);
        let d = (F_SURROUND * (1.0 - (1.0 / 3.6) * ((-l_a - 42.0) / 92.0).exp())).clamp(0.0, 1.0);
        let d_rgb = [
            d * y_w / rgb_w[0] + 1.0 - d,
            d * y_w / rgb_w[1] + 1.0 - d,
            d * y_w / rgb_w[2] + 1.0 - d,
        ];
        let rgb_wc = [
            d_rgb[0] * rgb_w[0],
            d_rgb[1] * rgb_w[1],
            d_rgb[2] * rgb_w[2],
        ];
        let n = y_b / y_w;
        let k = 1.0 / (5.0 * l_a + 1.0);
        let k4 = k.powi(4);
        let f_l = 0.2 * k4 * (5.0 * l_a) + 0.1 * (1.0 - k4).powi(2) * (5.0 * l_a).powf(1.0 / 3.0);
        let n_bb = 0.725 * (1.0 / n).powf(0.2);
        let n_cb = n_bb;
        let z = 1.48 + n.sqrt();
        let rgb_aw = post_forward(rgb_wc, f_l);
        let a_w = achromatic(rgb_aw, n_bb);
        Self {
            xyz_w,
            rgb_w,
            d_rgb,
            f_l,
            n,
            n_bb,
            n_cb,
            z,
            a_w,
            c: C_SURROUND,
            nc: NC_SURROUND,
            l_a,
            y_b,
            inverse_16: mat_inv(&MATRIX_16),
        }
    }

    pub fn xyz_to_jmh(&self, xyz: Vec3) -> (f64, f64, f64) {
        let xyz = [xyz[0] * 100.0, xyz[1] * 100.0, xyz[2] * 100.0];
        let rgb = mat_vec(&MATRIX_16, &xyz);
        let rgb_c = [
            self.d_rgb[0] * rgb[0],
            self.d_rgb[1] * rgb[1],
            self.d_rgb[2] * rgb[2],
        ];
        let rgb_a = post_forward(rgb_c, self.f_l);
        let a = rgb_a[0] - 12.0 * rgb_a[1] / 11.0 + rgb_a[2] / 11.0;
        let b = (rgb_a[0] + rgb_a[1] - 2.0 * rgb_a[2]) / 9.0;
        let h = hue_angle(a, b);
        let e_t = eccentricity(h);
        let aa = achromatic(rgb_a, self.n_bb);
        let j = 100.0 * signed_pow(aa / self.a_w, self.c * self.z);
        let t = ((50000.0 / 13.0) * self.nc * self.n_cb)
            * (e_t * (a * a + b * b).sqrt() / (rgb_a[0] + rgb_a[1] + 21.0 * rgb_a[2] / 20.0));
        let c = signed_pow(t, 0.9)
            * signed_pow(j / 100.0, 0.5)
            * signed_pow(1.64 - 0.29_f64.powf(self.n), 0.73);
        let m = c * self.f_l.powf(0.25);
        (j, m, h)
    }

    pub fn jmh_to_xyz(&self, j: f64, m: f64, h: f64) -> Vec3 {
        let c = m / self.f_l.powf(0.25);
        let j_safe = j.max(f64::EPSILON);
        let t = signed_pow(
            c / ((j_safe / 100.0).sqrt() * signed_pow(1.64 - 0.29_f64.powf(self.n), 0.73)),
            1.0 / 0.9,
        );
        let e_t = eccentricity(h);
        let aa = self.a_w * signed_pow(j / 100.0, 1.0 / (self.c * self.z));
        let p1 = (50000.0 / 13.0) * self.nc * self.n_cb * e_t / t;
        let p2 = aa / self.n_bb + 0.305;
        let p3 = 21.0 / 20.0;

        let hr = h.to_radians();
        let sin_hr = hr.sin();
        let cos_hr = hr.cos();
        let (a, b) = if sin_hr.abs() >= cos_hr.abs() {
            let cos_sin = cos_hr / sin_hr;
            let b = (p2 * (2.0 + p3) * (460.0 / 1403.0))
                / (p1 / sin_hr + (2.0 + p3) * (220.0 / 1403.0) * cos_sin - (27.0 / 1403.0)
                    + p3 * (6300.0 / 1403.0));
            (b * cos_sin, b)
        } else {
            let sin_cos = sin_hr / cos_hr;
            let a = (p2 * (2.0 + p3) * (460.0 / 1403.0))
                / (p1 / cos_hr + (2.0 + p3) * (220.0 / 1403.0)
                    - ((27.0 / 1403.0) - p3 * (6300.0 / 1403.0)) * sin_cos);
            (a, a * sin_cos)
        };
        let a = if t == 0.0 { 0.0 } else { a };
        let b = if t == 0.0 { 0.0 } else { b };
        let rgb_a = [
            (460.0 * p2 + 451.0 * a + 288.0 * b) / 1403.0,
            (460.0 * p2 - 891.0 * a - 261.0 * b) / 1403.0,
            (460.0 * p2 - 220.0 * a - 6300.0 * b) / 1403.0,
        ];
        let rgb_c = post_inverse(rgb_a, self.f_l);
        let rgb = [
            rgb_c[0] / self.d_rgb[0],
            rgb_c[1] / self.d_rgb[1],
            rgb_c[2] / self.d_rgb[2],
        ];
        let xyz = mat_vec(&self.inverse_16, &rgb);
        [xyz[0] / 100.0, xyz[1] / 100.0, xyz[2] / 100.0]
    }

    pub fn xyz_to_ucs(&self, xyz: Vec3) -> Vec3 {
        let (j, m, h) = self.xyz_to_jmh(xyz);
        jmh_to_ucs(j, m, h)
    }

    pub fn ucs_to_xyz(&self, jab: Vec3) -> Vec3 {
        let (j, m, h) = ucs_to_jmh(jab);
        self.jmh_to_xyz(j, m, h)
    }
}

pub fn jmh_to_ucs(j: f64, m: f64, h: f64) -> Vec3 {
    let jp = ((1.0 + 100.0 * C1) * j) / (1.0 + C1 * j);
    let mp = (1.0 / C2) * (1.0 + C2 * m).ln();
    let hr = h.to_radians();
    [jp, mp * hr.cos(), mp * hr.sin()]
}

pub fn ucs_to_jmh(jab: Vec3) -> (f64, f64, f64) {
    let jp = jab[0];
    let j = -jp / (C1 * jp - 1.0 - 100.0 * C1);
    let mp = (jab[1] * jab[1] + jab[2] * jab[2]).sqrt();
    let h = hue_angle(jab[1], jab[2]);
    let m = (mp * C2).exp_m1() / C2;
    (j, m, h)
}
