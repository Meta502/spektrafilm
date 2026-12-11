use crate::color::{mat_inv, mat_vec, Mat3, Vec3};

pub const XYZ_TO_LMS: Mat3 = [
    [0.41478972, 0.579999, 0.0146480],
    [-0.2015100, 1.120649, 0.0531008],
    [-0.0166008, 0.264800, 0.6684799],
];
pub const LMS_TO_XYZ: Mat3 = [
    [1.9242264357876067, -1.0047923125953657, 0.037651404030618],
    [
        0.35031676209499907,
        0.7264811939316552,
        -0.06538442294808501,
    ],
    [
        -0.09098281098284752,
        -0.3127282905230739,
        1.5227665613052603,
    ],
];
pub const LMS_P_TO_IZAZBZ: Mat3 = [
    [0.5, 0.5, 0.0],
    [3.524000, -4.066708, 0.542708],
    [0.199076, 1.096799, -1.295875],
];

const M1: f64 = 2610.0 / 4096.0 * (1.0 / 4.0);
const M2: f64 = 1.7 * 2523.0 / 4096.0 * 128.0;
const C1: f64 = 3424.0 / 4096.0;
const C2: f64 = 2413.0 / 4096.0 * 32.0;
const C3: f64 = 2392.0 / 4096.0 * 32.0;
const B: f64 = 1.15;
const G: f64 = 0.66;
const D: f64 = -0.56;
const D0: f64 = 1.6295499532821566e-11;

fn st2084_inverse(c: f64) -> f64 {
    let y = (c / 10000.0).max(0.0);
    let yp = y.powf(M1);
    ((C1 + C2 * yp) / (C3 * yp + 1.0)).powf(M2)
}

fn st2084(c: f64) -> f64 {
    let cp = c.max(0.0).powf(1.0 / M2);
    let num = (cp - C1).max(0.0);
    let den = C2 - C3 * cp;
    let y = if den == 0.0 { 0.0 } else { num / den };
    y.powf(1.0 / M1) * 10000.0
}

pub fn xyz_to_jzazbz(xyz: Vec3) -> Vec3 {
    let xp = B * xyz[0] - (B - 1.0) * xyz[2];
    let yp = G * xyz[1] - (G - 1.0) * xyz[0];
    let lms = mat_vec(&XYZ_TO_LMS, &[xp, yp, xyz[2]]);
    let lms_p = [
        st2084_inverse(lms[0]),
        st2084_inverse(lms[1]),
        st2084_inverse(lms[2]),
    ];
    let iz = 0.5 * (lms_p[0] + lms_p[1]);
    let az = 3.524 * lms_p[0] - 4.066708 * lms_p[1] + 0.542708 * lms_p[2];
    let bz = 0.199076 * lms_p[0] + 1.096799 * lms_p[1] - 1.295875 * lms_p[2];
    let jz = ((1.0 + D) * iz) / (1.0 + D * iz) - D0;
    [jz, az, bz]
}

pub fn jzazbz_to_xyz(jab: Vec3) -> Vec3 {
    let jz = jab[0];
    let jp = jz + D0;
    let iz = jp / (1.0 + D - D * jp);
    let lms_p = mat_vec(&mat_inv(&LMS_P_TO_IZAZBZ), &[iz, jab[1], jab[2]]);
    let lms = [st2084(lms_p[0]), st2084(lms_p[1]), st2084(lms_p[2])];
    let xyz_p = mat_vec(&LMS_TO_XYZ, &lms);
    let x = (xyz_p[0] + (B - 1.0) * xyz_p[2]) / B;
    let y = (xyz_p[1] + (G - 1.0) * x) / G;
    [x, y, xyz_p[2]]
}
