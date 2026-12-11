use crate::color::{mat_inv, mat_vec, Mat3, Vec3};

pub const M1: Mat3 = [
    [0.8189330101, 0.3618667424, -0.1288597137],
    [0.0329845436, 0.9293118715, 0.0361456387],
    [0.0482003018, 0.2643662691, 0.6338517070],
];
pub const M2: Mat3 = [
    [0.2104542553, 0.7936177850, -0.0040720468],
    [1.9779984951, -2.4285922050, 0.4505937099],
    [0.0259040371, 0.7827717662, -0.8086757660],
];

pub fn xyz_to_oklab(xyz: Vec3) -> Vec3 {
    let lms = mat_vec(&M1, &xyz);
    let lms = [lms[0].cbrt(), lms[1].cbrt(), lms[2].cbrt()];
    mat_vec(&M2, &lms)
}

pub fn oklab_to_xyz(lab: Vec3) -> Vec3 {
    let lms = mat_vec(&mat_inv(&M2), &lab);
    let lms = [lms[0].powi(3), lms[1].powi(3), lms[2].powi(3)];
    mat_vec(&mat_inv(&M1), &lms)
}
