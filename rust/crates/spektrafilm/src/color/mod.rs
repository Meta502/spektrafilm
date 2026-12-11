//! Colour science needed by the runtime.
//!
//! The reference implementation delegates these operations to
//! `colour-science`.  We implement the exact formulas used by the pipeline
//! (and embed the same RGB matrices / whitepoints / CMFs) so results stay
//! numerically compatible without a Python runtime.

pub mod cam16;
pub mod jzazbz;
pub mod oklab;
pub mod transfer;

use crate::error::{Error, Result};
use crate::generated_data::{RgbSpace, CMFS, RGB_SPACES};

pub type Vec3 = [f64; 3];
pub type Mat3 = [[f64; 3]; 3];

#[inline]
pub fn mat_vec(m: &Mat3, v: &Vec3) -> Vec3 {
    [
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    ]
}

#[inline]
pub fn mat_mul(a: &Mat3, b: &Mat3) -> Mat3 {
    let mut out = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            out[i][j] = a[i][0] * b[0][j] + a[i][1] * b[1][j] + a[i][2] * b[2][j];
        }
    }
    out
}

pub fn mat_inv(m: &Mat3) -> Mat3 {
    let a = m[0][0];
    let b = m[0][1];
    let c = m[0][2];
    let d = m[1][0];
    let e = m[1][1];
    let f = m[1][2];
    let g = m[2][0];
    let h = m[2][1];
    let i = m[2][2];
    let det = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g);
    let inv = 1.0 / det;
    [
        [
            (e * i - f * h) * inv,
            (c * h - b * i) * inv,
            (b * f - c * e) * inv,
        ],
        [
            (f * g - d * i) * inv,
            (a * i - c * g) * inv,
            (c * d - a * f) * inv,
        ],
        [
            (d * h - e * g) * inv,
            (b * g - a * h) * inv,
            (a * e - b * d) * inv,
        ],
    ]
}

pub fn dot(a: &Vec3, b: &Vec3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

pub fn norm(v: &[f64; 2]) -> f64 {
    (v[0] * v[0] + v[1] * v[1]).sqrt()
}

pub fn xy_to_xyz(xy: [f64; 2]) -> Vec3 {
    let y = xy[1].max(1e-12);
    [xy[0] / y, 1.0, (1.0 - xy[0] - xy[1]) / y]
}

pub fn xyz_to_xy(xyz: Vec3) -> [f64; 2] {
    let total = xyz[0] + xyz[1] + xyz[2];
    let t = if total.abs() < 1e-12 { 1e-12 } else { total };
    [xyz[0] / t, xyz[1] / t]
}

pub const CAT_MATRICES: [(&str, Mat3); 12] = [
    (
        "XYZ Scaling",
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
    ),
    (
        "Von Kries",
        [
            [0.40024, 0.7076, -0.08081],
            [-0.2263, 1.16532, 0.0457],
            [0.0, 0.0, 0.91822],
        ],
    ),
    (
        "Bradford",
        [
            [0.8951, 0.2664, -0.1614],
            [-0.7502, 1.7135, 0.0367],
            [0.0389, -0.0685, 1.0296],
        ],
    ),
    (
        "Sharp",
        [
            [1.2694, -0.0988, -0.1706],
            [-0.8364, 1.8006, 0.0357],
            [0.0297, -0.0315, 1.0018],
        ],
    ),
    (
        "Fairchild",
        [
            [0.8562, 0.3372, -0.1934],
            [-0.836, 1.8327, 0.0033],
            [0.0357, -0.0469, 1.0112],
        ],
    ),
    (
        "CMCCAT97",
        [
            [0.8951, -0.7502, 0.0389],
            [0.2664, 1.7135, 0.0685],
            [-0.1614, 0.0367, 1.0296],
        ],
    ),
    (
        "CMCCAT2000",
        [
            [0.7982, 0.3389, -0.1371],
            [-0.5918, 1.5512, 0.0406],
            [0.0008, 0.0239, 0.9753],
        ],
    ),
    (
        "CAT02",
        [
            [0.7328, 0.4296, -0.1624],
            [-0.7036, 1.6975, 0.0061],
            [0.003, 0.0136, 0.9834],
        ],
    ),
    (
        "CAT02 Brill 2008",
        [
            [0.7328, 0.4296, -0.1624],
            [-0.7036, 1.6975, 0.0061],
            [0.0, 0.0, 1.0],
        ],
    ),
    (
        "CAT16",
        [
            [0.401288, 0.650173, -0.051461],
            [-0.250268, 1.204414, 0.045854],
            [-0.002079, 0.048952, 0.953127],
        ],
    ),
    (
        "Bianco 2010",
        [
            [0.8752, 0.2787, -0.1539],
            [-0.8904, 1.8709, 0.0195],
            [-0.0061, 0.0162, 0.9899],
        ],
    ),
    (
        "Bianco PC 2010",
        [
            [0.6489, 0.3915, -0.0404],
            [-0.3775, 1.3055, 0.072],
            [-0.0271, 0.0888, 0.9383],
        ],
    ),
];

pub fn cat_matrix(name: &str) -> Result<Mat3> {
    CAT_MATRICES
        .iter()
        .find(|(n, _)| *n == name)
        .map(|(_, m)| *m)
        .ok_or_else(|| Error::InvalidParameter(format!("unknown chromatic adaptation {name:?}")))
}

/// Von Kries chromatic adaptation matrix, matching
/// `colour.matrix_chromatic_adaptation_VonKries`.
pub fn chromatic_adaptation_matrix(
    source_xy: [f64; 2],
    target_xy: [f64; 2],
    transform: &str,
) -> Result<Mat3> {
    let m = cat_matrix(transform)?;
    let src = mat_vec(&m, &xy_to_xyz(source_xy));
    let dst = mat_vec(&m, &xy_to_xyz(target_xy));
    let d = [
        [dst[0] / src[0], 0.0, 0.0],
        [0.0, dst[1] / src[1], 0.0],
        [0.0, 0.0, dst[2] / src[2]],
    ];
    Ok(mat_mul(&mat_mul(&mat_inv(&m), &d), &m))
}

pub fn find_rgb_space(name: &str) -> Result<&'static RgbSpace> {
    RGB_SPACES
        .iter()
        .find(|s| s.name == name)
        .ok_or_else(|| Error::UnknownColorSpace(name.to_string()))
}

pub fn rgb_space_whitepoint(name: &str) -> Result<[f64; 2]> {
    Ok(find_rgb_space(name)?.whitepoint)
}

pub fn rgb_to_xyz(
    rgb: Vec3,
    space: &RgbSpace,
    illuminant_xy: Option<[f64; 2]>,
    cat: Option<&str>,
) -> Result<Vec3> {
    let mut xyz = mat_vec(&space.matrix_rgb_to_xyz, &rgb);
    if let Some(cat_name) = cat {
        let target = illuminant_xy.unwrap_or(space.whitepoint);
        if target != space.whitepoint {
            let m = chromatic_adaptation_matrix(space.whitepoint, target, cat_name)?;
            xyz = mat_vec(&m, &xyz);
        }
    }
    Ok(xyz)
}

pub fn xyz_to_rgb(
    xyz: Vec3,
    space: &RgbSpace,
    illuminant_xy: Option<[f64; 2]>,
    cat: Option<&str>,
) -> Result<Vec3> {
    let mut xyz = xyz;
    if let Some(cat_name) = cat {
        let source = illuminant_xy.unwrap_or(space.whitepoint);
        if source != space.whitepoint {
            let m = chromatic_adaptation_matrix(source, space.whitepoint, cat_name)?;
            xyz = mat_vec(&m, &xyz);
        }
    }
    Ok(mat_vec(&space.matrix_xyz_to_rgb, &xyz))
}

pub fn rgb_to_rgb(
    rgb: Vec3,
    input_name: &str,
    output_name: &str,
    cat: Option<&str>,
    decode: bool,
    encode: bool,
) -> Result<Vec3> {
    Ok(RgbTransform::new(input_name, output_name, cat, decode, encode)?.apply(rgb))
}

/// A per-image RGB→RGB colour transform with all invariant matrices and
/// transfer-function choices resolved once.  Applying it per pixel is
/// identical to calling [`rgb_to_rgb`], but avoids rebuilding chromatic
/// adaptation matrices for every pixel.
#[derive(Clone, Copy, Debug)]
pub struct RgbTransform {
    matrix: Mat3,
    decode: Option<&'static str>,
    encode: Option<&'static str>,
}

impl RgbTransform {
    pub fn new(
        input_name: &str,
        output_name: &str,
        cat: Option<&str>,
        decode: bool,
        encode: bool,
    ) -> Result<Self> {
        let input = find_rgb_space(input_name)?;
        let output = find_rgb_space(output_name)?;
        let m_cat = if let Some(cat_name) = cat {
            chromatic_adaptation_matrix(input.whitepoint, output.whitepoint, cat_name)?
        } else {
            Cat::IDENTITY
        };
        let matrix = mat_mul(
            &output.matrix_xyz_to_rgb,
            &mat_mul(&m_cat, &input.matrix_rgb_to_xyz),
        );
        Ok(Self {
            matrix,
            decode: if decode { input.cctf_decoding } else { None },
            encode: if encode { output.cctf_encoding } else { None },
        })
    }

    #[inline]
    pub fn apply(&self, rgb: Vec3) -> Vec3 {
        let rgb = transfer::decode_rgb(rgb, self.decode);
        transfer::encode_rgb(mat_vec(&self.matrix, &rgb), self.encode)
    }
}

/// A per-image XYZ→RGB transform.  The chromatic adaptation matrix (when
/// needed) is built once and applied before the output matrix, preserving the
/// exact operation order of [`xyz_to_rgb`].
#[derive(Clone, Copy)]
pub struct XyzToRgbTransform {
    space: &'static RgbSpace,
    cat: Option<Mat3>,
}

impl XyzToRgbTransform {
    pub fn new(
        output_name: &str,
        illuminant_xy: Option<[f64; 2]>,
        cat: Option<&str>,
    ) -> Result<Self> {
        let space = find_rgb_space(output_name)?;
        let cat = match cat {
            Some(cat_name) => {
                let source = illuminant_xy.unwrap_or(space.whitepoint);
                if source != space.whitepoint {
                    Some(chromatic_adaptation_matrix(
                        source,
                        space.whitepoint,
                        cat_name,
                    )?)
                } else {
                    None
                }
            }
            None => None,
        };
        Ok(Self { space, cat })
    }

    #[inline]
    pub fn apply(&self, xyz: Vec3) -> Vec3 {
        let xyz = match &self.cat {
            Some(m) => mat_vec(m, &xyz),
            None => xyz,
        };
        mat_vec(&self.space.matrix_xyz_to_rgb, &xyz)
    }
}

/// A per-image RGB→XYZ transform, mirroring [`rgb_to_xyz`] exactly.
#[derive(Clone, Copy)]
pub struct RgbToXyzTransform {
    space: &'static RgbSpace,
    cat: Option<Mat3>,
}

impl RgbToXyzTransform {
    pub fn new(
        input_name: &str,
        illuminant_xy: Option<[f64; 2]>,
        cat: Option<&str>,
    ) -> Result<Self> {
        let space = find_rgb_space(input_name)?;
        let cat = match cat {
            Some(cat_name) => {
                let target = illuminant_xy.unwrap_or(space.whitepoint);
                if target != space.whitepoint {
                    Some(chromatic_adaptation_matrix(
                        space.whitepoint,
                        target,
                        cat_name,
                    )?)
                } else {
                    None
                }
            }
            None => None,
        };
        Ok(Self { space, cat })
    }

    #[inline]
    pub fn apply(&self, rgb: Vec3) -> Vec3 {
        let xyz = mat_vec(&self.space.matrix_rgb_to_xyz, &rgb);
        match &self.cat {
            Some(m) => mat_vec(m, &xyz),
            None => xyz,
        }
    }
}

pub struct Cat;
impl Cat {
    pub const IDENTITY: Mat3 = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
}

/// CIE 1931 spectral locus sampled at 5 nm from 380 to 705 nm, closed loop.
pub fn spectral_locus_xy() -> Vec<[f64; 2]> {
    let mut out = Vec::with_capacity(67);
    for row in CMFS.iter().take(66) {
        let total = row[0] + row[1] + row[2];
        let t = total.max(1e-12);
        out.push([row[0] / t, row[1] / t]);
    }
    out.push(out[0]);
    out
}

pub fn illuminant_xy_from_spectrum(illuminant: &[f64; 81]) -> [f64; 2] {
    let mut xyz = [0.0; 3];
    for (i, v) in illuminant.iter().enumerate() {
        for c in 0..3 {
            xyz[c] += v * CMFS[i][c];
        }
    }
    xyz_to_xy(xyz)
}
