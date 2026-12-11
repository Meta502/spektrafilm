use crate::generated_data::CMFS;
use crate::image::{RgbImage, SpectralImage};
use rayon::prelude::*;

/// `density_to_light`: transmittance `10^-density` times the illuminant.
pub fn density_to_light(density: &SpectralImage, light: &[f64; 81]) -> SpectralImage {
    let mut out = SpectralImage::zeros(density.width, density.height);
    out.data
        .par_chunks_exact_mut(SpectralImage::BANDS)
        .zip(density.data.par_chunks_exact(SpectralImage::BANDS))
        .for_each(|(dst, d)| {
            for l in 0..81 {
                let t = 10.0_f64.powf(-d[l]) * light[l];
                dst[l] = if t.is_nan() { 0.0 } else { t };
            }
        });
    out
}

/// `contract("ijk,kl->ijl", light, CMFS)`.
pub fn light_to_xyz(light: &SpectralImage) -> RgbImage {
    let mut out = RgbImage::zeros(light.width, light.height);
    out.data
        .par_chunks_exact_mut(3)
        .zip(light.data.par_chunks_exact(SpectralImage::BANDS))
        .for_each(|(dst, s)| {
            let mut xyz = [0.0; 3];
            for l in 0..81 {
                xyz[0] += s[l] * CMFS[l][0];
                xyz[1] += s[l] * CMFS[l][1];
                xyz[2] += s[l] * CMFS[l][2];
            }
            dst.copy_from_slice(&xyz);
        });
    out
}

pub fn illuminant_xyz(light: &[f64; 81]) -> [f64; 3] {
    let mut xyz = [0.0; 3];
    for l in 0..81 {
        for c in 0..3 {
            xyz[c] += light[l] * CMFS[l][c];
        }
    }
    xyz
}
