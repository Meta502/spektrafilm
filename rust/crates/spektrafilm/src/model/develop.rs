use crate::image::{RgbImage, SpectralImage};
use crate::model::couplers::apply_density_correction_dir_couplers;
use crate::model::density_curves::{interp_value, interpolate_exposure_to_density};
use crate::model::grain::apply_grain;
use crate::model::morph_curves::apply_print_curves_morph;
use crate::params::{DirCouplersParams, GrainParams, PrintCurvesMorphParams};
use crate::profile::DensityCurvesModel;
use rayon::prelude::*;

pub fn compute_density_spectral(
    channel_density: &[Vec<f64>],
    density_cmy: &RgbImage,
    base_density: Option<&[f64]>,
) -> SpectralImage {
    let n = channel_density.len();
    let mut out = SpectralImage::zeros(density_cmy.width, density_cmy.height);
    out.data
        .par_chunks_exact_mut(SpectralImage::BANDS)
        .enumerate()
        .for_each(|(p, dst)| {
            let px = &density_cmy.data[p * 3..p * 3 + 3];
            for l in 0..n {
                let cd = &channel_density[l];
                dst[l] = px[0] * cd[0] + px[1] * cd[1] + px[2] * cd[2];
            }
            if let Some(base) = base_density {
                for l in 0..n.min(base.len()) {
                    dst[l] += base[l];
                }
            }
        });
    out
}

pub fn develop_simple(
    log_raw: &RgbImage,
    log_exposure: &[f64],
    density_curves: &[Vec<f64>],
    gamma_factor: f64,
) -> RgbImage {
    interpolate_exposure_to_density(log_raw, density_curves, log_exposure, [gamma_factor; 3])
}

#[allow(clippy::too_many_arguments)]
pub fn develop(
    log_raw: &RgbImage,
    pixel_size_um: f64,
    log_exposure: &[f64],
    density_curves: &[Vec<f64>],
    density_curves_layers: &[Vec<Vec<f64>>],
    dir_couplers: &DirCouplersParams,
    grain: &GrainParams,
    profile_type: &str,
    gamma_factor: f64,
    bypass_grain: bool,
    use_fast_stats: bool,
    rng_seed: u64,
    micro_seed: u64,
    film_format_mm: f64,
    origin_px: [f64; 2],
) -> RgbImage {
    let mins = [
        density_curves
            .iter()
            .map(|r| r[0])
            .fold(f64::INFINITY, f64::min),
        density_curves
            .iter()
            .map(|r| r[1])
            .fold(f64::INFINITY, f64::min),
        density_curves
            .iter()
            .map(|r| r[2])
            .fold(f64::INFINITY, f64::min),
    ];
    let normalized: Vec<Vec<f64>> = density_curves
        .iter()
        .map(|r| vec![r[0] - mins[0], r[1] - mins[1], r[2] - mins[2]])
        .collect();
    let density_cmy = develop_simple(log_raw, log_exposure, &normalized, gamma_factor);
    let density_cmy = apply_density_correction_dir_couplers(
        &density_cmy,
        log_raw,
        pixel_size_um,
        log_exposure,
        &normalized,
        dir_couplers,
        profile_type,
        gamma_factor,
    );
    apply_grain(
        &density_cmy,
        pixel_size_um,
        grain,
        &normalized,
        density_curves_layers,
        profile_type,
        bypass_grain,
        use_fast_stats,
        rng_seed,
        micro_seed,
        film_format_mm,
        origin_px,
    )
}

pub fn develop_print_morph(
    log_raw: &RgbImage,
    log_exposure: &[f64],
    model: &DensityCurvesModel,
    morph: &PrintCurvesMorphParams,
    profile_type: &str,
) -> RgbImage {
    let curves = apply_print_curves_morph(log_exposure, model, morph, profile_type);
    // `interpolate_exposure_to_density` expects Vec<Vec<f64>>; the morphed
    // curves are already in row-major form.
    let curves_vec: Vec<Vec<f64>> = curves.iter().map(|r| r.to_vec()).collect();
    interpolate_exposure_to_density(log_raw, &curves_vec, log_exposure, [1.0; 3])
}

pub fn interpolate_curve(x: f64, xs: &[f64], ys: &[f64]) -> f64 {
    interp_value(x, xs, ys)
}
