//! Host-side DIR coupler planning.
//!
//! The bounded pipeline mirrors the scalar/Reference DIR sequence: an initial
//! development, a donor-silver projection through the coupler matrix, the
//! Gaussian plus exponential-tail interlayer diffusion and a final re-evaluation
//! of the pre-DIR characteristic curves. Only the arithmetic-free parts live
//! here: the scaled matrix, the baked pre-DIR table and the fitted filters.

use spektrafilm::error::Result;
use spektrafilm::model::couplers::{
    compute_density_curves_before_dir_couplers, compute_dir_couplers_matrix,
};
use spektrafilm::params::RuntimePhotoParams;

use super::filters::FilterSpec;
use crate::execution::{
    DependencyKind, ImageDomain, PersistentPlane, PreparationLifetime, StageContract,
};

pub(super) fn filter_stage(
    name: &'static str,
    recursive: bool,
    fir_radius: Option<u32>,
) -> StageContract {
    let mut stage = if recursive {
        let mut stage = StageContract::pointwise(name);
        stage.dependency = DependencyKind::AxisRecurrence;
        stage.finite_support_halo = fir_radius;
        stage
    } else {
        StageContract::finite_support(name, fir_radius.expect("FIR radius"))
    };
    stage.input_domain = ImageDomain::FilmDensity;
    stage.output_domain = ImageDomain::FilmDensity;
    stage.finite_support_scratch_bytes = Some(0);
    stage.preparation_lifetime = PreparationLifetime::RecipeLocal;
    stage.persistent_plane = PersistentPlane::Rgb;
    stage
}

/// Fixed three-Gaussian fit used by `fast_exponential_filter` (`EXP_FITS_3`).
/// Kept as `f32` literals to match the Reference mixture amplitudes exactly.
const EXPONENTIAL_FITS: [(f32, f32); 3] = [(0.1633, 0.5360), (0.6496, 1.5236), (0.1870, 2.7684)];

pub(super) struct DirPlan {
    pub(super) matrix: [[f64; 3]; 3],
    pub(super) density_max: [f64; 3],
    /// Channel-major `[channel][point]` pre-DIR curve values.
    pub(super) pre_dir_curves: Vec<f64>,
    pub(super) tail_weight: f64,
    pub(super) diffusion: bool,
    diff_px: f64,
    tail_px: f64,
}

impl DirPlan {
    pub(super) fn gaussian_spec(&self) -> Result<Option<FilterSpec>> {
        if self.diff_px <= 0.0 {
            return Ok(None);
        }
        // Reference transports the f32 sigma into the device filter setup.
        FilterSpec::legacy_new(f64::from(self.diff_px as f32))
    }

    /// One fitted Gaussian per exponential component. The fit amplitude is
    /// folded into the accumulation amount, in the scalar mixture order. The
    /// exponential-tail mixture weight itself is applied by `develop_final`
    /// (`(1 - w) * Gaussian + w * exponential`), exactly like the Reference
    /// redevelopment operator.
    pub(super) fn tail_fits(&self) -> Result<Vec<(FilterSpec, f64)>> {
        if self.tail_px <= 0.0 {
            return Ok(Vec::new());
        }
        let mut fits = Vec::with_capacity(EXPONENTIAL_FITS.len());
        for (amplitude, ratio) in EXPONENTIAL_FITS {
            // Reference multiplies the f32 decay by the f32 mixture ratio on
            // the device. Match that rounding before the filter is prepared.
            let sigma = f64::from((self.tail_px as f32) * ratio);
            if let Some(spec) = FilterSpec::legacy_new(sigma)? {
                fits.push((spec, f64::from(amplitude)));
            }
        }
        Ok(fits)
    }

    pub(super) fn tail_support(&self) -> Result<(bool, u32)> {
        let fits = self.tail_fits()?;
        let recursive = fits.iter().any(|(spec, _)| spec.iir);
        let radius = fits.iter().map(|(spec, _)| spec.radius).max().unwrap_or(0);
        Ok((recursive, radius))
    }

    pub(super) fn has_diffusion(&self) -> bool {
        self.diffusion
    }

    /// A zero-length tail is the exact identity of the exponential mixture, so
    /// the scalar model never builds the fitted Gaussians. Skip the stage and
    /// let `develop_final` use the raw correction as the tail plane.
    pub(super) fn has_tail(&self) -> bool {
        self.tail_px > 0.0
    }
}

pub(super) fn plan(
    parameters: &RuntimePhotoParams,
    width: usize,
    height: usize,
) -> Result<Option<DirPlan>> {
    let dir = &parameters.film_render.dir_couplers;
    if !dir.active {
        return Ok(None);
    }
    let positive = parameters.film.is_positive();
    let mut matrix = compute_dir_couplers_matrix(dir);
    for row in &mut matrix {
        for value in row {
            *value *= dir.amount;
        }
    }

    let gamma = parameters.film_render.density_curve_gamma;
    let log_exposure = &parameters.film.data.log_exposure;
    let scaled_log_exposure: Vec<f64> = log_exposure.iter().map(|value| value / gamma).collect();
    let scaled_matrix = matrix.map(|row| row.map(|value| value / gamma));

    let mut minima = [f64::INFINITY; 3];
    for row in &parameters.film.data.density_curves {
        for channel in 0..3 {
            minima[channel] = minima[channel].min(row[channel]);
        }
    }
    let normalized: Vec<Vec<f64>> = parameters
        .film
        .data
        .density_curves
        .iter()
        .map(|row| {
            (0..3)
                .map(|channel| row[channel] - minima[channel])
                .collect()
        })
        .collect();
    let baked = compute_density_curves_before_dir_couplers(
        &normalized,
        &scaled_log_exposure,
        scaled_matrix,
        positive,
    );

    let mut density_max = [f64::NEG_INFINITY; 3];
    for row in &normalized {
        for channel in 0..3 {
            if !row[channel].is_nan() {
                density_max[channel] = density_max[channel].max(row[channel]);
            }
        }
    }
    let mut pre_dir_curves = Vec::with_capacity(baked.len() * 3);
    for channel in 0..3 {
        for row in &baked {
            pre_dir_curves.push(row[channel]);
        }
    }

    let pixel_size_um = parameters.camera.film_format_mm * 1000.0 / width.max(height) as f64;
    let (diff_px, tail_px) = if dir.diffusion_size_um > 0.0 {
        (
            dir.diffusion_size_um / pixel_size_um,
            dir.diffusion_tail_um / pixel_size_um,
        )
    } else {
        (0.0, 0.0)
    };
    Ok(Some(DirPlan {
        matrix,
        density_max,
        pre_dir_curves,
        tail_weight: dir.diffusion_tail_weight,
        diffusion: dir.diffusion_size_um > 0.0,
        diff_px,
        tail_px,
    }))
}
