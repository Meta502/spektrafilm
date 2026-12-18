use spektrafilm::error::Result;
use spektrafilm::model::diffusion::{
    diffusion_filter_halo_px, diffusion_filter_intrinsic_radius_px, diffusion_filter_scatter,
    is_diffusion_family, DiffusionPsfSampler,
};
use spektrafilm::params::DiffusionFilterParams;
use spektrafilm::util::optical_scale::CANONICAL_LONG_EDGE;

use super::{require, unsupported};

pub(super) const RESIDUAL_RADIUS: usize = 2;
/// Maximum fitted long-range radius in *canonical* pixels. Above the canonical
/// long edge the PSF is sampled on the 2048-equivalent grid, so this bound is
/// independent of the requested output geometry.
pub(super) const MAX_FITTED_RADIUS: usize = 1024;
/// Base decimation ladder and the canonical-pixel annulus each level covers.
/// Above 2048 these become physical units by scaling with the geometry, so the
/// level grids and kernel radii stay canonical-sized.
const LEVELS: [(u32, usize); 4] = [(4, 16), (16, 64), (64, 256), (256, usize::MAX)];

#[derive(Clone, Debug, PartialEq)]
pub(super) struct DiffusionLevel {
    pub factor: u32,
    pub width: u32,
    pub height: u32,
    pub radius: u32,
    pub mass: [f32; 4],
    /// Interleaved four-channel rows of a square symmetric 2D kernel.
    pub weights: Vec<[f32; 4]>,
}

impl DiffusionLevel {
    pub fn frame_bytes(&self) -> u64 {
        self.width as u64 * self.height as u64 * 12
    }

    pub fn scratch_bytes(&self) -> u64 {
        2 * self.frame_bytes().div_ceil(256) * 256
    }

    fn heap_bytes(&self) -> u64 {
        (self.weights.len() * std::mem::size_of::<[f32; 4]>()) as u64
    }
}

#[derive(Clone, Debug, PartialEq)]
pub(super) struct DiffusionFit {
    /// Native-pixel physical halo used for stage/support reporting.
    pub reference_radius: u32,
    /// Fitted long-range radius on the fit grid (native at/below 2048,
    /// canonical-2048-equivalent above it).
    pub canonical_radius: u32,
    /// Native pixels per fit pixel: 1.0 at/below 2048, `long_edge / 2048`
    /// above it. The 5x5 residual is always sampled at the native pitch.
    pub canonical_scale: f64,
    /// Whether the long-range tail was fitted on the canonical grid.
    pub canonical: bool,
    pub residual: Vec<[f32; 4]>,
    pub residual_mass: [f32; 4],
    pub levels: Vec<DiffusionLevel>,
    pub scatter: f32,
}

impl DiffusionFit {
    pub fn new(
        parameters: &DiffusionFilterParams,
        width: usize,
        height: usize,
        pixel_size_um: f64,
    ) -> Result<Option<Self>> {
        if !parameters.active {
            return Ok(None);
        }
        require(
            is_diffusion_family(&parameters.filter_family),
            "diffusion family is outside the fitted revision 1 envelope",
        )?;
        require(
            parameters.strength.is_finite() && parameters.strength >= 0.0,
            "diffusion strength must be finite and nonnegative",
        )?;
        require(
            pixel_size_um.is_finite()
                && pixel_size_um > 0.0
                && parameters.spatial_scale.is_finite()
                && parameters.spatial_scale >= 0.0
                && parameters.halo_warmth.is_finite()
                && [
                    parameters.core_intensity,
                    parameters.halo_intensity,
                    parameters.bloom_intensity,
                ]
                .iter()
                .all(|value| value.is_finite() && *value >= 0.0)
                && [
                    parameters.core_size,
                    parameters.halo_size,
                    parameters.bloom_size,
                ]
                .iter()
                .all(|value| value.is_finite() && *value > 0.0),
            "diffusion controls must be finite with nonnegative spatial scales/intensities and positive group sizes",
        )?;
        if parameters.strength == 0.0 || parameters.spatial_scale == 0.0 {
            return Ok(None);
        }
        require(
            (0.125..=2.0).contains(&parameters.strength),
            "diffusion strength is outside the fitted 0.125 through 2 envelope",
        )?;
        let native_radius = diffusion_filter_halo_px(parameters, pixel_size_um, width, height);
        require(
            native_radius > 0,
            "diffusion PSF must have positive physical support",
        )?;
        // At or below the canonical long edge the native grid is unchanged.
        // Above it the long-range PSF is fitted on the capped 2048-equivalent
        // grid, so the fitted radius and construction work stop growing with
        // output geometry. The 5x5 residual is always sampled at the native
        // pitch, preserving full-resolution core detail.
        if width.max(height) <= CANONICAL_LONG_EDGE {
            require(
                native_radius <= MAX_FITTED_RADIUS,
                "diffusion PSF exceeds the 1024-pixel fitted radius envelope",
            )?;
            return Self::fit_native(parameters, width, height, pixel_size_um, native_radius)
                .map(Some);
        }
        Self::fit_canonical(parameters, width, height, pixel_size_um, native_radius).map(Some)
    }

    /// Native-grid fit used at and below the canonical long edge. This path is
    /// byte-for-byte the established revision-1 decomposition.
    fn fit_native(
        parameters: &DiffusionFilterParams,
        width: usize,
        height: usize,
        pixel_size_um: f64,
        radius: usize,
    ) -> Result<Self> {
        let sampler =
            DiffusionPsfSampler::new(parameters, &parameters.filter_family, pixel_size_um)
                .ok_or_else(|| unsupported("diffusion family has no scalar PSF sampler"))?;
        let residual = vec![[0.0f32; 4]; (2 * RESIDUAL_RADIUS + 1).pow(2)];
        let levels = LEVELS
            .iter()
            .map(|&(factor, cutoff)| {
                let effective_cutoff = cutoff.min(radius);
                let level_radius = effective_cutoff.div_ceil(factor as usize);
                DiffusionLevel {
                    factor,
                    width: width.div_ceil(factor as usize) as u32,
                    height: height.div_ceil(factor as usize) as u32,
                    radius: level_radius as u32,
                    mass: [0.0; 4],
                    weights: vec![[0.0; 4]; (2 * level_radius + 1).pow(2)],
                }
            })
            .collect::<Vec<_>>();
        let mut work_residual = vec![[0.0f64; 4]; residual.len()];
        let mut work_levels = levels
            .iter()
            .map(|level| vec![[0.0f64; 4]; level.weights.len()])
            .collect::<Vec<_>>();
        let mut total = [0.0f64; 3];
        let coordinate = (0..=2 * radius).map(|value| value as isize - radius as isize);
        for dy in coordinate.clone() {
            for dx in coordinate.clone() {
                let samples = sampler.sample(dx as f64, dy as f64);
                for channel in 0..3 {
                    total[channel] += samples[channel];
                }
                let support = dx.unsigned_abs().max(dy.unsigned_abs());
                if support <= RESIDUAL_RADIUS {
                    let index = (dy + RESIDUAL_RADIUS as isize) as usize
                        * (2 * RESIDUAL_RADIUS + 1)
                        + (dx + RESIDUAL_RADIUS as isize) as usize;
                    for channel in 0..3 {
                        work_residual[index][channel] += samples[channel];
                    }
                    continue;
                }
                let level_index = if support <= 16 {
                    0
                } else if support <= 64 {
                    1
                } else if support <= 256 {
                    2
                } else {
                    3
                };
                let level = &levels[level_index];
                let bin = |value: isize| -> isize {
                    let factor = level.factor as isize;
                    let sign = value.signum();
                    sign * ((value.abs() + factor / 2) / factor)
                };
                let x = bin(dx);
                let y = bin(dy);
                if x.unsigned_abs() > level.radius as usize
                    || y.unsigned_abs() > level.radius as usize
                {
                    return Err(unsupported(
                        "diffusion fitted level cannot represent a required target tap",
                    ));
                }
                let stride = 2 * level.radius as usize + 1;
                let index = (y + level.radius as isize) as usize * stride
                    + (x + level.radius as isize) as usize;
                for channel in 0..3 {
                    work_levels[level_index][index][channel] += samples[channel];
                }
            }
        }
        Self::finish(
            parameters,
            radius,
            radius,
            1.0,
            false,
            residual,
            levels,
            work_residual,
            work_levels,
            total,
        )
    }

    /// Canonical-2048 fit used above the canonical long edge. The long-range
    /// tail is sampled on the 2048-equivalent pitch while the 5x5 core stays at
    /// the native pitch. Level grids scale with the geometry so their dimensions
    /// and kernel radii remain canonical-sized.
    fn fit_canonical(
        parameters: &DiffusionFilterParams,
        width: usize,
        height: usize,
        pixel_size_um: f64,
        native_radius: usize,
    ) -> Result<Self> {
        let canonical_scale = width.max(height) as f64 / CANONICAL_LONG_EDGE as f64;
        let fit_pitch_um = pixel_size_um * canonical_scale;
        let fit_radius = ((native_radius as f64) / canonical_scale).ceil() as usize;
        require(
            fit_radius > 0 && fit_radius <= MAX_FITTED_RADIUS,
            "diffusion long-range fit exceeds the 1024-pixel canonical fitted radius envelope",
        )?;
        let sampler = DiffusionPsfSampler::new(parameters, &parameters.filter_family, fit_pitch_um)
            .ok_or_else(|| unsupported("diffusion family has no scalar PSF sampler"))?;
        let native_sampler =
            DiffusionPsfSampler::new(parameters, &parameters.filter_family, pixel_size_um)
                .ok_or_else(|| unsupported("diffusion family has no scalar PSF sampler"))?;
        let residual = vec![[0.0f32; 4]; (2 * RESIDUAL_RADIUS + 1).pow(2)];
        let level_factor = |base: u32| -> u32 {
            ((base as f64) * canonical_scale).round().max(base as f64) as u32
        };
        let levels = LEVELS
            .iter()
            .map(|&(base_factor, cutoff)| -> Result<DiffusionLevel> {
                let factor = level_factor(base_factor);
                // Annuli are canonical-pixel quantities above 2048. Convert
                // them to the native-pitch level grid; the level factor already
                // scales with the same ratio, so level radii stay canonical.
                let cutoff_native = if cutoff == usize::MAX {
                    native_radius
                } else {
                    ((cutoff as f64) * canonical_scale)
                        .round()
                        .min(native_radius as f64) as usize
                };
                let level_radius = cutoff_native.div_ceil(factor as usize);
                require(
                    level_radius <= 16,
                    "diffusion fitted level exceeds the fixed 16-tap kernel envelope",
                )?;
                Ok(DiffusionLevel {
                    factor,
                    width: width.div_ceil(factor as usize) as u32,
                    height: height.div_ceil(factor as usize) as u32,
                    radius: level_radius as u32,
                    mass: [0.0; 4],
                    weights: vec![[0.0; 4]; (2 * level_radius + 1).pow(2)],
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let mut work_residual = vec![[0.0f64; 4]; residual.len()];
        let mut work_levels = levels
            .iter()
            .map(|level| vec![[0.0f64; 4]; level.weights.len()])
            .collect::<Vec<_>>();
        let mut total = [0.0f64; 3];
        // Exact full-resolution core at the native pitch.
        for dy in -(RESIDUAL_RADIUS as isize)..=(RESIDUAL_RADIUS as isize) {
            for dx in -(RESIDUAL_RADIUS as isize)..=(RESIDUAL_RADIUS as isize) {
                let samples = native_sampler.sample(dx as f64, dy as f64);
                for channel in 0..3 {
                    total[channel] += samples[channel];
                }
                let index = (dy + RESIDUAL_RADIUS as isize) as usize * (2 * RESIDUAL_RADIUS + 1)
                    + (dx + RESIDUAL_RADIUS as isize) as usize;
                for channel in 0..3 {
                    work_residual[index][channel] += samples[channel];
                }
            }
        }
        // Long-range tail iterated on the fit grid and binned into the
        // native-pitch level grids by canonical annulus.
        let fit_coordinate = (0..=2 * fit_radius).map(|value| value as isize - fit_radius as isize);
        for dy in fit_coordinate.clone() {
            for dx in fit_coordinate.clone() {
                let nx = (dx as f64 * canonical_scale).round() as isize;
                let ny = (dy as f64 * canonical_scale).round() as isize;
                let support = nx.unsigned_abs().max(ny.unsigned_abs()) as usize;
                if support <= RESIDUAL_RADIUS || support > native_radius {
                    continue;
                }
                let canonical_support = support as f64 / canonical_scale;
                let level_index = if canonical_support <= 16.0 {
                    0
                } else if canonical_support <= 64.0 {
                    1
                } else if canonical_support <= 256.0 {
                    2
                } else {
                    3
                };
                let samples = sampler.sample(dx as f64, dy as f64);
                let level = &levels[level_index];
                let factor = level.factor as f64;
                let x = (nx as f64 / factor).round() as isize;
                let y = (ny as f64 / factor).round() as isize;
                if x.unsigned_abs() > level.radius as usize
                    || y.unsigned_abs() > level.radius as usize
                {
                    return Err(unsupported(
                        "diffusion fitted level cannot represent a required target tap",
                    ));
                }
                let stride = 2 * level.radius as usize + 1;
                let index = (y + level.radius as isize) as usize * stride
                    + (x + level.radius as isize) as usize;
                for channel in 0..3 {
                    total[channel] += samples[channel];
                    work_levels[level_index][index][channel] += samples[channel];
                }
            }
        }
        Self::finish(
            parameters,
            native_radius,
            fit_radius,
            canonical_scale,
            true,
            residual,
            levels,
            work_residual,
            work_levels,
            total,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn finish(
        parameters: &DiffusionFilterParams,
        reference_radius: usize,
        canonical_radius: usize,
        canonical_scale: f64,
        canonical: bool,
        mut residual: Vec<[f32; 4]>,
        mut levels: Vec<DiffusionLevel>,
        work_residual: Vec<[f64; 4]>,
        work_levels: Vec<Vec<[f64; 4]>>,
        total: [f64; 3],
    ) -> Result<Self> {
        require(
            total.iter().all(|value| value.is_finite() && *value > 0.0),
            "diffusion target PSF requires finite positive per-channel energy",
        )?;
        for (index, target) in residual.iter_mut().enumerate() {
            for channel in 0..3 {
                target[channel] = (work_residual[index][channel] / total[channel]) as f32;
            }
        }
        let mut fitted_levels = Vec::new();
        for (level, work) in levels.iter_mut().zip(work_levels) {
            let mut mass = [0.0f64; 3];
            for (target, source) in level.weights.iter_mut().zip(work) {
                for channel in 0..3 {
                    let value = source[channel] / total[channel];
                    target[channel] = value as f32;
                    mass[channel] += value;
                }
            }
            level.mass = [mass[0] as f32, mass[1] as f32, mass[2] as f32, 0.0];
            if mass.iter().any(|value| *value > 0.0) {
                fitted_levels.push(level.clone());
            }
        }
        let residual_mass = residual.iter().fold([0.0f64; 3], |mut mass, tap| {
            for channel in 0..3 {
                mass[channel] += tap[channel] as f64;
            }
            mass
        });
        let fitted = Self {
            reference_radius: reference_radius as u32,
            canonical_radius: canonical_radius as u32,
            canonical_scale,
            canonical,
            residual,
            residual_mass: [
                residual_mass[0] as f32,
                residual_mass[1] as f32,
                residual_mass[2] as f32,
                0.0,
            ],
            levels: fitted_levels,
            scatter: diffusion_filter_scatter(parameters.strength, &parameters.filter_family)
                as f32,
        };
        for channel in 0..3 {
            let mass = fitted.channel_energy(channel);
            require(
                (mass - 1.0).abs() < 1.0e-6,
                "diffusion residual and levels must preserve complete normalized channel energy",
            )?;
        }
        Ok(fitted)
    }

    pub fn channel_energy(&self, channel: usize) -> f64 {
        self.residual_mass[channel] as f64
            + self
                .levels
                .iter()
                .map(|level| level.mass[channel] as f64)
                .sum::<f64>()
    }

    pub fn hierarchical_parent(&self, index: usize) -> Option<usize> {
        let parent = index.checked_sub(1)?;
        let factor = self.levels[index].factor;
        let parent_factor = self.levels[parent].factor;
        (factor > parent_factor && factor % parent_factor == 0).then_some(parent)
    }

    /// A stripe owns a direct-minification chunk by its first input row.
    /// Keep the remaining input rows available to that chunk and keep the
    /// native residual's two-pixel support available to reconstruction.
    pub fn streaming_halo(&self) -> u32 {
        self.levels
            .iter()
            .enumerate()
            .filter(|(index, _)| self.hierarchical_parent(*index).is_none())
            .map(|(_, level)| level.factor.min(64) - 1)
            .fold(RESIDUAL_RADIUS as u32, u32::max)
    }

    pub fn scratch_bytes(&self) -> u64 {
        self.levels.iter().map(DiffusionLevel::scratch_bytes).sum()
    }

    pub fn heap_bytes(&self) -> u64 {
        (self.residual.len() * std::mem::size_of::<[f32; 4]>() + self.levels.len() * 64) as u64
            + self
                .levels
                .iter()
                .map(DiffusionLevel::heap_bytes)
                .sum::<u64>()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use spektrafilm::model::diffusion::diffusion_psf;

    fn parameters(family: &str) -> DiffusionFilterParams {
        DiffusionFilterParams {
            active: true,
            filter_family: family.to_string(),
            strength: 0.5,
            spatial_scale: 1.0,
            ..DiffusionFilterParams::default()
        }
    }

    #[test]
    fn all_families_partition_complete_normalized_target_energy() {
        for family in spektrafilm::model::diffusion::DIFFUSION_FAMILIES {
            let fitted = DiffusionFit::new(&parameters(family), 37, 19, 5000.0)
                .unwrap()
                .unwrap();
            let reference = diffusion_psf(
                fitted.reference_radius as usize,
                &parameters(family),
                family,
                5000.0,
            )
            .unwrap();
            for channel in 0..3 {
                assert!((fitted.channel_energy(channel) - 1.0).abs() < 2.0e-6);
                for y in 0..5 {
                    for x in 0..5 {
                        let reference_index = ((y + fitted.reference_radius as usize - 2)
                            * (2 * fitted.reference_radius as usize + 1)
                            + x
                            + fitted.reference_radius as usize
                            - 2)
                            * 3;
                        let residual_index = y * 5 + x;
                        assert!(
                            (fitted.residual[residual_index][channel] as f64
                                - reference[channel].data[reference_index])
                                .abs()
                                < 1.0e-5,
                            "{family} residual mismatch at {x},{y}, channel {channel}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn strength_changes_only_scatter_and_custom_controls_fit_exact_psf() {
        let mut custom = parameters("pro_mist");
        custom.halo_warmth = 0.8;
        custom.core_intensity = 0.4;
        custom.core_size = 1.2;
        custom.halo_intensity = 0.7;
        custom.halo_size = 0.9;
        custom.bloom_intensity = 1.3;
        custom.bloom_size = 0.8;
        let low = DiffusionFit::new(&custom, 37, 19, 5000.0).unwrap().unwrap();
        custom.strength = 1.0;
        let high = DiffusionFit::new(&custom, 37, 19, 5000.0).unwrap().unwrap();
        assert_eq!(low.residual, high.residual);
        assert_eq!(low.levels, high.levels);
        assert!(low.scatter < high.scatter);
        for level in &low.levels {
            assert!(level.mass[..3].iter().any(|value| *value > 0.0));
        }
        let mut baseline_parameters = custom.clone();
        baseline_parameters.core_intensity = 1.0;
        baseline_parameters.halo_intensity = 1.0;
        baseline_parameters.bloom_intensity = 1.0;
        custom.core_intensity = 0.0;
        custom.halo_intensity = 0.0;
        custom.bloom_intensity = 0.0;
        let zero_total = DiffusionFit::new(&custom, 37, 19, 5000.0).unwrap().unwrap();
        for channel in 0..3 {
            assert!((zero_total.channel_energy(channel) - 1.0).abs() < 2.0e-6);
        }
        let baseline = DiffusionFit::new(&baseline_parameters, 37, 19, 5000.0)
            .unwrap()
            .unwrap();
        assert_eq!(zero_total.residual, baseline.residual);
        assert_eq!(zero_total.levels, baseline.levels);
    }

    #[test]
    fn wide_far_level_mass_matches_the_exact_target_annuli() {
        let parameters = parameters("cinebloom");
        let fitted = DiffusionFit::new(&parameters, 521, 517, 17.0)
            .unwrap()
            .unwrap();
        assert!(fitted.levels.iter().any(|level| level.factor == 256));
        let radius = fitted.reference_radius as usize;
        let target = diffusion_psf(radius, &parameters, "cinebloom", 17.0).unwrap();
        let mut expected = std::collections::BTreeMap::<u32, [f64; 3]>::new();
        for y in 0..=2 * radius {
            for x in 0..=2 * radius {
                let dx = x.abs_diff(radius);
                let dy = y.abs_diff(radius);
                let support = dx.max(dy);
                let factor = match support {
                    0..=2 => continue,
                    3..=16 => 4,
                    17..=64 => 16,
                    65..=256 => 64,
                    _ => 256,
                };
                let index = (y * (2 * radius + 1) + x) * 3;
                let masses = expected.entry(factor).or_default();
                for channel in 0..3 {
                    masses[channel] += target[channel].data[index];
                }
            }
        }
        for level in &fitted.levels {
            for channel in 0..3 {
                let level_mass = expected[&level.factor][channel];
                assert!(
                    (level.mass[channel] as f64 - level_mass).abs()
                        <= (level_mass.abs() * 0.001).max(2.0e-8),
                    "level {} channel {channel}: {} versus {level_mass}",
                    level.factor,
                    level.mass[channel]
                );
            }
        }
    }

    #[test]
    fn every_family_canonical_fit_is_bounded_and_energy_normalized() {
        for family in spektrafilm::model::diffusion::DIFFUSION_FAMILIES {
            for (width, height) in [
                (2048usize, 1536usize),
                (3072, 2304),
                (4096, 3072),
                (6144, 4096),
            ] {
                let pitch = 35_000.0 / width.max(height) as f64;
                let fit = DiffusionFit::new(&parameters(family), width, height, pitch)
                    .unwrap()
                    .unwrap();
                assert_eq!(fit.canonical, width.max(height) > CANONICAL_LONG_EDGE);
                assert!(
                    fit.canonical_radius <= MAX_FITTED_RADIUS as u32,
                    "{family} {width}x{height}: canonical radius {}",
                    fit.canonical_radius
                );
                for level in &fit.levels {
                    assert!(
                        level.radius <= 16,
                        "{family} {width}x{height}: level radius {}",
                        level.radius
                    );
                    assert!(
                        level.width <= 2048 && level.height <= 2048,
                        "{family} {width}x{height}: level shape {}x{}",
                        level.width,
                        level.height
                    );
                }
                for channel in 0..3 {
                    assert!(
                        (fit.channel_energy(channel) - 1.0).abs() < 1.0e-6,
                        "{family} {width}x{height}: channel {channel} energy"
                    );
                }
                if width.max(height) >= 3072 && matches!(family, "pro_mist" | "cinebloom") {
                    assert!(
                        fit.reference_radius > MAX_FITTED_RADIUS as u32,
                        "{family} {width}x{height}: native radius should exceed the old envelope"
                    );
                }
            }
        }
    }

    #[test]
    fn identity_unknown_and_invalid_requests_are_explicit() {
        let mut identity = parameters("cinebloom");
        identity.strength = 0.0;
        assert!(DiffusionFit::new(&identity, 37, 19, 5000.0)
            .unwrap()
            .is_none());
        identity.strength = 0.5;
        identity.spatial_scale = 0.0;
        assert!(DiffusionFit::new(&identity, 37, 19, 5000.0)
            .unwrap()
            .is_none());
        identity.spatial_scale = 1.0;
        identity.filter_family = "unknown".to_string();
        assert!(DiffusionFit::new(&identity, 37, 19, 5000.0).is_err());
        identity.filter_family = "cinebloom".to_string();
        identity.strength = -0.001;
        assert!(DiffusionFit::new(&identity, 37, 19, 5000.0).is_err());
        identity.strength = 0.0;
        identity.spatial_scale = -1.0;
        assert!(DiffusionFit::new(&identity, 37, 19, 5000.0).is_err());
        identity.spatial_scale = 0.0;
        identity.halo_warmth = f64::NAN;
        assert!(DiffusionFit::new(&identity, 37, 19, 5000.0).is_err());
    }

    #[test]
    fn canonical_fit_admits_strong_3072_pro_mist_and_stays_bounded() {
        let parameters = parameters("pro_mist");
        let film_format_um = 35_000.0;
        let native = |width: usize, height: usize| {
            DiffusionFit::new(
                &parameters,
                width,
                height,
                film_format_um / width.max(height) as f64,
            )
            .unwrap()
            .unwrap()
        };
        let base = native(2048, 1536);
        assert!(!base.canonical);
        assert!((base.canonical_scale - 1.0).abs() < 1e-12);

        // The native-pitch halo grows with output geometry, but the fitted
        // long-range radius is anchored at the 2048-equivalent grid.
        let strong = native(3072, 2304);
        assert!(strong.canonical);
        assert!(strong.reference_radius > MAX_FITTED_RADIUS as u32);
        assert!(strong.canonical_radius <= MAX_FITTED_RADIUS as u32);
        assert!((strong.canonical_scale - 1.5).abs() < 1e-12);
        for channel in 0..3 {
            assert!((strong.channel_energy(channel) - 1.0).abs() < 1e-6);
        }
        assert_eq!(strong.residual.len(), 25);
        assert_eq!(strong.levels.len(), base.levels.len());
        for level in &strong.levels {
            assert!(level.radius <= 16, "level radius {}", level.radius);
        }

        // 4096 and 6144 keep the canonical fit radius bounded; only the
        // intended native level-grid factors grow with the geometry.
        for (width, height, scale) in [(4096usize, 3072usize, 2.0), (6144, 4096, 3.0)] {
            let fit = native(width, height);
            assert!(fit.canonical);
            assert!((fit.canonical_scale - scale).abs() < 1e-12);
            assert!(fit.canonical_radius <= MAX_FITTED_RADIUS as u32);
            for channel in 0..3 {
                assert!((fit.channel_energy(channel) - 1.0).abs() < 1e-6);
            }
            for level in &fit.levels {
                assert!(level.radius <= 16, "level radius {}", level.radius);
                // Level grids stay at canonical-scale dimensions, bounded by
                // the 2048-equivalent level size plus rounding.
                assert!(level.width <= 2048, "level width {}", level.width);
                assert!(level.height <= 2048, "level height {}", level.height);
            }
        }
    }

    #[test]
    fn canonical_fit_does_not_drop_tail_beyond_the_documented_support_cap() {
        // A quadrant stride-2 lattice estimate keeps support accounting cheap
        // while always including the PSF centre. The capped and intrinsic sums
        // share the same inner lattice, so their ratio is the retained fraction.
        const STRIDE: isize = 2;
        let mass = |sampler: &DiffusionPsfSampler, radius: usize| -> [f64; 3] {
            let limit = radius as isize;
            let mut total = [0.0; 3];
            let mut y = 0;
            while y <= limit {
                let mut x = 0;
                while x <= limit {
                    let samples = sampler.sample(x as f64, y as f64);
                    let multiplicity = if x == 0 && y == 0 {
                        1.0
                    } else if x == 0 || y == 0 {
                        2.0
                    } else {
                        4.0
                    };
                    for channel in 0..3 {
                        total[channel] += samples[channel] * multiplicity;
                    }
                    x += STRIDE;
                }
                y += STRIDE;
            }
            for value in &mut total {
                *value *= (STRIDE * STRIDE) as f64;
            }
            total
        };
        for family in spektrafilm::model::diffusion::DIFFUSION_FAMILIES {
            for (width, height) in [(1536usize, 512usize), (3072, 1024)] {
                let params = parameters(family);
                let pitch = 35_000.0 / width.max(height) as f64;
                let fit = DiffusionFit::new(&params, width, height, pitch)
                    .unwrap()
                    .unwrap();
                let intrinsic = diffusion_filter_intrinsic_radius_px(&params, pitch);
                let native_sampler = DiffusionPsfSampler::new(&params, family, pitch).unwrap();
                let native_capped = mass(&native_sampler, fit.reference_radius as usize);
                let native_total = mass(&native_sampler, intrinsic);
                let native_retained: Vec<f64> = (0..3)
                    .map(|channel| native_capped[channel] / native_total[channel])
                    .collect();

                // The canonical fit must cover the same physical support as
                // the native fit, within one canonical pixel. If it did not,
                // the common-grid matrix would compare two different targets.
                let fit_pitch = pitch * fit.canonical_scale;
                let canonical_physical = fit.canonical_radius as f64 * fit_pitch;
                let native_physical = fit.reference_radius as f64 * pitch;
                assert!(
                    canonical_physical + fit_pitch >= native_physical - 1.0e-9,
                    "{family} {width}x{height}: canonical support {canonical_physical} um < native {native_physical} um"
                );
                eprintln!(
                    "{family} {width}x{height}: intrinsic {intrinsic} px, capped {} px, retained {native_retained:?}, canonical/native support {canonical_physical:.3}/{native_physical:.3} um",
                    fit.reference_radius
                );
            }
        }
    }

    #[test]
    fn canonical_residual_is_the_exact_native_core() {
        let parameters = parameters("black_pro_mist");
        let pitch = 35_000.0 / 3072.0;
        let fit = DiffusionFit::new(&parameters, 3072, 2304, pitch)
            .unwrap()
            .unwrap();
        let sampler = DiffusionPsfSampler::new(&parameters, "black_pro_mist", pitch).unwrap();
        let center = sampler.sample(0.0, 0.0);
        for channel in 0..3 {
            for y in 0..5 {
                for x in 0..5 {
                    let reference = sampler.sample(x as f64 - 2.0, y as f64 - 2.0);
                    let actual =
                        fit.residual[y * 5 + x][channel] as f64 / fit.residual[12][channel] as f64;
                    let expected = reference[channel] / center[channel];
                    assert!(
                        (actual - expected).abs() < 1.0e-5,
                        "canonical residual shape mismatch at {x},{y}, channel {channel}"
                    );
                }
            }
        }
    }
}
