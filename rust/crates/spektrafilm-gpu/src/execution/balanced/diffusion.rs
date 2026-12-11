use spektrafilm::error::Result;
use spektrafilm::model::diffusion::{
    diffusion_filter_halo_px, diffusion_filter_scatter, DiffusionPsfSampler,
};
use spektrafilm::params::DiffusionFilterParams;

use super::{require, unsupported};

pub(super) const RESIDUAL_RADIUS: usize = 2;
pub(super) const MAX_FITTED_RADIUS: usize = 1024;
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
    pub reference_radius: u32,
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
            matches!(
                parameters.filter_family.as_str(),
                "glimmerglass" | "black_pro_mist" | "pro_mist" | "cinebloom"
            ),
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
        let radius = diffusion_filter_halo_px(parameters, pixel_size_um, width, height);
        require(
            radius > 0 && radius <= MAX_FITTED_RADIUS,
            "diffusion PSF exceeds the 1024-pixel fitted radius envelope",
        )?;
        let sampler =
            DiffusionPsfSampler::new(parameters, &parameters.filter_family, pixel_size_um)
                .ok_or_else(|| unsupported("diffusion family has no scalar PSF sampler"))?;
        let mut residual = vec![[0.0f32; 4]; (2 * RESIDUAL_RADIUS + 1).pow(2)];
        let mut levels = LEVELS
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
            reference_radius: radius as u32,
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
        Ok(Some(fitted))
    }

    pub fn channel_energy(&self, channel: usize) -> f64 {
        self.residual_mass[channel] as f64
            + self
                .levels
                .iter()
                .map(|level| level.mass[channel] as f64)
                .sum::<f64>()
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
        for family in ["glimmerglass", "black_pro_mist", "pro_mist", "cinebloom"] {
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
    fn identity_unknown_and_out_of_envelope_requests_are_explicit() {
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
        identity.spatial_scale = 1000.0;
        assert!(DiffusionFit::new(&identity, 4097, 4097, 17.0).is_err());
        identity.spatial_scale = 1.0;
        identity.strength = -0.001;
        assert!(DiffusionFit::new(&identity, 37, 19, 5000.0).is_err());
        identity.strength = 0.0;
        identity.spatial_scale = -1.0;
        assert!(DiffusionFit::new(&identity, 37, 19, 5000.0).is_err());
        identity.spatial_scale = 0.0;
        identity.halo_warmth = f64::NAN;
        assert!(DiffusionFit::new(&identity, 37, 19, 5000.0).is_err());
    }
}
