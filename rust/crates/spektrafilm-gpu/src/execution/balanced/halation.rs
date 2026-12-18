use spektrafilm::error::Result;
use spektrafilm::params::RuntimePhotoParams;

use super::require;

pub(super) const MAX_RADIUS: usize = 128;
/// Bounded native core for the canonical halation residual above 2048.
pub(super) const NATIVE_CORE_RADIUS: usize = 16;
const EXPONENTIAL_FIT: [(f64, f64); 3] = [(0.1633, 0.5360), (0.6496, 1.5236), (0.1870, 2.7684)];

/// One rank-one 2D response: the same one-dimensional Gaussian is used for
/// both axes. Distinct Gaussian components are never merged before both axis
/// passes, because that would introduce cross-component 2D products.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct AxisFit {
    pub radii: [u32; 3],
    pub taps: Vec<[f32; 4]>,
    /// Applied once, on the second separable axis only.
    pub weights: [f32; 4],
}

impl AxisFit {
    fn from_components(components: &[Vec<(usize, f64)>; 3]) -> Self {
        let mut radii = [0u32; 3];
        let mut taps = vec![[0.0f32; 4]; MAX_RADIUS + 1];
        for channel in 0..3 {
            let mut combined = vec![0.0f64; MAX_RADIUS + 1];
            for &(offset, tap) in &components[channel] {
                combined[offset] += tap;
            }
            radii[channel] = combined
                .iter()
                .rposition(|value| *value != 0.0)
                .unwrap_or(0) as u32;
            for offset in 0..=MAX_RADIUS {
                taps[offset][channel] = combined[offset] as f32;
            }
        }
        Self {
            radii,
            taps,
            weights: [1.0, 1.0, 1.0, 0.0],
        }
    }

    #[cfg(test)]
    fn channel_energy(&self, channel: usize) -> f64 {
        self.weights[channel] as f64
            * (self.taps[0][channel] as f64
                + 2.0
                    * self.taps[1..=self.radii[channel] as usize]
                        .iter()
                        .map(|tap| tap[channel] as f64)
                        .sum::<f64>())
    }
}

fn gaussian(sigma: f64, limit: usize, truncate: bool) -> Result<Vec<(f64, usize)>> {
    use spektrafilm::util::fast_gaussian_filter::{
        gaussian_kernel_area, GAUSSIAN_SUPPORT_TRUNCATE,
    };

    require(
        sigma.is_finite() && sigma >= 0.0,
        "halation Gaussian sigmas must be finite and nonnegative",
    )?;
    if sigma == 0.0 {
        // A delta at zero. The old padded-vector form silently produced a
        // constant kernel for a zero-sigma channel.
        let mut result = vec![(0.0, 0); limit + 1];
        result[0] = (1.0, 0);
        return Ok(result);
    }
    // One continuous area-integrated Gaussian, shared with the scalar
    // Reference: no FIR/YVV switch and a fixed 4.5-sigma support.
    let (kernel, radius) = gaussian_kernel_area(sigma, GAUSSIAN_SUPPORT_TRUNCATE);
    if radius > limit {
        let reason = if limit == MAX_RADIUS {
            "halation 4.5-sigma support exceeds the 128-pixel fitted envelope"
        } else {
            "halation 4.5-sigma support exceeds the bounded native residual envelope"
        };
        require(truncate, reason)?;
        let mut taps: Vec<(f64, usize)> = vec![(0.0, 0); limit + 1];
        for offset in 0..=limit {
            taps[offset] = (kernel[radius + offset], offset);
        }
        let total = taps[0].0 + 2.0 * taps[1..].iter().map(|(tap, _)| tap).sum::<f64>();
        require(
            total.is_finite() && total > 0.0,
            "halation truncated Gaussian must have positive mass",
        )?;
        for (tap, _) in &mut taps {
            *tap /= total;
        }
        return Ok(taps);
    }
    let mut result = vec![(0.0, 0); limit + 1];
    for offset in 0..=radius {
        result[offset] = (kernel[radius + offset], offset);
    }
    Ok(result)
}

fn component(sigmas: [f64; 3], weights: [f64; 3], limit: usize, truncate: bool) -> Result<AxisFit> {
    let mut components: [Vec<(usize, f64)>; 3] = std::array::from_fn(|_| Vec::new());
    for channel in 0..3 {
        let kernel = gaussian(sigmas[channel], limit, truncate)?;
        for (offset, &(tap, _)) in kernel.iter().enumerate() {
            if tap != 0.0 {
                components[channel].push((offset, tap));
            }
        }
    }
    let mut fit = AxisFit::from_components(&components);
    fit.weights = [weights[0] as f32, weights[1] as f32, weights[2] as f32, 0.0];
    Ok(fit)
}

type FittedKernel = Vec<(f64, usize)>;
type ChannelComponents = Vec<(f64, FittedKernel)>;

fn rank_one_components(components: [ChannelComponents; 3]) -> Result<AxisFit> {
    let mut fitted: [Vec<(usize, f64)>; 3] = std::array::from_fn(|_| Vec::new());
    for channel in 0..3 {
        if components[channel].is_empty() {
            continue;
        }
        let radius = components[channel]
            .iter()
            .map(|(_, kernel)| kernel.iter().rposition(|(tap, _)| *tap != 0.0).unwrap_or(0))
            .max()
            .unwrap_or(0);
        let size = 2 * radius + 1;
        let mut matrix = vec![vec![0.0f64; size]; size];
        for (weight, kernel) in &components[channel] {
            let mut vector = vec![0.0f64; size];
            for offset in 0..size {
                vector[offset] = kernel[offset.abs_diff(radius)].0;
            }
            for y in 0..size {
                for x in 0..size {
                    matrix[y][x] += weight * vector[y] * vector[x];
                }
            }
        }
        let mut response = vec![1.0 / (size as f64).sqrt(); size];
        for _ in 0..64 {
            let mut next = vec![0.0f64; size];
            for (row, target) in next.iter_mut().enumerate() {
                *target = matrix[row]
                    .iter()
                    .zip(&response)
                    .map(|(value, input)| value * input)
                    .sum();
            }
            let norm = next.iter().map(|value| value * value).sum::<f64>().sqrt();
            require(
                norm.is_finite() && norm > 0.0,
                "halation rank-one fit requires positive matrix energy",
            )?;
            for value in &mut next {
                *value /= norm;
            }
            let delta = next
                .iter()
                .zip(&response)
                .map(|(next, previous)| (next - previous).abs())
                .sum::<f64>();
            response = next;
            if delta < 1.0e-12 {
                break;
            }
        }
        let transformed = matrix
            .iter()
            .map(|row| {
                row.iter()
                    .zip(&response)
                    .map(|(value, input)| value * input)
                    .sum::<f64>()
            })
            .collect::<Vec<_>>();
        let eigenvalue: f64 = response
            .iter()
            .zip(transformed)
            .map(|(left, right)| left * right)
            .sum();
        let target_energy = components[channel]
            .iter()
            .map(|(weight, kernel)| {
                weight * (kernel[0].0 + 2.0 * kernel[1..].iter().map(|(tap, _)| tap).sum::<f64>())
            })
            .sum::<f64>();
        let scale = eigenvalue.sqrt();
        let energy = response.iter().sum::<f64>() * scale;
        require(
            energy.is_finite() && energy.abs() > 1.0e-12,
            "halation rank-one fit requires nonzero normalized energy",
        )?;
        for offset in 0..=radius {
            let low = response[radius - offset];
            let high = response[radius + offset];
            let tap = 0.5 * (low + high) * scale * target_energy / energy;
            fitted[channel].push((offset, tap));
        }
    }
    Ok(AxisFit::from_components(&fitted))
}

fn rank_one_bounce(
    sigma_first: [f64; 3],
    amount: [f64; 3],
    decay: &[f64],
    limit: usize,
    truncate: bool,
) -> Result<AxisFit> {
    let mut components: [ChannelComponents; 3] = std::array::from_fn(|_| Vec::new());
    for channel in 0..3 {
        if amount[channel] == 0.0 {
            continue;
        }
        for (index, weight) in decay.iter().copied().enumerate() {
            let sigma = (sigma_first[channel] * ((index + 1) as f64).sqrt()).max(1.0e-6);
            components[channel].push((weight, gaussian(sigma, limit, truncate)?));
        }
    }
    rank_one_components(components)
}

#[derive(Clone, Debug, PartialEq)]
pub(super) struct HalationFit {
    pub scatter_components: Vec<AxisFit>,
    pub bounce_components: Vec<AxisFit>,
    pub scatter_identity: [f32; 4],
    pub scatter_active: bool,
    pub bounce_active: bool,
    pub amount: [f32; 4],
    pub divisor: [f32; 4],
}

impl HalationFit {
    pub fn new(parameters: &RuntimePhotoParams, width: usize, height: usize) -> Result<Self> {
        let pixel_size = parameters.camera.film_format_mm * 1000.0 / width.max(height) as f64;
        Self::new_with_pitch(parameters, pixel_size, MAX_RADIUS, false)
    }

    /// Build the fitted components at an explicit pitch. Tiled/canonical
    /// execution uses a bounded native residual (`truncate = true`) and the
    /// canonical full response (`truncate = false`).
    pub fn new_with_pitch(
        parameters: &RuntimePhotoParams,
        pixel_size: f64,
        limit: usize,
        truncate: bool,
    ) -> Result<Self> {
        let h = &parameters.film_render.halation;
        require(
            pixel_size.is_finite() && pixel_size > 0.0,
            "halation requires a finite positive pixel size",
        )?;
        require(
            h.scatter_amount.is_finite()
                && (0.0..=1.0).contains(&h.scatter_amount)
                && h.scatter_spatial_scale.is_finite()
                && h.scatter_spatial_scale >= 0.0
                && h.halation_amount.is_finite()
                && h.halation_amount >= 0.0
                && h.halation_spatial_scale.is_finite()
                && h.halation_spatial_scale >= 0.0
                && h.halation_n_bounces <= 4
                && h.halation_bounce_decay.is_finite()
                && (0.0..=1.0).contains(&h.halation_bounce_decay)
                && h.scatter_tail_weight
                    .iter()
                    .chain(h.halation_strength.iter())
                    .all(|value| value.is_finite() && *value >= 0.0)
                && h.scatter_tail_weight.iter().all(|value| *value <= 1.0)
                && h.scatter_core_um
                    .iter()
                    .chain(h.scatter_tail_um.iter())
                    .chain(h.halation_first_sigma_um.iter())
                    .all(|value| value.is_finite() && *value >= 0.0),
            "halation controls exceed the fitted revision 1 envelope",
        )?;
        let sigma_core = h
            .scatter_core_um
            .map(|value| value * h.scatter_spatial_scale / pixel_size);
        let lambda_tail = h
            .scatter_tail_um
            .map(|value| value * h.scatter_spatial_scale / pixel_size);
        let scatter_active = h.scatter_amount > 0.0
            && (sigma_core.iter().any(|value| *value > 0.0)
                || lambda_tail.iter().any(|value| *value > 0.0));
        let mut scatter_components = Vec::new();
        if scatter_active {
            scatter_components.push(component(
                sigma_core.map(|value| value.max(1.0e-6)),
                std::array::from_fn(|channel| {
                    h.scatter_amount * (1.0 - h.scatter_tail_weight[channel])
                }),
                limit,
                truncate,
            )?);
            for &(amplitude, ratio) in &EXPONENTIAL_FIT {
                scatter_components.push(component(
                    lambda_tail.map(|value| (ratio * value).max(1.0e-6)),
                    std::array::from_fn(|channel| {
                        amplitude * h.scatter_amount * h.scatter_tail_weight[channel]
                    }),
                    limit,
                    truncate,
                )?);
            }
        }

        let sigma_first = h
            .halation_first_sigma_um
            .map(|value| value * h.halation_spatial_scale / pixel_size);
        let amount = h.halation_strength.map(|value| value * h.halation_amount);
        let bounce_active = h.halation_n_bounces >= 1
            && amount.iter().any(|value| *value > 0.0)
            && sigma_first.iter().any(|value| *value > 0.0);
        let mut bounce_components = Vec::new();
        if bounce_active {
            let mut decay = (0..h.halation_n_bounces)
                .map(|index| h.halation_bounce_decay.powi(index as i32))
                .collect::<Vec<_>>();
            let total = decay.iter().sum::<f64>();
            require(
                total.is_finite() && total > 0.0,
                "halation bounce normalization must be finite and positive",
            )?;
            for value in &mut decay {
                *value /= total;
            }
            // Fit one genuine rank-one 2D operator to the complete normalized
            // multi-bounce response. It preserves the dominant response shape
            // without N recurrences or artificial cross-component products.
            bounce_components.push(rank_one_bounce(
                sigma_first,
                amount,
                &decay,
                limit,
                truncate,
            )?);
        }
        let divisor = if bounce_active && h.halation_renormalize {
            amount.map(|value| 1.0 + value)
        } else {
            [1.0; 3]
        };
        require(
            amount
                .iter()
                .chain(divisor.iter())
                .all(|value| value.is_finite() && *value >= 0.0 && *value <= f32::MAX as f64)
                && divisor.iter().all(|value| *value > 0.0),
            "halation derived channel strength exceeds the finite f32 envelope",
        )?;
        Ok(Self {
            scatter_components,
            bounce_components,
            scatter_identity: if scatter_active {
                let identity = (1.0 - h.scatter_amount) as f32;
                [identity, identity, identity, 0.0]
            } else {
                [1.0, 1.0, 1.0, 0.0]
            },
            scatter_active,
            bounce_active,
            amount: [amount[0] as f32, amount[1] as f32, amount[2] as f32, 0.0],
            divisor: [divisor[0] as f32, divisor[1] as f32, divisor[2] as f32, 0.0],
        })
    }

    #[cfg(test)]
    pub fn maximum_radius(&self) -> u32 {
        self.scatter_components
            .iter()
            .chain(&self.bounce_components)
            .flat_map(|component| component.radii)
            .max()
            .unwrap_or(0)
    }

    pub fn vertical_halo(&self) -> u32 {
        // Components within one response share an input, while bounce consumes
        // the completed scatter response.
        let radius = |components: &[AxisFit]| {
            components
                .iter()
                .flat_map(|component| component.radii)
                .max()
                .unwrap_or(0)
        };
        radius(&self.scatter_components) + radius(&self.bounce_components)
    }

    pub fn heap_bytes(&self) -> u64 {
        self.scatter_components
            .iter()
            .chain(&self.bounce_components)
            .map(|component| component.taps.len() * std::mem::size_of::<[f32; 4]>())
            .sum::<usize>() as u64
    }

    #[cfg(test)]
    fn components_energy(components: &[AxisFit], channel: usize) -> f64 {
        components
            .iter()
            .map(|component| component.channel_energy(channel))
            .sum()
    }

    #[cfg(test)]
    fn flat_response(&self, channel: usize) -> f64 {
        let scattered = self.scatter_identity[channel] as f64
            + Self::components_energy(&self.scatter_components, channel);
        let bounced = if self.bounce_active {
            self.amount[channel] as f64
                * Self::components_energy(&self.bounce_components, channel)
                * scattered
        } else {
            0.0
        };
        (scattered + bounced) / self.divisor[channel] as f64
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fitted_components_preserve_mass_and_reference_renormalization() {
        let mut parameters = super::super::halation_fixture();
        let fit = HalationFit::new(&parameters, 2048, 1536).unwrap();
        assert!(fit.scatter_active && fit.bounce_active);
        for channel in 0..3 {
            if fit.amount[channel] > 0.0 {
                assert!(
                    (HalationFit::components_energy(&fit.bounce_components, channel) - 1.0).abs()
                        < 2.0e-6
                );
            }
            let scatter = fit.scatter_identity[channel] as f64
                + HalationFit::components_energy(&fit.scatter_components, channel);
            assert!((scatter - 1.0).abs() < 0.001);
            assert!((fit.flat_response(channel) - scatter).abs() < 2.0e-6);
        }
        parameters.film_render.halation.halation_renormalize = false;
        let unrenormalized = HalationFit::new(&parameters, 2048, 1536).unwrap();
        for channel in 0..3 {
            let scatter = unrenormalized.scatter_identity[channel] as f64
                + HalationFit::components_energy(&unrenormalized.scatter_components, channel);
            let expected = scatter
                * (1.0
                    + unrenormalized.amount[channel] as f64
                        * HalationFit::components_energy(
                            &unrenormalized.bounce_components,
                            channel,
                        ));
            assert!((unrenormalized.flat_response(channel) - expected).abs() < 2.0e-6);
        }
        parameters.film_render.halation.scatter_amount = 1.0;
        parameters.film_render.halation.scatter_tail_weight = [1.0; 3];
        let exponential = HalationFit::new(&parameters, 2048, 1536).unwrap();
        for channel in 0..3 {
            assert!(
                (HalationFit::components_energy(&exponential.scatter_components, channel) - 0.9999)
                    .abs()
                    < 2.0e-6
            );
        }
    }

    #[test]
    fn zero_decay_and_disabled_branches_match_scientific_control_flow() {
        let mut parameters = super::super::halation_fixture();
        parameters.film_render.halation.halation_bounce_decay = 0.0;
        let fit = HalationFit::new(&parameters, 2048, 1536).unwrap();
        assert_eq!(fit.bounce_components.len(), 1);
        assert!((HalationFit::components_energy(&fit.bounce_components, 0) - 1.0).abs() < 2.0e-6);
        parameters.film_render.halation.halation_n_bounces = 0;
        parameters.film_render.halation.halation_renormalize = true;
        let no_bounces = HalationFit::new(&parameters, 2048, 1536).unwrap();
        assert!(!no_bounces.bounce_active && no_bounces.bounce_components.is_empty());
        assert_eq!(no_bounces.divisor, [1.0, 1.0, 1.0, 0.0]);
        parameters.film_render.halation.scatter_amount = 0.0;
        let no_scatter = HalationFit::new(&parameters, 2048, 1536).unwrap();
        assert!(!no_scatter.scatter_active && no_scatter.scatter_components.is_empty());
    }

    #[test]
    fn paired_scatter_components_match_scalar_reference_on_finer_wave_edges() {
        fn reflect(index: isize, size: usize) -> usize {
            let period = 2 * size as isize;
            let mut folded = index.rem_euclid(period);
            if folded >= size as isize {
                folded = period - 1 - folded;
            }
            folded as usize
        }
        fn filter(
            input: &spektrafilm::RgbImage,
            fit: &AxisFit,
            axis: usize,
        ) -> spektrafilm::RgbImage {
            let mut output = spektrafilm::RgbImage::zeros(input.width, input.height);
            for y in 0..input.height {
                for x in 0..input.width {
                    for channel in 0..3 {
                        let base = (y * input.width + x) * 3 + channel;
                        let mut value = fit.taps[0][channel] as f64 * input.data[base];
                        for (offset, tap) in fit
                            .taps
                            .iter()
                            .enumerate()
                            .take(fit.radii[channel] as usize + 1)
                            .skip(1)
                        {
                            let weight = tap[channel] as f64;
                            for sign in [-1isize, 1isize] {
                                let (mut sx, mut sy) = (x as isize, y as isize);
                                if axis == 0 {
                                    sx += sign * offset as isize;
                                } else {
                                    sy += sign * offset as isize;
                                }
                                value += weight
                                    * input.data[(reflect(sy, input.height) * input.width
                                        + reflect(sx, input.width))
                                        * 3
                                        + channel];
                            }
                        }
                        if axis == 0 {
                            value *= fit.weights[channel] as f64;
                        }
                        output.data[base] = value;
                    }
                }
            }
            output
        }

        let mut parameters = super::super::halation_fixture();
        parameters.camera.film_format_mm = 3.5;
        parameters.film_render.halation.halation_amount = 0.0;
        let parameters = spektrafilm::runtime::params_builder::digest_params(&parameters);
        let input = spektrafilm::RgbImage::from_fn(257, 129, |x, y| {
            let value = if (x + y) % 2 == 0 { 0.05 } else { 0.9 };
            [value, value * 0.8, value * 0.6]
        });
        let pixel_size = parameters.camera.film_format_mm * 1000.0 / 257.0;
        let expected = spektrafilm::model::diffusion::apply_halation_um(
            &input,
            &parameters.film_render.halation,
            pixel_size,
        );
        let fit = HalationFit::new(&parameters, 257, 129).unwrap();
        let mut actual = spektrafilm::RgbImage::from_fn(input.width, input.height, |x, y| {
            let base = (y * input.width + x) * 3;
            std::array::from_fn(|channel| {
                fit.scatter_identity[channel] as f64 * input.data[base + channel]
            })
        });
        for component in &fit.scatter_components {
            let filtered = filter(&filter(&input, component, 1), component, 0);
            for (destination, value) in actual.data.iter_mut().zip(filtered.data) {
                *destination += value;
            }
        }
        let maximum = actual
            .data
            .iter()
            .zip(&expected.data)
            .map(|(actual, expected)| (actual - expected).abs())
            .fold(0.0f64, f64::max);
        assert!(maximum < 2.0e-5, "maximum scatter discrepancy {maximum}");
    }

    #[test]
    fn zero_sigma_channels_are_exact_deltas_not_constant_kernels() {
        let mut parameters = super::super::halation_fixture();
        parameters.film_render.halation.scatter_core_um = [0.0, 2.0, 1.6];
        parameters.film_render.halation.scatter_tail_um = [0.0, 9.7, 9.1];
        parameters.film_render.halation.scatter_tail_weight = [0.0, 0.65, 0.67];
        parameters.film_render.halation.halation_first_sigma_um = [0.0, 65.0, 65.0];
        parameters.film_render.halation.halation_strength = [0.0, 0.015, 0.0];
        let fit = HalationFit::new(&parameters, 2048, 1536).unwrap();
        for component in &fit.scatter_components {
            assert_eq!(component.taps[0][0], 1.0);
            for offset in 1..=component.radii[0] as usize {
                assert_eq!(
                    component.taps[offset][0], 0.0,
                    "zero-sigma channel produced a constant kernel at offset {offset}"
                );
            }
        }
        for component in &fit.bounce_components {
            assert_eq!(component.taps[0][0], 0.0);
        }
    }

    #[test]
    fn canonical_halation_fit_admits_strong_high_resolution_where_native_rejects() {
        let mut parameters = super::super::halation_fixture();
        parameters.film_render.halation.halation_spatial_scale = 2.0;
        let width = 6144usize;
        let height = 4096usize;
        let pitch = 35_000.0 / width as f64;
        assert!(
            HalationFit::new(&parameters, width, height).is_err(),
            "native halation should exceed the 128-pixel envelope at this scale"
        );
        let factor = width.div_ceil(2048);
        let canonical =
            HalationFit::new_with_pitch(&parameters, pitch * factor as f64, MAX_RADIUS, false)
                .unwrap();
        assert!(canonical.maximum_radius() <= MAX_RADIUS as u32);
        let residual =
            HalationFit::new_with_pitch(&parameters, pitch, NATIVE_CORE_RADIUS, true).unwrap();
        assert!(residual.maximum_radius() <= NATIVE_CORE_RADIUS as u32);
        for channel in 0..3 {
            assert!((canonical.flat_response(channel) - 1.0).abs() < 1.0e-4);
            // The residual is a bounded high-pass correction; its retained
            // mass is at most the complete response.
            let retained = residual.flat_response(channel);
            assert!((0.0..=1.0 + 1.0e-6).contains(&retained), "{retained}");
        }
    }

    #[test]
    fn unsupported_sigmas_and_counts_are_rejected_without_clamping() {
        let mut parameters = super::super::halation_fixture();
        parameters.film_render.halation.halation_n_bounces = 5;
        assert!(HalationFit::new(&parameters, 2048, 1536).is_err());
        parameters.film_render.halation.halation_n_bounces = 3;
        parameters.film_render.halation.halation_first_sigma_um = [5000.0; 3];
        assert!(HalationFit::new(&parameters, 2048, 1536).is_err());
        parameters.film_render.halation.halation_first_sigma_um = [65.0; 3];
        parameters.film_render.halation.scatter_tail_weight[0] = f64::NAN;
        assert!(HalationFit::new(&parameters, 2048, 1536).is_err());
        parameters.film_render.halation.scatter_tail_weight = [0.78, 0.65, 0.67];
        parameters.film_render.halation.halation_strength = [f64::MAX, 0.0, 0.0];
        parameters.film_render.halation.halation_amount = 2.0;
        assert!(HalationFit::new(&parameters, 2048, 1536).is_err());
        parameters.film_render.halation.halation_amount = 1.0;
        parameters.film_render.halation.halation_strength = [f32::MAX as f64 * 2.0, 0.0, 0.0];
        assert!(HalationFit::new(&parameters, 2048, 1536).is_err());
    }
}
