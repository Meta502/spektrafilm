use spektrafilm::error::Result;
use spektrafilm::params::RuntimePhotoParams;

use super::require;

pub(super) const MAX_RADIUS: usize = 128;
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

fn yvv_half_response(sigma: f64, radius: usize) -> Vec<f64> {
    let q = if sigma >= 2.5 {
        0.98711 * sigma - 0.96330
    } else {
        3.97156 - 4.14554 * (1.0 - 0.26891 * sigma).sqrt()
    };
    let q2 = q * q;
    let q3 = q2 * q;
    let b0 = 1.57825 + 2.44413 * q + 1.4281 * q2 + 0.422205 * q3;
    let b1 = (2.44413 * q + 2.85619 * q2 + 1.26661 * q3) / b0;
    let b2 = -(1.4281 * q2 + 1.26661 * q3) / b0;
    let b3 = 0.422205 * q3 / b0;
    let b = 1.0 - (b1 + b2 + b3);
    let context = (12.0 * sigma).ceil() as usize;
    let center = context;
    let size = 2 * context + 1;
    let mut forward = vec![0.0f64; size];
    let (mut w1, mut w2, mut w3) = (0.0, 0.0, 0.0);
    for (index, value) in forward.iter_mut().enumerate() {
        let input = if index == center { 1.0 } else { 0.0 };
        let filtered = b * input + b1 * w1 + b2 * w2 + b3 * w3;
        *value = filtered;
        w3 = w2;
        w2 = w1;
        w1 = filtered;
    }
    let mut response = vec![0.0f64; size];
    let (mut y1, mut y2, mut y3) = (0.0, 0.0, 0.0);
    for index in (0..size).rev() {
        let value = b * forward[index] + b1 * y1 + b2 * y2 + b3 * y3;
        response[index] = value;
        y3 = y2;
        y2 = y1;
        y1 = value;
    }
    (0..=radius)
        .map(|offset| response[center + offset])
        .collect()
}

fn gaussian(sigma: f64) -> Result<Vec<(f64, usize)>> {
    require(
        sigma.is_finite() && sigma >= 0.0,
        "halation Gaussian sigmas must be finite and nonnegative",
    )?;
    if sigma == 0.0 {
        return Ok(vec![(1.0, 0); MAX_RADIUS + 1]);
    }
    let radius = (3.0 * sigma + 0.5) as usize;
    require(
        radius <= MAX_RADIUS,
        "halation three-sigma support exceeds the 128-pixel fitted envelope",
    )?;
    let mut result = vec![(0.0, 0); MAX_RADIUS + 1];
    if radius == 0 {
        result[0] = (1.0, 0);
        return Ok(result);
    }
    let half = if sigma >= 3.0 {
        yvv_half_response(sigma, radius)
    } else {
        (0..=radius)
            .map(|offset| (-0.5 * (offset as f64 / sigma).powi(2)).exp())
            .collect()
    };
    let total = half[0] + 2.0 * half[1..].iter().sum::<f64>();
    for offset in 0..=radius {
        result[offset] = (half[offset] / total, offset);
    }
    Ok(result)
}

fn component(sigmas: [f64; 3], weights: [f64; 3]) -> Result<AxisFit> {
    let mut components: [Vec<(usize, f64)>; 3] = std::array::from_fn(|_| Vec::new());
    for channel in 0..3 {
        let kernel = gaussian(sigmas[channel])?;
        for (offset, &(tap, _)) in kernel.iter().enumerate().take(MAX_RADIUS + 1) {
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

fn rank_one_bounce(sigma_first: [f64; 3], amount: [f64; 3], decay: &[f64]) -> Result<AxisFit> {
    let mut components: [ChannelComponents; 3] = std::array::from_fn(|_| Vec::new());
    for channel in 0..3 {
        if amount[channel] == 0.0 {
            continue;
        }
        for (index, weight) in decay.iter().copied().enumerate() {
            let sigma = (sigma_first[channel] * ((index + 1) as f64).sqrt()).max(1.0e-6);
            components[channel].push((weight, gaussian(sigma)?));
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
        let h = &parameters.film_render.halation;
        let pixel_size = parameters.camera.film_format_mm * 1000.0 / width.max(height) as f64;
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
            )?);
            for &(amplitude, ratio) in &EXPONENTIAL_FIT {
                scatter_components.push(component(
                    lambda_tail.map(|value| (ratio * value).max(1.0e-6)),
                    std::array::from_fn(|channel| {
                        amplitude * h.scatter_amount * h.scatter_tail_weight[channel]
                    }),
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
            bounce_components.push(rank_one_bounce(sigma_first, amount, &decay)?);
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

    pub fn maximum_radius(&self) -> u32 {
        self.scatter_components
            .iter()
            .chain(&self.bounce_components)
            .flat_map(|component| component.radii)
            .max()
            .unwrap_or(0)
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
