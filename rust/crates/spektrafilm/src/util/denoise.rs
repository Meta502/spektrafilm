//! Sensor-noise reduction for camera RAW input, applied in linear light.
//!
//! Phone RAWs bypass the vendor ISP's noise reduction, so captured sensor
//! noise is carried straight into the film pipeline, where the log/density
//! curves, the stacked negative×print gamma, the grain stage and the final
//! unsharp mask all amplify it.  High-contrast scenes suffer most because the
//! develop-time auto-exposure lift raises the noisy shadows into the midtones.
//!
//! This module is a deliberately small, dependency-free edge-preserving filter
//! that runs on the decoded linear RGB image before any film stage, so both
//! the CPU and GPU engines receive the same cleaned input.  It is not part of
//! the film model: it approximates the capture-side noise reduction that a
//! vendor ISP would have applied to the preview stream.

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::image::RgbImage;

/// Spatial radius of the bilateral window; 3 gives a 7×7 kernel.
const RADIUS: isize = 3;
/// Standard deviation of the spatial Gaussian, in pixels.
const SPATIAL_SIGMA: f64 = 1.6;
/// Range gate, in multiples of the estimated noise sigma at the pixel.
const RANGE_SIGMA: f64 = 3.5;
/// Compensation for demosaic correlation: interpolated RAW noise is spatially
/// correlated, which lowers the Laplacian quantile compared with independent
/// noise, so the pointwise sigma is larger than the raw estimate.  Calibrated
/// on LibRaw AHD/PPG output; the filter stays well behaved if it is slightly
/// off because [`RANGE_SIGMA`] bounds the range gate.
const DEMOSAIC_CORRELATION: f64 = 1.8;
/// Mid-grey level used to normalise the shot-noise model.
const MID_GREY: f64 = 0.18;
/// Read-noise floor keeps the shot-noise model finite at black.
const READ_FLOOR: f64 = 1e-3;
/// Lower bound for the shot-noise scaling.  Pure shot-noise scaling would let
/// the range gate collapse toward black, but the film pipeline's `log10` stretch
/// amplifies relative noise exactly there (and sensors keep a read-noise floor),
/// so shadows are filtered with at least this fraction of the mid-grey gate.
const MIN_NOISE_SCALE: f64 = 0.5;
/// Upper bound for the estimated sigma, so texture-heavy frames cannot turn
/// the filter into a large blur.
const MAX_SIGMA: f64 = 0.06;
/// ISO at which the noise model is anchored (the lowest strength).
const ISO_ANCHOR: f64 = 100.0;
/// Strength added per doubling of ISO above the anchor.
const ISO_STRENGTH_PER_STOP: f64 = 0.2;
/// Minimum automatic strength; even clean captures carry some chroma noise.
const MIN_AUTO_STRENGTH: f64 = 0.15;
/// Sigma at which an ISO-less frame reaches full automatic strength.
const SIGMA_FULL_STRENGTH: f64 = 0.010;

/// What a denoise call actually did.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DenoiseStats {
    /// Strength used by the filter, in `0..=1`.
    pub strength: f64,
    /// Per-channel Gaussian noise sigma measured before filtering.
    pub sigma: [f64; 3],
}

/// Automatic strength from the capture ISO: 0.15 at ISO 100, +0.2 per stop,
/// saturating at 1.0.
pub fn auto_strength_from_iso(iso: f32) -> f64 {
    let iso = (iso as f64).max(ISO_ANCHOR);
    let stops = (iso / ISO_ANCHOR).log2();
    (MIN_AUTO_STRENGTH + ISO_STRENGTH_PER_STOP * stops).clamp(MIN_AUTO_STRENGTH, 1.0)
}

/// Automatic strength from the measured noise level, used when the caller has
/// no capture ISO.  Frames at or above [`SIGMA_FULL_STRENGTH`] get full
/// strength.  The demosaic-correlation compensation is applied here so the
/// mapping matches the pointwise noise the range gate sees.
pub fn auto_strength_from_sigma(sigma: [f64; 3]) -> f64 {
    let mean = sigma.iter().sum::<f64>() / sigma.len() as f64 * DEMOSAIC_CORRELATION;
    (mean / SIGMA_FULL_STRENGTH).clamp(MIN_AUTO_STRENGTH, 1.0)
}

/// Estimate the per-channel Gaussian noise sigma of a linear image.
///
/// The estimate uses the 25th percentile of the Laplacian magnitude on a
/// subsampled grid: robust against edges and texture (which inflate higher
/// percentiles) while still stable on small images.  For the 5-point
/// Laplacian kernel the 25th percentile of a Gaussian noise field is
/// `1.425·sigma`.
pub fn estimate_noise_sigma(image: &RgbImage) -> [f64; 3] {
    const LAPLACIAN_QUANTILE_SCALE: f64 = 1.425;
    let width = image.width;
    let height = image.height;
    if width < 3 || height < 3 {
        return [0.0; 3];
    }
    let step = if width * height > 2_000_000 { 2 } else { 1 };
    let mut sigma = [0.0; 3];
    for (channel, value) in sigma.iter_mut().enumerate() {
        let mut magnitudes = Vec::with_capacity(((width / step) + 1) * ((height / step) + 1));
        let row_stride = width * 3;
        for y in (1..height - 1).step_by(step) {
            for x in (1..width - 1).step_by(step) {
                let i = y * row_stride + x * 3 + channel;
                let center = image.data[i];
                let laplacian = image.data[i - row_stride]
                    + image.data[i + row_stride]
                    + image.data[i - 3]
                    + image.data[i + 3]
                    - 4.0 * center;
                magnitudes.push(laplacian.abs());
            }
        }
        if magnitudes.is_empty() {
            continue;
        }
        let index = ((magnitudes.len() as f64 - 1.0) * 0.25).round() as usize;
        let (_, value_at_index, _) = magnitudes.select_nth_unstable_by(index, |a, b| {
            a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal)
        });
        let raw_sigma = *value_at_index / LAPLACIAN_QUANTILE_SCALE;
        *value = if raw_sigma.is_finite() {
            raw_sigma.clamp(0.0, MAX_SIGMA)
        } else {
            0.0
        };
    }
    sigma
}

/// Automatic denoise: the strength scales with the capture ISO when known,
/// otherwise with the measured noise level.  The per-pixel range gate always
/// uses the measured sigma, so the filter adapts even when ISO is absent.
pub fn denoise_auto(image: &mut RgbImage, capture_iso: Option<f32>) -> DenoiseStats {
    let sigma = estimate_noise_sigma(image);
    let strength = match capture_iso {
        Some(iso) if iso > 0.0 => auto_strength_from_iso(iso),
        _ => auto_strength_from_sigma(sigma),
    };
    apply_bilateral(image, strength, sigma);
    DenoiseStats { strength, sigma }
}

/// Denoise with an explicit strength in `0..=1`; `0` is an exact no-op.
pub fn denoise_with_strength(image: &mut RgbImage, strength: f64) -> DenoiseStats {
    let strength = if strength.is_finite() {
        strength.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let sigma = estimate_noise_sigma(image);
    apply_bilateral(image, strength, sigma);
    DenoiseStats { strength, sigma }
}

/// Edge-preserving bilateral filter with a signal-dependent noise model.
///
/// The range gate at a pixel is
/// `strength · RANGE_SIGMA · DEMOSAIC_CORRELATION · sigma`, scaled by
/// `sqrt((value + read) / (mid-grey + read))` for shot-noise behaviour and
/// floored by [`MIN_NOISE_SCALE`] so the film pipeline's `log10` stretch does
/// not magnify unsmoothed shadow noise.  Neighbours beyond the gate receive
/// zero weight (Tukey range kernel), which preserves edges instead of
/// averaging across them.
fn apply_bilateral(image: &mut RgbImage, strength: f64, sigma: [f64; 3]) {
    let width = image.width;
    let height = image.height;
    if strength <= 0.0 || width < 3 || height < 3 {
        return;
    }

    let mut spatial = [[0.0f64; (RADIUS * 2 + 1) as usize]; (RADIUS * 2 + 1) as usize];
    for dy in -RADIUS..=RADIUS {
        for dx in -RADIUS..=RADIUS {
            let distance = (dy * dy + dx * dx) as f64;
            spatial[(dy + RADIUS) as usize][(dx + RADIUS) as usize] =
                (-distance / (2.0 * SPATIAL_SIGMA * SPATIAL_SIGMA)).exp();
        }
    }

    for channel in 0..3 {
        if sigma[channel] <= 0.0 {
            continue;
        }
        // A single f32 copy keeps the transient footprint small on full-sensor
        // develops (~48 MB at 12 MP instead of two f64 full images); rows are
        // written back in place because each worker owns a disjoint row.
        let source: Vec<f32> = image
            .data
            .par_chunks_exact(3)
            .map(|pixel| pixel[channel] as f32)
            .collect();
        let row_stride = width;
        let row_samples = width * 3;
        image
            .data
            .par_chunks_mut(row_samples)
            .enumerate()
            .for_each(|(y, row)| {
                let y_start = (y as isize - RADIUS).max(0) as usize;
                let y_end = ((y as isize + RADIUS) as usize).min(height - 1);
                for x in 0..width {
                    let center = source[y * row_stride + x] as f64;
                    let scale = (((center.max(0.0) + READ_FLOOR) / (MID_GREY + READ_FLOOR)).sqrt())
                        .max(MIN_NOISE_SCALE);
                    let gate =
                        strength * RANGE_SIGMA * sigma[channel] * DEMOSAIC_CORRELATION * scale;
                    let gate_squared = gate * gate;
                    if gate_squared < 1e-12 {
                        continue;
                    }
                    let x_start = (x as isize - RADIUS).max(0) as usize;
                    let x_end = ((x as isize + RADIUS) as usize).min(width - 1);
                    let mut sum = center;
                    let mut weight_sum = 1.0;
                    for yy in y_start..=y_end {
                        let row_offset = yy * row_stride;
                        let spatial_y = (yy as isize - y as isize + RADIUS) as usize;
                        for xx in x_start..=x_end {
                            let value = source[row_offset + xx] as f64;
                            let difference = value - center;
                            let range = 1.0 - (difference * difference) / gate_squared;
                            if range > 0.0 {
                                let weight = range
                                    * range
                                    * spatial[spatial_y]
                                        [(xx as isize - x as isize + RADIUS) as usize];
                                sum += weight * value;
                                weight_sum += weight;
                            }
                        }
                    }
                    row[x * 3 + channel] = sum / weight_sum;
                }
            });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::rngs::StdRng;
    use rand::SeedableRng;
    use rand_distr::{Distribution, StandardNormal};

    fn noisy_image(width: usize, height: usize, level: f64, sigma: f64, seed: u64) -> RgbImage {
        let mut rng = StdRng::seed_from_u64(seed);
        RgbImage::from_fn(width, height, |_, _| {
            let mut sample = [0.0; 3];
            for value in &mut sample {
                let noise: f64 = StandardNormal.sample(&mut rng);
                *value = (level + sigma * noise).clamp(0.0, 1.0);
            }
            sample
        })
    }

    fn channel_std(image: &RgbImage, channel: usize) -> f64 {
        let values: Vec<f64> = image.data.chunks_exact(3).map(|p| p[channel]).collect();
        let mean = values.iter().sum::<f64>() / values.len() as f64;
        (values.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / values.len() as f64).sqrt()
    }

    #[test]
    fn zero_strength_is_an_exact_noop() {
        let original = noisy_image(64, 48, 0.3, 0.01, 3);
        let mut filtered = original.clone();
        let stats = denoise_with_strength(&mut filtered, 0.0);
        assert_eq!(stats.strength, 0.0);
        assert_eq!(filtered, original);
    }

    #[test]
    fn reduces_noise_in_flat_regions() {
        let original = noisy_image(96, 96, 0.3, 0.01, 7);
        let mut filtered = original.clone();
        denoise_with_strength(&mut filtered, 1.0);
        for channel in 0..3 {
            let before = channel_std(&original, channel);
            let after = channel_std(&filtered, channel);
            assert!(
                after < before * 0.65,
                "channel {channel}: sigma {before:.4} -> {after:.4}"
            );
        }
    }

    #[test]
    fn preserves_hard_edges() {
        let mut image = RgbImage::from_fn(64, 48, |x, _| {
            if x < 32 {
                [0.05, 0.05, 0.05]
            } else {
                [0.6, 0.6, 0.6]
            }
        });
        let original = image.clone();
        denoise_with_strength(&mut image, 1.0);
        for y in 0..48 {
            for x in [30, 31, 32, 33] {
                let before = original.pixel(x, y);
                let after = image.pixel(x, y);
                assert!(
                    (after[0] - before[0]).abs() < 0.02,
                    "edge pixel ({x},{y}) moved {before:?} -> {after:?}"
                );
            }
        }
    }

    #[test]
    fn estimates_injected_noise_level() {
        for sigma in [0.005, 0.02] {
            let image = noisy_image(96, 96, 0.3, sigma, 11);
            let estimated = estimate_noise_sigma(&image);
            let mean = estimated.iter().sum::<f64>() / 3.0;
            assert!(
                mean > sigma * 0.6 && mean < sigma * 1.6,
                "injected {sigma}, estimated {estimated:?}"
            );
        }
    }

    #[test]
    fn auto_strength_tracks_iso() {
        assert!(auto_strength_from_iso(100.0) < auto_strength_from_iso(800.0));
        assert!(auto_strength_from_iso(800.0) < auto_strength_from_iso(3200.0));
        assert_eq!(auto_strength_from_iso(6400.0), 1.0);
        assert_eq!(auto_strength_from_iso(0.0), MIN_AUTO_STRENGTH);
    }

    #[test]
    fn auto_denoise_without_iso_still_reduces_noise() {
        let original = noisy_image(96, 96, 0.3, 0.01, 42);
        let mut filtered = original.clone();
        let stats = denoise_auto(&mut filtered, None);
        assert!(stats.strength > MIN_AUTO_STRENGTH);
        assert!(channel_std(&filtered, 1) < channel_std(&original, 1));
    }
}
