//! Physical-band channel-independent Microstructure (spec #51, ticket #61).
//!
//! Mirrors `spektrafilm/model/microstructure.py`. The field is one scalar
//! lognormal clumping factor shared by every film density channel and defined
//! by absolute physical lattice cells, so crops, tiles, and row-width changes
//! cannot shift the smooth field. Two linear value-noise bands carry the
//! Gaussian clumping covariance; weights were fitted once against the
//! area-integrated scientific model.

use rayon::prelude::*;

pub const MICROSTRUCTURE_EFFECT: u64 = 0x4D49_4352; // "MICR"
const BAND_CONST: u64 = 0x9E37_79B9_7F4A_7C15;
const MIX_A: u64 = 0xBF58_476D_1CE4_E5B9;
const MIX_B: u64 = 0x94D0_49BB_1331_11EB;
const CELL_X: u64 = 0xD1B5_4A32_D192_ED03;
const CELL_Y: u64 = 0x8CB9_2BA7_2F3D_8DD7;
const BAND_RATIOS: [f64; 2] = [2.0, 4.0];
const BAND_VARIANCE_WEIGHTS: [f64; 2] = [1.76764, 0.48236];
const TWO_PI: f64 = std::f64::consts::TAU;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MicrostructureBands {
    pub pixel_size_um: f64,
    pub sigma_um: f64,
    pub amplitude_um: f64,
    pub band_cell_um: [f64; 2],
    pub band_amplitude: [f64; 2],
    pub variance: f64,
    pub log_variance: f64,
}

/// Device-uniform projection shared by every GPU host plan. Keeping the
/// conversion here prevents the Reference, Balanced and legacy paths from
/// drifting in their log-variance or amplitude mapping.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GpuMicroValues {
    pub variance: f32,
    pub log_sigma: f32,
    pub inv_std: f32,
    pub band_amplitude: [f32; 2],
    pub band_cell_um: [f32; 2],
}

impl MicrostructureBands {
    pub fn active(&self) -> bool {
        self.variance > 0.0 && self.amplitude_um > 0.0 && self.band_cell_um[0] > 0.0
    }

    pub fn log_sigma(&self) -> f64 {
        self.log_variance.sqrt()
    }

    pub fn inv_std(&self) -> f64 {
        if self.variance > 0.0 {
            1.0 / self.variance.sqrt()
        } else {
            0.0
        }
    }

    pub fn gpu_values(&self) -> GpuMicroValues {
        GpuMicroValues {
            variance: self.variance as f32,
            log_sigma: self.log_sigma() as f32,
            inv_std: self.inv_std() as f32,
            band_amplitude: [self.band_amplitude[0] as f32, self.band_amplitude[1] as f32],
            band_cell_um: [self.band_cell_um[0] as f32, self.band_cell_um[1] as f32],
        }
    }
}

fn splitmix64(value: u64) -> u64 {
    let mut x = value;
    x ^= x >> 30;
    x = x.wrapping_mul(MIX_A);
    x ^= x >> 27;
    x = x.wrapping_mul(MIX_B);
    x ^ (x >> 31)
}

fn cell_normal(ix: i64, iy: i64, seed: u64, band: usize) -> f64 {
    let key = seed
        ^ MICROSTRUCTURE_EFFECT
        ^ splitmix64((ix as u64).wrapping_add(CELL_X))
        ^ splitmix64((iy as u64).wrapping_add(CELL_Y))
        ^ ((band as u64 + 1).wrapping_mul(0x9E37_79B1));
    let first = splitmix64(key ^ BAND_CONST);
    let second = splitmix64(first ^ MIX_B);
    let inv = 1.0 / 9_007_199_254_740_992.0;
    let u1 = (((first >> 11) as f64) * inv).max(inv);
    let u2 = ((second >> 11) as f64) * inv;
    (-2.0 * u1.ln()).sqrt() * (TWO_PI * u2).cos()
}

fn value_noise(x_um: f64, y_um: f64, cell_um: f64, seed: u64, band: usize) -> f64 {
    let cx = x_um / cell_um;
    let cy = y_um / cell_um;
    let ix = cx.floor() as i64;
    let iy = cy.floor() as i64;
    let fx = cx - ix as f64;
    let fy = cy - iy as f64;
    let n00 = cell_normal(ix, iy, seed, band);
    let n10 = cell_normal(ix + 1, iy, seed, band);
    let n01 = cell_normal(ix, iy + 1, seed, band);
    let n11 = cell_normal(ix + 1, iy + 1, seed, band);
    let top = n00 + fx * (n10 - n00);
    let bottom = n01 + fx * (n11 - n01);
    top + fy * (bottom - top)
}

fn exit_variance(pitch_um: f64, sigma_um: f64, amplitude_um: f64) -> f64 {
    if amplitude_um <= 0.0 || pitch_um <= 0.0 {
        return 0.0;
    }
    let white = amplitude_um * amplitude_um / (pitch_um * pitch_um);
    if sigma_um <= 0.0 {
        return white;
    }
    let ratio = pitch_um / (2.0 * sigma_um);
    let kernel = if ratio < 0.1 {
        let t2 = ratio * ratio;
        1.0 - t2 / 6.0 + 7.0 * t2 * t2 / 180.0
    } else {
        let area = 2.0
            * (pitch_um * std::f64::consts::PI.sqrt() * sigma_um * libm::erf(ratio)
                - 2.0 * sigma_um * sigma_um * (-(-ratio * ratio).exp_m1()));
        area / (pitch_um * pitch_um)
    };
    white * kernel * kernel * ratio * ratio / std::f64::consts::PI
}

pub fn bands(micro_structure: [f64; 2], pixel_size_um: f64) -> MicrostructureBands {
    let pitch = if pixel_size_um.is_finite() && pixel_size_um > 0.0 {
        pixel_size_um
    } else {
        1.0
    };
    let sigma = if micro_structure[0].is_finite() {
        micro_structure[0].max(0.0)
    } else {
        0.0
    };
    let amplitude = if micro_structure[1].is_finite() {
        micro_structure[1].max(0.0) * 0.001
    } else {
        0.0
    };
    let variance = exit_variance(pitch, sigma, amplitude);
    // Smoothstep blend between the resolved physical scale and the
    // aperture-inclusive sub-pixel scale. It equals the stored blur at
    // sigma == pitch and approaches the pixel footprint below it, with no
    // threshold jump.
    let aperture_scale = (sigma * sigma + pitch * pitch / 12.0).sqrt();
    let t = (sigma / pitch).min(1.0);
    let blend = 3.0 * t * t - 2.0 * t * t * t;
    let band_scale = aperture_scale + (sigma - aperture_scale) * blend;
    let cells = [band_scale * BAND_RATIOS[0], band_scale * BAND_RATIOS[1]];
    let scale = variance.max(0.0).sqrt();
    let amplitudes = [
        scale * BAND_VARIANCE_WEIGHTS[0].sqrt(),
        scale * BAND_VARIANCE_WEIGHTS[1].sqrt(),
    ];
    MicrostructureBands {
        pixel_size_um: pitch,
        sigma_um: sigma,
        amplitude_um: amplitude,
        band_cell_um: cells,
        band_amplitude: amplitudes,
        variance,
        log_variance: variance.ln_1p(),
    }
}

/// One scalar physical-band field with point variance `bands.variance`.
pub fn standardized(
    width: usize,
    height: usize,
    bands: &MicrostructureBands,
    seed: u64,
    origin_px: [f64; 2],
) -> Vec<f64> {
    let mut out = vec![0.0; width * height];
    if !bands.active() || width == 0 || height == 0 {
        return out;
    }
    out.par_chunks_mut(width).enumerate().for_each(|(y, row)| {
        let y_um = (y as f64 + 0.5 + origin_px[0]) * bands.pixel_size_um;
        for (x, value) in row.iter_mut().enumerate() {
            let x_um = (x as f64 + 0.5 + origin_px[1]) * bands.pixel_size_um;
            let mut sum = 0.0;
            for band in 0..2 {
                sum += bands.band_amplitude[band]
                    * value_noise(x_um, y_um, bands.band_cell_um[band], seed, band);
            }
            *value = sum;
        }
    });
    out
}

/// Mean-one lognormal clumping factor for one shared scalar field.
pub fn synthesize(
    width: usize,
    height: usize,
    micro_structure: [f64; 2],
    pixel_size_um: f64,
    seed: u64,
    origin_px: [f64; 2],
) -> Vec<f64> {
    let bands = bands(micro_structure, pixel_size_um);
    let mut out = vec![1.0; width * height];
    if !bands.active() {
        return out;
    }
    let field = standardized(width, height, &bands, seed, origin_px);
    let log_sigma = bands.log_variance.sqrt();
    let inv_std = 1.0 / bands.variance.sqrt();
    let half_log = 0.5 * bands.log_variance;
    out.par_iter_mut()
        .zip(field.par_iter())
        .for_each(|(value, z)| {
            *value = (-half_log + log_sigma * inv_std * z).exp();
        });
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mean(values: &[f64]) -> f64 {
        values.iter().sum::<f64>() / values.len() as f64
    }

    fn variance(values: &[f64]) -> f64 {
        let m = mean(values);
        values.iter().map(|v| (v - m) * (v - m)).sum::<f64>() / values.len() as f64
    }

    fn block_reduce(values: &[f64], width: usize, height: usize, block: usize) -> Vec<f64> {
        let out_width = width.div_ceil(block);
        let out_height = height.div_ceil(block);
        let mut out = vec![0.0; out_width * out_height];
        let mut count = vec![0.0; out_width * out_height];
        for y in 0..height {
            for x in 0..width {
                let oy = y / block;
                let ox = x / block;
                out[oy * out_width + ox] += values[y * width + x];
                count[oy * out_width + ox] += 1.0;
            }
        }
        for (value, n) in out.iter_mut().zip(count) {
            *value /= n;
        }
        out
    }

    #[test]
    fn field_is_crop_and_width_invariant() {
        let complete = synthesize(300, 300, [4.0, 3000.0], 8.0, 3, [0.0, 0.0]);
        let crop = synthesize(100, 100, [4.0, 3000.0], 8.0, 3, [100.0, 100.0]);
        for y in 0..100 {
            for x in 0..100 {
                let a = crop[y * 100 + x];
                let b = complete[(y + 100) * 300 + x + 100];
                assert_eq!(a.to_bits(), b.to_bits(), "crop mismatch at {x},{y}");
            }
        }
        // Non-diagonal tile origin: index 0 is the row, index 1 the column.
        let tile = synthesize(64, 48, [4.0, 3000.0], 8.0, 3, [32.0, 96.0]);
        for y in 0..48 {
            for x in 0..64 {
                assert_eq!(
                    tile[y * 64 + x].to_bits(),
                    complete[(y + 32) * 300 + x + 96].to_bits(),
                    "non-diagonal tile mismatch at {x},{y}"
                );
            }
        }
        let wide = synthesize(160, 96, [16.0, 3000.0], 8.0, 3, [0.0, 0.0]);
        let narrow = synthesize(64, 96, [16.0, 3000.0], 8.0, 3, [0.0, 0.0]);
        for y in 0..96 {
            for x in 0..64 {
                assert_eq!(wide[y * 160 + x].to_bits(), narrow[y * 64 + x].to_bits());
            }
        }
    }

    #[test]
    fn seed_repeats_and_independent_seeds_differ() {
        let a = synthesize(64, 64, [16.0, 3000.0], 8.0, 1, [0.0, 0.0]);
        let b = synthesize(64, 64, [16.0, 3000.0], 8.0, 1, [0.0, 0.0]);
        let c = synthesize(64, 64, [16.0, 3000.0], 8.0, 2, [0.0, 0.0]);
        assert_eq!(a, b);
        assert_ne!(a, c);
    }

    #[test]
    fn equal_area_variance_is_stable_across_sampling_density() {
        let coarse = synthesize(128, 128, [16.0, 3000.0], 16.0, 5, [0.0, 0.0]);
        let fine = synthesize(256, 256, [16.0, 3000.0], 8.0, 5, [0.0, 0.0]);
        let reduced = block_reduce(&fine, 256, 256, 2);
        let coarse_var = variance(&coarse);
        let reduced_var = variance(&reduced);
        assert!(
            (coarse_var / reduced_var - 1.0).abs() < 0.12,
            "{coarse_var} vs {reduced_var}"
        );
    }

    #[test]
    fn resolved_lag_covariance_matches_the_physical_response() {
        let pitch = 8.0;
        let bands = bands([16.0, 3000.0], pitch);
        let field = standardized(256, 256, &bands, 11, [0.0, 0.0]);
        let m = mean(&field);
        let var = variance(&field);
        for lag in [1usize, 2, 4] {
            let mut covariance = 0.0;
            let mut count = 0.0;
            for y in 0..256 {
                for x in 0..256 - lag {
                    covariance += (field[y * 256 + x] - m) * (field[y * 256 + x + lag] - m);
                    count += 1.0;
                }
            }
            let measured = covariance / count / var;
            let expected =
                (-((lag as f64 * pitch).powi(2)) / (4.0 * bands.sigma_um * bands.sigma_um)).exp();
            assert!(
                (measured - expected).abs() < 0.08,
                "lag {lag}: {measured} vs {expected}"
            );
        }
    }

    #[test]
    fn scalar_reference_matches_the_python_scientific_field() {
        // Python `synthesize_microstructure((3, 4), (8.0, 3000.0), 6.0,
        // seed=123)` on the same absolute lattice. The two scalar references
        // share the hash and band plan; the GPU stream is statistically equal
        // rather than stream-identical.
        let expected = [
            1.010_447_565_540_579_1,
            0.936_392_320_395_978_6,
            0.867_764_550_679_549_4,
            0.871_601_935_648_256_2,
            0.968_488_497_936_358_7,
            0.954_238_596_568_122_8,
            0.940_198_361_798_341_3,
            0.954_991_319_326_452_3,
            0.928_271_790_266_741_7,
            0.972_424_996_816_762_8,
            1.018_678_348_678_846_7,
            1.046_358_874_031_835_7,
        ];
        let actual = synthesize(4, 3, [8.0, 3000.0], 6.0, 123, [0.0, 0.0]);
        for (index, (actual, expected)) in actual.iter().zip(expected).enumerate() {
            assert!(
                (actual - expected).abs() < 1.0e-10,
                "sample {index}: {actual} vs {expected}"
            );
        }
    }

    #[test]
    fn zero_amplitude_is_an_exact_bypass_and_zero_blur_is_native_detail() {
        let ones = synthesize(32, 32, [16.0, 0.0], 8.0, 0, [0.0, 0.0]);
        assert!(ones.iter().all(|value| *value == 1.0));
        // Zero clumping blur is band-limited native detail with the
        // area-integrated variance, not a mathematical white process.
        let detail = synthesize(64, 64, [0.0, 3000.0], 8.0, 0, [0.0, 0.0]);
        assert!(detail.iter().any(|value| *value != 1.0));
    }
}
