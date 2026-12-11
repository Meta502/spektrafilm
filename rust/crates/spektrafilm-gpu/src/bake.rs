//! Baked 3-D colour LUT for the pointwise part of the pipeline.
//!
//! The simulation pipeline is a pure per-pixel function once spatial and
//! stochastic effects are disabled.  Baking that function into a dense RGB to
//! RGB LUT lets a GPU evaluate it with one tetrahedrally interpolated lookup
//! per pixel, without porting the spectral maths to WGSL.
//!
//! The input is mapped through a logarithmic shaper before lookup.  Linear
//! input can span several stops while the output transfer curve amplifies
//! errors in the shadows; the shaper spends most LUT samples where they matter.

use spektrafilm::error::{Error, Result};
use spektrafilm::image::RgbImage;
use spektrafilm::params::RuntimePhotoParams;
use spektrafilm::runtime::params_builder::digest_params;
use spektrafilm::runtime::process::Simulator;

/// Logarithmic input shaper used by both the bake and the GPU shader.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Shaper {
    /// Largest input value represented by the LUT.
    pub max: f32,
    /// Soft knee: smaller values get more LUT samples.
    pub pivot: f32,
}

impl Shaper {
    pub fn new(max: f32, pivot: f32) -> Self {
        Self {
            max: max.max(1e-6),
            pivot: pivot.max(1e-6),
        }
    }

    /// Map a linear value to the normalised LUT coordinate.
    pub fn shape(self, value: f64) -> f64 {
        let max = self.max as f64;
        let pivot = self.pivot as f64;
        let denom = (1.0 + max / pivot).ln();
        let v = (1.0 + value.max(0.0) / pivot).ln() / denom;
        v.clamp(0.0, 1.0)
    }

    /// Map a normalised LUT coordinate back to a linear value.
    pub fn inverse(self, u: f64) -> f64 {
        let max = self.max as f64;
        let pivot = self.pivot as f64;
        let u = u.clamp(0.0, 1.0);
        ((1.0 + max / pivot).powf(u) - 1.0) * pivot
    }
}

impl Default for Shaper {
    fn default() -> Self {
        Self::new(8.0, 0.01)
    }
}

/// Input domain of a baked LUT.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum LutDomain {
    /// Logarithmic shaper with a shared maximum and pivot.
    Log(Shaper),
    /// Per-channel linear range.  Used for intermediate taps such as log
    /// exposure and CMY density, which are not linear-light RGB.
    Linear { min: [f32; 3], max: [f32; 3] },
}

impl LutDomain {
    pub fn linear(min: [f32; 3], max: [f32; 3]) -> Self {
        let mut lo = [0.0f32; 3];
        let mut hi = [0.0f32; 3];
        for c in 0..3 {
            lo[c] = min[c].min(max[c]);
            hi[c] = min[c].max(max[c]);
            if (hi[c] - lo[c]).abs() < 1e-6 {
                hi[c] = lo[c] + 1e-3;
            }
        }
        Self::Linear { min: lo, max: hi }
    }

    /// Normalise a value to `[0, 1]` for the LUT coordinate.
    pub fn normalize(&self, rgb: [f64; 3]) -> [f64; 3] {
        match self {
            Self::Log(shaper) => [
                shaper.shape(rgb[0]),
                shaper.shape(rgb[1]),
                shaper.shape(rgb[2]),
            ],
            Self::Linear { min, max } => {
                let mut out = [0.0; 3];
                for c in 0..3 {
                    let lo = min[c] as f64;
                    let hi = max[c] as f64;
                    out[c] = ((rgb[c] - lo) / (hi - lo)).clamp(0.0, 1.0);
                }
                out
            }
        }
    }

    /// Map a normalised LUT coordinate back to its input value.
    pub fn inverse(&self, u: [f64; 3]) -> [f64; 3] {
        match self {
            Self::Log(shaper) => [
                shaper.inverse(u[0]),
                shaper.inverse(u[1]),
                shaper.inverse(u[2]),
            ],
            Self::Linear { min, max } => {
                let mut out = [0.0; 3];
                for c in 0..3 {
                    let lo = min[c] as f64;
                    let hi = max[c] as f64;
                    out[c] = lo + u[c].clamp(0.0, 1.0) * (hi - lo);
                }
                out
            }
        }
    }
}

/// A dense RGB -> RGB LUT baked from the pointwise CPU pipeline.
#[derive(Clone, Debug)]
pub struct BakedLut {
    /// Number of samples along each axis.
    pub size: usize,
    pub domain: LutDomain,
    /// Interleaved RGB samples, indexed as `((b * size + g) * size + r) * 3`.
    pub data: Vec<f32>,
}

impl BakedLut {
    pub fn bytes(&self) -> usize {
        self.data.len() * std::mem::size_of::<f32>()
    }

    pub fn flat(&self) -> &[f32] {
        &self.data
    }

    /// Tetrahedral LUT lookup.  This mirrors `lut3d.wgsl` exactly and is used
    /// for CPU validation.
    pub fn sample(&self, rgb: [f64; 3]) -> [f64; 3] {
        let n = self.size;
        debug_assert!(n >= 2);
        let last = (n - 1) as f64;
        let u = self.domain.normalize(rgb);
        let mut p = [u[0] * last, u[1] * last, u[2] * last];
        for v in &mut p {
            *v = v.min(last);
        }
        let i = [
            (p[0].floor() as usize).min(n - 2),
            (p[1].floor() as usize).min(n - 2),
            (p[2].floor() as usize).min(n - 2),
        ];
        let f = [p[0] - i[0] as f64, p[1] - i[1] as f64, p[2] - i[2] as f64];
        let (fr, fg, fb) = (f[0], f[1], f[2]);
        let (r0, g0, b0) = (i[0], i[1], i[2]);

        let at = |dr: usize, dg: usize, db: usize, ch: usize| -> f64 {
            let idx = ((b0 + db) * n + (g0 + dg)) * n + (r0 + dr);
            self.data[idx * 3 + ch] as f64
        };

        let mut out = [0.0; 3];
        for (ch, value) in out.iter_mut().enumerate() {
            let v = if fr > fg {
                if fg > fb {
                    at(0, 0, 0, ch) * (1.0 - fr)
                        + at(1, 0, 0, ch) * (fr - fg)
                        + at(1, 1, 0, ch) * (fg - fb)
                        + at(1, 1, 1, ch) * fb
                } else if fr > fb {
                    at(0, 0, 0, ch) * (1.0 - fr)
                        + at(1, 0, 0, ch) * (fr - fb)
                        + at(1, 0, 1, ch) * (fb - fg)
                        + at(1, 1, 1, ch) * fg
                } else {
                    at(0, 0, 0, ch) * (1.0 - fb)
                        + at(0, 0, 1, ch) * (fb - fr)
                        + at(1, 0, 1, ch) * (fr - fg)
                        + at(1, 1, 1, ch) * fg
                }
            } else if fb > fg {
                at(0, 0, 0, ch) * (1.0 - fb)
                    + at(0, 0, 1, ch) * (fb - fg)
                    + at(0, 1, 1, ch) * (fg - fr)
                    + at(1, 1, 1, ch) * fr
            } else if fb > fr {
                at(0, 0, 0, ch) * (1.0 - fg)
                    + at(0, 1, 0, ch) * (fg - fb)
                    + at(0, 1, 1, ch) * (fb - fr)
                    + at(1, 1, 1, ch) * fr
            } else {
                at(0, 0, 0, ch) * (1.0 - fg)
                    + at(0, 1, 0, ch) * (fg - fr)
                    + at(1, 1, 0, ch) * (fr - fb)
                    + at(1, 1, 1, ch) * fb
            };
            *value = v;
        }
        out
    }
}

/// Options for baking a pointwise LUT.
#[derive(Clone, Debug)]
pub struct BakeOptions {
    /// Samples along each axis.  65 is a good default; 97 is higher quality.
    pub size: usize,
    pub shaper: Shaper,
}

impl Default for BakeOptions {
    fn default() -> Self {
        Self {
            size: 65,
            shaper: Shaper::default(),
        }
    }
}

impl BakeOptions {
    pub fn validate(&self) -> Result<()> {
        if !(2..=256).contains(&self.size) {
            return Err(Error::InvalidParameter(format!(
                "LUT size must be between 2 and 256, got {}",
                self.size
            )));
        }
        Ok(())
    }
}

/// Bake a LUT using an existing simulator.  The simulator must already have
/// its pixel size configured; `process_preprocessed` is used so auto-exposure
/// and cropping are not applied twice.
pub fn bake_pointwise_with(simulator: &mut Simulator, options: &BakeOptions) -> Result<BakedLut> {
    options.validate()?;
    let n = options.size;
    let domain = LutDomain::Log(options.shaper);
    let width = n * n;
    let height = n;
    let mut grid = RgbImage::zeros(width, height);
    for b in 0..n {
        for g in 0..n {
            for r in 0..n {
                let idx = (b * width + g * n + r) * 3;
                let u = [
                    r as f64 / (n - 1) as f64,
                    g as f64 / (n - 1) as f64,
                    b as f64 / (n - 1) as f64,
                ];
                let values = domain.inverse(u);
                grid.data[idx] = values[0];
                grid.data[idx + 1] = values[1];
                grid.data[idx + 2] = values[2];
            }
        }
    }
    let output = simulator.process_preprocessed(&grid)?;
    finish_bake(output, n, domain)
}

/// Bake a LUT for one pipeline segment between two taps.
///
/// The simulator must have its pixel size configured, and the parameters used
/// to construct it should already have spatial and stochastic effects disabled
/// so the segment is a pure per-pixel function.
pub fn bake_segment_with(
    simulator: &mut Simulator,
    inject: &str,
    collect: &str,
    domain: LutDomain,
    size: usize,
) -> Result<BakedLut> {
    if !(2..=256).contains(&size) {
        return Err(Error::InvalidParameter(format!(
            "LUT size must be between 2 and 256, got {size}"
        )));
    }
    let n = size;
    let width = n * n;
    let height = n;
    let mut grid = RgbImage::zeros(width, height);
    for b in 0..n {
        for g in 0..n {
            for r in 0..n {
                let idx = (b * width + g * n + r) * 3;
                let u = [
                    r as f64 / (n - 1) as f64,
                    g as f64 / (n - 1) as f64,
                    b as f64 / (n - 1) as f64,
                ];
                let values = domain.inverse(u);
                grid.data[idx] = values[0];
                grid.data[idx + 1] = values[1];
                grid.data[idx + 2] = values[2];
            }
        }
    }
    let output = simulator.process_between(&grid, inject, collect)?;
    finish_bake(output, n, domain)
}

fn finish_bake(output: RgbImage, n: usize, domain: LutDomain) -> Result<BakedLut> {
    let width = n * n;
    let height = n;
    if output.width != width || output.height != height {
        return Err(Error::Internal(format!(
            "LUT bake changed image size: expected {width}x{height}, got {}x{}",
            output.width, output.height
        )));
    }
    let data = output.data.iter().map(|v| *v as f32).collect();
    Ok(BakedLut {
        size: n,
        domain,
        data,
    })
}

/// Convenience wrapper that constructs a pointwise simulator for a segment.
pub fn bake_segment(
    params: &RuntimePhotoParams,
    pixel_size_um: Option<f64>,
    inject: &str,
    collect: &str,
    domain: LutDomain,
    size: usize,
) -> Result<BakedLut> {
    let mut simulator = Simulator::new(params.clone())?;
    simulator.set_pixel_size_um(pixel_size_um);
    bake_segment_with(&mut simulator, inject, collect, domain, size)
}

/// Convenience wrapper that constructs a simulator for the bake.
pub fn bake_pointwise(
    params: &RuntimePhotoParams,
    pixel_size_um: Option<f64>,
    options: &BakeOptions,
) -> Result<BakedLut> {
    let digested = digest_params(params);
    if !digested.debug.deactivate_spatial_effects || !digested.debug.deactivate_stochastic_effects {
        return Err(Error::Unsupported(
            "bake_pointwise requires debug.deactivate_spatial_effects and \
             debug.deactivate_stochastic_effects (direct bake of a pointwise run)"
                .to_string(),
        ));
    }
    let mut simulator = Simulator::new(digested)?;
    simulator.set_pixel_size_um(pixel_size_um);
    bake_pointwise_with(&mut simulator, options)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shaper_roundtrips() {
        let shaper = Shaper::new(8.0, 0.01);
        for i in 0..=20 {
            let x = shaper.inverse(i as f64 / 20.0);
            let u = shaper.shape(x);
            assert!((u - i as f64 / 20.0).abs() < 1e-9);
        }
    }
}
