//! Host-side descriptions for the shared Balanced separable filter.

use spektrafilm::error::Result;
use spektrafilm::params::RuntimePhotoParams;

use super::require;

pub(super) const FIR_VERTICAL: u32 = 0;
pub(super) const FIR_HORIZONTAL: u32 = 1;
pub(super) const IIR_HORIZONTAL: u32 = 2;
pub(super) const IIR_VERTICAL: u32 = 3;
pub(super) const IIR_VERTICAL_ACCUMULATE: u32 = 6;
pub(super) const FIR_HORIZONTAL_ACCUMULATE: u32 = 7;

/// One deterministic filter plan. `taps` is empty for the IIR branch.
#[derive(Clone, Debug)]
pub(super) struct FilterSpec {
    pub sigma: f32,
    pub radius: u32,
    pub taps: Vec<f32>,
    pub iir: bool,
}

impl FilterSpec {
    pub(super) fn new(sigma: f64) -> Result<Option<Self>> {
        require(
            sigma.is_finite() && sigma >= 0.0,
            "spatial filter sigma must be finite and non-negative",
        )?;
        if sigma <= 0.0 {
            return Ok(None);
        }
        if sigma >= 3.0 {
            return Ok(Some(Self {
                sigma: sigma as f32,
                radius: 0,
                taps: Vec::new(),
                iir: true,
            }));
        }
        // Same radius and normalized reflect kernel as the scalar
        // `gaussian_kernel_1d` and reference/filters.wgsl.
        let radius = (3.0 * sigma + 0.5) as u32;
        let mut taps = Vec::with_capacity(2 * radius as usize + 1);
        let mut total = 0.0f64;
        for tap in 0..=2 * radius {
            let x = tap as f64 - radius as f64;
            let scaled = x / sigma;
            let weight = (-0.5 * scaled * scaled).exp();
            taps.push(weight);
            total += weight;
        }
        for tap in &mut taps {
            *tap /= total;
        }
        Ok(Some(Self {
            sigma: sigma as f32,
            radius,
            taps: taps.into_iter().map(|value| value as f32).collect(),
            iir: false,
        }))
    }

    pub(super) fn halo(&self) -> u32 {
        if self.iir {
            // IIR support is unbounded; this is a conservative scheduling halo
            // only. The stage reuses the already-reserved input buffer, so it
            // does not add tiled scratch to the certificate.
            (7.0 * (self.sigma as f64)).ceil() as u32
        } else {
            self.radius
        }
    }
}

fn pixel_size_um(parameters: &RuntimePhotoParams, width: usize, height: usize) -> f64 {
    parameters.camera.film_format_mm * 1000.0 / width.max(height) as f64
}

pub(super) fn camera_lens(
    parameters: &RuntimePhotoParams,
    width: usize,
    height: usize,
) -> Result<Option<FilterSpec>> {
    if parameters.camera.lens_blur_um <= 0.0 {
        return Ok(None);
    }
    let sigma = parameters.camera.lens_blur_um / pixel_size_um(parameters, width, height);
    FilterSpec::new(sigma)
}

/// Scanner blur is expressed in pixels, exactly like the scalar model.
pub(super) fn scanner_lens(parameters: &RuntimePhotoParams) -> Result<Option<FilterSpec>> {
    FilterSpec::new(parameters.scanner.lens_blur)
}

pub(super) fn scanner_unsharp(
    parameters: &RuntimePhotoParams,
) -> Result<Option<(FilterSpec, f64)>> {
    let [sigma, amount] = parameters.scanner.unsharp_mask;
    if !(sigma > 0.0 && amount > 0.0) {
        return Ok(None);
    }
    Ok(FilterSpec::new(sigma)?.map(|spec| (spec, amount)))
}

/// The scalar grain blur gate depends on the model: the layered path blurs the
/// developed density for any positive `grain.blur`, while the single-layer path
/// keeps the historical `> 0.4` pixels gate. Layered dye-cloud and
/// microstructure filters are owned by the grain stage itself.
pub(super) fn grain_blur(parameters: &RuntimePhotoParams) -> Result<Option<FilterSpec>> {
    let grain = &parameters.film_render.grain;
    if !grain.active {
        return Ok(None);
    }
    let threshold = if grain.sublayers_active { 0.0 } else { 0.4 };
    if !(grain.blur > threshold) {
        return Ok(None);
    }
    FilterSpec::new(grain.blur)
}

/// Print glare uses the same scalar/Reference filter once the field exists.
/// A zero blur is an identity FIR (the field itself is still added), and the
/// IIR branch only starts at sigma 3.
pub(super) fn print_glare_iir(parameters: &RuntimePhotoParams) -> Result<Option<FilterSpec>> {
    if parameters.io.scan_film
        || !parameters.print_render.glare.active
        || parameters.print_render.glare.percent <= 0.0
        || parameters.print_render.glare.blur < 3.0
    {
        return Ok(None);
    }
    FilterSpec::new(parameters.print_render.glare.blur)
}
