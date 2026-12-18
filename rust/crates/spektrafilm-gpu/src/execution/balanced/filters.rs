//! Host-side descriptions for the shared Balanced separable filter.

use spektrafilm::error::Result;
use spektrafilm::params::RuntimePhotoParams;
use spektrafilm::util::fast_gaussian_filter::{gaussian_kernel_area, GAUSSIAN_SUPPORT_TRUNCATE};
use spektrafilm::util::optical_scale::canonical_pixel_scale;

use super::require;

pub(super) const FIR_VERTICAL: u32 = 0;
pub(super) const FIR_HORIZONTAL: u32 = 1;
pub(super) const IIR_HORIZONTAL: u32 = 2;
pub(super) const IIR_VERTICAL: u32 = 3;
pub(super) const IIR_VERTICAL_ACCUMULATE: u32 = 6;
pub(super) const FIR_HORIZONTAL_ACCUMULATE: u32 = 7;
pub(super) const IIR_STRIPE_HORIZONTAL: u32 = 8;
pub(super) const IIR_STRIPE_FORWARD: u32 = 9;
pub(super) const IIR_STRIPE_REVERSE: u32 = 10;
pub(super) const IIR_STRIPE_REVERSE_ACCUMULATE: u32 = 11;

/// Deterministic separable filter with legacy recursion for DIR and print glare.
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
        let (kernel, radius) = gaussian_kernel_area(sigma, GAUSSIAN_SUPPORT_TRUNCATE);
        Ok(Some(Self {
            sigma: sigma as f32,
            radius: radius as u32,
            taps: kernel.into_iter().map(|value| value as f32).collect(),
            iir: false,
        }))
    }

    pub(super) fn halo(&self) -> u32 {
        if self.iir {
            // Recursive support is unbounded; conservative scheduling halo only.
            (7.0 * (self.sigma as f64)).ceil() as u32
        } else {
            self.radius
        }
    }

    /// Pre-#53 selection retained only for the deferred DIR couplers (#57).
    /// The Gaussian diffusion uses the point-sampled kernel below 3 px and the
    /// recursive branch at and above 3 px. This keeps the 4096 DIR tail at
    /// O(N) instead of a 4.5-sigma FIR with a ~100-pixel radius. It is an
    /// explicit scope exception, not a continuous-response claim for DIR.
    pub(super) fn legacy_new(sigma: f64) -> Result<Option<Self>> {
        require(
            sigma.is_finite() && sigma >= 0.0,
            "DIR filter sigma must be finite and non-negative",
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
        let (kernel, radius) =
            spektrafilm::util::fast_gaussian_filter::gaussian_kernel_point_sampled(sigma, 3.0);
        Ok(Some(Self {
            sigma: sigma as f32,
            radius: radius as u32,
            taps: kernel.into_iter().map(|value| value as f32).collect(),
            iir: false,
        }))
    }

    /// Legacy recursive plan retained only for Print glare, whose canonical
    /// per-pixel conversion and physical-band revision is ticket #62. Every
    /// other shared filter uses [`FilterSpec::new`] (one continuous FIR).
    pub(super) fn legacy_iir(sigma: f64) -> Result<Option<Self>> {
        require(
            sigma.is_finite() && sigma >= 0.0,
            "spatial filter sigma must be finite and non-negative",
        )?;
        if sigma <= 0.0 {
            return Ok(None);
        }
        Ok(Some(Self {
            sigma: sigma as f32,
            radius: 0,
            taps: Vec::new(),
            iir: true,
        }))
    }
}

fn pixel_size_um(parameters: &RuntimePhotoParams, width: usize, height: usize) -> f64 {
    parameters.camera.film_format_mm * 1000.0 / width.max(height) as f64
}

/// Convert a stored canonical-2048 pixel value to current pixel units.
fn canonical(parameters: &RuntimePhotoParams, value: f64, width: usize, height: usize) -> f64 {
    let pixel = pixel_size_um(parameters, width, height);
    value * canonical_pixel_scale(pixel, parameters.camera.film_format_mm)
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

/// Scanner blur is stored as canonical-2048 reference pixels.
pub(super) fn scanner_lens(
    parameters: &RuntimePhotoParams,
    width: usize,
    height: usize,
) -> Result<Option<FilterSpec>> {
    FilterSpec::new(canonical(
        parameters,
        parameters.scanner.lens_blur,
        width,
        height,
    ))
}

pub(super) fn scanner_unsharp(
    parameters: &RuntimePhotoParams,
    width: usize,
    height: usize,
) -> Result<Option<(FilterSpec, f64)>> {
    let [sigma, amount] = parameters.scanner.unsharp_mask;
    if !(sigma > 0.0 && amount > 0.0) {
        return Ok(None);
    }
    let sigma = canonical(parameters, sigma, width, height);
    Ok(FilterSpec::new(sigma)?.map(|spec| (spec, amount)))
}

/// Grain post-blur is stored as canonical-2048 reference pixels; there is no
/// hard subpixel activation gate (the area-integrated Gaussian approaches
/// identity continuously).
pub(super) fn grain_blur(
    parameters: &RuntimePhotoParams,
    width: usize,
    height: usize,
) -> Result<Option<FilterSpec>> {
    let grain = &parameters.film_render.grain;
    if !grain.active || !(grain.blur > 0.0) {
        return Ok(None);
    }
    FilterSpec::new(canonical(parameters, grain.blur, width, height))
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
    FilterSpec::legacy_iir(parameters.print_render.glare.blur)
}

#[cfg(test)]
mod tests {
    use super::FilterSpec;

    #[test]
    fn continuous_filters_never_select_the_recursive_branch() {
        for sigma in [0.5, 2.3, 3.0, 23.4] {
            let spec = FilterSpec::new(sigma).unwrap().unwrap();
            assert!(!spec.iir, "continuous sigma {sigma}");
            assert_eq!(spec.radius, (4.5 * sigma + 0.5) as u32);
        }
    }

    #[test]
    fn deferred_dir_keeps_the_pre_53_fir_iir_selection() {
        let small = FilterSpec::legacy_new(2.3).unwrap().unwrap();
        assert!(!small.iir);
        assert_eq!(small.radius, (3.0 * 2.3 + 0.5) as u32);
        let large = FilterSpec::legacy_new(23.4).unwrap().unwrap();
        assert!(large.iir);
        assert_eq!(large.radius, 0);
        assert!(large.taps.is_empty());
    }
}
