use std::sync::{Arc, Mutex, OnceLock};

use spektrafilm::error::{Error, Result};
use spektrafilm::params::RuntimePhotoParams;
use spektrafilm::util::optical_scale::CANONICAL_LONG_EDGE;

use super::{
    diffusion::DiffusionFit,
    halation::{HalationFit, MAX_RADIUS, NATIVE_CORE_RADIUS},
};

const FIT_REVISION: u32 = 2;

/// Canonical long-range halation above 2048: the complete response on the
/// capped 2048-equivalent grid plus a bounded native residual for high-pass
/// detail.
#[derive(Clone, Debug)]
pub(super) struct CanonicalHalation {
    pub full: Arc<HalationFit>,
    pub residual: Arc<HalationFit>,
    pub width: usize,
    pub height: usize,
}

impl CanonicalHalation {
    pub fn scratch_bytes(&self) -> u64 {
        // Source, axis scratch and result on the canonical grid, plus the
        // combined fitted tap table and resample uniforms.
        const CANONICAL_BUFFERS: u64 = 3; // source, axis scratch, result
        const RESAMPLE_UNIFORMS: u64 = 3; // minify, highpass, add
        const ALIGN: u64 = 256;
        let components = self.full.scatter_components.len()
            + self.full.bounce_components.len()
            + self.residual.scatter_components.len()
            + self.residual.bounce_components.len();
        let taps =
            components as u64 * (MAX_RADIUS as u64 + 1) * std::mem::size_of::<[f32; 4]>() as u64;
        let rgb = 3 * std::mem::size_of::<f32>() as u64;
        let canonical = self.width as u64 * self.height as u64 * rgb;
        CANONICAL_BUFFERS * canonical.div_ceil(ALIGN) * ALIGN
            + taps
            + RESAMPLE_UNIFORMS * ALIGN
            + 4096
    }
}

#[derive(Clone, Debug)]
pub(super) struct SpatialPreparation {
    pub halation: Option<Arc<HalationFit>>,
    pub halation_canonical: Option<CanonicalHalation>,
    pub camera_diffusion: Option<Arc<DiffusionFit>>,
    pub enlarger_diffusion: Option<Arc<DiffusionFit>>,
}

impl SpatialPreparation {
    pub fn has_halation(&self) -> bool {
        self.halation.is_some() || self.halation_canonical.is_some()
    }

    pub fn halation_halo(&self, native_height: usize) -> Option<u32> {
        self.halation_canonical
            .as_ref()
            .map(|canonical| {
                // Assign a canonical row by its leading edge. An area footprint
                // can cross the stripe end, and the shader's f32 edges can round
                // across an integer native row at either end.
                canonical.residual.vertical_halo()
                    + native_height.div_ceil(canonical.height.max(1)) as u32
                    + 1
            })
            .or_else(|| self.halation.as_ref().map(|fit| fit.vertical_halo()))
    }

    pub fn halation_scratch_bytes(&self) -> u64 {
        // The native path reuses the shared upload as axis scratch and needs
        // no additional allocation; `Some(0)` is deliberate, not a skipped
        // expanded-tile workspace.
        self.halation_canonical
            .as_ref()
            .map(CanonicalHalation::scratch_bytes)
            .unwrap_or(0)
    }

    pub fn heap_bytes(&self) -> u64 {
        self.halation
            .as_ref()
            .map(|fit| fit.heap_bytes() + 64)
            .unwrap_or(0)
            + self
                .halation_canonical
                .as_ref()
                .map(|canonical| {
                    canonical.full.heap_bytes() + canonical.residual.heap_bytes() + 128
                })
                .unwrap_or(0)
            + self
                .camera_diffusion
                .as_ref()
                .map(|fit| fit.heap_bytes() + 128)
                .unwrap_or(0)
            + self
                .enlarger_diffusion
                .as_ref()
                .map(|fit| fit.heap_bytes() + 128)
                .unwrap_or(0)
    }

    /// Conservative prepared/fit-construction reservation, including rank-one
    /// matrix scratch and simultaneous fitted/work coefficient storage. The old
    /// cache entry is retired before this interval begins.
    pub fn construction_reserve_bytes(&self) -> u64 {
        let rank_one_matrix = if self
            .halation
            .iter()
            .chain(
                self.halation_canonical
                    .iter()
                    .map(|canonical| &canonical.full),
            )
            .any(|fit| !fit.bounce_components.is_empty())
        {
            let axis = (2 * MAX_RADIUS + 1) as u64;
            axis * axis * std::mem::size_of::<f64>() as u64
        } else {
            0
        };
        let diffusion_work = self
            .camera_diffusion
            .iter()
            .chain(&self.enlarger_diffusion)
            .map(|fit| fit.heap_bytes() + 128)
            .max()
            .unwrap_or(0);
        self.heap_bytes() + rank_one_matrix + diffusion_work
    }
}

fn build(
    parameters: &RuntimePhotoParams,
    width: usize,
    height: usize,
) -> Result<SpatialPreparation> {
    let pixel_size_um = parameters.camera.film_format_mm * 1000.0 / width.max(height) as f64;
    let (halation, halation_canonical) = if parameters.film_render.halation.active {
        if width.max(height) <= CANONICAL_LONG_EDGE {
            (
                Some(Arc::new(HalationFit::new(parameters, width, height)?)),
                None,
            )
        } else {
            let scale = width.max(height) as f64 / CANONICAL_LONG_EDGE as f64;
            let full =
                HalationFit::new_with_pitch(parameters, pixel_size_um * scale, MAX_RADIUS, false)?;
            let residual =
                HalationFit::new_with_pitch(parameters, pixel_size_um, NATIVE_CORE_RADIUS, true)?;
            (
                None,
                Some(CanonicalHalation {
                    full: Arc::new(full),
                    residual: Arc::new(residual),
                    width: (width as f64 / scale).round() as usize,
                    height: (height as f64 / scale).round() as usize,
                }),
            )
        }
    } else {
        (None, None)
    };
    Ok(SpatialPreparation {
        halation,
        halation_canonical,
        camera_diffusion: DiffusionFit::new(
            &parameters.camera.diffusion_filter,
            width,
            height,
            pixel_size_um,
        )?
        .map(Arc::new),
        enlarger_diffusion: if parameters.io.scan_film {
            None
        } else {
            DiffusionFit::new(
                &parameters.enlarger.diffusion_filter,
                width,
                height,
                pixel_size_um,
            )?
            .map(Arc::new)
        },
    })
}

/// One geometry-keyed mathematical fit, shared by planning and execution.
/// Device-independent scalar coefficients are deterministic under replacement;
/// no image, GPU buffer or device generation is retained here.
pub(super) fn get(
    parameters: &RuntimePhotoParams,
    recipe_sha256: &str,
    width: usize,
    height: usize,
) -> Result<Arc<SpatialPreparation>> {
    let key = format!("{FIT_REVISION}:{recipe_sha256}:{width}x{height}");
    let cache = CACHE.get_or_init(|| Mutex::new(None));
    let mut entry = cache
        .lock()
        .map_err(|_| Error::Internal("Balanced spatial fit cache is poisoned".to_string()))?;
    if let Some((cached_key, value)) = entry.as_ref() {
        if cached_key == &key {
            return Ok(value.clone());
        }
    }
    // Retire the previous fit before constructing a replacement. Miss
    // construction is serialized with every Balanced cache access and cannot
    // create an uncharged old-plus-new replacement transient.
    *entry = None;
    let prepared = Arc::new(build(parameters, width, height)?);
    *entry = Some((key, prepared.clone()));
    Ok(prepared)
}

type SpatialCacheEntry = (String, Arc<SpatialPreparation>);

static CACHE: OnceLock<Mutex<Option<SpatialCacheEntry>>> = OnceLock::new();

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn canonical_fit_reuse_and_eviction_are_output_neutral() {
        let mut parameters = super::super::grain_only_fixture();
        parameters.camera.diffusion_filter.active = true;
        parameters.camera.diffusion_filter.filter_family = "pro_mist".to_string();
        parameters.camera.diffusion_filter.strength = 1.0;

        let first = get(&parameters, "recipe-a", 2048, 1536).unwrap();
        let first_fit = first.camera_diffusion.clone().unwrap();
        // Constructing a different request retires the previous cache entry.
        let _other = get(&parameters, "recipe-b", 2048, 1536).unwrap();
        let again = get(&parameters, "recipe-a", 2048, 1536).unwrap();
        let again_fit = again.camera_diffusion.clone().unwrap();
        assert_eq!(
            first_fit, again_fit,
            "cache eviction changed the fitted coefficients"
        );

        // The complete identity includes geometry: a different canonical scale
        // is a different fit, not a reused one.
        let larger = get(&parameters, "recipe-a", 4096, 3072).unwrap();
        let larger_fit = larger.camera_diffusion.clone().unwrap();
        assert!(larger_fit.canonical);
        assert!((larger_fit.canonical_scale - 2.0).abs() < 1e-12);
        let canonical = get(&parameters, "recipe-a", 3072, 2048).unwrap();
        assert!((canonical.camera_diffusion.as_ref().unwrap().canonical_scale - 1.5).abs() < 1e-12);
        assert!(!first_fit.canonical);
        assert!((first_fit.canonical_scale - 1.0).abs() < 1e-12);

        // A changed Recipe parameter must not reuse the previous coefficients.
        parameters.camera.diffusion_filter.halo_warmth = 0.6;
        let warm = get(&parameters, "recipe-warm", 2048, 1536).unwrap();
        let warm_fit = warm.camera_diffusion.clone().unwrap();
        assert_ne!(
            first_fit.residual, warm_fit.residual,
            "warmth did not change the fitted residual"
        );

        // The enlarger fit participates in the same identity and eviction
        // contract as the camera fit.
        parameters.camera.diffusion_filter.halo_warmth = 0.0;
        parameters.enlarger.diffusion_filter.active = true;
        parameters.enlarger.diffusion_filter.filter_family = "cinebloom".to_string();
        let combined = get(&parameters, "recipe-a", 3072, 2048).unwrap();
        let camera_fit = combined.camera_diffusion.clone().unwrap();
        let enlarger_fit = combined.enlarger_diffusion.clone().unwrap();
        assert_ne!(camera_fit, enlarger_fit);
        let _other = get(&parameters, "recipe-b", 3072, 2048).unwrap();
        let again = get(&parameters, "recipe-a", 3072, 2048).unwrap();
        assert_eq!(
            enlarger_fit,
            again.enlarger_diffusion.clone().unwrap(),
            "cache eviction changed the enlarger coefficients"
        );
        parameters.enlarger.diffusion_filter.halo_warmth = -0.6;
        let warm_enlarger = get(&parameters, "recipe-warm-enlarger", 3072, 2048).unwrap();
        assert_ne!(
            enlarger_fit.residual,
            warm_enlarger.enlarger_diffusion.clone().unwrap().residual,
            "enlarger warmth did not change the fitted residual"
        );
    }
}
