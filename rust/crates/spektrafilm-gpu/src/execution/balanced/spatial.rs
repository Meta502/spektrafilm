use std::sync::{Arc, Mutex, OnceLock};

use spektrafilm::error::{Error, Result};
use spektrafilm::params::RuntimePhotoParams;

use super::{
    diffusion::DiffusionFit,
    halation::{HalationFit, MAX_RADIUS},
};

const FIT_REVISION: u32 = 1;

#[derive(Clone, Debug)]
pub(super) struct SpatialPreparation {
    pub halation: Option<Arc<HalationFit>>,
    pub camera_diffusion: Option<Arc<DiffusionFit>>,
    pub enlarger_diffusion: Option<Arc<DiffusionFit>>,
}

impl SpatialPreparation {
    pub fn heap_bytes(&self) -> u64 {
        self.halation
            .as_ref()
            .map(|fit| fit.heap_bytes() + 64)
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
            .as_ref()
            .is_some_and(|fit| !fit.bounce_components.is_empty())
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
    Ok(SpatialPreparation {
        halation: if parameters.film_render.halation.active {
            Some(Arc::new(HalationFit::new(parameters, width, height)?))
        } else {
            None
        },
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
