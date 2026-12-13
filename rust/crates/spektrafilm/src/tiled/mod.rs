//! Memory-bounded tiled execution for the simulation pipeline.
//!
//! The full-frame pipeline is still the reference implementation.  This module
//! provides an opt-in engine that:
//!
//! - keeps the full-frame interchange image in `f32` (or `f64`) storage;
//! - processes independent pointwise tiles in parallel;
//! - runs spatial stages on a tile plus a parameter-derived halo;
//! - gives each tile a deterministic stochastic seed offset;
//! - reports progress and supports cooperative cancellation.
//!
//! Spatial results are tolerance-compatible with the full-frame path rather
//! than bit-identical.  The enlarger/scanner LUTs are required.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use rayon::prelude::*;

use crate::error::{Error, Result};
use crate::image::RgbImage;
use crate::model::diffusion::diffusion_filter_halo_px;
use crate::model::grain::max_dye_cloud_sigma_px;
use crate::params::RuntimePhotoParams;
use crate::runtime::params_builder::digest_params;
use crate::runtime::process::Simulator;

/// Precision of the full-frame interchange storage.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Precision {
    F32,
    F64,
}

impl Default for Precision {
    fn default() -> Self {
        Self::F32
    }
}

/// Cooperative cancellation token shared with the tiled scheduler.
#[derive(Clone, Default)]
pub struct CancelToken {
    inner: Arc<AtomicBool>,
}

impl CancelToken {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn cancel(&self) {
        self.inner.store(true, Ordering::SeqCst);
    }

    pub fn is_cancelled(&self) -> bool {
        self.inner.load(Ordering::SeqCst)
    }
}

/// A progress callback is invoked after each completed tile.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ProgressUpdate {
    pub completed: usize,
    pub total: usize,
}

pub type ProgressFn = Arc<dyn Fn(ProgressUpdate) + Send + Sync>;

/// Options for the tiled engine.
#[derive(Clone)]
pub struct TiledOptions {
    /// Maximum width/height of a pointwise tile, in pixels.
    pub tile_size: usize,
    /// Precision of the full-frame storage buffers.
    pub precision: Precision,
    /// Optional explicit spatial halo.  `None` computes it from the active
    /// film/print/scanner parameters.
    pub halo_px: Option<usize>,
    /// Base seed for tile-local stochastic fields.
    pub rng_seed: u64,
    /// Optional limit on concurrently processed tiles.  `None` uses the
    /// global rayon pool.  Mobile callers should set this to the number of
    /// performance cores, which also bounds peak memory.
    pub workers: Option<usize>,
    /// Optional per-tile progress callback.
    pub progress: Option<ProgressFn>,
    /// Cooperative cancellation token.
    pub cancel: CancelToken,
}

impl Default for TiledOptions {
    fn default() -> Self {
        Self {
            tile_size: 384,
            precision: Precision::F32,
            halo_px: None,
            rng_seed: 0,
            workers: None,
            progress: None,
            cancel: CancelToken::new(),
        }
    }
}

impl TiledOptions {
    pub fn with_tile_size(mut self, tile_size: usize) -> Self {
        self.tile_size = tile_size;
        self
    }

    pub fn with_precision(mut self, precision: Precision) -> Self {
        self.precision = precision;
        self
    }

    pub fn with_halo(mut self, halo_px: usize) -> Self {
        self.halo_px = Some(halo_px);
        self
    }

    pub fn with_rng_seed(mut self, seed: u64) -> Self {
        self.rng_seed = seed;
        self
    }

    pub fn with_workers(mut self, workers: usize) -> Self {
        self.workers = Some(workers.max(1));
        self
    }

    pub fn with_progress(
        mut self,
        progress: impl Fn(ProgressUpdate) + Send + Sync + 'static,
    ) -> Self {
        self.progress = Some(Arc::new(progress));
        self
    }

    pub fn with_cancel_token(mut self, cancel: CancelToken) -> Self {
        self.cancel = cancel;
        self
    }
}

/// A rectangular tile in image coordinates.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TileRect {
    pub x: usize,
    pub y: usize,
    pub width: usize,
    pub height: usize,
}

impl TileRect {
    pub fn tiles(width: usize, height: usize, tile_size: usize) -> Vec<Self> {
        let tile_size = tile_size.max(1);
        let mut out = Vec::with_capacity(width.div_ceil(tile_size) * height.div_ceil(tile_size));
        let mut y = 0;
        while y < height {
            let h = tile_size.min(height - y);
            let mut x = 0;
            while x < width {
                let w = tile_size.min(width - x);
                out.push(Self {
                    x,
                    y,
                    width: w,
                    height: h,
                });
                x += w;
            }
            y += h;
        }
        out
    }
}

enum StorageData {
    F32(Vec<f32>),
    F64(Vec<f64>),
}

/// Full-frame interleaved RGB storage used as the interchange between tiles.
pub struct RgbStorage {
    pub width: usize,
    pub height: usize,
    precision: Precision,
    data: StorageData,
}

impl RgbStorage {
    pub fn from_image(image: &RgbImage, precision: Precision) -> Self {
        let data = match precision {
            Precision::F32 => StorageData::F32(image.data.iter().map(|v| *v as f32).collect()),
            Precision::F64 => StorageData::F64(image.data.clone()),
        };
        Self {
            width: image.width,
            height: image.height,
            precision,
            data,
        }
    }

    pub fn zeros(width: usize, height: usize, precision: Precision) -> Self {
        let len = width * height * 3;
        let data = match precision {
            Precision::F32 => StorageData::F32(vec![0.0; len]),
            Precision::F64 => StorageData::F64(vec![0.0; len]),
        };
        Self {
            width,
            height,
            precision,
            data,
        }
    }

    pub fn precision(&self) -> Precision {
        self.precision
    }

    pub fn pixel_count(&self) -> usize {
        self.width * self.height
    }

    pub fn bytes(&self) -> usize {
        match self.data {
            StorageData::F32(_) => self.width * self.height * 3 * 4,
            StorageData::F64(_) => self.width * self.height * 3 * 8,
        }
    }

    pub fn as_f32(&self) -> Option<&[f32]> {
        match &self.data {
            StorageData::F32(values) => Some(values),
            StorageData::F64(_) => None,
        }
    }

    pub fn as_f64(&self) -> Option<&[f64]> {
        match &self.data {
            StorageData::F32(_) => None,
            StorageData::F64(values) => Some(values),
        }
    }

    pub fn into_f32(self) -> Option<Vec<f32>> {
        match self.data {
            StorageData::F32(values) => Some(values),
            StorageData::F64(_) => None,
        }
    }

    pub fn into_f64(self) -> Option<Vec<f64>> {
        match self.data {
            StorageData::F32(_) => None,
            StorageData::F64(values) => Some(values),
        }
    }

    pub fn to_image(&self) -> RgbImage {
        let data = match &self.data {
            StorageData::F32(values) => values.iter().map(|v| *v as f64).collect(),
            StorageData::F64(values) => values.clone(),
        };
        RgbImage {
            width: self.width,
            height: self.height,
            data,
        }
    }

    /// Copy a tile out as an owned f64 image for the pipeline.
    pub fn get_tile(&self, rect: TileRect) -> RgbImage {
        debug_assert!(rect.x + rect.width <= self.width);
        debug_assert!(rect.y + rect.height <= self.height);
        let mut out = vec![0.0; rect.width * rect.height * 3];
        match &self.data {
            StorageData::F32(values) => {
                for row in 0..rect.height {
                    let src = ((rect.y + row) * self.width + rect.x) * 3;
                    let dst = row * rect.width * 3;
                    for i in 0..rect.width * 3 {
                        out[dst + i] = values[src + i] as f64;
                    }
                }
            }
            StorageData::F64(values) => {
                for row in 0..rect.height {
                    let src = ((rect.y + row) * self.width + rect.x) * 3;
                    let dst = row * rect.width * 3;
                    out[dst..dst + rect.width * 3]
                        .copy_from_slice(&values[src..src + rect.width * 3]);
                }
            }
        }
        RgbImage {
            width: rect.width,
            height: rect.height,
            data: out,
        }
    }

    /// Write a processed tile back into the full-frame storage.
    pub fn put_tile(&mut self, rect: TileRect, tile: &RgbImage) {
        debug_assert_eq!(tile.width, rect.width);
        debug_assert_eq!(tile.height, rect.height);
        debug_assert!(rect.x + rect.width <= self.width);
        debug_assert!(rect.y + rect.height <= self.height);
        match &mut self.data {
            StorageData::F32(values) => {
                for row in 0..rect.height {
                    let src = row * rect.width * 3;
                    let dst = ((rect.y + row) * self.width + rect.x) * 3;
                    for i in 0..rect.width * 3 {
                        values[dst + i] = tile.data[src + i] as f32;
                    }
                }
            }
            StorageData::F64(values) => {
                for row in 0..rect.height {
                    let src = row * rect.width * 3;
                    let dst = ((rect.y + row) * self.width + rect.x) * 3;
                    values[dst..dst + rect.width * 3]
                        .copy_from_slice(&tile.data[src..src + rect.width * 3]);
                }
            }
        }
    }
}

/// Run the pipeline in memory-bounded tiles.
///
/// This mirrors [`crate::simulate`] and digests `params` before running.  The
/// enlarger/scanner LUTs are required; `halation.boost_ev` must be zero because
/// its maximum is a full-frame statistic.  Spatial effects are computed with a
/// halo, so their output is tolerance-compatible with the full-frame path.
pub fn simulate_tiled(
    image: &RgbImage,
    params: &RuntimePhotoParams,
    options: &TiledOptions,
) -> Result<RgbImage> {
    simulate_tiled_owned(image.clone(), params, options)
}

/// Owned-input variant of [`simulate_tiled`].  Use this when the caller no
/// longer needs the source image; it lets the pre-processing pass drop the f64
/// input as soon as the tile storage exists.
pub fn simulate_tiled_owned(
    image: RgbImage,
    params: &RuntimePhotoParams,
    options: &TiledOptions,
) -> Result<RgbImage> {
    Ok(simulate_tiled_storage(image, params, options)?.to_image())
}

/// Owned-input variant that returns the full-frame storage directly instead of
/// converting it back to a f64 [`RgbImage`].  This keeps peak memory lower for
/// mobile/FFI callers that consume f32 storage.
pub fn simulate_tiled_storage(
    image: RgbImage,
    params: &RuntimePhotoParams,
    options: &TiledOptions,
) -> Result<RgbStorage> {
    if options.tile_size == 0 {
        return Err(Error::InvalidParameter(
            "tiled tile_size must be greater than zero".to_string(),
        ));
    }
    let params = digest_params(params);
    if !params.settings.use_enlarger_lut || !params.settings.use_scanner_lut {
        return Err(Error::Unsupported(
            "tiled mode requires the enlarger and scanner LUTs".to_string(),
        ));
    }
    if params.film_render.halation.boost_ev != 0.0 {
        return Err(Error::Unsupported(
            "tiled mode currently requires halation boost_ev = 0; the global              highlight maximum is a full-frame statistic"
                .to_string(),
        ));
    }
    if options.cancel.is_cancelled() {
        return Err(Error::Cancelled);
    }

    // Auto-exposure, crop, and rescale are global passes; run them once.
    let mut base = Simulator::new(params.clone())?;
    let preprocessed = base.preprocess_owned(image)?;
    let pixel_size_um = base.pixel_size_um();
    let frame_origin = base.origin_px();
    let input = RgbStorage::from_image(&preprocessed, options.precision);
    // The f32/f64 storage is the interchange from here on; release the
    // full-frame preprocessed buffer before starting workers.
    drop(preprocessed);
    let storage_size = (input.width, input.height);
    // Physical diffusion radii from the complete frame. Workers must reuse
    // these rather than re-deriving a smaller radius from an expanded edge
    // tile, which would shrink the PSF.
    let diffusion_pixel_size_um = pixel_size_um.unwrap_or(1.0);
    let camera_diffusion_radius = diffusion_filter_halo_px(
        &params.camera.diffusion_filter,
        diffusion_pixel_size_um,
        input.width,
        input.height,
    );
    let enlarger_diffusion_radius = diffusion_filter_halo_px(
        &params.enlarger.diffusion_filter,
        diffusion_pixel_size_um,
        input.width,
        input.height,
    );
    let tiles = TileRect::tiles(input.width, input.height, options.tile_size);
    let halo = options.halo_px.unwrap_or_else(|| {
        auto_halo(
            &params,
            pixel_size_um.unwrap_or(1.0),
            input.width,
            input.height,
        )
    });
    let total = tiles.len();
    let completed = AtomicUsize::new(0);
    // Halos read from neighbouring tiles, so output must go to a separate
    // buffer; writing back into the input would corrupt those reads.
    let out_storage = Mutex::new(RgbStorage::zeros(
        input.width,
        input.height,
        options.precision,
    ));
    let cancel = options.cancel.clone();
    let progress = options.progress.clone();
    let worker_params = params.clone();

    let run = || {
        tiles.par_iter().try_for_each_init(
            || {
                // The base simulator has already validated these parameters,
                // so constructing the per-thread worker is expected to succeed.
                let mut sim = Simulator::new(worker_params.clone())
                    .expect("tiled worker simulator initialization");
                sim.set_pixel_size_um(pixel_size_um);
                sim.set_diffusion_radius_override(
                    (camera_diffusion_radius > 0).then_some(camera_diffusion_radius),
                    (enlarger_diffusion_radius > 0).then_some(enlarger_diffusion_radius),
                );
                sim
            },
            |sim, rect| -> Result<()> {
                if cancel.is_cancelled() {
                    return Err(Error::Cancelled);
                }
                let expanded = expand_rect(*rect, halo, storage_size.0, storage_size.1);
                let tile = input.get_tile(expanded);
                // Origin is [row, column]; ExpandedTile x/y are column/row.
                sim.set_origin_px([
                    frame_origin[0] + expanded.y as f64,
                    frame_origin[1] + expanded.x as f64,
                ]);
                sim.set_rng_seed(tile_seed(options.rng_seed, rect.x, rect.y));
                sim.set_micro_seed(options.rng_seed);
                let processed = sim.process_preprocessed(&tile)?;
                let output = if expanded == *rect {
                    processed
                } else {
                    crop_region(
                        &processed,
                        rect.x - expanded.x,
                        rect.y - expanded.y,
                        rect.width,
                        rect.height,
                    )
                };
                if output.width != rect.width || output.height != rect.height {
                    return Err(Error::Internal(format!(
                        "tiled output size {}x{} does not match tile {}x{}",
                        output.width, output.height, rect.width, rect.height
                    )));
                }
                if cancel.is_cancelled() {
                    return Err(Error::Cancelled);
                }
                {
                    let mut output_storage = out_storage
                        .lock()
                        .map_err(|_| Error::Internal("tiled storage lock poisoned".to_string()))?;
                    output_storage.put_tile(*rect, &output);
                }
                let done = completed.fetch_add(1, Ordering::SeqCst) + 1;
                if let Some(callback) = &progress {
                    callback(ProgressUpdate {
                        completed: done,
                        total,
                    });
                }
                Ok(())
            },
        )
    };

    let result = match options.workers {
        Some(workers) => {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(workers.max(1))
                .build()
                .map_err(|error| Error::Internal(format!("tiled worker pool: {error}")))?;
            pool.install(run)
        }
        None => run(),
    };

    result?;
    if cancel.is_cancelled() {
        return Err(Error::Cancelled);
    }
    out_storage
        .into_inner()
        .map_err(|_| Error::Internal("tiled storage lock poisoned".to_string()))
}

fn auto_halo(
    params: &RuntimePhotoParams,
    pixel_size_um: f64,
    width: usize,
    height: usize,
) -> usize {
    let px = pixel_size_um.max(1e-9);
    let mut halo = 0.0f64;
    let halation = &params.film_render.halation;
    if halation.active {
        for c in 0..3 {
            let core = halation.scatter_core_um[c] * halation.scatter_spatial_scale / px;
            let tail = halation.scatter_tail_um[c] * halation.scatter_spatial_scale / px;
            let first = halation.halation_first_sigma_um[c] * halation.halation_spatial_scale / px;
            let bounce = first * (halation.halation_n_bounces.max(1) as f64).sqrt();
            halo = halo.max(7.0 * core).max(7.0 * tail).max(7.0 * bounce);
        }
    }
    let couplers = &params.film_render.dir_couplers;
    if couplers.active && couplers.diffusion_size_um > 0.0 {
        halo = halo
            .max(7.0 * couplers.diffusion_size_um / px)
            .max(7.0 * couplers.diffusion_tail_um / px);
    }
    let grain = &params.film_render.grain;
    if grain.active {
        let dye_sigma = max_dye_cloud_sigma_px(grain, px, &params.film.data.density_curves_layers);
        halo = halo
            .max(7.0 * grain.blur)
            .max(7.0 * dye_sigma)
            .max(7.0 * grain.micro_structure[0] / px)
            .max(7.0 * grain.micro_structure[1] * 0.001 / px);
    }
    if params.print_render.glare.active {
        halo = halo.max(7.0 * params.print_render.glare.blur);
    }
    halo = halo
        .max(7.0 * params.scanner.lens_blur)
        .max(7.0 * params.scanner.unsharp_mask[0]);
    halo = halo
        .max(diffusion_filter_halo_px(&params.camera.diffusion_filter, px, width, height) as f64);
    if !params.io.scan_film {
        halo =
            halo.max(
                diffusion_filter_halo_px(&params.enlarger.diffusion_filter, px, width, height)
                    as f64,
            );
    }
    halo.ceil() as usize
}

fn expand_rect(rect: TileRect, halo: usize, width: usize, height: usize) -> TileRect {
    let x = rect.x.saturating_sub(halo);
    let y = rect.y.saturating_sub(halo);
    let right = (rect.x + rect.width + halo).min(width);
    let bottom = (rect.y + rect.height + halo).min(height);
    TileRect {
        x,
        y,
        width: right - x,
        height: bottom - y,
    }
}

fn crop_region(image: &RgbImage, x: usize, y: usize, width: usize, height: usize) -> RgbImage {
    let mut out = RgbImage::zeros(width, height);
    for row in 0..height {
        let src = ((y + row) * image.width + x) * 3;
        let dst = row * width * 3;
        out.data[dst..dst + width * 3].copy_from_slice(&image.data[src..src + width * 3]);
    }
    out
}

fn tile_seed(base: u64, x: usize, y: usize) -> u64 {
    let mut z = base
        ^ (x as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ (y as u64).wrapping_mul(0xC2B2_AE3D_27D4_EB4F);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}
