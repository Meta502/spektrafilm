//! Bounded reuse of immutable per-device, per-recipe simulation preparation.
//!
//! A single retained entry is intentional: it avoids unbounded GPU allocations
//! when someone alternates recipes. Per-frame inputs, statistics, diagnostic
//! state, RNG streams and signal workspaces are never part of this cache.

use std::sync::{Arc, Mutex, OnceLock};

use spektrafilm::error::{Error, Result};
use spektrafilm::{RgbImage, RuntimePhotoParams};

use super::UnifiedPreparedSimulation;
use crate::context::GpuContext;

struct Entry {
    // Recipe buffers and pipelines must retire before their owning context.
    simulation: Arc<UnifiedPreparedSimulation>,
    recipe: Vec<u8>,
    context: Arc<GpuContext>,
}

fn cache() -> &'static Mutex<Option<Entry>> {
    static CACHE: OnceLock<Mutex<Option<Entry>>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(None))
}

#[cfg(test)]
static BUILDS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

#[cfg(test)]
fn builds() -> usize {
    BUILDS.load(std::sync::atomic::Ordering::Relaxed)
}

#[cfg(test)]
fn count_build() {
    BUILDS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

fn poisoned() -> Error {
    Error::Internal("unified prepared-simulation cache lock is poisoned".to_string())
}

pub(super) fn acquire_cached(
    context: &Arc<GpuContext>,
    parameters: RuntimePhotoParams,
) -> Result<(Arc<UnifiedPreparedSimulation>, bool)> {
    let trace = std::env::var_os("SPEKTRAFILM_GPU_TRACE").is_some();
    let started = std::time::Instant::now();
    // Serializing the complete effective recipe prevents collisions between
    // films with the same name but different data or creative/runtime fields.
    let Ok(recipe) = serde_json::to_vec(&parameters) else {
        return Ok((
            Arc::new(UnifiedPreparedSimulation::new(context, parameters)?),
            false,
        ));
    };
    if trace {
        eprintln!(
            "[gpu-cache] recipe key: {} bytes in {:.3}s",
            recipe.len(),
            started.elapsed().as_secs_f64()
        );
    }

    let mut slot = cache().lock().map_err(|_| poisoned())?;
    if let Some(entry) = slot.as_ref() {
        if Arc::ptr_eq(&entry.context, context) && entry.recipe == recipe {
            let simulation = entry.simulation.clone();
            drop(slot);
            if trace {
                eprintln!("[gpu-cache] prepared simulation hit");
            }
            return Ok((simulation, true));
        }
    }

    // Drop incompatible preparation before constructing its replacement, so a
    // bounded process-wide live-allocation guard never includes both entries.
    *slot = None;
    if trace {
        eprintln!("[gpu-cache] prepared simulation rebuild");
    }
    let prepared_started = std::time::Instant::now();
    let simulation = Arc::new(UnifiedPreparedSimulation::new_shared(context, parameters)?);
    if trace {
        eprintln!(
            "[gpu-cache] prepared state built in {:.3}s",
            prepared_started.elapsed().as_secs_f64()
        );
    }
    *slot = Some(Entry {
        context: context.clone(),
        recipe,
        simulation: simulation.clone(),
    });
    #[cfg(test)]
    count_build();
    drop(slot);
    Ok((simulation, false))
}

pub(crate) fn prepare_cached(
    context: &Arc<GpuContext>,
    parameters: RuntimePhotoParams,
) -> Result<bool> {
    acquire_cached(context, parameters).map(|(_, hit)| hit)
}

pub(crate) fn simulate_cached(
    context: &Arc<GpuContext>,
    image: &RgbImage,
    parameters: RuntimePhotoParams,
) -> Result<RgbImage> {
    let trace = std::env::var_os("SPEKTRAFILM_GPU_TRACE").is_some();
    let (simulation, hit) = acquire_cached(context, parameters)?;
    if hit {
        return Ok(simulation.execute(context, image)?.image);
    }
    let execute_started = std::time::Instant::now();
    let output = simulation.execute(context, image)?.image;
    if trace {
        eprintln!(
            "[gpu-cache] missed frame executed in {:.3}s",
            execute_started.elapsed().as_secs_f64()
        );
    }
    Ok(output)
}

#[cfg(test)]
mod tests {
    use spektrafilm::init_params;

    use super::super::UnifiedKernels;
    use super::*;

    #[test]
    fn same_recipe_is_reused_and_cold_warm_results_are_identical() {
        const CHILD: &str = "SPEKTRAFILM_GPU_ISOLATE_SAME_RECIPE_CACHE";
        if !crate::test_support::isolate(
            "reference::unified::prepared_cache::tests::same_recipe_is_reused_and_cold_warm_results_are_identical",
            CHILD,
        ) {
            return;
        }
        run_same_recipe_cache_check();
    }

    fn run_same_recipe_cache_check() {
        let Some(context) = GpuContext::new().map(Arc::new) else {
            return;
        };
        let mut parameters = init_params("kodak_portra_400", "kodak_portra_endura").unwrap();
        parameters.input_adjust.brightness_ev = 0.123_456;
        parameters.io.crop = false;
        parameters.io.upscale_factor = 1.0;
        parameters.camera.auto_exposure = false;
        let input = RgbImage::from_fn(64, 48, |x, y| {
            let u = x as f64 / 63.0;
            let v = y as f64 / 47.0;
            [0.06 + u * 0.55, 0.05 + v * 0.5, 0.04 + (u + v) * 0.22]
        });
        let baseline = builds();
        let cold = simulate_cached(&context, &input, parameters.clone()).unwrap();
        assert_eq!(builds(), baseline + 1);
        let warm = simulate_cached(&context, &input, parameters).unwrap();
        assert_eq!(builds(), baseline + 1);
        assert_eq!(cold.data, warm.data);
    }

    #[test]
    fn recipe_misses_share_device_kernels_but_not_recipe_state() {
        const CHILD: &str = "SPEKTRAFILM_GPU_ISOLATE_RECIPE_MISS_CACHE";
        if !crate::test_support::isolate(
            "reference::unified::prepared_cache::tests::recipe_misses_share_device_kernels_but_not_recipe_state",
            CHILD,
        ) {
            return;
        }
        run_recipe_miss_cache_check();
    }

    fn run_recipe_miss_cache_check() {
        let Some(context) = GpuContext::new().map(Arc::new) else {
            return;
        };
        let mut first_parameters = init_params("kodak_portra_400", "kodak_portra_endura").unwrap();
        first_parameters.io.crop = false;
        first_parameters.io.upscale_factor = 1.0;
        first_parameters.camera.auto_exposure = false;
        first_parameters.settings.use_fast_stats = true;
        let (first, first_hit) = acquire_cached(&context, first_parameters.clone()).unwrap();
        assert!(!first_hit);

        let mut second_parameters = first_parameters;
        second_parameters.input_adjust.contrast = 1.125;
        let (second, second_hit) = acquire_cached(&context, second_parameters).unwrap();
        assert!(!second_hit);
        assert!(!Arc::ptr_eq(&first, &second));
        assert!(Arc::ptr_eq(&first.kernels, &second.kernels));
        assert_ne!(
            first.state.parameters.input_adjust.contrast,
            second.state.parameters.input_adjust.contrast
        );
    }

    #[test]
    fn replacing_a_device_drops_its_kernels_before_the_context() {
        const CHILD: &str = "SPEKTRAFILM_GPU_ISOLATE_REPLACING_DEVICE_CACHE";
        if !crate::test_support::isolate(
            "reference::unified::prepared_cache::tests::replacing_a_device_drops_its_kernels_before_the_context",
            CHILD,
        ) {
            return;
        }
        run_replacing_device_cache_check();
    }

    fn run_replacing_device_cache_check() {
        let Some(first_context) = GpuContext::new().map(Arc::new) else {
            return;
        };
        let first_kernels = UnifiedKernels::shared(&first_context, true).unwrap();
        drop(first_kernels);
        drop(first_context);

        // Constructing another device must safely retire the statically retained
        // kernels from the first device and leave the new entry usable.
        let Some(second_context) = GpuContext::new().map(Arc::new) else {
            return;
        };
        let second_kernels = UnifiedKernels::shared(&second_context, true).unwrap();
        assert!(second_kernels.point.binding_count > 0);
    }
}
