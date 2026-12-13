use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use spektrafilm::tiled::{CancelToken, Precision, RgbStorage, TileRect, TiledOptions};
use spektrafilm::{init_params, simulate, simulate_tiled, RgbImage, RuntimePhotoParams};

fn pointwise_params() -> RuntimePhotoParams {
    let mut params = init_params("kodak_portra_400", "kodak_portra_endura").unwrap();
    params.settings.use_enlarger_lut = true;
    params.settings.use_scanner_lut = true;
    params.settings.lut_resolution = 17;
    params.settings.preview_mode = false;
    params.debug.deactivate_spatial_effects = true;
    params.debug.deactivate_stochastic_effects = true;
    params
}

fn test_image(width: usize, height: usize) -> RgbImage {
    RgbImage::from_fn(width, height, |x, y| {
        let fx = x as f64 / (width.max(2) - 1) as f64;
        let fy = y as f64 / (height.max(2) - 1) as f64;
        [0.05 + 0.8 * fx, 0.1 + 0.6 * fy, 0.2 + 0.3 * (fx + fy) * 0.5]
    })
}

#[test]
fn storage_roundtrips_tiles_in_both_precisions() {
    let image = test_image(37, 23);
    for precision in [Precision::F32, Precision::F64] {
        let mut storage = RgbStorage::from_image(&image, precision);
        let rect = TileRect {
            x: 5,
            y: 4,
            width: 13,
            height: 11,
        };
        let tile = storage.get_tile(rect);
        let mut changed = tile.clone();
        for v in &mut changed.data {
            *v *= 0.5;
        }
        storage.put_tile(rect, &changed);
        let restored = storage.to_image();
        assert_eq!(restored.width, image.width);
        assert_eq!(restored.height, image.height);
        let tolerance = if precision == Precision::F32 {
            1e-6
        } else {
            0.0
        };
        for y in 0..image.height {
            for x in 0..image.width {
                let expected = if (rect.x..rect.x + rect.width).contains(&x)
                    && (rect.y..rect.y + rect.height).contains(&y)
                {
                    image.pixel(x, y).map(|v| v * 0.5)
                } else {
                    image.pixel(x, y)
                };
                let actual = restored.pixel(x, y);
                for c in 0..3 {
                    assert!(
                        (actual[c] - expected[c]).abs() <= tolerance,
                        "precision={precision:?} pixel=({x},{y}) channel={c} \
                         actual={} expected={}",
                        actual[c],
                        expected[c]
                    );
                }
            }
        }
    }
}

#[test]
fn f64_tiled_pointwise_matches_full_frame() {
    let image = test_image(96, 64);
    let params = pointwise_params();
    let full = simulate(&image, &params).unwrap();
    let tiled = simulate_tiled(
        &image,
        &params,
        &TiledOptions::default()
            .with_precision(Precision::F64)
            .with_tile_size(19),
    )
    .unwrap();
    assert_eq!(full.width, tiled.width);
    assert_eq!(full.height, tiled.height);
    let mut max_abs = 0.0f64;
    for (a, b) in full.data.iter().zip(&tiled.data) {
        max_abs = max_abs.max((a - b).abs());
    }
    assert!(max_abs <= 1e-12, "max abs diff {max_abs}");
}

#[test]
fn f32_tiled_pointwise_is_close_to_full_frame() {
    let image = test_image(96, 64);
    let params = pointwise_params();
    let full = simulate(&image, &params).unwrap();
    let tiled = simulate_tiled(
        &image,
        &params,
        &TiledOptions::default()
            .with_precision(Precision::F32)
            .with_tile_size(23),
    )
    .unwrap();
    let mut max_abs = 0.0f64;
    for (a, b) in full.data.iter().zip(&tiled.data) {
        max_abs = max_abs.max((a - b).abs());
    }
    assert!(max_abs <= 2e-4, "max abs diff {max_abs}");
}

#[test]
fn tiled_progress_counts_every_tile() {
    let image = test_image(64, 48);
    let params = pointwise_params();
    let seen = Arc::new(AtomicUsize::new(0));
    let progress_seen = seen.clone();
    let tiled = simulate_tiled(
        &image,
        &params,
        &TiledOptions::default()
            .with_precision(Precision::F64)
            .with_tile_size(16)
            .with_progress(move |progress| {
                assert_eq!(progress.total, 12);
                assert!(progress.completed <= progress.total);
                progress_seen.fetch_add(1, Ordering::SeqCst);
            }),
    )
    .unwrap();
    assert_eq!(tiled.width, image.width);
    assert_eq!(seen.load(Ordering::SeqCst), 12);
}

#[test]
fn tiled_cancellation_is_cooperative() {
    let image = test_image(32, 32);
    let params = pointwise_params();
    let cancel = CancelToken::new();
    cancel.cancel();
    let error = simulate_tiled(
        &image,
        &params,
        &TiledOptions::default().with_cancel_token(cancel),
    )
    .unwrap_err();
    assert!(matches!(error, spektrafilm::Error::Cancelled));
}

#[test]
fn tiled_rejects_non_lut_mode() {
    let image = test_image(16, 16);
    let mut params = pointwise_params();
    params.settings.use_scanner_lut = false;
    let error = simulate_tiled(&image, &params, &TiledOptions::default()).unwrap_err();
    assert!(matches!(error, spektrafilm::Error::Unsupported(_)));
}

#[test]
fn tiled_rejects_global_highlight_boost() {
    let image = test_image(16, 16);
    let mut params = pointwise_params();
    params.film_render.halation.boost_ev = 0.5;
    let error = simulate_tiled(&image, &params, &TiledOptions::default()).unwrap_err();
    assert!(matches!(error, spektrafilm::Error::Unsupported(_)));
}

#[test]
fn tiled_spatial_matches_full_frame_without_stochastic() {
    let image = test_image(96, 64);
    let mut params = pointwise_params();
    params.debug.deactivate_spatial_effects = false;
    let full = simulate(&image, &params).unwrap();
    let tiled = simulate_tiled(
        &image,
        &params,
        &TiledOptions::default()
            .with_precision(Precision::F64)
            .with_tile_size(32),
    )
    .unwrap();
    let mut max_abs = 0.0f64;
    for (a, b) in full.data.iter().zip(&tiled.data) {
        max_abs = max_abs.max((a - b).abs());
    }
    assert!(max_abs <= 2e-4, "max abs diff {max_abs}");
}

#[test]
fn tiled_stochastic_pipeline_smoke() {
    let image = test_image(64, 48);
    let mut params = pointwise_params();
    params.debug.deactivate_spatial_effects = false;
    params.debug.deactivate_stochastic_effects = false;
    let tiled = simulate_tiled(
        &image,
        &params,
        &TiledOptions::default()
            .with_precision(Precision::F32)
            .with_tile_size(24),
    )
    .unwrap();
    assert_eq!(tiled.width, image.width);
    assert_eq!(tiled.height, image.height);
    assert!(tiled.data.iter().all(|v| v.is_finite()));
}

fn diffusion_params(family: &str) -> RuntimePhotoParams {
    let mut params = init_params("kodak_portra_400", "kodak_portra_endura").unwrap();
    params.settings.use_enlarger_lut = true;
    params.settings.use_scanner_lut = true;
    params.settings.lut_resolution = 17;
    params.settings.preview_mode = false;
    params.debug.deactivate_spatial_effects = false;
    params.debug.deactivate_stochastic_effects = true;
    params.film_render.halation.active = false;
    params.film_render.grain.active = false;
    params.film_render.dir_couplers.active = false;
    params.print_render.glare.active = false;
    params.camera.lens_blur_um = 0.0;
    params.enlarger.lens_blur = 0.0;
    params.scanner.lens_blur = 0.0;
    params.scanner.unsharp_mask = [0.0, 0.0];
    params.camera.diffusion_filter.active = true;
    params.camera.diffusion_filter.filter_family = family.to_string();
    params.camera.diffusion_filter.strength = 0.5;
    params.camera.diffusion_filter.spatial_scale = 1.0;
    params
}

#[test]
fn f64_tiled_diffusion_matches_full_frame_for_every_family() {
    let image = test_image(96, 64);
    for family in ["glimmerglass", "black_pro_mist", "pro_mist", "cinebloom"] {
        let params = diffusion_params(family);
        let full = simulate(&image, &params).unwrap();
        let tiled = simulate_tiled(
            &image,
            &params,
            &TiledOptions::default()
                .with_precision(Precision::F64)
                .with_tile_size(16),
        )
        .unwrap();
        assert_eq!(full.width, tiled.width, "{family}");
        assert_eq!(full.height, tiled.height, "{family}");
        let mut max_abs = 0.0f64;
        for (a, b) in full.data.iter().zip(&tiled.data) {
            max_abs = max_abs.max((a - b).abs());
        }
        eprintln!("tiled diffusion {family}: max abs {max_abs:.3e}");
        assert!(max_abs <= 1e-7, "{family}: max abs diff {max_abs}");
    }
}

fn enlarger_diffusion_params(family: &str) -> RuntimePhotoParams {
    let mut params = diffusion_params(family);
    params.camera.diffusion_filter.active = false;
    params.enlarger.diffusion_filter.active = true;
    params.enlarger.diffusion_filter.filter_family = family.to_string();
    params.enlarger.diffusion_filter.strength = 0.5;
    params.enlarger.diffusion_filter.spatial_scale = 1.0;
    params
}

#[test]
fn f64_tiled_enlarger_diffusion_matches_full_frame_for_every_family() {
    let image = test_image(96, 64);
    for family in ["glimmerglass", "black_pro_mist", "pro_mist", "cinebloom"] {
        let params = enlarger_diffusion_params(family);
        let full = simulate(&image, &params).unwrap();
        let tiled = simulate_tiled(
            &image,
            &params,
            &TiledOptions::default()
                .with_precision(Precision::F64)
                .with_tile_size(16),
        )
        .unwrap();
        let mut max_abs = 0.0f64;
        for (a, b) in full.data.iter().zip(&tiled.data) {
            max_abs = max_abs.max((a - b).abs());
        }
        eprintln!("tiled enlarger diffusion {family}: max abs {max_abs:.3e}");
        assert!(max_abs <= 1e-7, "{family}: max abs diff {max_abs}");
    }
}
