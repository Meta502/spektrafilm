use spektrafilm::runtime::params_builder::digest_params;
use spektrafilm::{init_params, simulate, RgbImage, RuntimePhotoParams, TAP_CMY_FILM};

use spektrafilm_gpu::{
    bake_pointwise, simulate_gpu, simulate_gpu_effects, simulate_with_backend, Backend,
    BackendUsed, BakeOptions, BakedLut, GpuBackend, GpuContext, GpuContextOptions, GpuOptions,
    GpuPipeline, LutDomain, Shaper,
};

fn pointwise_params() -> RuntimePhotoParams {
    let mut params = init_params("kodak_portra_400", "kodak_portra_endura").unwrap();
    params.settings.use_enlarger_lut = true;
    params.settings.use_scanner_lut = true;
    params.settings.use_fast_stats = true;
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
        [
            0.02 + 0.9 * fx,
            0.03 + 0.7 * fy,
            0.05 + 0.5 * (fx + fy) * 0.5,
        ]
    })
}

fn max_abs_diff(a: &RgbImage, b: &RgbImage) -> f64 {
    assert_eq!(a.width, b.width);
    assert_eq!(a.height, b.height);
    a.data
        .iter()
        .zip(&b.data)
        .fold(0.0f64, |acc, (x, y)| acc.max((x - y).abs()))
}

fn mean_abs_diff(a: &RgbImage, b: &RgbImage) -> f64 {
    let sum: f64 = a.data.iter().zip(&b.data).map(|(x, y)| (x - y).abs()).sum();
    sum / a.data.len() as f64
}

#[test]
fn context_uses_direct_vulkan_11() {
    let Some(context) = GpuContext::new() else {
        eprintln!("no Vulkan 1.1 compute adapter available; skipping adapter test");
        return;
    };
    assert_eq!(context.info().backend, GpuBackend::Vulkan);
    assert!(context.info().vulkan_version() >= (1, 1, 0));
    assert!(!context.info().name.is_empty());
}

#[test]
fn highlight_boost_uses_unified_gpu_device_reduction() {
    if !spektrafilm_gpu::gpu_available() {
        eprintln!("no GPU adapter available; skipping highlight-boost test");
        return;
    }
    let image = test_image(48, 32);
    let mut params = pointwise_params();
    params.film_render.halation.boost_ev = 0.5;
    let (output, used) = simulate_with_backend(&image, &params, &GpuOptions::default()).unwrap();
    assert_eq!(used, BackendUsed::Gpu);
    let reference = simulate(&image, &params).unwrap();
    let max = max_abs_diff(&reference, &output);
    assert!(max <= 2e-4, "GPU highlight-boost max abs error {max}");

    let strict = GpuOptions {
        backend: Backend::Gpu,
        fallback_to_cpu: false,
        ..GpuOptions::default()
    };
    let (strict_output, strict_used) = simulate_with_backend(&image, &params, &strict).unwrap();
    assert_eq!(strict_used, BackendUsed::Gpu);
    assert!(max_abs_diff(&strict_output, &reference) <= 2e-4);
}

#[test]
fn gpu_effects_diffusion_smoke() {
    if !spektrafilm_gpu::gpu_available() {
        eprintln!("no GPU adapter available; skipping diffusion test");
        return;
    }
    let image = test_image(48, 32);
    let mut params = pointwise_params();
    params.debug.deactivate_spatial_effects = false;
    params.camera.diffusion_filter.active = true;
    params.camera.diffusion_filter.strength = 0.5;
    let options = GpuOptions {
        backend: Backend::Gpu,
        bake: BakeOptions {
            size: 33,
            ..BakeOptions::default()
        },
        ..GpuOptions::default()
    };
    let gpu = simulate_gpu_effects(&image, &params, &options).unwrap();
    assert!(gpu.data.iter().all(|v| v.is_finite()));
    let cpu = simulate(&image, &params).unwrap();
    let max = max_abs_diff(&cpu, &gpu);
    assert!(max <= 2e-4, "diffusion max abs error {max}");
}

#[test]
fn gpu_effects_micro_structure_changes_grain() {
    if !spektrafilm_gpu::gpu_available() {
        eprintln!("no GPU adapter available; skipping micro-structure test");
        return;
    }
    let image = test_image(256, 192);
    let mut params = init_params("kodak_gold_200", "kodak_portra_endura").unwrap();
    // Pixel size is about 137 um at this resolution, so these values make the
    // micro-structure sigma 0.073 and the clump blur sub-pixel.
    params.film_render.grain.micro_structure = [10.0, 10_000.0];
    let options = GpuOptions {
        backend: Backend::Gpu,
        bake: BakeOptions {
            size: 33,
            ..BakeOptions::default()
        },
        ..GpuOptions::default()
    };
    let with_micro = simulate_gpu_effects(&image, &params, &options).unwrap();
    let mut without_params = params.clone();
    without_params.film_render.grain.micro_structure = [0.0, 0.0];
    let without_micro = simulate_gpu_effects(&image, &without_params, &options).unwrap();
    let difference = mean_abs_diff(&with_micro, &without_micro);
    assert!(
        difference > 1e-6,
        "micro-structure did not change the grain: {difference}"
    );
    assert!(with_micro.data.iter().all(|v| v.is_finite()));
}

#[test]
fn gpu_effects_glare_smoke() {
    if !spektrafilm_gpu::gpu_available() {
        eprintln!("no GPU adapter available; skipping glare test");
        return;
    }
    let image = test_image(40, 28);
    let mut params = pointwise_params();
    params.debug.deactivate_spatial_effects = false;
    params.debug.deactivate_stochastic_effects = false;
    params.print_render.glare.active = true;
    params.print_render.glare.percent = 0.03;
    params.print_render.glare.roughness = 0.7;
    params.print_render.glare.blur = 0.5;
    let options = GpuOptions {
        backend: Backend::Gpu,
        bake: BakeOptions {
            size: 33,
            ..BakeOptions::default()
        },
        ..GpuOptions::default()
    };
    let output = simulate_gpu_effects(&image, &params, &options).unwrap();
    assert!(output.data.iter().all(|v| v.is_finite()));
}

#[test]
fn gpu_effects_scan_film_smoke() {
    if !spektrafilm_gpu::gpu_available() {
        eprintln!("no GPU adapter available; skipping scan-film effects test");
        return;
    }
    let image = test_image(40, 28);
    let mut params = pointwise_params();
    params.debug.deactivate_spatial_effects = false;
    params.debug.deactivate_stochastic_effects = false;
    params.io.scan_film = true;
    let options = GpuOptions {
        backend: Backend::Gpu,
        bake: BakeOptions {
            size: 33,
            ..BakeOptions::default()
        },
        ..GpuOptions::default()
    };
    let output = simulate_gpu_effects(&image, &params, &options).unwrap();
    assert_eq!(output.width, image.width);
    assert_eq!(output.height, image.height);
    assert!(output.data.iter().all(|v| v.is_finite()));
}

#[test]
fn gpu_effects_pipeline_smoke() {
    if !spektrafilm_gpu::gpu_available() {
        eprintln!("no GPU adapter available; skipping effects pipeline test");
        return;
    }
    let image = test_image(256, 192);
    let params = init_params("kodak_gold_200", "kodak_portra_endura").unwrap();
    let options = GpuOptions {
        backend: Backend::Gpu,
        bake: BakeOptions {
            size: 33,
            ..BakeOptions::default()
        },
        effects: true,
        ..GpuOptions::default()
    };
    let (gpu, used) = simulate_with_backend(&image, &params, &options).unwrap();
    assert_eq!(used, BackendUsed::Gpu);
    assert_eq!(gpu.width, image.width);
    assert_eq!(gpu.height, image.height);
    assert!(gpu.data.iter().all(|v| v.is_finite()));
    let cpu = simulate(&image, &params).unwrap();
    let mean = mean_abs_diff(&cpu, &gpu);
    let average = |image: &RgbImage| image.data.iter().sum::<f64>() / image.data.len() as f64;
    eprintln!(
        "GPU effects vs CPU mean abs error: {mean:.4}; averages cpu={:.6} gpu={:.6}",
        average(&cpu),
        average(&gpu)
    );
    assert!(mean < 0.01, "default full-statistics mean abs error {mean}");
    assert!(
        (average(&cpu) - average(&gpu)).abs() < 0.001,
        "default full-statistics output average shifted"
    );

    let mut baseline_params = params.clone();
    baseline_params.debug.deactivate_stochastic_effects = true;
    let (baseline_gpu, baseline_used) =
        simulate_with_backend(&image, &baseline_params, &options).unwrap();
    assert_eq!(baseline_used, BackendUsed::Gpu);
    let baseline_cpu = simulate(&image, &baseline_params).unwrap();
    eprintln!(
        "no-stochastic controls: max={:.6}; averages cpu={:.6} gpu={:.6}",
        max_abs_diff(&baseline_cpu, &baseline_gpu),
        average(&baseline_cpu),
        average(&baseline_gpu)
    );
    assert!(max_abs_diff(&baseline_cpu, &baseline_gpu) <= 2e-4);

    let mut fast_params = params.clone();
    fast_params.settings.use_fast_stats = true;
    let (fast_gpu, fast_used) = simulate_with_backend(&image, &fast_params, &options).unwrap();
    assert_eq!(fast_used, BackendUsed::Gpu);
    let fast_cpu = simulate(&image, &fast_params).unwrap();
    let fast_mean = mean_abs_diff(&fast_cpu, &fast_gpu);
    eprintln!(
        "fast effects vs CPU mean abs error: {:.4}; averages cpu={:.6} gpu={:.6}",
        fast_mean,
        average(&fast_cpu),
        average(&fast_gpu)
    );
    assert!(
        fast_mean < 0.01,
        "fast-statistics mean abs error {fast_mean}"
    );
    assert!((average(&fast_cpu) - average(&fast_gpu)).abs() < 0.001);

    let mut no_grain = fast_params.clone();
    no_grain.film_render.grain.active = false;
    let mut no_glare = fast_params;
    no_glare.print_render.glare.active = false;
    {
        let (label, varied) = ("no-glare", no_glare);
        let (gpu, used) = simulate_with_backend(&image, &varied, &options).unwrap();
        assert_eq!(used, BackendUsed::Gpu);
        let cpu = simulate(&image, &varied).unwrap();
        eprintln!(
            "{label}: mean_error={:.6}; averages cpu={:.6} gpu={:.6}",
            mean_abs_diff(&cpu, &gpu),
            average(&cpu),
            average(&gpu)
        );
    }
    for percent in [0.0, 1.0e-12, 0.0001, 0.03] {
        let mut varied = no_grain.clone();
        varied.print_render.glare.percent = percent;
        varied.print_render.glare.roughness = 0.0;
        let (gpu, used) = simulate_with_backend(&image, &varied, &options).unwrap();
        assert_eq!(used, BackendUsed::Gpu);
        let cpu = simulate(&image, &varied).unwrap();
        let max = max_abs_diff(&cpu, &gpu);
        eprintln!(
            "deterministic glare percent={percent}: max={max:.9}; averages cpu={:.9} gpu={:.9}",
            average(&cpu),
            average(&gpu)
        );
        assert!(
            max <= 2e-4,
            "glare illuminant normalization: percent={percent}, max_abs={max}"
        );
    }
}

#[test]
fn layered_grain_matches_reference_channel_means_at_film_density() {
    if !spektrafilm_gpu::gpu_available() {
        eprintln!("no GPU adapter available; skipping layered-grain mean test");
        return;
    }
    let image = test_image(512, 384);
    let options = GpuOptions {
        backend: Backend::Gpu,
        fallback_to_cpu: false,
        ..GpuOptions::default()
    };
    for fast in [true, false] {
        let mut params = init_params("kodak_gold_200", "kodak_portra_endura").unwrap();
        params.camera.auto_exposure = false;
        params.debug.deactivate_spatial_effects = false;
        params.settings.use_fast_stats = fast;
        params.taps.collect = Some(TAP_CMY_FILM.to_string());
        let gpu = simulate_gpu(&image, &params, &options).unwrap();
        let cpu = simulate(&image, &params).unwrap();
        for channel in 0..3 {
            let mean = |image: &RgbImage| {
                image.data[channel..].iter().step_by(3).sum::<f64>()
                    / (image.width * image.height) as f64
            };
            let actual = mean(&gpu);
            let expected = mean(&cpu);
            let variance = |image: &RgbImage, mean: f64| {
                image.data[channel..]
                    .iter()
                    .step_by(3)
                    .map(|value| (value - mean).powi(2))
                    .sum::<f64>()
                    / (image.width * image.height) as f64
            };
            eprintln!(
                "layered grain fast={fast} channel={channel}: cpu={expected:.9} gpu={actual:.9}; variance cpu={:.9} gpu={:.9}",
                variance(&cpu, expected),
                variance(&gpu, actual)
            );
            assert!(
                (actual - expected).abs() < 0.01,
                "layered grain channel mean shifted: fast={fast} channel={channel} cpu={expected} gpu={actual}"
            );
        }
    }
}

#[test]
fn legacy_grain_rejects_counts_beyond_the_f32_exact_integer_domain() {
    if !spektrafilm_gpu::gpu_available() {
        eprintln!("no GPU adapter available; skipping legacy grain domain test");
        return;
    }
    let mut params = init_params("kodak_gold_200", "kodak_portra_endura").unwrap();
    params.camera.auto_exposure = false;
    params.settings.use_fast_stats = false;
    params.taps.collect = Some(TAP_CMY_FILM.to_string());
    let options = GpuOptions {
        backend: Backend::Gpu,
        fallback_to_cpu: false,
        ..GpuOptions::default()
    };
    let error = simulate_gpu(&test_image(48, 32), &params, &options).unwrap_err();
    assert!(
        error.to_string().contains("stochastic sampler"),
        "expected a device sampler domain error, got {error}"
    );
}

#[test]
fn baked_lut_cpu_sample_tracks_pointwise_pipeline() {
    let image = test_image(64, 48);
    let params = pointwise_params();
    let digested = digest_params(&params);
    let full = simulate(&image, &params).unwrap();

    // Reproduce the preprocessing step so the bake sees the same image
    // statistics the GPU path uses.
    let mut simulator = spektrafilm::Simulator::new(digested.clone()).unwrap();
    let preprocessed = simulator.preprocess(&image).unwrap();
    let baked = bake_pointwise(
        &digested,
        simulator.pixel_size_um(),
        &BakeOptions {
            size: 97,
            ..BakeOptions::default()
        },
    )
    .unwrap();

    let mut sampled = RgbImage::zeros(preprocessed.width, preprocessed.height);
    for y in 0..preprocessed.height {
        for x in 0..preprocessed.width {
            sampled.set_pixel(x, y, baked.sample(preprocessed.pixel(x, y)));
        }
    }

    let max = max_abs_diff(&full, &sampled);
    let mean = mean_abs_diff(&full, &sampled);
    assert!(max <= 5e-3, "max abs error {max}");
    assert!(mean <= 5e-4, "mean abs error {mean}");
}

#[test]
fn gpu_shader_matches_cpu_tetrahedral_sampler() {
    let width = 37usize;
    let height = 23usize;
    let size = 5usize;
    let mut data = Vec::with_capacity(size * size * size * 3);
    for b in 0..size {
        for g in 0..size {
            for r in 0..size {
                let base = (r * 3 + g * 5 + b * 7) as f32;
                data.push((base % 13.0) / 12.0);
                data.push(((base + 5.0) % 17.0) / 16.0);
                data.push(((base + 9.0) % 19.0) / 18.0);
            }
        }
    }
    let lut = BakedLut {
        size,
        domain: spektrafilm_gpu::LutDomain::Log(Shaper::new(8.0, 0.01)),
        data,
    };

    let mut input = vec![0.0f32; width * height * 3];
    for y in 0..height {
        for x in 0..width {
            let fx = x as f32 / (width - 1) as f32;
            let fy = y as f32 / (height - 1) as f32;
            let idx = (y * width + x) * 3;
            input[idx] = fx * 8.0;
            input[idx + 1] = fy * 3.0;
            input[idx + 2] = (fx * fy) * 5.0;
        }
    }

    // Force several bands so the copy/map loop is exercised.
    let options = GpuContextOptions {
        max_band_bytes: (width * 3 * 4 * 5) as u64,
        ..GpuContextOptions::default()
    };
    let Some(context) = GpuContext::with_options(&options) else {
        eprintln!("no GPU adapter available; skipping shader test");
        return;
    };
    let gpu = context.apply_lut(&input, width, height, &lut).unwrap();

    let mut max = 0.0f32;
    for y in 0..height {
        for x in 0..width {
            let idx = (y * width + x) * 3;
            let rgb = [
                input[idx] as f64,
                input[idx + 1] as f64,
                input[idx + 2] as f64,
            ];
            let expected = lut.sample(rgb);
            for c in 0..3 {
                max = max.max((gpu[idx + c] - expected[c] as f32).abs());
            }
        }
    }
    assert!(max <= 1e-5, "GPU sampler differs from CPU by {max}");
}

#[test]
fn gpu_pipeline_kernels_smoke() {
    if !spektrafilm_gpu::gpu_available() {
        eprintln!("no GPU adapter available; skipping pipeline kernel test");
        return;
    }
    let width = 32usize;
    let height = 24usize;
    let context = std::sync::Arc::new(GpuContext::new().unwrap());
    let mut pipeline = GpuPipeline::new(context, width, height).unwrap();

    let mut input = vec![0.0f32; width * height * 3];
    for y in 0..height {
        for x in 0..width {
            let idx = (y * width + x) * 3;
            input[idx] = x as f32 / (width - 1) as f32;
            input[idx + 1] = y as f32 / (height - 1) as f32;
            input[idx + 2] = 0.5;
        }
    }
    pipeline.upload(0, &input).unwrap();

    // Identity LUT on a linear [0,1] domain.
    let n = 4usize;
    let mut data = Vec::with_capacity(n * n * n * 3);
    for b in 0..n {
        for g in 0..n {
            for r in 0..n {
                data.push(r as f32 / (n - 1) as f32);
                data.push(g as f32 / (n - 1) as f32);
                data.push(b as f32 / (n - 1) as f32);
            }
        }
    }
    let lut = BakedLut {
        size: n,
        domain: LutDomain::linear([0.0; 3], [1.0; 3]),
        data,
    };
    pipeline.apply_lut(0, 1, &lut).unwrap();
    pipeline.blur(1, 2, 3, [1.5, 1.5, 1.5], 3.0).unwrap();
    pipeline
        .combine(
            4,
            0,
            3,
            0,
            0,
            [[0.5, 0.5, 0.5], [0.5, 0.5, 0.5], [0.0; 3], [0.0; 3]],
        )
        .unwrap();
    let result = pipeline.download(4).unwrap();
    assert_eq!(result.len(), input.len());
    assert!(result.iter().all(|v| v.is_finite()));
}

#[test]
fn gpu_pointwise_matches_cpu_reference() {
    if !spektrafilm_gpu::gpu_available() {
        eprintln!("no GPU adapter available; skipping GPU parity test");
        return;
    }
    let image = test_image(80, 56);
    let params = pointwise_params();
    let options = GpuOptions {
        backend: Backend::Gpu,
        bake: pair_lut_size(65),
        ..GpuOptions::default()
    };
    let gpu = simulate_gpu(&image, &params, &options).unwrap();
    let cpu = simulate(&image, &params).unwrap();
    let max = max_abs_diff(&cpu, &gpu);
    let mean = mean_abs_diff(&cpu, &gpu);
    assert!(max <= 2e-4, "max abs error {max}");
    assert!(mean <= 5e-5, "mean abs error {mean}");
}

#[test]
fn unified_simulation_never_consumes_preview_bake_options() {
    if !spektrafilm_gpu::gpu_available() {
        eprintln!("no GPU adapter available; skipping unified bake-boundary test");
        return;
    }
    let image = test_image(40, 28);
    let params = pointwise_params();
    let options = GpuOptions {
        backend: Backend::Gpu,
        fallback_to_cpu: false,
        bake: BakeOptions {
            size: 0,
            ..BakeOptions::default()
        },
        ..GpuOptions::default()
    };
    let (output, used) = simulate_with_backend(&image, &params, &options).unwrap();
    assert_eq!(used, BackendUsed::Gpu);
    let cpu = simulate(&image, &params).unwrap();
    assert!(max_abs_diff(&output, &cpu) <= 2e-4);
}

fn pair_lut_size(size: usize) -> BakeOptions {
    BakeOptions {
        size,
        ..BakeOptions::default()
    }
}

#[test]
fn gpu_handles_film_scan_and_linear_output() {
    if !spektrafilm_gpu::gpu_available() {
        eprintln!("no GPU adapter available; skipping film-scan test");
        return;
    }
    let image = test_image(48, 32);
    let mut params = pointwise_params();
    params.io.scan_film = true;
    params.io.output_cctf_encoding = false;
    params.io.output_color_space = "ACEScg".to_string();
    params.io.output_gamut_compress.algorithm = "aces_rgc".to_string();

    let gpu = simulate_gpu(
        &image,
        &params,
        &GpuOptions {
            backend: Backend::Gpu,
            bake: pair_lut_size(65),
            ..GpuOptions::default()
        },
    )
    .unwrap();
    let cpu = simulate(&image, &params).unwrap();
    let max = max_abs_diff(&cpu, &gpu);
    assert!(max <= 2e-4, "max abs error {max}");
}

#[test]
fn auto_backend_reports_gpu_for_pointwise_when_available() {
    if !spektrafilm_gpu::gpu_available() {
        eprintln!("no GPU adapter available; skipping backend selection test");
        return;
    }
    let image = test_image(32, 24);
    let params = pointwise_params();
    let (output, used) = simulate_with_backend(&image, &params, &GpuOptions::default()).unwrap();
    assert_eq!(used, BackendUsed::Gpu);
    assert_eq!(output.width, image.width);
}

#[test]
fn spatial_runs_use_gpu_effects_when_available() {
    if !spektrafilm_gpu::gpu_available() {
        eprintln!("no GPU adapter available; skipping GPU effects test");
        return;
    }
    let image = test_image(32, 24);
    let mut params = pointwise_params();
    params.debug.deactivate_spatial_effects = false;
    let options = GpuOptions {
        bake: BakeOptions {
            size: 33,
            ..BakeOptions::default()
        },
        ..GpuOptions::default()
    };
    let (output, used) = simulate_with_backend(&image, &params, &options).unwrap();
    assert_eq!(used, BackendUsed::Gpu);
    let reference = simulate(&image, &params).unwrap();
    // Stochastic effects are disabled in this configuration, so the complete
    // spectral/spatial graph must meet the deterministic reference tolerance.
    let max = max_abs_diff(&reference, &output);
    assert!(max <= 2e-4, "max abs error {max}");
}

#[test]
fn spatial_runs_fall_back_when_effects_disabled() {
    let image = test_image(32, 24);
    let mut params = pointwise_params();
    params.debug.deactivate_spatial_effects = false;
    let options = GpuOptions {
        effects: false,
        ..GpuOptions::default()
    };
    let (output, used) = simulate_with_backend(&image, &params, &options).unwrap();
    assert_eq!(used, BackendUsed::Cpu);
    let reference = simulate(&image, &params).unwrap();
    assert_eq!(max_abs_diff(&reference, &output), 0.0);
}

#[test]
fn gpu_execution_failure_falls_back_to_cpu() {
    if !spektrafilm_gpu::gpu_available() {
        eprintln!("no GPU adapter available; skipping fallback test");
        return;
    }
    let image = test_image(96, 40);
    let mut params = init_params("kodak_ektachrome_100", "kodak_portra_endura").unwrap();
    params.io.scan_film = true;
    params.io.crop = false;
    params.io.upscale_factor = 1.0;
    params.camera.auto_exposure = false;
    params.settings.use_fast_stats = true;
    params.debug.deactivate_spatial_effects = true;
    params.debug.deactivate_stochastic_effects = true;
    // Unified source-spectrum blur remains an explicit rejection. Use it to
    // check that generic automatic fallback still uses the CPU reference.
    params.settings.spectral_gaussian_blur = 1.0;
    let options = GpuOptions {
        backend: Backend::Gpu,
        fallback_to_cpu: true,
        ..GpuOptions::default()
    };
    let (output, used) = simulate_with_backend(&image, &params, &options).unwrap();
    assert_eq!(used, BackendUsed::Cpu);
    let reference = simulate(&image, &params).unwrap();
    let max = max_abs_diff(&reference, &output);
    assert!(max <= 1e-5, "fallback differs from CPU by {max}");

    let strict = GpuOptions {
        fallback_to_cpu: false,
        ..options
    };
    let error = simulate_with_backend(&image, &params, &strict).unwrap_err();
    assert!(error.to_string().contains("U-HANATOS-BLUR"), "{error}");
}

#[test]
fn custom_live_buffer_budget_is_honored() {
    if !spektrafilm_gpu::gpu_available() {
        eprintln!("no GPU adapter available; skipping custom memory-budget test");
        return;
    }
    let image = test_image(24, 16);
    let params = pointwise_params();
    let options = GpuOptions {
        backend: Backend::Gpu,
        fallback_to_cpu: false,
        max_live_bytes: 1024,
        ..GpuOptions::default()
    };
    let error = simulate_gpu(&image, &params, &options).unwrap_err();
    assert!(error.to_string().contains("mapped-buffer guard"), "{error}");

    let fallback = GpuOptions {
        fallback_to_cpu: true,
        ..options
    };
    let (output, used) = simulate_with_backend(&image, &params, &fallback).unwrap();
    assert_eq!(used, BackendUsed::Cpu);
    let reference = simulate(&image, &params).unwrap();
    assert_eq!(max_abs_diff(&output, &reference), 0.0);
}

#[test]
fn explicit_cpu_backend_never_uses_gpu() {
    let image = test_image(24, 16);
    let params = pointwise_params();
    let options = GpuOptions {
        backend: Backend::Cpu,
        ..GpuOptions::default()
    };
    let (output, used) = simulate_with_backend(&image, &params, &options).unwrap();
    assert_eq!(used, BackendUsed::Cpu);
    let reference = simulate(&image, &params).unwrap();
    assert_eq!(max_abs_diff(&reference, &output), 0.0);
}
