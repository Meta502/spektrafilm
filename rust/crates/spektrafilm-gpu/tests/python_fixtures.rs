use std::fs;
use std::path::PathBuf;

use serde_json::Value;
use spektrafilm::{init_params, RgbImage, RuntimePhotoParams};
use spektrafilm_gpu::{simulate_gpu, Backend, GpuOptions};

const FIXTURE_COUNT: usize = 21;

fn fixture_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures")
}

fn read_fixture(name: &str) -> (RgbImage, Vec<f64>) {
    let bytes = fs::read(fixture_dir().join(format!("{name}.bin"))).unwrap();
    let width = u32::from_le_bytes(bytes[0..4].try_into().unwrap()) as usize;
    let height = u32::from_le_bytes(bytes[4..8].try_into().unwrap()) as usize;
    let samples = width * height * 3;
    assert_eq!(bytes.len(), 8 + samples * 16, "{name}: binary length");
    let mut offset = 8;
    let mut input = Vec::with_capacity(samples);
    for _ in 0..samples {
        input.push(f64::from_le_bytes(
            bytes[offset..offset + 8].try_into().unwrap(),
        ));
        offset += 8;
    }
    let mut expected = Vec::with_capacity(samples);
    for _ in 0..samples {
        expected.push(f64::from_le_bytes(
            bytes[offset..offset + 8].try_into().unwrap(),
        ));
        offset += 8;
    }
    (RgbImage::new(width, height, input).unwrap(), expected)
}

fn params_from_meta(meta: &Value) -> RuntimePhotoParams {
    let mut params = init_params(
        meta["film"].as_str().unwrap(),
        meta["print"].as_str().unwrap(),
    )
    .unwrap();
    params.debug.deactivate_spatial_effects = !meta["spatial"].as_bool().unwrap();
    params.debug.deactivate_stochastic_effects = !meta["stochastic"].as_bool().unwrap();
    params.settings.use_enlarger_lut = meta["use_enlarger_lut"].as_bool().unwrap();
    params.settings.use_scanner_lut = meta["use_scanner_lut"].as_bool().unwrap();
    params.settings.lut_resolution = meta["lut_resolution"].as_u64().unwrap_or(17) as usize;
    params.enlarger.preflash_exposure = meta["preflash_exposure"].as_f64().unwrap_or(0.0);
    params.camera.diffusion_filter.active =
        meta["camera_diffusion_active"].as_bool().unwrap_or(false);
    params.camera.diffusion_filter.strength =
        meta["camera_diffusion_strength"].as_f64().unwrap_or(0.5);
    params.camera.diffusion_filter.spatial_scale = meta["camera_diffusion_spatial_scale"]
        .as_f64()
        .unwrap_or(1.0);
    if let Some(family) = meta["camera_diffusion_family"].as_str() {
        params.camera.diffusion_filter.filter_family = family.to_string();
    }
    params.print_render.density_curves_morph.active =
        meta["print_morph_active"].as_bool().unwrap_or(false);
    params.print_render.density_curves_morph.gamma_factor =
        meta["print_morph_gamma"].as_f64().unwrap_or(1.0);
    params
        .print_render
        .density_curves_morph
        .developer_exhaustion = meta["print_morph_exhaustion"].as_f64().unwrap_or(0.0);
    params.io.upscale_factor = 1.0;
    params.io.crop = false;
    params.camera.auto_exposure = false;
    params.camera.exposure_compensation_ev = 0.0;
    params.io.scan_film = meta["scan_film"].as_bool().unwrap();
    params.io.input_color_space = meta["input_color_space"].as_str().unwrap().to_string();
    params.io.output_color_space = meta["output_color_space"].as_str().unwrap().to_string();
    params.io.input_cctf_decoding = meta["input_cctf_decoding"].as_bool().unwrap();
    params.io.output_cctf_encoding = meta["output_cctf_encoding"].as_bool().unwrap();
    params.io.input_gamut_compress.algorithm = meta["input_gamut"].as_str().unwrap().to_string();
    params.io.input_gamut_compress.active = meta["input_gamut_active"].as_bool().unwrap();
    params.io.output_gamut_compress.algorithm = meta["output_gamut"].as_str().unwrap().to_string();
    if let Some(collect) = meta["collect"].as_str() {
        params.taps.collect = Some(collect.to_string());
    }
    params
}

#[test]
fn every_python_fixture_passes_through_the_public_strict_gpu_api() {
    if !spektrafilm_gpu::gpu_available() {
        eprintln!("no GPU adapter available; skipping public Python-fixture validation");
        return;
    }
    let options = GpuOptions {
        backend: Backend::Gpu,
        fallback_to_cpu: false,
        effects: true,
        ..GpuOptions::default()
    };
    let mut names = fs::read_dir(fixture_dir())
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .filter(|path| path.extension().and_then(|extension| extension.to_str()) == Some("json"))
        .map(|path| path.file_stem().unwrap().to_str().unwrap().to_string())
        .collect::<Vec<_>>();
    names.sort();
    assert_eq!(
        names.len(),
        FIXTURE_COUNT,
        "checked-in Python fixture count"
    );

    let mut failures = Vec::new();
    let mut worst = 0.0f64;
    for name in names {
        let meta: Value = serde_json::from_str(
            &fs::read_to_string(fixture_dir().join(format!("{name}.json"))).unwrap(),
        )
        .unwrap();
        let (image, expected) = read_fixture(&name);
        let params = params_from_meta(&meta);
        let actual = simulate_gpu(&image, &params, &options)
            .unwrap_or_else(|error| panic!("public GPU fixture {name}: {error}"));
        assert_eq!(actual.data.len(), expected.len(), "{name}: output length");
        let max_abs = actual
            .data
            .iter()
            .zip(&expected)
            .map(|(actual, expected)| (actual - expected).abs())
            .fold(0.0f64, f64::max);
        println!("public GPU fixture {name}: max_abs={max_abs:.9e}");
        worst = worst.max(max_abs);
        if max_abs > 2e-4 {
            failures.push(format!("{name}: max_abs={max_abs:.9e}"));
        }
    }
    println!("public GPU fixture status: {FIXTURE_COUNT}/{FIXTURE_COUNT}, worst={worst:.9e}");
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}
