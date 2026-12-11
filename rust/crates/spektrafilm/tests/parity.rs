use std::fs;
use std::path::PathBuf;

use serde_json::Value;
use spektrafilm::{init_params, simulate, RgbImage};

fn fixture_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures")
}

fn read_fixture(name: &str) -> (RgbImage, Vec<f64>) {
    let bytes = fs::read(fixture_dir().join(format!("{name}.bin"))).unwrap();
    let w = u32::from_le_bytes(bytes[0..4].try_into().unwrap()) as usize;
    let h = u32::from_le_bytes(bytes[4..8].try_into().unwrap()) as usize;
    let n = w * h * 3;
    let mut off = 8;
    let mut input = Vec::with_capacity(n);
    for _ in 0..n {
        input.push(f64::from_le_bytes(bytes[off..off + 8].try_into().unwrap()));
        off += 8;
    }
    let mut expected = Vec::with_capacity(n);
    for _ in 0..n {
        expected.push(f64::from_le_bytes(bytes[off..off + 8].try_into().unwrap()));
        off += 8;
    }
    (RgbImage::new(w, h, input).unwrap(), expected)
}

fn params_from_meta(meta: &Value) -> spektrafilm::RuntimePhotoParams {
    let mut params = init_params(
        meta["film"].as_str().unwrap(),
        meta["print"].as_str().unwrap(),
    )
    .unwrap();
    let spatial = meta["spatial"].as_bool().unwrap();
    let stochastic = meta["stochastic"].as_bool().unwrap();
    params.debug.deactivate_spatial_effects = !spatial;
    params.debug.deactivate_stochastic_effects = !stochastic;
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
fn python_reference_parity() {
    let dir = fixture_dir();
    let mut failures = Vec::new();
    for entry in fs::read_dir(&dir).unwrap() {
        let path = entry.unwrap().path();
        if path.extension().and_then(|s| s.to_str()) != Some("json") {
            continue;
        }
        let name = path.file_stem().unwrap().to_str().unwrap().to_string();
        let meta: Value = serde_json::from_str(&fs::read_to_string(&path).unwrap()).unwrap();
        let (image, expected) = read_fixture(&name);
        let params = params_from_meta(&meta);
        let actual = simulate(&image, &params).unwrap_or_else(|e| panic!("{name}: {e}"));
        assert_eq!(actual.data.len(), expected.len(), "{name}: length");
        let mut max_abs = 0.0f64;
        let mut mean_abs = 0.0f64;
        let mut worst = 0usize;
        for i in 0..expected.len() {
            let d = (actual.data[i] - expected[i]).abs();
            mean_abs += d;
            if d > max_abs {
                max_abs = d;
                worst = i;
            }
        }
        mean_abs /= expected.len() as f64;
        println!(
            "{name}: max_abs={max_abs:.6e} mean_abs={mean_abs:.6e} worst_idx={worst} \
             actual={:.9} expected={:.9}",
            actual.data[worst], expected[worst]
        );
        if max_abs > 2e-4 {
            failures.push(format!(
                "{name}: max_abs={max_abs:.6e} mean_abs={mean_abs:.6e}"
            ));
        }
    }
    if !failures.is_empty() {
        panic!("parity failures:\n{}", failures.join("\n"));
    }
}
