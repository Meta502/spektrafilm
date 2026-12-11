use spektrafilm::{init_params, simulate, RgbImage, RuntimePhotoParams};

#[test]
fn default_stochastic_pipeline_smoke() {
    let params = init_params("kodak_portra_400", "kodak_portra_endura").unwrap();
    let image = RgbImage::filled(8, 8, [0.184, 0.184, 0.184]);
    let out = simulate(&image, &params).unwrap();
    assert_eq!(out.width, 8);
    assert_eq!(out.height, 8);
    for v in &out.data {
        assert!(v.is_finite());
        assert!((0.0..=1.0).contains(v));
    }
}

#[test]
fn scan_film_smoke() {
    let mut params = init_params("kodak_portra_400", "kodak_portra_endura").unwrap();
    params.io.scan_film = true;
    params.film_render.grain.active = false;
    params.print_render.glare.active = false;
    let image = RgbImage::filled(8, 8, [0.3, 0.1, 0.05]);
    let out = simulate(&image, &params).unwrap();
    assert!(out.data.iter().all(|v| v.is_finite()));
}

#[test]
fn external_data_pack_is_loaded_through_the_same_parser() {
    let json = std::fs::read_to_string(
        std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("data/profiles/kodak_portra_400.json"),
    )
    .unwrap();
    let profile = spektrafilm::load_profile_from_str(&json, "kodak_portra_400").unwrap();
    assert_eq!(profile.stock(), "kodak_portra_400");
    assert!(profile.is_negative());
    assert_eq!(profile.data.log_sensitivity.len(), 81);
}

#[test]
fn all_bundled_profiles_load_and_roundtrip() {
    for stock in spektrafilm::list_profiles() {
        let profile = spektrafilm::load_profile(&stock).unwrap();
        assert_eq!(profile.stock(), stock);
        let text = serde_json::to_string(&profile).unwrap();
        let restored = spektrafilm::load_profile_from_str(&text, &stock).unwrap();
        assert_eq!(restored.stock(), stock);
    }
}

#[test]
fn params_roundtrip_json_keeps_profiles() {
    let params = init_params("kodak_portra_400", "kodak_portra_endura").unwrap();
    let text = serde_json::to_string(&params).unwrap();
    let restored: RuntimePhotoParams = serde_json::from_str(&text).unwrap();
    assert_eq!(restored.film.stock(), params.film.stock());
    assert_eq!(restored.print.stock(), params.print.stock());
}
