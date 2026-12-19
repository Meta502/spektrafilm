use spektrafilm::{init_params, load_profile, simulate, Profile, RgbImage};

fn assert_matching_model_channels(stock: &str, field: &str, rows: &[Vec<f64>]) {
    assert_eq!(rows.len(), 3, "{stock} {field}");
    for (left, right) in [(0, 1), (1, 2)] {
        assert_eq!(rows[left].len(), rows[right].len(), "{stock} {field}");
        for index in 0..rows[left].len() {
            assert_eq!(
                rows[left][index].to_bits(),
                rows[right][index].to_bits(),
                "{stock} {field} sublayer {index}"
            );
        }
    }
}

fn assert_neutral_rows(stock: &str, field: &str, rows: &[Vec<f64>]) {
    assert!(!rows.is_empty(), "{stock} {field}");
    for (index, row) in rows.iter().enumerate() {
        assert_eq!(row.len(), 3, "{stock} {field} row {index}");
        assert_eq!(
            row[0].to_bits(),
            row[1].to_bits(),
            "{stock} {field} row {index}"
        );
        assert_eq!(
            row[1].to_bits(),
            row[2].to_bits(),
            "{stock} {field} row {index}"
        );
    }
}

#[test]
fn monochrome_profiles_expand_measured_channels_for_rgb_runtime() {
    for stock in ["kodak_doublex", "kodak_trix", "kodak_2302"] {
        let profile = load_profile(stock).expect("monochrome profile should load");
        assert!(profile.is_bw());
        assert_eq!(profile.data.n_channels(), 3);
        assert_neutral_rows(stock, "log_sensitivity", &profile.data.log_sensitivity);
        assert_neutral_rows(stock, "channel_density", &profile.data.channel_density);
        if stock == "kodak_doublex" {
            let source: Profile =
                serde_json::from_str(include_str!("../data/profiles/kodak_doublex.json"))
                    .expect("source profile");
            for (actual, expected) in profile
                .data
                .channel_density
                .iter()
                .zip(&source.data.channel_density)
            {
                assert!(actual.iter().all(|v| *v == expected[0] / 3.0));
            }
        }
        assert_neutral_rows(stock, "density_curves", &profile.data.density_curves);
        assert_eq!(profile.data.density_curves_model.centers.len(), 3);
        assert_matching_model_channels(
            stock,
            "model centers",
            &profile.data.density_curves_model.centers,
        );
        assert_matching_model_channels(
            stock,
            "model amplitudes",
            &profile.data.density_curves_model.amplitudes,
        );
        assert_matching_model_channels(
            stock,
            "model sigmas",
            &profile.data.density_curves_model.sigmas,
        );
    }
}

#[test]
fn monochrome_uses_the_experimental_representative_middle_development() {
    let raw: Profile = serde_json::from_str(include_str!("../data/profiles/kodak_doublex.json"))
        .expect("raw profile JSON");
    assert_eq!(raw.data.development_time.first().copied(), Some(4.0));

    let expanded = load_profile("kodak_doublex").expect("expanded profile");
    for (actual_row, raw_row) in expanded
        .data
        .density_curves
        .iter()
        .zip(&raw.data.density_curves)
    {
        // With 4, 5, 6.5, 9 and 12 minutes available, the representative middle is 6.5.
        assert!(actual_row.iter().all(|v| *v == raw_row[2]));
    }
    assert_eq!(
        expanded.data.density_curves_model.centers[0],
        raw.data.density_curves_model.centers[2]
    );
    assert_eq!(
        expanded.data.density_curves_model.centers,
        vec![raw.data.density_curves_model.centers[2].clone(); 3]
    );
}

#[test]
fn monochrome_development_smoke_stays_neutral_for_colour_input() {
    for film in ["kodak_doublex", "kodak_trix"] {
        let mut params = init_params(film, "kodak_2302").expect("valid B&W pairing");
        params.camera.auto_exposure = false;
        params.debug.deactivate_spatial_effects = true;
        params.debug.deactivate_stochastic_effects = true;
        let image = RgbImage::from_fn(4, 3, |x, y| match (x + y) % 3 {
            0 => [0.6, 0.1, 0.05],
            1 => [0.08, 0.45, 0.12],
            _ => [0.1, 0.2, 0.55],
        });
        let output = simulate(&image, &params).expect("B&W render");
        let mean = output.data.iter().sum::<f64>() / output.data.len() as f64;
        let reference_mean = if film == "kodak_doublex" {
            0.5543165284332627 // experimental pipeline, same synthetic input
        } else {
            0.36560999690972973
        };
        assert!(
            (mean - reference_mean).abs() < 0.005,
            "{film} output mean {mean}, experimental reference {reference_mean}"
        );
        for pixel in output.data.chunks_exact(3) {
            assert!(pixel.iter().all(|v| v.is_finite()));
            let min = pixel.iter().copied().fold(f64::INFINITY, f64::min);
            let max = pixel.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            assert!(
                max - min < 1e-3,
                "{film} residual saturation: {}",
                max - min
            );
        }
    }
}

#[test]
fn hp5_plus_print_preserves_tone_order_and_neutrality() {
    let exposures = [0.023, 0.046, 0.092, 0.184, 0.368, 0.736];
    let image = RgbImage::from_fn(exposures.len(), 1, |x, _| [exposures[x]; 3]);
    for paper in [
        "kodak_2302",
        "ilford_multigrade_rc_deluxe",
        "ilford_multigrade_iv_rc_deluxe",
        "ilford_multigrade_rc_warmtone",
        "ilford_multigrade_rc_cooltone",
    ] {
        let mut params = init_params("ilford_hp5_plus", paper).expect("HP5 Plus print pairing");
        assert!(params.film.is_bw());
        assert!(params.film.is_negative());
        assert!(!params.io.scan_film);
        if paper.starts_with("ilford_") {
            assert!(params.print.is_bw());
            assert!(params.print.is_printing());
        }
        params.camera.auto_exposure = false;
        params.debug.deactivate_spatial_effects = true;
        params.debug.deactivate_stochastic_effects = true;

        let output = simulate(&image, &params).expect("HP5 Plus print");
        let mut previous = f64::NEG_INFINITY;
        for pixel in output.data.chunks_exact(3) {
            assert!(pixel.iter().all(|value| value.is_finite()));
            assert!((pixel[0] - pixel[1]).abs() < 1e-3, "{paper}: {pixel:?}");
            assert!((pixel[1] - pixel[2]).abs() < 1e-3, "{paper}: {pixel:?}");
            assert!(
                pixel[1] > previous,
                "{paper} HP5 Plus tones: {:?}",
                output.data
            );
            previous = pixel[1];
        }
    }
}

#[test]
fn monochrome_density_expansion_is_idempotent_after_serialization() {
    for stock in ["kodak_doublex", "kodak_trix", "kodak_2302"] {
        let original = load_profile(stock).expect("original normalized profile");
        let text = serde_json::to_string(&original).expect("serialize normalized profile");
        let reloaded =
            spektrafilm::load_profile_from_str(&text, stock).expect("reloaded normalized profile");
        for (before, after) in original
            .data
            .channel_density
            .iter()
            .flatten()
            .zip(reloaded.data.channel_density.iter().flatten())
        {
            assert_eq!(
                before.to_bits(),
                after.to_bits(),
                "{stock} density rescaled on reload"
            );
        }
    }
}

#[test]
fn monochrome_metadata_survives_normalization() {
    let trix = load_profile("kodak_trix").expect("Tri-X");
    assert!(trix.is_positive());
    assert!(trix.is_cine());
    assert_eq!(
        trix.info.name.as_deref(),
        Some("Kodak Tri-X Reversal Film 7266")
    );

    let paper = load_profile("kodak_2302").expect("2302 print film");
    assert!(paper.is_negative());
    assert!(paper.is_printing());
    assert_eq!(paper.info.name.as_deref(), Some("Kodak Print Film 2302"));
}
