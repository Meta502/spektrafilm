use crate::error::Result;
use crate::generated_data::NEUTRAL_PRINT_FILTERS_JSON;
use crate::params::*;
use crate::profile::{load_profile, Profile};

pub fn init_params(film_profile: &str, print_profile: &str) -> Result<RuntimePhotoParams> {
    Ok(RuntimePhotoParams::new(
        load_profile(film_profile)?,
        load_profile(print_profile)?,
    ))
}

pub fn photo_params(film_profile: &str, print_profile: &str) -> Result<RuntimePhotoParams> {
    let mut params = init_params(film_profile, print_profile)?;
    params.io.full_image = Some(true);
    params.io.preview_resize_factor = Some(1.0);
    Ok(params)
}

pub fn apply_database_neutral_print_filters(
    params: &mut RuntimePhotoParams,
    database: Option<&serde_json::Value>,
    warn_missing: bool,
) {
    if !params.settings.neutral_print_filters_from_database {
        return;
    }
    let owned;
    let value = match database {
        Some(v) => v,
        None => {
            owned = serde_json::from_str::<serde_json::Value>(NEUTRAL_PRINT_FILTERS_JSON)
                .unwrap_or(serde_json::Value::Null);
            &owned
        }
    };
    let path = [
        params.print.stock(),
        &params.enlarger.illuminant,
        params.film.stock(),
    ];
    let mut node = value;
    for key in path {
        match node.get(key) {
            Some(v) => node = v,
            None => {
                if warn_missing {
                    eprintln!(
                        "Warning: No neutral print filters found in database for print stock {} \
                         with illuminant {} and film stock {}. Using defaults.",
                        params.print.stock(),
                        params.enlarger.illuminant,
                        params.film.stock()
                    );
                }
                return;
            }
        }
    }
    if let Some(arr) = node.as_array() {
        if arr.len() >= 3 {
            params.enlarger.c_filter_neutral = arr[0].as_f64().unwrap_or(0.0);
            params.enlarger.m_filter_neutral = arr[1].as_f64().unwrap_or(0.0);
            params.enlarger.y_filter_neutral = arr[2].as_f64().unwrap_or(0.0);
        }
    }
}

pub fn digest_params(params: &RuntimePhotoParams) -> RuntimePhotoParams {
    digest_params_with_stocks(params, true)
}

/// Digest the parameters, optionally applying the film/print stock-specific
/// presets.  The GUI uses `apply_stocks_specifics = false` after the first run
/// so user edits to halation/coupler values survive a re-digest, matching the
/// Python controller's `apply_stocks_specifics` flag.
pub fn digest_params_with_stocks(
    params: &RuntimePhotoParams,
    apply_stocks_specifics: bool,
) -> RuntimePhotoParams {
    let mut out = params.clone();
    apply_database_neutral_print_filters(&mut out, None, true);
    if out.settings.preview_mode {
        out.enlarger.lens_blur = 0.0;
        out.film_render.dir_couplers.diffusion_size_um = 0.0;
        out.film_render.grain.active = false;
        out.film_render.grain.particle_area_um2 = 0.0;
        out.film_render.grain.blur = 0.0;
        out.print_render.glare.blur = 0.0;
        out.camera.lens_blur_um = 0.0;
        out.scanner.lens_blur = 0.0;
        out.scanner.unsharp_mask = [0.0, 0.0];
    }
    if apply_stocks_specifics {
        apply_film_specifics(&mut out);
    }
    if out.debug.lut_mode {
        out.debug.deactivate_spatial_effects = true;
        out.debug.deactivate_stochastic_effects = true;
        out.camera.auto_exposure = false;
        out.camera.exposure_compensation_ev = 0.0;
        out.enlarger.print_exposure_compensation = false;
        out.enlarger.print_exposure = 1.0;
        out.film_render.halation.boost_ev = 0.0;
        out.scanner.white_correction = false;
        out.scanner.black_correction = false;
        out.scanner.unsharp_mask = [0.0, 0.0];
    }
    if out.debug.deactivate_spatial_effects {
        out.film_render.halation.active = false;
        out.film_render.halation.scatter_core_um = [0.0; 3];
        out.film_render.halation.scatter_tail_um = [0.0; 3];
        out.film_render.halation.halation_first_sigma_um = [0.0; 3];
        out.film_render.dir_couplers.diffusion_size_um = 0.0;
        out.film_render.grain.blur = 0.0;
        out.film_render.grain.blur_dye_clouds_um = 0.0;
        out.print_render.glare.blur = 0.0;
        out.camera.lens_blur_um = 0.0;
        out.camera.sensor_denoise = false;
        out.camera.sensor_denoise_iso = 0.0;
        out.camera.sensor_denoise_noise_profile = None;
        out.camera.sensor_chroma_denoise = 0.0;
        out.enlarger.lens_blur = 0.0;
        out.enlarger.diffusion_filter.active = false;
        out.camera.diffusion_filter.active = false;
        out.scanner.lens_blur = 0.0;
        out.scanner.unsharp_mask = [0.0, 0.0];
    }
    if out.debug.deactivate_stochastic_effects {
        out.film_render.grain.active = false;
        out.print_render.glare.active = false;
    }
    out
}

fn apply_film_specifics(params: &mut RuntimePhotoParams) {
    if params.film.is_positive() {
        params.film_render.dir_couplers.gamma_samelayer_rgb = [0.12, 0.08, 0.06];
        params.film_render.dir_couplers.gamma_interlayer_r_to_gb = [0.12, 0.06];
        params.film_render.dir_couplers.gamma_interlayer_g_to_rb = [0.08, 0.06];
        params.film_render.dir_couplers.gamma_interlayer_b_to_rg = [0.06, 0.06];
    }
    if params.film.is_negative() {
        params.film_render.dir_couplers.gamma_samelayer_rgb = [0.336, 0.319, 0.273];
        params.film_render.dir_couplers.gamma_interlayer_r_to_gb = [0.353, 0.302];
        params.film_render.dir_couplers.gamma_interlayer_g_to_rb = [0.154, 0.353];
        params.film_render.dir_couplers.gamma_interlayer_b_to_rg = [0.168, 0.226];
    }
    if params.film.is_bw() {
        // The source pack's interlayer values are inert for a single B&W channel.
        // Keep them zero after channel expansion so RGB cannot diverge.
        let same_layer = if params.film.is_positive() {
            0.2291
        } else {
            0.5159
        };
        params.film_render.dir_couplers.gamma_samelayer_rgb = [same_layer; 3];
        params.film_render.dir_couplers.gamma_interlayer_r_to_gb = [0.0, 0.0];
        params.film_render.dir_couplers.gamma_interlayer_g_to_rb = [0.0, 0.0];
        params.film_render.dir_couplers.gamma_interlayer_b_to_rg = [0.0, 0.0];
        // Keep the existing particle-area grain path. Experimental RMS grain
        // values use a different model and must not be transplanted verbatim.
    }
    apply_halation_preset(params);
    if params.film.stock() == "fujifilm_velvia_100" {
        params.film_render.dir_couplers.gamma_samelayer_rgb = [0.108, 0.072, 0.054];
        params.film_render.dir_couplers.gamma_interlayer_r_to_gb = [0.108, 0.054];
        params.film_render.dir_couplers.gamma_interlayer_g_to_rb = [0.072, 0.054];
        params.film_render.dir_couplers.gamma_interlayer_b_to_rg = [0.054, 0.054];
    }
    if params.film.stock() == "fujifilm_provia_100f" {
        params.film_render.dir_couplers.gamma_samelayer_rgb = [0.156, 0.104, 0.078];
        params.film_render.dir_couplers.gamma_interlayer_r_to_gb = [0.156, 0.078];
        params.film_render.dir_couplers.gamma_interlayer_g_to_rb = [0.104, 0.078];
        params.film_render.dir_couplers.gamma_interlayer_b_to_rg = [0.078, 0.078];
    }
}

fn apply_halation_preset(params: &mut RuntimePhotoParams) {
    if !params.film.is_film() {
        return;
    }
    let info = &params.film.info;
    let use_ = info.use_.as_str();
    let antihalation = info.antihalation.as_str();
    let (sigma, strength) = match (use_, antihalation) {
        ("still", "strong") => (65.0, [0.015, 0.005, 0.0]),
        ("still", "weak") => (65.0, [0.08, 0.02, 0.0]),
        ("still", "no") => (65.0, [0.30, 0.10, 0.015]),
        ("cine", "strong") => (50.0, [0.015, 0.005, 0.0]),
        ("cine", "weak") => (50.0, [0.08, 0.02, 0.0]),
        ("cine", "no") => (50.0, [0.30, 0.10, 0.015]),
        _ => return,
    };
    params.film_render.halation.halation_first_sigma_um = [sigma; 3];
    params.film_render.halation.halation_strength = strength;
}

pub fn clone_with_shared_profiles(params: &RuntimePhotoParams) -> RuntimePhotoParams {
    params.clone()
}

pub fn profile_ref<'a>(p: &'a Profile) -> &'a Profile {
    p
}
