//! Runtime glue: state -> params, image preview/display conversion, saving.

use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};

use gpui_kit::RenderImage;
use image::RgbaImage;
use rayon::prelude::*;

use spektrafilm::color::RgbTransform;
use spektrafilm::image::RgbImage;
use spektrafilm::params::{DiffusionFilterParams, EnlargerParams, GlareParams, RuntimePhotoParams};
use spektrafilm::profile::Profile;
use spektrafilm::runtime::params_builder::{digest_params, digest_params_with_stocks};

use crate::state::GuiState;

const DISPLAY_COLOR_SPACE: &str = "sRGB";
const DISPLAY_CAT: &str = "CAT02";

#[derive(Clone, Debug, Default)]
pub struct ProfileOverrides {
    pub profiles_dir: Option<PathBuf>,
    pub film_file: Option<PathBuf>,
    pub print_file: Option<PathBuf>,
}

static OVERRIDES: OnceLock<ProfileOverrides> = OnceLock::new();
static EXTERNAL_FILM: OnceLock<Option<Profile>> = OnceLock::new();
static EXTERNAL_PRINT: OnceLock<Option<Profile>> = OnceLock::new();

/// Register optional external profile sources before the GUI opens.
///
/// External files are added to the profile dropdowns as well as used by the
/// simulation, so Python-era profile data packs work from the GUI too.
pub fn configure(overrides: ProfileOverrides) {
    let external_film = match overrides.film_file.as_ref() {
        Some(path) => match spektrafilm::io::load_profile_path(path) {
            Ok(profile) => Some(profile),
            Err(error) => {
                eprintln!("failed to load film profile {}: {error}", path.display());
                None
            }
        },
        None => None,
    };
    let external_print = match overrides.print_file.as_ref() {
        Some(path) => match spektrafilm::io::load_profile_path(path) {
            Ok(profile) => Some(profile),
            Err(error) => {
                eprintln!("failed to load print profile {}: {error}", path.display());
                None
            }
        },
        None => None,
    };
    let _ = EXTERNAL_FILM.set(external_film);
    let _ = EXTERNAL_PRINT.set(external_print);
    let _ = OVERRIDES.set(overrides);
}

fn overrides() -> Option<&'static ProfileOverrides> {
    OVERRIDES.get()
}

fn load_film_profile(slug: &str) -> Result<Profile, String> {
    if let Some(Some(profile)) = EXTERNAL_FILM.get() {
        if profile.stock() == slug {
            return Ok(profile.clone());
        }
    }
    if let Some(dir) = overrides().and_then(|o| o.profiles_dir.as_ref()) {
        if let Ok(profile) = spektrafilm::io::load_profile_from_dir(dir, slug) {
            return Ok(profile);
        }
    }
    spektrafilm::load_profile(slug).map_err(|e| e.to_string())
}

fn load_print_profile(slug: &str) -> Result<Profile, String> {
    if let Some(Some(profile)) = EXTERNAL_PRINT.get() {
        if profile.stock() == slug {
            return Ok(profile.clone());
        }
    }
    if let Some(dir) = overrides().and_then(|o| o.profiles_dir.as_ref()) {
        if let Ok(profile) = spektrafilm::io::load_profile_from_dir(dir, slug) {
            return Ok(profile);
        }
    }
    spektrafilm::load_profile(slug).map_err(|e| e.to_string())
}

pub fn build_params(
    state: &GuiState,
    preview: bool,
    apply_stocks_specifics: bool,
) -> Result<RuntimePhotoParams, String> {
    let (film_stock, print_paper) = state.selection();
    if film_stock.trim().is_empty() || print_paper.trim().is_empty() {
        return Err("select a film profile and a print paper first".into());
    }
    let film = load_film_profile(&film_stock)
        .map_err(|e| format!("failed to load film profile {film_stock}: {e}"))?;
    let print = load_print_profile(&print_paper)
        .map_err(|e| format!("failed to load print profile {print_paper}: {e}"))?;
    let mut params = RuntimePhotoParams::new(film, print);

    apply_channel_swap(
        &mut params.film,
        &int_tuple(state, "special", "film_channel_swap", 3),
    );
    apply_channel_swap(
        &mut params.print,
        &int_tuple(state, "special", "print_channel_swap", 3),
    );

    params.film_render.density_curve_gamma = state
        .get_f64("special", "film_render.density_curve_gamma")
        .unwrap_or(1.0);
    params.print_render.glare = state.section_typed::<GlareParams>("glare");
    params.camera = state.section_typed("camera");
    params.camera.diffusion_filter =
        state.section_typed::<DiffusionFilterParams>("camera_diffusion");

    params.io = state.input_image_io();
    params.io.output_color_space = state.output_color_space();
    params.io.output_cctf_encoding = true;
    params.io.scan_film = state.scan_film();
    params.io.input_gamut_compress = state.section_typed("input_gamut_compress");
    params.io.output_gamut_compress = state.section_typed("output_gamut_compress");

    params.film_render.halation = state.section_typed("halation");
    params.film_render.grain = state.section_typed("grain");
    params.film_render.dir_couplers = state.section_typed("couplers");
    params.print_render.density_curves_morph = state.section_typed("chemistry");

    let preflash = state.section_typed::<EnlargerParams>("preflashing");
    params.enlarger.illuminant = state.get_string("simulation", "enlarger.illuminant");
    params.enlarger.print_exposure = state
        .get_f64("simulation", "enlarger.print_exposure")
        .unwrap_or(1.0);
    params.enlarger.print_exposure_compensation =
        state.get_bool("simulation", "enlarger.print_exposure_compensation");
    params.enlarger.y_filter_shift = state
        .get_f64("simulation", "enlarger.y_filter_shift")
        .unwrap_or(0.0);
    params.enlarger.m_filter_shift = state
        .get_f64("simulation", "enlarger.m_filter_shift")
        .unwrap_or(0.0);
    params.enlarger.diffusion_filter =
        state.section_typed::<DiffusionFilterParams>("enlarger_diffusion");
    params.enlarger.preflash_exposure = preflash.preflash_exposure;
    params.enlarger.preflash_y_filter_shift = preflash.preflash_y_filter_shift;
    params.enlarger.preflash_m_filter_shift = preflash.preflash_m_filter_shift;

    params.scanner = state.section_typed("scanner");

    params.settings = state.input_image_settings();
    params.settings.preview_max_size = state.display_preview_max_size();
    params.settings.use_enlarger_lut = true;
    params.settings.use_scanner_lut = true;
    params.settings.lut_resolution = 17;
    params.settings.use_fast_stats = true;
    params.settings.preview_mode = preview;

    Ok(digest_params_with_stocks(&params, apply_stocks_specifics))
}

pub fn digest_after_selection(mut params: RuntimePhotoParams) -> RuntimePhotoParams {
    params = digest_params(&params);
    params.io.scan_film = params.film.is_positive();
    params
}

pub fn state_after_profile_sync(
    params: &RuntimePhotoParams,
    film_stock: &str,
    print_paper: &str,
) -> GuiState {
    GuiState::from_params(params, film_stock, print_paper)
}

fn int_tuple(state: &GuiState, section: &str, path: &str, len: usize) -> Vec<usize> {
    let mut out = Vec::with_capacity(len);
    for index in 0..len {
        out.push(
            state
                .get_f64_at(section, path, index)
                .unwrap_or(index as f64)
                .round()
                .clamp(0.0, 2.0) as usize,
        );
    }
    out
}

fn apply_channel_swap(profile: &mut Profile, order: &[usize]) {
    if order.len() != 3 || order == [0, 1, 2] {
        return;
    }
    for row in &mut profile.data.channel_density {
        if row.len() >= 3 {
            let old = row.clone();
            for (index, source) in order.iter().enumerate() {
                row[index] = old.get(*source).copied().unwrap_or(old[index]);
            }
        }
    }
}

/// Load a still image (PNG/JPEG/TIFF/EXR) as scene-referred linear-ish RGB.
pub fn load_input_image(path: impl AsRef<Path>) -> Result<RgbImage, String> {
    spektrafilm::io::load_image(path).map_err(|e| e.to_string())
}

/// Decode a camera RAW file with LibRaw into linear ProPhoto RGB.
pub fn load_raw_image(
    path: impl AsRef<Path>,
    white_balance: spektrafilm::raw::RawWhiteBalance,
) -> Result<RgbImage, String> {
    spektrafilm::raw::load_raw_with(
        path,
        spektrafilm::raw::RawOptions {
            white_balance,
            ..spektrafilm::raw::RawOptions::default()
        },
    )
    .map_err(|e| e.to_string())
}

pub fn resize_for_preview(image: &RgbImage, max_size: usize) -> RgbImage {
    spektrafilm::util::crop_resize::resize_for_preview(image, max_size)
}

pub fn rotate_image(image: &RgbImage, quarter_turns: i32) -> RgbImage {
    let turns = quarter_turns.rem_euclid(4);
    match turns {
        0 => image.clone(),
        1 => {
            // 90 degrees counter-clockwise: new(x, y) = old(width - 1 - y, x)
            let mut out = RgbImage::zeros(image.height, image.width);
            for y in 0..image.width {
                for x in 0..image.height {
                    let src = image.pixel(image.width - 1 - y, x);
                    out.set_pixel(x, y, src);
                }
            }
            out
        }
        2 => {
            let mut out = RgbImage::zeros(image.width, image.height);
            for y in 0..image.height {
                for x in 0..image.width {
                    let src = image.pixel(image.width - 1 - x, image.height - 1 - y);
                    out.set_pixel(x, y, src);
                }
            }
            out
        }
        _ => {
            // 90 degrees clockwise: new(x, y) = old(y, height - 1 - x)
            let mut out = RgbImage::zeros(image.height, image.width);
            for y in 0..image.width {
                for x in 0..image.height {
                    let src = image.pixel(y, image.height - 1 - x);
                    out.set_pixel(x, y, src);
                }
            }
            out
        }
    }
}

/// Convert an input image to the sRGB values shown in the viewer.
pub fn input_display_image(
    image: &RgbImage,
    input_color_space: &str,
    apply_cctf_decoding: bool,
) -> RgbImage {
    let Ok(transform) = RgbTransform::new(
        input_color_space,
        DISPLAY_COLOR_SPACE,
        Some(DISPLAY_CAT),
        apply_cctf_decoding,
        true,
    ) else {
        return convert_each(image, clamp_pixel);
    };
    convert_each(image, |rgb| {
        let normalized = clamp_pixel(rgb);
        let v = transform.apply(normalized);
        [
            v[0].clamp(0.0, 1.0),
            v[1].clamp(0.0, 1.0),
            v[2].clamp(0.0, 1.0),
        ]
    })
}

/// Convert a pipeline scan (already encoded in the output color space) to the
/// sRGB values shown in the viewer.
pub fn output_display_image(
    scan: &RgbImage,
    output_color_space: &str,
    use_display_transform: bool,
) -> RgbImage {
    if !use_display_transform {
        return convert_each(scan, clamp_pixel);
    }
    let Ok(transform) = RgbTransform::new(
        output_color_space,
        DISPLAY_COLOR_SPACE,
        Some(DISPLAY_CAT),
        true,
        true,
    ) else {
        return convert_each(scan, clamp_pixel);
    };
    convert_each(scan, |rgb| {
        let v = transform.apply(rgb);
        [
            v[0].clamp(0.0, 1.0),
            v[1].clamp(0.0, 1.0),
            v[2].clamp(0.0, 1.0),
        ]
    })
}

/// Prepare the float output for saving: convert from the simulation's output
/// color space into the configured saving color space.
pub fn saving_image(
    scan: &RgbImage,
    output_color_space: &str,
    saving_color_space: &str,
    saving_cctf_encoding: bool,
) -> RgbImage {
    if output_color_space == saving_color_space && saving_cctf_encoding {
        return scan.clone();
    }
    let Ok(transform) = RgbTransform::new(
        output_color_space,
        saving_color_space,
        Some(DISPLAY_CAT),
        true,
        saving_cctf_encoding,
    ) else {
        return scan.clone();
    };
    convert_each(scan, |rgb| transform.apply(rgb))
}

pub fn save_output_image(
    path: impl AsRef<Path>,
    scan: &RgbImage,
    output_color_space: &str,
    saving_color_space: &str,
    saving_cctf_encoding: bool,
) -> Result<(), String> {
    let image = saving_image(
        scan,
        output_color_space,
        saving_color_space,
        saving_cctf_encoding,
    );
    spektrafilm::io::save_image(path, &image, 16).map_err(|e| e.to_string())
}

fn clamp_pixel(rgb: [f64; 3]) -> [f64; 3] {
    [
        rgb[0].clamp(0.0, 1.0),
        rgb[1].clamp(0.0, 1.0),
        rgb[2].clamp(0.0, 1.0),
    ]
}

fn convert_each(image: &RgbImage, f: impl Fn([f64; 3]) -> [f64; 3] + Sync + Send) -> RgbImage {
    image.map_pixels(|rgb| f(rgb))
}

/// Build the BGRA image GPUI expects.
pub fn to_render_image(image: &RgbImage) -> Arc<RenderImage> {
    // Full-resolution scans can be larger than a GPU texture.  The viewer
    // stays responsive by capping the displayed raster; saving always uses the
    // untouched float scan.
    let resized;
    let image = if image.width.max(image.height) > 8192 {
        resized = resize_for_preview(image, 8192);
        &resized
    } else {
        image
    };
    let (width, height) = (image.width as u32, image.height as u32);
    let mut data = vec![0u8; width as usize * height as usize * 4];
    data.par_chunks_exact_mut(4)
        .zip(image.data.par_chunks_exact(3))
        .for_each(|(dst, pixel)| {
            dst[0] = (pixel[2].clamp(0.0, 1.0) * 255.0).round() as u8;
            dst[1] = (pixel[1].clamp(0.0, 1.0) * 255.0).round() as u8;
            dst[2] = (pixel[0].clamp(0.0, 1.0) * 255.0).round() as u8;
            dst[3] = 255;
        });
    let buffer = RgbaImage::from_raw(width, height, data).expect("render buffer size");
    Arc::new(RenderImage::new(vec![image::Frame::new(buffer)]))
}

#[derive(Clone, Debug)]
pub struct ProfileChoice {
    pub value: String,
    pub title: String,
}

const FILM_ORDER: &[&str] = &[
    // Kodak pro
    "kodak_ektar_100",
    "kodak_portra_160",
    "kodak_portra_400",
    "kodak_portra_800",
    "kodak_portra_800_push1",
    "kodak_portra_800_push2",
    // Kodak consumer
    "kodak_gold_200",
    "kodak_ultramax_400",
    // Kodak cine
    "kodak_vision3_50d",
    "kodak_vision3_250d",
    "kodak_verita_200d",
    "kodak_vision3_200t",
    "kodak_vision3_500t",
    // Fuji pro
    "fujifilm_pro_400h",
    // Fuji consumer
    "fujifilm_c200",
    "fujifilm_xtra_400",
    // Positive
    "kodak_ektachrome_100",
    "kodak_kodachrome_64",
    "fujifilm_velvia_100",
    "fujifilm_provia_100f",
];

const PAPER_ORDER: &[&str] = &[
    "kodak_ultra_endura",
    "kodak_endura_premier",
    "kodak_ektacolor_edge",
    "kodak_supra_endura",
    "kodak_portra_endura",
    "fujifilm_crystal_archive_typeii",
    "kodak_2383",
    "kodak_2393",
];

pub fn profile_choices(films: bool) -> Vec<ProfileChoice> {
    let available = spektrafilm::list_profiles();
    let preferred: &[&str] = if films { FILM_ORDER } else { PAPER_ORDER };
    let mut ordered: Vec<String> = preferred
        .iter()
        .filter(|slug| available.iter().any(|candidate| candidate == *slug))
        .map(|slug| (*slug).to_string())
        .collect();
    for slug in &available {
        if !ordered.iter().any(|candidate| candidate == slug) {
            ordered.push(slug.clone());
        }
    }

    let mut out = Vec::new();
    let add_profile = |out: &mut Vec<ProfileChoice>, profile: Profile| {
        let keep = if films {
            profile.is_film()
        } else {
            profile.is_paper()
        };
        if !keep {
            return;
        }
        let slug = profile.stock().to_string();
        if out.iter().any(|choice| choice.value == slug) {
            return;
        }
        let prefix = if profile.is_cine() {
            "cine"
        } else if profile.is_still() {
            "still"
        } else {
            ""
        };
        let title = if prefix.is_empty() {
            slug.clone()
        } else {
            format!("{prefix} / {slug}")
        };
        out.push(ProfileChoice { value: slug, title });
    };

    if films {
        if let Some(Some(profile)) = EXTERNAL_FILM.get() {
            add_profile(&mut out, profile.clone());
        }
    } else if let Some(Some(profile)) = EXTERNAL_PRINT.get() {
        add_profile(&mut out, profile.clone());
    }
    if let Some(dir) = overrides().and_then(|o| o.profiles_dir.as_ref()) {
        if let Ok(slugs) = spektrafilm::io::list_profiles_in_dir(dir) {
            for slug in slugs {
                if let Ok(profile) = spektrafilm::io::load_profile_from_dir(dir, &slug) {
                    add_profile(&mut out, profile);
                }
            }
        }
    }

    for slug in ordered {
        let Ok(profile) = spektrafilm::load_profile(&slug) else {
            continue;
        };
        add_profile(&mut out, profile);
    }
    out
}
