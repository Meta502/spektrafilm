//! Runtime parameter schema.  Field names and defaults mirror
//! `spektrafilm.runtime.params_schema` exactly.

use serde::{Deserialize, Serialize};

use crate::profile::Profile;

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct DiffusionFilterParams {
    pub active: bool,
    pub filter_family: String,
    pub strength: f64,
    pub spatial_scale: f64,
    pub halo_warmth: f64,
    pub core_intensity: f64,
    pub core_size: f64,
    pub halo_intensity: f64,
    pub halo_size: f64,
    pub bloom_intensity: f64,
    pub bloom_size: f64,
}

impl Default for DiffusionFilterParams {
    fn default() -> Self {
        Self {
            active: false,
            filter_family: "black_pro_mist".to_string(),
            strength: 0.5,
            spatial_scale: 1.0,
            halo_warmth: 0.0,
            core_intensity: 1.0,
            core_size: 1.0,
            halo_intensity: 1.0,
            halo_size: 1.0,
            bloom_intensity: 1.0,
            bloom_size: 1.0,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct CameraParams {
    pub exposure_compensation_ev: f64,
    pub auto_exposure: bool,
    pub auto_exposure_method: String,
    pub lens_blur_um: f64,
    pub film_format_mm: f64,
    pub filter_uv: [f64; 3],
    pub filter_ir: [f64; 3],
    pub diffusion_filter: DiffusionFilterParams,
    /// Automatic balanced two-stage pre-film sensor denoise. When enabled,
    /// MobileBalanced inserts a luma-guided chroma bilateral pass followed by
    /// a small luma-guided self-guided filter. Strength is derived from the
    /// measured per-channel noise sigma and capture ISO inside the GPU stages.
    #[serde(default, skip_serializing_if = "is_false")]
    pub sensor_denoise: bool,
    /// Capture ISO supplied by the mobile request for automatic sensor-denoise
    /// scaling. Zero means unknown; it is not a recipe creative value.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub sensor_denoise_iso: f64,
    /// Camera2 `SENSOR_NOISE_PROFILE` mapped to RGB shot/read coefficients:
    /// `[S_r, O_r, S_g, O_g, S_b, O_b]`, where local noise variance is
    /// `S * signal + O` for normalized scene-linear signal. None falls back to
    /// the device-resident Laplacian sigma estimate.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sensor_denoise_noise_profile: Option<[f64; 6]>,
    /// Legacy explicit pre-film sensor chroma cleanup strength. Zero is a true
    /// bypass and is omitted from serialized/digested parameters so existing
    /// recipes keep their hashes.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub sensor_chroma_denoise: f64,
}

fn is_zero(value: &f64) -> bool {
    *value == 0.0
}

fn is_false(value: &bool) -> bool {
    !*value
}

impl Default for CameraParams {
    fn default() -> Self {
        Self {
            exposure_compensation_ev: 0.0,
            auto_exposure: true,
            auto_exposure_method: "center_weighted".to_string(),
            lens_blur_um: 0.0,
            film_format_mm: 35.0,
            filter_uv: [0.0, 410.0, 8.0],
            filter_ir: [0.0, 675.0, 15.0],
            diffusion_filter: DiffusionFilterParams::default(),
            sensor_denoise: false,
            sensor_denoise_iso: 0.0,
            sensor_denoise_noise_profile: None,
            sensor_chroma_denoise: 0.0,
        }
    }
}

/// Per-pixel grade of the incoming scene image.
///
/// Applied after metering and before the negative is exposed, in the input
/// colour space's linear light. All defaults are identity and the pipeline
/// short-circuits them, so existing recipes remain bit-exact.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct InputAdjustParams {
    /// Linear-light exposure multiplier: `2 ** brightness_ev`.
    pub brightness_ev: f64,
    /// Power contrast around 18% mid-grey (`0.184` in linear light).
    pub contrast: f64,
    /// Luma-preserving chroma mix: 0 = monochrome, 1 = neutral, 2 = doubled.
    pub saturation: f64,
}

impl Default for InputAdjustParams {
    fn default() -> Self {
        Self {
            brightness_ev: 0.0,
            contrast: 1.0,
            saturation: 1.0,
        }
    }
}

impl InputAdjustParams {
    pub fn is_identity(&self) -> bool {
        self.brightness_ev == 0.0 && self.contrast == 1.0 && self.saturation == 1.0
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct EnlargerParams {
    pub illuminant: String,
    pub print_exposure: f64,
    pub print_exposure_compensation: bool,
    pub normalize_print_exposure: bool,
    pub y_filter_shift: f64,
    pub m_filter_shift: f64,
    pub y_filter_neutral: f64,
    pub m_filter_neutral: f64,
    pub c_filter_neutral: f64,
    pub lens_blur: f64,
    pub diffusion_filter: DiffusionFilterParams,
    pub preflash_exposure: f64,
    pub preflash_y_filter_shift: f64,
    pub preflash_m_filter_shift: f64,
}

impl Default for EnlargerParams {
    fn default() -> Self {
        Self {
            illuminant: "TH-KG3".to_string(),
            print_exposure: 1.0,
            print_exposure_compensation: true,
            normalize_print_exposure: true,
            y_filter_shift: 0.0,
            m_filter_shift: 0.0,
            y_filter_neutral: 55.0,
            m_filter_neutral: 65.0,
            c_filter_neutral: 0.0,
            lens_blur: 0.0,
            diffusion_filter: DiffusionFilterParams::default(),
            preflash_exposure: 0.0,
            preflash_y_filter_shift: 0.0,
            preflash_m_filter_shift: 0.0,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct ScannerParams {
    pub lens_blur: f64,
    pub white_correction: bool,
    pub black_correction: bool,
    pub white_level: f64,
    pub black_level: f64,
    pub unsharp_mask: [f64; 2],
}

impl Default for ScannerParams {
    fn default() -> Self {
        Self {
            lens_blur: 0.0,
            white_correction: false,
            black_correction: false,
            white_level: 0.98,
            black_level: 0.01,
            unsharp_mask: [0.7, 0.7],
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct GrainParams {
    pub active: bool,
    pub sublayers_active: bool,
    pub particle_area_um2: f64,
    pub particle_scale: [f64; 3],
    pub particle_scale_layers: [f64; 3],
    pub density_min: [f64; 3],
    pub uniformity: [f64; 3],
    pub blur: f64,
    pub blur_dye_clouds_um: f64,
    pub micro_structure: [f64; 2],
    pub n_sub_layers: usize,
}

impl Default for GrainParams {
    fn default() -> Self {
        Self {
            active: true,
            sublayers_active: true,
            particle_area_um2: 0.2,
            particle_scale: [1.6, 1.6, 3.2],
            particle_scale_layers: [2.0, 1.0, 0.5],
            density_min: [0.03, 0.03, 0.03],
            uniformity: [0.97, 0.99, 0.97],
            blur: 0.65,
            blur_dye_clouds_um: 1.0,
            micro_structure: [0.2, 30.0],
            n_sub_layers: 1,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct HalationParams {
    pub active: bool,
    pub scatter_amount: f64,
    pub scatter_spatial_scale: f64,
    pub halation_amount: f64,
    pub halation_spatial_scale: f64,
    pub scatter_core_um: [f64; 3],
    pub scatter_tail_um: [f64; 3],
    pub scatter_tail_weight: [f64; 3],
    pub boost_ev: f64,
    pub boost_range: f64,
    pub protect_ev: f64,
    pub halation_strength: [f64; 3],
    pub halation_first_sigma_um: [f64; 3],
    pub halation_n_bounces: usize,
    pub halation_bounce_decay: f64,
    pub halation_renormalize: bool,
}

impl Default for HalationParams {
    fn default() -> Self {
        Self {
            active: true,
            scatter_amount: 1.0,
            scatter_spatial_scale: 1.0,
            halation_amount: 1.0,
            halation_spatial_scale: 1.0,
            scatter_core_um: [2.2, 2.0, 1.6],
            scatter_tail_um: [9.3, 9.7, 9.1],
            scatter_tail_weight: [0.78, 0.65, 0.67],
            boost_ev: 0.0,
            boost_range: 0.3,
            protect_ev: 4.0,
            halation_strength: [0.05, 0.015, 0.0],
            halation_first_sigma_um: [65.0, 65.0, 65.0],
            halation_n_bounces: 3,
            halation_bounce_decay: 0.5,
            halation_renormalize: true,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct DirCouplersParams {
    pub active: bool,
    pub amount: f64,
    pub inhibition_samelayer: f64,
    pub inhibition_interlayer: f64,
    pub gamma_samelayer_rgb: [f64; 3],
    pub gamma_interlayer_r_to_gb: [f64; 2],
    pub gamma_interlayer_g_to_rb: [f64; 2],
    pub gamma_interlayer_b_to_rg: [f64; 2],
    pub diffusion_size_um: f64,
    pub diffusion_tail_um: f64,
    pub diffusion_tail_weight: f64,
}

impl Default for DirCouplersParams {
    fn default() -> Self {
        Self {
            active: true,
            amount: 1.0,
            inhibition_samelayer: 1.0,
            inhibition_interlayer: 1.0,
            gamma_samelayer_rgb: [0.341, 0.324, 0.273],
            gamma_interlayer_r_to_gb: [0.355, 0.305],
            gamma_interlayer_g_to_rb: [0.154, 0.358],
            gamma_interlayer_b_to_rg: [0.171, 0.225],
            diffusion_size_um: 20.0,
            diffusion_tail_um: 200.0,
            diffusion_tail_weight: 0.06,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct GlareParams {
    pub active: bool,
    pub percent: f64,
    pub roughness: f64,
    pub blur: f64,
}

impl Default for GlareParams {
    fn default() -> Self {
        Self {
            active: true,
            percent: 0.03,
            roughness: 0.7,
            blur: 0.5,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct PrintCurvesMorphParams {
    pub active: bool,
    pub gamma_factor: f64,
    pub gamma_factor_fast: f64,
    pub gamma_factor_slow: f64,
    pub gamma_factor_red: f64,
    pub gamma_factor_green: f64,
    pub gamma_factor_blue: f64,
    pub developer_exhaustion: f64,
}

impl Default for PrintCurvesMorphParams {
    fn default() -> Self {
        Self {
            active: true,
            gamma_factor: 1.0,
            gamma_factor_fast: 1.0,
            gamma_factor_slow: 1.0,
            gamma_factor_red: 1.0,
            gamma_factor_green: 1.0,
            gamma_factor_blue: 1.0,
            developer_exhaustion: 0.0,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct FilmRenderingParams {
    pub density_curve_gamma: f64,
    pub grain: GrainParams,
    pub halation: HalationParams,
    pub dir_couplers: DirCouplersParams,
    pub glare: GlareParams,
}

impl Default for FilmRenderingParams {
    fn default() -> Self {
        Self {
            density_curve_gamma: 1.0,
            grain: GrainParams::default(),
            halation: HalationParams::default(),
            dir_couplers: DirCouplersParams::default(),
            glare: GlareParams::default(),
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct PrintRenderingParams {
    pub glare: GlareParams,
    pub density_curves_morph: PrintCurvesMorphParams,
}

impl Default for PrintRenderingParams {
    fn default() -> Self {
        Self {
            glare: GlareParams::default(),
            density_curves_morph: PrintCurvesMorphParams {
                active: false,
                ..PrintCurvesMorphParams::default()
            },
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct InputGamutCompressSpec {
    pub active: bool,
    pub algorithm: String,
    pub knee: [f64; 3],
}

impl Default for InputGamutCompressSpec {
    fn default() -> Self {
        Self {
            active: true,
            algorithm: "xy".to_string(),
            knee: [0.0, 1.0, 6.0],
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct OutputGamutCompressSpec {
    pub algorithm: String,
    pub knee: [f64; 3],
    pub lightness_compression: Option<[f64; 3]>,
}

impl Default for OutputGamutCompressSpec {
    fn default() -> Self {
        Self {
            algorithm: "cam16ucs".to_string(),
            knee: [0.0, 1.0, 6.0],
            lightness_compression: Some([0.7, 1.0, 2.2]),
        }
    }
}

impl OutputGamutCompressSpec {
    pub fn active(&self) -> bool {
        self.algorithm != "off"
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct IOParams {
    pub input_color_space: String,
    pub input_cctf_decoding: bool,
    pub output_color_space: String,
    pub output_cctf_encoding: bool,
    pub input_gamut_compress: InputGamutCompressSpec,
    pub output_gamut_compress: OutputGamutCompressSpec,
    pub crop: bool,
    pub crop_center: [f64; 2],
    pub crop_size: [f64; 2],
    pub upscale_factor: f64,
    pub scan_film: bool,
    /// Legacy ART keys accepted by the Python code but ignored.
    pub compute_negative: Option<bool>,
    pub full_image: Option<bool>,
    pub preview_resize_factor: Option<f64>,
}

impl Default for IOParams {
    fn default() -> Self {
        Self {
            input_color_space: "ProPhoto RGB".to_string(),
            input_cctf_decoding: false,
            output_color_space: "sRGB".to_string(),
            output_cctf_encoding: true,
            input_gamut_compress: InputGamutCompressSpec::default(),
            output_gamut_compress: OutputGamutCompressSpec::default(),
            crop: false,
            crop_center: [0.5, 0.5],
            crop_size: [0.1, 0.1],
            upscale_factor: 1.0,
            scan_film: false,
            compute_negative: None,
            full_image: None,
            preview_resize_factor: None,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct DebugParams {
    pub deactivate_spatial_effects: bool,
    pub deactivate_stochastic_effects: bool,
    pub print_timings: bool,
    pub lut_mode: bool,
    pub return_film_log_raw: Option<bool>,
}

impl Default for DebugParams {
    fn default() -> Self {
        Self {
            deactivate_spatial_effects: false,
            deactivate_stochastic_effects: false,
            print_timings: false,
            lut_mode: false,
            return_film_log_raw: None,
        }
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct TapsParams {
    pub inject: Option<String>,
    pub collect: Option<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct SettingsParams {
    pub rgb_to_raw_method: String,
    pub apply_hanatos2025_adaptation_window: bool,
    pub apply_hanatos2025_adaptation_surface: bool,
    pub spectral_gaussian_blur: f64,
    pub use_enlarger_lut: bool,
    pub use_scanner_lut: bool,
    pub lut_resolution: usize,
    pub use_fast_stats: bool,
    pub preview_max_size: usize,
    pub preview_mode: bool,
    pub neutral_print_filters_from_database: bool,
}

impl Default for SettingsParams {
    fn default() -> Self {
        Self {
            rgb_to_raw_method: "hanatos2025".to_string(),
            apply_hanatos2025_adaptation_window: true,
            apply_hanatos2025_adaptation_surface: false,
            spectral_gaussian_blur: 0.0,
            use_enlarger_lut: false,
            use_scanner_lut: false,
            lut_resolution: 17,
            use_fast_stats: false,
            preview_max_size: 640,
            preview_mode: false,
            neutral_print_filters_from_database: true,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RuntimePhotoParams {
    pub film: Profile,
    pub print: Profile,
    #[serde(default)]
    pub film_render: FilmRenderingParams,
    #[serde(default)]
    pub print_render: PrintRenderingParams,
    #[serde(default)]
    pub camera: CameraParams,
    #[serde(default)]
    pub enlarger: EnlargerParams,
    #[serde(default)]
    pub scanner: ScannerParams,
    #[serde(default)]
    pub io: IOParams,
    #[serde(default)]
    pub debug: DebugParams,
    #[serde(default)]
    pub settings: SettingsParams,
    #[serde(default)]
    pub taps: TapsParams,
    #[serde(default)]
    pub input_adjust: InputAdjustParams,
}

impl RuntimePhotoParams {
    pub fn new(film: Profile, print: Profile) -> Self {
        Self {
            film,
            print,
            film_render: FilmRenderingParams::default(),
            print_render: PrintRenderingParams::default(),
            camera: CameraParams::default(),
            enlarger: EnlargerParams::default(),
            scanner: ScannerParams::default(),
            io: IOParams::default(),
            debug: DebugParams::default(),
            settings: SettingsParams::default(),
            taps: TapsParams::default(),
            input_adjust: InputAdjustParams::default(),
        }
    }
}

pub const TAP_RGB_IN: &str = "rgb_in";
pub const TAP_RGB_PRE: &str = "rgb_pre";
pub const TAP_LOG_E_FILM: &str = "log_e_film";
pub const TAP_CMY_FILM: &str = "cmy_film";
pub const TAP_LOG_E_PRINT: &str = "log_e_print";
pub const TAP_CMY_PRINT: &str = "cmy_print";
pub const TAP_RGB_OUT: &str = "rgb_out";
