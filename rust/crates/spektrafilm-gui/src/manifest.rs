//! Presentation manifest for the GUI.
//!
//! This is a Rust transcription of `spektrafilm_gui.param_manifest`.  Every
//! entry keeps the Python GUI's label, tooltip, range, step and ordering so the
//! ported panels read the same.  Runtime values live in [`crate::state::GuiState`]
//! as JSON keyed by the same dotted paths the Python GUI uses.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DynamicEnum {
    Films,
    Papers,
}

#[derive(Clone, Copy, Debug)]
pub enum ParamKind {
    Bool,
    Int {
        min: Option<f64>,
        max: Option<f64>,
        step: f64,
    },
    Float {
        min: Option<f64>,
        max: Option<f64>,
        step: f64,
        decimals: usize,
    },
    FloatTuple {
        len: usize,
        min: Option<f64>,
        max: Option<f64>,
        step: f64,
        decimals: usize,
    },
    IntTuple {
        len: usize,
        min: Option<f64>,
        max: Option<f64>,
        step: f64,
    },
    Enum(&'static [&'static str]),
    DynamicEnum(DynamicEnum),
}

#[derive(Clone, Copy, Debug)]
pub struct ParamSpec {
    /// Dotted path relative to the owning state section.
    pub path: &'static str,
    /// Visible label; the Python GUI lower-cases all labels.
    pub label: &'static str,
    pub tooltip: &'static str,
    /// Optional flat key used in the Python GUI state file.
    pub flat_name: Option<&'static str>,
    pub kind: ParamKind,
}

impl ParamSpec {
    pub fn flat_key(&self) -> &'static str {
        self.flat_name
            .unwrap_or_else(|| self.path.rsplit('.').next().unwrap_or(self.path))
    }

    pub fn kind_label(&self) -> &'static str {
        match self.kind {
            ParamKind::Bool => "bool",
            ParamKind::Int { .. } => "int",
            ParamKind::Float { .. } => "float",
            ParamKind::FloatTuple { .. } => "float tuple",
            ParamKind::IntTuple { .. } => "int tuple",
            ParamKind::Enum(_) => "enum",
            ParamKind::DynamicEnum(_) => "profile",
        }
    }
}

const fn bool_spec(path: &'static str, label: &'static str, tooltip: &'static str) -> ParamSpec {
    ParamSpec {
        path,
        label,
        tooltip,
        flat_name: None,
        kind: ParamKind::Bool,
    }
}

const fn int_spec(
    path: &'static str,
    label: &'static str,
    tooltip: &'static str,
    min: Option<f64>,
    max: Option<f64>,
    step: f64,
) -> ParamSpec {
    ParamSpec {
        path,
        label,
        tooltip,
        flat_name: None,
        kind: ParamKind::Int { min, max, step },
    }
}

const fn float_spec(
    path: &'static str,
    label: &'static str,
    tooltip: &'static str,
    min: Option<f64>,
    max: Option<f64>,
    step: f64,
    decimals: usize,
) -> ParamSpec {
    ParamSpec {
        path,
        label,
        tooltip,
        flat_name: None,
        kind: ParamKind::Float {
            min,
            max,
            step,
            decimals,
        },
    }
}

const fn float_tuple(
    path: &'static str,
    label: &'static str,
    tooltip: &'static str,
    len: usize,
    min: Option<f64>,
    max: Option<f64>,
    step: f64,
    decimals: usize,
) -> ParamSpec {
    ParamSpec {
        path,
        label,
        tooltip,
        flat_name: None,
        kind: ParamKind::FloatTuple {
            len,
            min,
            max,
            step,
            decimals,
        },
    }
}

const fn int_tuple(
    path: &'static str,
    label: &'static str,
    tooltip: &'static str,
    len: usize,
    min: Option<f64>,
    max: Option<f64>,
    step: f64,
) -> ParamSpec {
    ParamSpec {
        path,
        label,
        tooltip,
        flat_name: None,
        kind: ParamKind::IntTuple {
            len,
            min,
            max,
            step,
        },
    }
}

const fn enum_spec(
    path: &'static str,
    label: &'static str,
    tooltip: &'static str,
    options: &'static [&'static str],
) -> ParamSpec {
    ParamSpec {
        path,
        label,
        tooltip,
        flat_name: None,
        kind: ParamKind::Enum(options),
    }
}

const fn flat(mut spec: ParamSpec, name: &'static str) -> ParamSpec {
    spec.flat_name = Some(name);
    spec
}

pub const RGB_COLOR_SPACES: &[&str] = &[
    "sRGB",
    "DCI-P3",
    "Display P3",
    "Adobe RGB (1998)",
    "ITU-R BT.2020",
    "ProPhoto RGB",
    "ACES2065-1",
];

pub const SPECTRAL_METHODS: &[&str] = &["hanatos2025", "mallett2019"];
pub const AUTO_EXPOSURE_METHODS: &[&str] = &[
    "center_weighted",
    "matrix",
    "multi_zone",
    "partial",
    "highlight_weighted",
    "median",
    "average",
];
pub const NAPARI_INTERPOLATION_MODES: &[&str] = &[
    "nearest", "linear", "cubic", "spline16", "spline36", "lanczos", "blackman",
];
pub const DIFFUSION_FAMILIES: &[&str] =
    &["glimmerglass", "black_pro_mist", "pro_mist", "cinebloom"];
pub const INPUT_GAMUT_ALGORITHMS: &[&str] = &["xy", "oklch"];
pub const OUTPUT_GAMUT_ALGORITHMS: &[&str] =
    &["off", "oklch", "aces_rgc", "oklrab", "jzazbz", "cam16ucs"];
pub const RAW_WHITE_BALANCE: &[&str] = &["as_shot", "daylight", "tungsten", "custom"];
pub const ILLUMINANTS: &[&str] = &["TH-KG3"];

// ---------------------------------------------------------------------------
// Film groups
// ---------------------------------------------------------------------------

pub static COUPLERS_FIELDS: &[ParamSpec] = &[
    bool_spec("active", "active", "Enable DIR coupler inhibition."),
    float_spec(
        "amount",
        "amount",
        "Global multiplier on the DIR coupler inhibition matrix. 1.0 leaves the per-channel gammas as-is.",
        Some(0.0),
        None,
        0.05,
        2,
    ),
    float_spec(
        "inhibition_samelayer",
        "inhibition samelayer",
        "Multiplier on the same-layer (diagonal) inhibition. Controls overall contrast / gamma reduction within each RGB layer.",
        Some(0.0),
        None,
        0.05,
        2,
    ),
    float_spec(
        "inhibition_interlayer",
        "inhibition interlayer",
        "Multiplier on the cross-layer (off-diagonal) inhibition. Controls saturation enhancement from interlayer DIR effects.",
        Some(0.0),
        None,
        0.05,
        2,
    ),
    float_tuple(
        "gamma_samelayer_rgb",
        "gamma samelayer rgb",
        "Per-channel same-layer DIR gamma (R, G, B). Effective gamma reduction of each layer's density curve.",
        3,
        Some(0.0),
        None,
        0.02,
        3,
    ),
    float_tuple(
        "gamma_interlayer_r_to_gb",
        "gamma interlayer r to gb",
        "DIR inhibition from the R layer onto the G and B layers respectively (g_R->G, g_R->B).",
        2,
        Some(0.0),
        None,
        0.02,
        3,
    ),
    float_tuple(
        "gamma_interlayer_g_to_rb",
        "gamma interlayer g to rb",
        "DIR inhibition from the G layer onto the R and B layers respectively (g_G->R, g_G->B).",
        2,
        Some(0.0),
        None,
        0.02,
        3,
    ),
    float_tuple(
        "gamma_interlayer_b_to_rg",
        "gamma interlayer b to rg",
        "DIR inhibition from the B layer onto the R and G layers respectively (g_B->R, g_B->G).",
        2,
        Some(0.0),
        None,
        0.02,
        3,
    ),
    float_spec(
        "diffusion_size_um",
        "diffusion size um",
        "Sigma in um for the diffusion of the couplers, (5-20 um), controls sharpness and affects saturation.",
        Some(0.0),
        None,
        5.0,
        2,
    ),
];

pub static HALATION_FIELDS: &[ParamSpec] = &[
    bool_spec(
        "active",
        "active",
        "Enable halation and in-emulsion scatter.",
    ),
    float_spec(
        "scatter_amount",
        "scatter amount",
        "High-level scatter strength. 1.0 = full physical scatter, 0.0 = no scatter. Scales the fraction of light that undergoes in-emulsion scattering.",
        Some(0.0),
        None,
        0.05,
        2,
    ),
    float_spec(
        "scatter_spatial_scale",
        "scatter spatial scale",
        "High-level scatter size multiplier (1.0 = physical defaults). Scales both core and tail sigmas.",
        Some(0.0),
        None,
        0.1,
        2,
    ),
    float_spec(
        "halation_amount",
        "halation amount",
        "High-level halation strength multiplier (1.0 = physical defaults). Scales the per-channel halation amplitudes.",
        Some(0.0),
        None,
        0.05,
        2,
    ),
    float_spec(
        "halation_spatial_scale",
        "halation spatial scale",
        "High-level halation size multiplier (1.0 = physical defaults). Scales the first-bounce sigma.",
        Some(0.0),
        None,
        0.1,
        2,
    ),
    float_spec(
        "boost_ev",
        "boost ev",
        "Maximum highlight boost in stops.",
        Some(0.0),
        None,
        0.5,
        2,
    ),
    float_spec(
        "protect_ev",
        "protect ev",
        "Protected range above midgray for the boost onset in stops.",
        Some(0.0),
        None,
        0.5,
        2,
    ),
    float_spec(
        "boost_range",
        "boost range",
        "Controls how quickly the highlight boost ramps in, from 0 to 1.",
        Some(0.0),
        Some(1.0),
        0.05,
        2,
    ),
    float_tuple(
        "scatter_core_um",
        "scatter core um",
        "Sigma of the scatter core Gaussian per channel [R,G,B], in micrometers. Controls fine-scale sharpness loss in the emulsion.",
        3,
        Some(0.0),
        None,
        0.5,
        2,
    ),
    float_tuple(
        "scatter_tail_um",
        "scatter tail um",
        "Decay constant of the scatter exponential tail per channel [R,G,B], in micrometers (internally approximated by a sum of Gaussians). Controls extended low-level spread within the emulsion.",
        3,
        Some(0.0),
        None,
        1.0,
        2,
    ),
    float_tuple(
        "scatter_tail_weight",
        "scatter tail weight",
        "Weight of the scatter tail Gaussian per channel [R,G,B] (0-1). Tail weight + core weight = 1. Higher values put more scattered light into the long tail.",
        3,
        Some(0.0),
        Some(1.0),
        0.01,
        2,
    ),
    float_tuple(
        "halation_strength",
        "halation strength",
        "Total back-reflection halation amplitude per channel [R,G,B] (0-1). Typical red channel: weak AH 0.02-0.08, no AH 0.08-0.25. The blue channel is usually near zero.",
        3,
        Some(0.0),
        None,
        0.005,
        3,
    ),
    float_tuple(
        "halation_first_sigma_um",
        "halation first sigma um",
        "Sigma of the first halation bounce per channel [R,G,B], in micrometers. Set by the base thickness (40-80 um for typical cine/still bases).",
        3,
        Some(0.0),
        None,
        1.0,
        2,
    ),
    int_spec(
        "halation_n_bounces",
        "halation n bounces",
        "Number of multi-bounce Gaussians summed in the halation pass. Subsequent bounces use sqrt(k)-spaced widths. Typical: 2-3.",
        Some(1.0),
        Some(5.0),
        1.0,
    ),
    float_spec(
        "halation_bounce_decay",
        "halation bounce decay",
        "Per-bounce amplitude decay ratio (rho). Physical range 0.3-0.7. Controls how fast the halation energy falls off between bounces.",
        Some(0.0),
        Some(1.0),
        0.05,
        2,
    ),
    bool_spec(
        "halation_renormalize",
        "halation renormalize",
        "If enabled, divide by (1 + sum of bounce amplitudes) so mid-grey is preserved. If disabled, halation is purely additive and subtly lifts shadows as well as highlights.",
    ),
];

pub static GRAIN_FIELDS: &[ParamSpec] = &[
    bool_spec("active", "active", "Add grain to the negative"),
    bool_spec(
        "sublayers_active",
        "sublayers active",
        "Enable per-sublayer grain structure.",
    ),
    float_spec(
        "particle_area_um2",
        "particle area um2",
        "Area of the particles in um2, relates to ISO. Approximately 0.1 for ISO 100, 0.1 for ISO 200, 0.4 for ISO 400 and so on.",
        Some(0.0),
        None,
        0.2,
        2,
    ),
    float_tuple(
        "particle_scale",
        "particle scale",
        "Scale of particle area for the RGB layers, multiplies particle_area_um2",
        3,
        None,
        None,
        0.01,
        2,
    ),
    float_tuple(
        "particle_scale_layers",
        "particle scale layers",
        "Scale of particle area for the sublayers in every color layer, multiplies particle_area_um2",
        3,
        Some(0.0),
        None,
        0.25,
        2,
    ),
    float_tuple(
        "density_min",
        "density min",
        "Minimum density of the grain, typical values (0.03-0.06)",
        3,
        None,
        None,
        0.01,
        2,
    ),
    float_tuple(
        "uniformity",
        "uniformity",
        "Uniformity of the grain, typical values (0.94-0.98)",
        3,
        None,
        None,
        0.01,
        2,
    ),
    float_spec(
        "blur",
        "blur",
        "Sigma of gaussian blur in pixels for the grain, to be increased at high magnifications, (should be 0.8-0.9 at high resolution, reduce down to 0.6 for lower res).",
        Some(0.0),
        None,
        0.05,
        2,
    ),
    float_spec(
        "blur_dye_clouds_um",
        "blur dye clouds um",
        "Scale the sigma of gaussian blur in um for the dye clouds, to be used at high magnifications, (default 1)",
        Some(0.0),
        None,
        0.1,
        2,
    ),
    float_tuple(
        "micro_structure",
        "micro structure",
        "Parameter for micro-structure due to clumps at the molecular level, [sigma blur of micro-structure / ultimate light-resolution (0.10 um default), size of molecular clumps in nm (30 nm default)]. Only for insane magnifications.",
        2,
        Some(0.0),
        None,
        0.1,
        2,
    ),
];

// ---------------------------------------------------------------------------
// Print groups
// ---------------------------------------------------------------------------

pub static GLARE_FIELDS: &[ParamSpec] = &[
    bool_spec("active", "active", "Add glare to the print"),
    float_spec(
        "percent",
        "percent",
        "Percentage of the glare light (typically 0.1-0.25)",
        Some(0.0),
        Some(1.0),
        0.01,
        2,
    ),
    float_spec(
        "roughness",
        "roughness",
        "Roughness of the glare light (0-1)",
        Some(0.0),
        Some(1.0),
        0.05,
        2,
    ),
    float_spec(
        "blur",
        "blur",
        "Sigma of gaussian blur in pixels for the glare",
        Some(0.0),
        None,
        0.1,
        2,
    ),
];

pub static CHEMISTRY_FIELDS: &[ParamSpec] = &[
    bool_spec("active", "active", "Enable print density-curve morphing."),
    float_spec(
        "gamma_factor",
        "gamma factor",
        "Global coupled gamma multiplier for the print density curves.",
        Some(0.5),
        Some(2.0),
        0.05,
        2,
    ),
    float_spec(
        "gamma_factor_fast",
        "gamma factor fast",
        "Gamma factor applied to the fast sub-layer.",
        Some(0.5),
        Some(2.0),
        0.05,
        2,
    ),
    float_spec(
        "gamma_factor_slow",
        "gamma factor slow",
        "Gamma factor applied to the mid and slow sub-layers.",
        Some(0.5),
        Some(2.0),
        0.05,
        2,
    ),
    float_spec(
        "gamma_factor_red",
        "gamma factor red",
        "Per-channel gamma factor applied to the red channel.",
        Some(0.5),
        Some(2.0),
        0.02,
        2,
    ),
    float_spec(
        "gamma_factor_green",
        "gamma factor green",
        "Per-channel gamma factor applied to the green channel.",
        Some(0.5),
        Some(2.0),
        0.02,
        2,
    ),
    float_spec(
        "gamma_factor_blue",
        "gamma factor blue",
        "Per-channel gamma factor applied to the blue channel.",
        Some(0.5),
        Some(2.0),
        0.02,
        2,
    ),
    float_spec(
        "developer_exhaustion",
        "developer exhaustion",
        "Blend all three print sub-layers toward the matched Gumbel shoulder while preserving midgray via a common horizontal offset.",
        Some(0.0),
        Some(1.0),
        0.02,
        2,
    ),
];

pub static PREFLASH_FIELDS: &[ParamSpec] = &[
    flat(
        float_spec(
            "preflash_exposure",
            "exposure",
            "Preflash exposure value in ev for the print",
            Some(0.0),
            None,
            0.005,
            3,
        ),
        "preflash_exposure",
    ),
    flat(
        float_spec(
            "preflash_y_filter_shift",
            "y filter shift",
            "Shift the Y filter of the enlarger from the neutral position for the preflash, typical values (-20-20), in Kodak CC units",
            None,
            None,
            1.0,
            2,
        ),
        "preflash_y_filter_shift",
    ),
    flat(
        float_spec(
            "preflash_m_filter_shift",
            "m filter shift",
            "Shift the M filter of the enlarger from the neutral position for the preflash, typical values (-20-20), in Kodak CC units",
            None,
            None,
            1.0,
            2,
        ),
        "preflash_m_filter_shift",
    ),
];

// ---------------------------------------------------------------------------
// Camera / scanner / diffusion
// ---------------------------------------------------------------------------

pub static CAMERA_PANEL_FIELDS: &[ParamSpec] = &[
    float_spec(
        "film_format_mm",
        "film format mm",
        "Long edge of the film format in millimeters, e.g. 8, 16, 35, 60, 120.",
        Some(8.0),
        Some(120.0),
        1.0,
        0,
    ),
    float_spec(
        "lens_blur_um",
        "lens blur um",
        "Sigma of gaussian filter in um for the camera lens blur. About 5 um for typical lenses, down to 2-4 um for high quality lenses; used for sharp input simulations without lens blur.",
        Some(0.0),
        None,
        0.05,
        2,
    ),
    enum_spec(
        "auto_exposure_method",
        "auto exposure method",
        "Metering method used by the virtual camera's auto-exposure.",
        AUTO_EXPOSURE_METHODS,
    ),
];

pub static CAMERA_EXPOSURE_BORROWED_FIELDS: &[ParamSpec] = &[
    bool_spec(
        "auto_exposure",
        "auto exposure",
        "Use the auto-exposure feature of the virtual camera.",
    ),
    float_spec(
        "exposure_compensation_ev",
        "exposure compensation ev",
        "Add a bias to the auto-exposure of the camera.",
        Some(-100.0),
        Some(100.0),
        0.25,
        2,
    ),
];

pub static SCANNER_FIELDS: &[ParamSpec] = &[
    float_spec(
        "lens_blur",
        "lens blur",
        "Sigma of gaussian filter in pixel for the scanner lens blur.",
        Some(0.0),
        None,
        0.05,
        2,
    ),
    bool_spec(
        "white_correction",
        "white correction",
        "Enable white point correction applied to the scanner output.",
    ),
    float_spec(
        "white_level",
        "white level",
        "Target white level applied when white correction is enabled.",
        Some(0.0),
        Some(1.0),
        0.005,
        3,
    ),
    bool_spec(
        "black_correction",
        "black correction",
        "Enable black point correction applied to the scanner output.",
    ),
    float_spec(
        "black_level",
        "black level",
        "Target black level applied when black correction is enabled.",
        Some(0.0),
        Some(1.0),
        0.005,
        3,
    ),
    float_tuple(
        "unsharp_mask",
        "unsharp mask",
        "Apply unsharp mask to the scan, [sigma in pixel, amount].",
        2,
        Some(0.0),
        None,
        0.05,
        2,
    ),
];

pub static DIFFUSION_FIELDS: &[ParamSpec] = &[
    bool_spec(
        "active",
        "active",
        "Toggle the diffusion filter (Pro-Mist family).",
    ),
    enum_spec(
        "filter_family",
        "filter family",
        "PSF family. pro_mist / glimmerglass / cinebloom are transparent (energy-preserving); black_pro_mist absorbs a fraction of the deflected light, lifting shadows by reducing local contrast.",
        DIFFUSION_FAMILIES,
    ),
    float_spec(
        "strength",
        "strength",
        "Commercial filter stop: 0, 1/8=0.125, 1/4=0.25, 1/2=0.5, 1, 2. Maps internally to the (p_s, p_a) deflected/absorbed photon fractions.",
        Some(0.0),
        Some(2.0),
        0.125,
        3,
    ),
    float_spec(
        "spatial_scale",
        "spatial scale",
        "Multiplier on the image-plane PSF widths (all per-group lambdas). Adjust for image-format / print-size differences.",
        Some(0.0),
        None,
        0.1,
        2,
    ),
    float_spec(
        "halo_warmth",
        "halo warmth",
        "Additive offset on the family's halo warmth axis. Positive = warm outer halo / cool inner halo. Energy-preserving per channel. 0 = use family default.",
        Some(-1.5),
        Some(1.5),
        0.05,
        2,
    ),
    float_spec(
        "core_intensity",
        "core intensity",
        "Advanced. Multiplier on the core weight; the three group weights are renormalized to sum to 1. 1.0 = use family default.",
        Some(0.0),
        Some(4.0),
        0.05,
        2,
    ),
    float_spec(
        "core_size",
        "core size",
        "Advanced. Multiplier on the core lambda. 1.0 = use family default.",
        Some(0.1),
        Some(4.0),
        0.05,
        2,
    ),
    float_spec(
        "halo_intensity",
        "halo intensity",
        "Advanced. Multiplier on the halo weight; the three group weights are renormalized to sum to 1. 1.0 = use family default.",
        Some(0.0),
        Some(4.0),
        0.05,
        2,
    ),
    float_spec(
        "halo_size",
        "halo size",
        "Advanced. Multiplier on the halo lambda. 1.0 = use family default.",
        Some(0.1),
        Some(4.0),
        0.05,
        2,
    ),
    float_spec(
        "bloom_intensity",
        "bloom intensity",
        "Advanced. Multiplier on the bloom weight; the three group weights are renormalized to sum to 1. 1.0 = use family default.",
        Some(0.0),
        Some(4.0),
        0.05,
        2,
    ),
    float_spec(
        "bloom_size",
        "bloom size",
        "Advanced. Multiplier on the bloom lambda. 1.0 = use family default.",
        Some(0.1),
        Some(4.0),
        0.05,
        2,
    ),
];

// ---------------------------------------------------------------------------
// Gamut compression
// ---------------------------------------------------------------------------

pub static INPUT_GAMUT_FIELDS: &[ParamSpec] = &[
    bool_spec(
        "active",
        "active",
        "Compress input chromaticities toward the visible spectral locus before spectral upsampling. Off passes input through unchanged.",
    ),
    enum_spec(
        "algorithm",
        "algorithm",
        "xy: radial compression in CIE 1931 chromaticity (ACES RGC family, hue-preserving). oklch: perceptual chroma reduction at constant Oklch (L, h).",
        INPUT_GAMUT_ALGORITHMS,
    ),
    float_tuple(
        "knee",
        "knee",
        "Reinhard knee (threshold, limit, power). Defaults (0.0, 1.0, 6.0) apply a soft full-range roll-off that asymptotes at the spectral locus boundary.",
        3,
        Some(0.0),
        None,
        0.05,
        3,
    ),
];

pub static OUTPUT_GAMUT_FIELDS: &[ParamSpec] = &[
    enum_spec(
        "algorithm",
        "algorithm",
        "off: disable output gamut compression. cam16ucs (default): CAM16-UCS chroma reduction with the smoothest constant-hue behavior. oklch: perceptual chroma reduction in OkLab, preserves hue + lightness. aces_rgc: per-channel ACES RGC v1.3, matches Resolve/Nuke/OCIO. oklrab/jzazbz: alternative perceptual spaces.",
        OUTPUT_GAMUT_ALGORITHMS,
    ),
    float_tuple(
        "knee",
        "knee",
        "Reinhard knee (threshold, limit, power) on normalized chroma C/C_max. Default (0.0, 1.0, 6.0) rolls off smoothly from the center with the asymptote on the output cube edge.",
        3,
        Some(0.0),
        None,
        0.05,
        3,
    ),
];

// ---------------------------------------------------------------------------
// Input image / crop / spectral
// ---------------------------------------------------------------------------

pub static INPUT_PANEL_FIELDS: &[ParamSpec] = &[
    enum_spec(
        "io.input_color_space",
        "Input color space",
        "Color space of the input image, will be internally converted to sRGB and negative values clipped",
        RGB_COLOR_SPACES,
    ),
    bool_spec(
        "io.input_cctf_decoding",
        "Apply CCTF decoding",
        "Apply the inverse cctf transfer function of the color space",
    ),
];

pub static CROP_PANEL_FIELDS: &[ParamSpec] = &[
    float_spec(
        "io.upscale_factor",
        "Upscale factor",
        "Scale image size up to increase resolution",
        Some(0.0),
        None,
        0.5,
        2,
    ),
    bool_spec(
        "io.crop",
        "Crop",
        "Crop image to a fraction of the original size to preview details at full scale",
    ),
    float_tuple(
        "io.crop_center",
        "Crop center",
        "Center of the crop region in relative coordinates in x, y (0-1)",
        2,
        Some(0.0),
        Some(1.0),
        0.01,
        3,
    ),
    float_tuple(
        "io.crop_size",
        "Crop size",
        "Normalized size of the crop region in x, y (0,1), as fraction of the long side.",
        2,
        Some(0.0),
        Some(1.0),
        0.01,
        3,
    ),
];

pub static SPECTRAL_PANEL_FIELDS: &[ParamSpec] = &[
    enum_spec(
        "settings.rgb_to_raw_method",
        "Spectral upsampling",
        "Method to upsample the spectral resolution of the image, hanatos2025 works on the full visible locus, mallett2019 works only on sRGB (will clip input).",
        SPECTRAL_METHODS,
    ),
    bool_spec(
        "settings.apply_hanatos2025_adaptation_window",
        "hanatos2025 adaptation window",
        "Apply the hanatos2025 bandpass adaptation window when reconstructing spectra.",
    ),
    bool_spec(
        "settings.apply_hanatos2025_adaptation_surface",
        "hanatos2025 adaptation surface",
        "Apply the hanatos2025 surface adaptation polynomial when reconstructing spectra.",
    ),
    float_spec(
        "settings.spectral_gaussian_blur",
        "Spectral gaussian blur",
        "Sigma in nm for Gaussian blur applied to reconstructed spectra.",
        Some(0.0),
        None,
        0.1,
        2,
    ),
];

pub static ALL_INPUT_IMAGE_FIELDS: &[ParamSpec] = &[
    INPUT_PANEL_FIELDS[0],
    INPUT_PANEL_FIELDS[1],
    CROP_PANEL_FIELDS[0],
    CROP_PANEL_FIELDS[1],
    CROP_PANEL_FIELDS[2],
    CROP_PANEL_FIELDS[3],
    SPECTRAL_PANEL_FIELDS[0],
    SPECTRAL_PANEL_FIELDS[1],
    SPECTRAL_PANEL_FIELDS[2],
    SPECTRAL_PANEL_FIELDS[3],
];

// ---------------------------------------------------------------------------
// Special / display / simulation
// ---------------------------------------------------------------------------

pub static SPECIAL_SWAP_FIELDS: &[ParamSpec] = &[
    int_tuple(
        "film_channel_swap",
        "film channel swap",
        "Film channel swap",
        3,
        Some(0.0),
        Some(2.0),
        1.0,
    ),
    int_tuple(
        "print_channel_swap",
        "print channel swap",
        "Print channel swap",
        3,
        Some(0.0),
        Some(2.0),
        1.0,
    ),
];

pub static TUNE_FIELDS: &[ParamSpec] = &[flat(
    float_spec(
        "film_render.density_curve_gamma",
        "Film gamma factor",
        "Gamma factor of the density curves of the negative, < 1 reduce contrast, > 1 increase contrast",
        Some(0.0),
        None,
        0.05,
        2,
    ),
    "film_gamma_factor",
)];

pub static DISPLAY_FIELDS: &[ParamSpec] = &[
    bool_spec(
        "use_display_transform",
        "Use display transform",
        "Use a display transform to apply it to the viewer output, if disabled the output color space is used",
    ),
    bool_spec(
        "gray_18_canvas",
        "Gray 18% canvas",
        "Use neutral 18% gray as backgroung to judge the exposure and neutral colors",
    ),
    float_spec(
        "white_padding",
        "White padding",
        "Expand the white border layer around the normalized preview frame, expressed as a fraction of the image long edge.",
        Some(0.0),
        Some(1.0),
        0.01,
        3,
    ),
    int_spec(
        "settings.preview_max_size",
        "Preview max size",
        "max size of the long edge of the preview image in pixels",
        Some(128.0),
        None,
        128.0,
    ),
    enum_spec(
        "output_interpolation",
        "Output interpolation",
        "Interpolation mode used to display the output layer in the viewer.",
        NAPARI_INTERPOLATION_MODES,
    ),
];

pub static SIMULATION_PROFILE_FIELDS: &[ParamSpec] = &[
    ParamSpec {
        path: "selection.film_stock",
        label: "Film profile",
        tooltip: "Film stock to simulate",
        flat_name: None,
        kind: ParamKind::DynamicEnum(DynamicEnum::Films),
    },
    ParamSpec {
        path: "selection.print_paper",
        label: "Print profile",
        tooltip: "Print paper to simulate",
        flat_name: None,
        kind: ParamKind::DynamicEnum(DynamicEnum::Papers),
    },
];

pub static SIMULATION_SPECIAL_BORROWED_FIELDS: &[ParamSpec] = &[flat(
    enum_spec(
        "enlarger.illuminant",
        "Print illuminant",
        "Print illuminant to simulate",
        ILLUMINANTS,
    ),
    "print_illuminant",
)];

pub static SIMULATION_EXPOSURE_FIELDS: &[ParamSpec] = &[
    flat(
        bool_spec(
            "enlarger.print_exposure_compensation",
            "Print auto compensation",
            "Auto adjust the print exposure for the camera exposure compensation ev",
        ),
        "print_exposure_compensation",
    ),
    flat(
        float_spec(
            "enlarger.print_exposure",
            "Print exposure",
            "Changes the exposure time set in the virtual enlarger",
            Some(0.0),
            None,
            0.02,
            3,
        ),
        "print_exposure",
    ),
];

pub static SIMULATION_ENLARGER_FIELDS: &[ParamSpec] = &[
    flat(
        float_spec(
            "enlarger.y_filter_shift",
            "Print Y filter shift",
            "Y filter shift of the color enlarger from a neutral position, in Kodak CC units",
            Some(-200.0),
            None,
            1.0,
            2,
        ),
        "print_y_filter_shift",
    ),
    flat(
        float_spec(
            "enlarger.m_filter_shift",
            "Print M filter shift",
            "M filter shift of the color enlarger from a neutral position, in Kodak CC units",
            Some(-200.0),
            None,
            1.0,
            2,
        ),
        "print_m_filter_shift",
    ),
];

pub static SIMULATION_OUTPUT_FIELDS: &[ParamSpec] = &[
    enum_spec(
        "io.output_color_space",
        "Output color space",
        "Output color space of the simulation",
        RGB_COLOR_SPACES,
    ),
    enum_spec(
        "workflow.saving_color_space",
        "Saving color space",
        "Color space of the saved image file",
        RGB_COLOR_SPACES,
    ),
    bool_spec(
        "workflow.saving_cctf_encoding",
        "Saving CCTF encoding",
        "Add or not the CCTF to the saved image file",
    ),
];

pub static SIMULATION_FOOTER_FIELDS: &[ParamSpec] = &[
    bool_spec(
        "workflow.auto_preview",
        "Auto preview",
        "trigger the preview after every change of gui parameters, use mouse scrollwheel on parameters field, read preview tooltip for details",
    ),
    bool_spec(
        "io.scan_film",
        "Scan film",
        "Show a scan of the negative instead of the print",
    ),
];

pub static SIMULATION_FIELDS: &[ParamSpec] = &[
    SIMULATION_PROFILE_FIELDS[0],
    SIMULATION_PROFILE_FIELDS[1],
    SIMULATION_SPECIAL_BORROWED_FIELDS[0],
    SIMULATION_EXPOSURE_FIELDS[0],
    SIMULATION_EXPOSURE_FIELDS[1],
    SIMULATION_ENLARGER_FIELDS[0],
    SIMULATION_ENLARGER_FIELDS[1],
    SIMULATION_OUTPUT_FIELDS[0],
    SIMULATION_OUTPUT_FIELDS[1],
    SIMULATION_OUTPUT_FIELDS[2],
    SIMULATION_FOOTER_FIELDS[0],
    SIMULATION_FOOTER_FIELDS[1],
];

pub static LOAD_RAW_FIELDS: &[ParamSpec] = &[
    enum_spec(
        "white_balance",
        "White balance",
        "Select white balance settings, if custom you can tune temperature and tint",
        RAW_WHITE_BALANCE,
    ),
    float_spec(
        "temperature",
        "Temperature",
        "Temperature in Kelvin for the custom whitebalance, not used for the other white balance settings",
        Some(1000.0),
        None,
        100.0,
        0,
    ),
    float_spec(
        "tint",
        "Tint",
        "Tint value for the custom white balance, not used for the other white balance settings",
        Some(0.0),
        None,
        0.01,
        2,
    ),
    bool_spec(
        "lens_correction",
        "Lens correction",
        "Apply lens corrections",
    ),
];

// ---------------------------------------------------------------------------
// Panels
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug)]
pub struct FieldRef {
    pub section: &'static str,
    pub spec: &'static ParamSpec,
}

#[derive(Clone, Debug)]
pub struct PanelSpec {
    pub key: &'static str,
    pub title: &'static str,
    pub collapsed: bool,
    pub fields: Vec<FieldRef>,
}

fn refs(section: &'static str, specs: &'static [ParamSpec]) -> Vec<FieldRef> {
    specs
        .iter()
        .map(|spec| FieldRef { section, spec })
        .collect()
}

pub fn panel(
    key: &'static str,
    title: &'static str,
    collapsed: bool,
    fields: Vec<FieldRef>,
) -> PanelSpec {
    PanelSpec {
        key,
        title,
        collapsed,
        fields,
    }
}

pub fn main_panels() -> Vec<PanelSpec> {
    vec![
        panel("filepicker", "Import RGB", true, Vec::new()),
        panel(
            "load_raw",
            "Import Raw",
            true,
            refs("gui_only.load_raw", LOAD_RAW_FIELDS),
        ),
        panel(
            "preview_crop",
            "Crop and upscale",
            true,
            refs("input_image", CROP_PANEL_FIELDS),
        ),
        panel(
            "input_image",
            "Input",
            true,
            refs("input_image", INPUT_PANEL_FIELDS),
        ),
        panel(
            "camera",
            "Camera",
            true,
            refs("camera", CAMERA_PANEL_FIELDS),
        ),
        panel(
            "simulation",
            "Profiles",
            false,
            refs("simulation", SIMULATION_PROFILE_FIELDS),
        ),
        {
            let mut fields = refs("camera", CAMERA_EXPOSURE_BORROWED_FIELDS);
            fields.extend(refs("simulation", SIMULATION_EXPOSURE_FIELDS));
            panel("exposure_control", "Exposure control", false, fields)
        },
        panel(
            "enlarger",
            "Enlarger",
            false,
            refs("simulation", SIMULATION_ENLARGER_FIELDS),
        ),
        panel("scanner", "Scanner", true, refs("scanner", SCANNER_FIELDS)),
        panel(
            "output",
            "Output",
            true,
            refs("simulation", SIMULATION_OUTPUT_FIELDS),
        ),
    ]
}

pub fn film_panels() -> Vec<PanelSpec> {
    vec![
        panel(
            "halation",
            "Halation",
            true,
            refs("halation", HALATION_FIELDS),
        ),
        panel(
            "couplers",
            "Couplers",
            true,
            refs("couplers", COUPLERS_FIELDS),
        ),
        panel("grain", "Grain", true, refs("grain", GRAIN_FIELDS)),
        panel(
            "camera_diffusion",
            "Diffusion",
            true,
            refs("camera_diffusion", DIFFUSION_FIELDS),
        ),
    ]
}

pub fn print_panels() -> Vec<PanelSpec> {
    vec![
        panel(
            "chemistry",
            "Chemistry",
            true,
            refs("chemistry", CHEMISTRY_FIELDS),
        ),
        panel("glare", "Glare", true, refs("glare", GLARE_FIELDS)),
        panel(
            "preflashing",
            "Preflash",
            true,
            refs("preflashing", PREFLASH_FIELDS),
        ),
        panel(
            "enlarger_diffusion",
            "Diffusion",
            true,
            refs("enlarger_diffusion", DIFFUSION_FIELDS),
        ),
    ]
}

pub fn advanced_panels() -> Vec<PanelSpec> {
    vec![
        panel(
            "spectral_upsampling",
            "Spectral upsampling",
            true,
            refs("input_image", SPECTRAL_PANEL_FIELDS),
        ),
        panel(
            "input_gamut_compress",
            "Input gamut compress",
            true,
            refs("input_gamut_compress", INPUT_GAMUT_FIELDS),
        ),
        panel(
            "output_gamut_compress",
            "Output gamut compress",
            true,
            refs("output_gamut_compress", OUTPUT_GAMUT_FIELDS),
        ),
        panel("tune", "Tune", false, refs("special", TUNE_FIELDS)),
        {
            let mut fields = refs("simulation", SIMULATION_SPECIAL_BORROWED_FIELDS);
            fields.extend(refs("special", SPECIAL_SWAP_FIELDS));
            panel("special", "Experimental", true, fields)
        },
    ]
}

pub fn config_panels() -> Vec<PanelSpec> {
    vec![
        panel("gui_config", "GUI parameters", false, Vec::new()),
        panel(
            "display",
            "Display",
            false,
            refs("gui_only.display", DISPLAY_FIELDS),
        ),
        panel("about", "About", true, Vec::new()),
    ]
}

/// All fields that participate in persistence, in the Python GUI's order.
pub fn input_image_specs() -> &'static [ParamSpec] {
    ALL_INPUT_IMAGE_FIELDS
}

pub fn special_specs() -> Vec<&'static ParamSpec> {
    let mut out: Vec<&'static ParamSpec> = SPECIAL_SWAP_FIELDS.iter().collect();
    out.extend(TUNE_FIELDS.iter());
    out
}

pub fn simulation_specs() -> &'static [ParamSpec] {
    SIMULATION_FIELDS
}

pub fn display_specs() -> &'static [ParamSpec] {
    DISPLAY_FIELDS
}
