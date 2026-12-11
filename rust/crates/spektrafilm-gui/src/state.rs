//! GUI state and persistence.
//!
//! The live state is a JSON tree with the same section layout as the Python
//! `spektrafilm_gui.state.GuiState`.  Keeping the state dynamic mirrors the
//! path-keyed manifest: panels read and write dotted paths, profile sync can
//! replace whole sections, and the Python `gui_default_state.json` file can be
//! loaded and saved byte-for-byte in its flat presentation form.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use serde::de::DeserializeOwned;
use serde_json::{Map, Value, json};

use spektrafilm::params::{EnlargerParams, IOParams, RuntimePhotoParams, SettingsParams};
use spektrafilm::runtime::params_builder::{digest_params, init_params};

use crate::manifest::{
    ParamSpec, display_specs, input_image_specs, simulation_specs, special_specs,
};

pub const DEFAULT_FILM: &str = "kodak_gold_200";
pub const DEFAULT_PAPER: &str = "kodak_supra_endura";
pub const DEFAULT_STATE_FILENAME: &str = "gui_default_state.json";

pub const INPUT_IMAGE_LEGACY_ALIASES: &[(&str, &str)] = &[
    ("apply_cctf_decoding", "input_cctf_decoding"),
    ("spectral_upsampling_method", "rgb_to_raw_method"),
];

#[derive(Clone, Debug)]
pub struct GuiState {
    root: Value,
}

impl Default for GuiState {
    fn default() -> Self {
        Self::factory_default()
    }
}

impl GuiState {
    pub fn factory_default() -> Self {
        let params = init_params(DEFAULT_FILM, DEFAULT_PAPER)
            .map(|p| digest_params(&p))
            .unwrap_or_else(|_| RuntimePhotoParams::new(Default::default(), Default::default()));
        let mut state = Self::from_params(&params, DEFAULT_FILM, DEFAULT_PAPER);
        let positive = params.film.is_positive();
        state.set_bool("simulation", "io.scan_film", positive);
        state
    }

    pub fn from_params(params: &RuntimePhotoParams, film_stock: &str, print_paper: &str) -> Self {
        let input_image = json!({
            "io": serde_json::to_value(&params.io).unwrap_or(Value::Null),
            "settings": serde_json::to_value(&params.settings).unwrap_or(Value::Null),
        });
        let preflashing = serde_json::to_value(&params.enlarger).unwrap_or(Value::Null);
        let chemistry =
            serde_json::to_value(&params.print_render.density_curves_morph).unwrap_or(Value::Null);
        let camera = serde_json::to_value(&params.camera).unwrap_or(Value::Null);
        let enlarger_diffusion =
            serde_json::to_value(&params.enlarger.diffusion_filter).unwrap_or(Value::Null);
        let camera_diffusion =
            serde_json::to_value(&params.camera.diffusion_filter).unwrap_or(Value::Null);
        let simulation = json!({
            "selection": {
                "film_stock": film_stock,
                "print_paper": print_paper,
            },
            "enlarger": {
                "illuminant": params.enlarger.illuminant,
                "print_exposure": params.enlarger.print_exposure,
                "print_exposure_compensation": params.enlarger.print_exposure_compensation,
                "y_filter_shift": params.enlarger.y_filter_shift,
                "m_filter_shift": params.enlarger.m_filter_shift,
            },
            "io": {
                "output_color_space": params.io.output_color_space,
                "output_cctf_encoding": params.io.output_cctf_encoding,
                "scan_film": params.io.scan_film,
            },
            "workflow": {
                "saving_color_space": "sRGB",
                "saving_cctf_encoding": params.io.output_cctf_encoding,
                "auto_preview": true,
            },
        });
        let gui_only = json!({
            "load_raw": {
                "white_balance": "as_shot",
                "temperature": 5500.0,
                "tint": 1.0,
                "lens_correction": false,
            },
            "display": {
                "use_display_transform": true,
                "gray_18_canvas": true,
                "output_interpolation": "spline36",
                "white_padding": 0.03,
                "settings": {
                    "preview_max_size": params.settings.preview_max_size,
                },
            },
        });
        let root = json!({
            "input_image": input_image,
            "grain": serde_json::to_value(&params.film_render.grain).unwrap_or(Value::Null),
            "preflashing": preflashing,
            "halation": serde_json::to_value(&params.film_render.halation).unwrap_or(Value::Null),
            "couplers": serde_json::to_value(&params.film_render.dir_couplers).unwrap_or(Value::Null),
            "chemistry": chemistry,
            "camera": camera,
            "enlarger_diffusion": enlarger_diffusion,
            "camera_diffusion": camera_diffusion,
            "glare": serde_json::to_value(&params.print_render.glare).unwrap_or(Value::Null),
            "scanner": serde_json::to_value(&params.scanner).unwrap_or(Value::Null),
            "input_gamut_compress": serde_json::to_value(&params.io.input_gamut_compress)
                .unwrap_or(Value::Null),
            "output_gamut_compress": serde_json::to_value(&params.io.output_gamut_compress)
                .unwrap_or(Value::Null),
            "special": {
                "film_channel_swap": [0, 1, 2],
                "print_channel_swap": [0, 1, 2],
                "film_render": {
                    "density_curve_gamma": params.film_render.density_curve_gamma,
                },
            },
            "simulation": simulation,
            "gui_only": gui_only,
        });
        Self { root }
    }

    pub fn from_json_str(text: &str) -> Result<Self, String> {
        let value: Value = serde_json::from_str(text).map_err(|e| e.to_string())?;
        Ok(Self::from_value(value))
    }

    pub fn from_value(value: Value) -> Self {
        let defaults = Self::factory_default();
        let mut out = defaults.root.clone();
        let Some(obj) = value.as_object() else {
            return defaults;
        };
        let mut input = obj.clone();

        // Python keeps `load_raw` and `display` at the top level of the file,
        // while the dataclass nests them under `gui_only`.
        if !input.contains_key("gui_only") {
            let mut gui_only = Map::new();
            if let Some(load_raw) = input.remove("load_raw") {
                gui_only.insert("load_raw".into(), load_raw);
            }
            if let Some(display) = input.remove("display") {
                gui_only.insert("display".into(), normalize_display(display));
            }
            if !gui_only.is_empty() {
                input.insert("gui_only".into(), Value::Object(gui_only));
            }
        } else if let Some(gui_only) = input.get_mut("gui_only").and_then(Value::as_object_mut) {
            if let Some(display) = gui_only.get("display").cloned() {
                gui_only.insert("display".into(), normalize_display(display));
            }
        }

        for (key, default_value) in defaults.root.as_object().into_iter().flatten() {
            let Some(mut loaded) = input.get(key).cloned() else {
                continue;
            };
            loaded = match key.as_str() {
                "input_image" => normalize_input_image(loaded),
                "special" => normalize_special(loaded),
                "simulation" => normalize_simulation(loaded),
                _ => loaded,
            };
            if let Some(target) = out.get_mut(key) {
                deep_merge_known(target, loaded, default_value);
            }
        }

        // The GUI-only display section also accepts legacy flat encodings.
        if let Some(loaded) = input
            .get("gui_only")
            .and_then(|v| v.get("display"))
            .cloned()
        {
            if let Some(target) = out.get_mut("gui_only").and_then(|v| v.get_mut("display")) {
                let default_value = target.clone();
                deep_merge_known(target, normalize_display(loaded), &default_value);
            }
        }
        if let Some(loaded) = input
            .get("gui_only")
            .and_then(|v| v.get("load_raw"))
            .cloned()
        {
            if let Some(target) = out.get_mut("gui_only").and_then(|v| v.get_mut("load_raw")) {
                let default_value = target.clone();
                deep_merge_known(target, loaded, &default_value);
            }
        }

        Self { root: out }
    }

    /// The Python-compatible flat presentation used by `gui_state_to_dict`.
    pub fn to_python_value(&self) -> Value {
        let mut out = self.root.clone();
        let Some(obj) = out.as_object_mut() else {
            return out;
        };

        obj.insert(
            "input_image".into(),
            flat_section(self, "input_image", input_image_specs()),
        );
        let special_specs = special_specs();
        obj.insert(
            "special".into(),
            flat_section_refs(self, "special", &special_specs),
        );
        obj.insert(
            "simulation".into(),
            flat_section(self, "simulation", simulation_specs()),
        );
        obj.insert(
            "display".into(),
            flat_section(self, "gui_only.display", display_specs()),
        );
        if let Some(load_raw) = self
            .root
            .get("gui_only")
            .and_then(|v| v.get("load_raw"))
            .cloned()
        {
            obj.insert("load_raw".into(), load_raw);
        }
        obj.remove("gui_only");
        obj.remove("selection");
        out
    }

    pub fn to_pretty_json(&self) -> Result<String, String> {
        serde_json::to_string_pretty(&self.to_python_value()).map_err(|e| e.to_string())
    }

    /// Copy selected top-level sections from another state, mirroring the
    /// Python GUI's profile-sync section list (display and gamut-compression
    /// settings are intentionally preserved).
    pub fn apply_sections_from(&mut self, source: &GuiState, sections: &[&str]) {
        for section in sections {
            if let Some(value) = source.root.get(*section).cloned() {
                if let Some(target) = self.root.get_mut(*section) {
                    *target = value;
                }
            }
        }
    }

    pub fn section(&self, section: &str) -> Option<&Value> {
        get_in(&self.root, section)
    }

    pub fn section_mut(&mut self, section: &str) -> Option<&mut Value> {
        get_in_mut(&mut self.root, section)
    }

    pub fn get(&self, section: &str, path: &str) -> Option<&Value> {
        get_in(self.section(section)?, path)
    }

    pub fn get_cloned(&self, section: &str, path: &str) -> Option<Value> {
        self.get(section, path).cloned()
    }

    pub fn get_f64(&self, section: &str, path: &str) -> Option<f64> {
        self.get(section, path).and_then(value_as_f64)
    }

    pub fn get_f64_at(&self, section: &str, path: &str, index: usize) -> Option<f64> {
        self.get(section, path)
            .and_then(Value::as_array)
            .and_then(|a| a.get(index))
            .and_then(value_as_f64)
    }

    pub fn get_bool(&self, section: &str, path: &str) -> bool {
        self.get(section, path)
            .and_then(Value::as_bool)
            .unwrap_or(false)
    }

    pub fn get_string(&self, section: &str, path: &str) -> String {
        self.get(section, path)
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string()
    }

    pub fn set(&mut self, section: &str, path: &str, value: Value) {
        if let Some(section_value) = get_in_mut(&mut self.root, section) {
            set_in(section_value, path, value);
        }
    }

    pub fn set_bool(&mut self, section: &str, path: &str, value: bool) {
        self.set(section, path, Value::Bool(value));
    }

    pub fn set_number(&mut self, section: &str, path: &str, value: f64, index: Option<usize>) {
        match index {
            Some(index) => {
                let Some(array) = self.get(section, path).and_then(Value::as_array).cloned() else {
                    return;
                };
                let mut array = array;
                if index < array.len() {
                    array[index] = number_value(value);
                    self.set(section, path, Value::Array(array));
                }
            }
            None => self.set(section, path, number_value(value)),
        }
    }

    pub fn set_string(&mut self, section: &str, path: &str, value: impl Into<String>) {
        self.set(section, path, Value::String(value.into()));
    }

    pub fn section_typed<T: DeserializeOwned + Default>(&self, section: &str) -> T {
        self.section(section)
            .cloned()
            .and_then(|v| serde_json::from_value(v).ok())
            .unwrap_or_default()
    }

    pub fn input_image_io(&self) -> IOParams {
        self.root
            .get("input_image")
            .and_then(|v| v.get("io"))
            .cloned()
            .and_then(|v| serde_json::from_value(v).ok())
            .unwrap_or_default()
    }

    pub fn input_image_settings(&self) -> SettingsParams {
        self.root
            .get("input_image")
            .and_then(|v| v.get("settings"))
            .cloned()
            .and_then(|v| serde_json::from_value(v).ok())
            .unwrap_or_default()
    }

    pub fn preflashing_params(&self) -> EnlargerParams {
        self.section_typed("preflashing")
    }

    pub fn selection(&self) -> (String, String) {
        (
            self.get_string("simulation", "selection.film_stock"),
            self.get_string("simulation", "selection.print_paper"),
        )
    }

    pub fn auto_preview(&self) -> bool {
        self.get_bool("simulation", "workflow.auto_preview")
    }

    pub fn scan_film(&self) -> bool {
        self.get_bool("simulation", "io.scan_film")
    }

    pub fn display_preview_max_size(&self) -> usize {
        self.get_f64("gui_only.display", "settings.preview_max_size")
            .unwrap_or(640.0)
            .max(1.0) as usize
    }

    pub fn gray_18_canvas(&self) -> bool {
        self.get_bool("gui_only.display", "gray_18_canvas")
    }

    pub fn white_padding(&self) -> f64 {
        self.get_f64("gui_only.display", "white_padding")
            .unwrap_or(0.03)
            .max(0.0)
    }

    pub fn use_display_transform(&self) -> bool {
        self.get_bool("gui_only.display", "use_display_transform")
    }

    pub fn output_color_space(&self) -> String {
        self.get_string("simulation", "io.output_color_space")
    }

    pub fn saving_color_space(&self) -> String {
        self.get_string("simulation", "workflow.saving_color_space")
    }

    pub fn saving_cctf_encoding(&self) -> bool {
        self.get_bool("simulation", "workflow.saving_cctf_encoding")
    }

    pub fn film_stock(&self) -> String {
        self.get_string("simulation", "selection.film_stock")
    }

    pub fn print_paper(&self) -> String {
        self.get_string("simulation", "selection.print_paper")
    }
}

fn flat_section(state: &GuiState, section: &str, specs: &[ParamSpec]) -> Value {
    let mut map = Map::new();
    for spec in specs {
        if let Some(value) = state.get(section, spec.path) {
            map.insert(spec.flat_key().to_string(), value.clone());
        }
    }
    Value::Object(map)
}

fn flat_section_refs(state: &GuiState, section: &str, specs: &[&ParamSpec]) -> Value {
    let mut map = Map::new();
    for spec in specs {
        if let Some(value) = state.get(section, spec.path) {
            map.insert(spec.flat_key().to_string(), value.clone());
        }
    }
    Value::Object(map)
}

fn number_value(value: f64) -> Value {
    if value.fract() == 0.0 && value.abs() < 9_007_199_254_740_992.0 {
        Value::from(value as i64)
    } else {
        serde_json::Number::from_f64(value)
            .map(Value::Number)
            .unwrap_or(Value::Null)
    }
}

pub fn value_as_f64(value: &Value) -> Option<f64> {
    match value {
        Value::Number(n) => n.as_f64(),
        Value::Bool(b) => Some(if *b { 1.0 } else { 0.0 }),
        Value::String(s) => s.trim().parse().ok(),
        _ => None,
    }
}

fn get_in<'a>(mut value: &'a Value, path: &str) -> Option<&'a Value> {
    for part in path.split('.') {
        value = value.get(part)?;
    }
    Some(value)
}

fn get_in_mut<'a>(mut value: &'a mut Value, path: &str) -> Option<&'a mut Value> {
    for part in path.split('.') {
        value = value.get_mut(part)?;
    }
    Some(value)
}

fn set_in(value: &mut Value, path: &str, new_value: Value) {
    let parts: Vec<&str> = path.split('.').collect();
    let Some((last, parents)) = parts.split_last() else {
        return;
    };
    let mut current = value;
    for part in parents {
        let Some(next) = current.get_mut(*part) else {
            return;
        };
        current = next;
    }
    if let Some(obj) = current.as_object_mut() {
        obj.insert((*last).to_string(), new_value);
    }
}

/// Merge `loaded` into `target`, keeping only keys the default schema knows.
fn deep_merge_known(target: &mut Value, loaded: Value, default_value: &Value) {
    match (target, loaded) {
        (Value::Object(target_map), Value::Object(loaded_map)) => {
            let default_map = default_value.as_object();
            for (key, value) in loaded_map {
                if let Some(target_value) = target_map.get_mut(&key) {
                    let child_default = default_map
                        .and_then(|m| m.get(&key))
                        .cloned()
                        .unwrap_or(Value::Null);
                    deep_merge_known(target_value, value, &child_default);
                }
            }
        }
        (target, loaded) => {
            if !loaded.is_null() {
                *target = loaded;
            }
        }
    }
}

fn normalize_input_image(value: Value) -> Value {
    let Some(obj) = value.as_object() else {
        return value;
    };
    if obj.contains_key("io") || obj.contains_key("settings") {
        return value;
    }
    let mut nested: Map<String, Value> = Map::new();
    let mut io = Map::new();
    let mut settings = Map::new();
    for spec in input_image_specs() {
        let (group, leaf) = spec.path.split_once('.').unwrap_or(("", spec.path));
        let legacy = INPUT_IMAGE_LEGACY_ALIASES
            .iter()
            .find_map(|(old, new)| if *new == leaf { Some(*old) } else { None });
        let mut found = None;
        for key in std::iter::once(leaf).chain(legacy) {
            if let Some(v) = obj.get(key) {
                found = Some(v.clone());
                break;
            }
        }
        if let Some(v) = found {
            match group {
                "io" => io.insert(leaf.to_string(), v),
                "settings" => settings.insert(leaf.to_string(), v),
                _ => None,
            };
        }
    }
    if !io.is_empty() {
        nested.insert("io".into(), Value::Object(io));
    }
    if !settings.is_empty() {
        nested.insert("settings".into(), Value::Object(settings));
    }
    Value::Object(nested)
}

fn normalize_special(value: Value) -> Value {
    let Some(obj) = value.as_object() else {
        return value;
    };
    if obj.contains_key("film_render") {
        return value;
    }
    json!({
        "film_channel_swap": obj.get("film_channel_swap").cloned().unwrap_or(json!([0,1,2])),
        "print_channel_swap": obj.get("print_channel_swap").cloned().unwrap_or(json!([0,1,2])),
        "film_render": {
            "density_curve_gamma": obj.get("film_gamma_factor").cloned().unwrap_or(json!(1.0)),
        },
    })
}

fn normalize_simulation(value: Value) -> Value {
    let Some(obj) = value.as_object() else {
        return value;
    };
    if obj.contains_key("enlarger") || obj.contains_key("io") || obj.contains_key("workflow") {
        return value;
    }
    json!({
        "selection": {
            "film_stock": obj.get("film_stock").cloned().unwrap_or(json!(DEFAULT_FILM)),
            "print_paper": obj.get("print_paper").cloned().unwrap_or(json!(DEFAULT_PAPER)),
        },
        "enlarger": {
            "illuminant": obj.get("print_illuminant").cloned().unwrap_or(json!("TH-KG3")),
            "print_exposure": obj.get("print_exposure").cloned().unwrap_or(json!(1.0)),
            "print_exposure_compensation": obj.get("print_exposure_compensation").cloned().unwrap_or(json!(true)),
            "y_filter_shift": obj.get("print_y_filter_shift").cloned().unwrap_or(json!(0.0)),
            "m_filter_shift": obj.get("print_m_filter_shift").cloned().unwrap_or(json!(0.0)),
        },
        "io": {
            "output_color_space": obj.get("output_color_space").cloned().unwrap_or(json!("sRGB")),
            "scan_film": obj.get("scan_film").cloned().unwrap_or(json!(false)),
        },
        "workflow": {
            "saving_color_space": obj.get("saving_color_space").cloned().unwrap_or(json!("sRGB")),
            "saving_cctf_encoding": obj.get("saving_cctf_encoding").cloned().unwrap_or(json!(true)),
            "auto_preview": obj.get("auto_preview").cloned().unwrap_or(json!(true)),
        },
    })
}

fn normalize_display(value: Value) -> Value {
    let Some(obj) = value.as_object() else {
        return value;
    };
    if obj.contains_key("settings") {
        return value;
    }
    json!({
        "use_display_transform": obj.get("use_display_transform").cloned().unwrap_or(json!(true)),
        "gray_18_canvas": obj.get("gray_18_canvas").cloned().unwrap_or(json!(true)),
        "white_padding": obj.get("white_padding").cloned().unwrap_or(json!(0.03)),
        "output_interpolation": obj.get("output_interpolation").cloned().unwrap_or(json!("spline36")),
        "settings": {
            "preview_max_size": obj.get("preview_max_size").cloned().unwrap_or(json!(640)),
        },
    })
}

pub fn config_dir() -> PathBuf {
    if let Ok(xdg) = std::env::var("XDG_CONFIG_HOME") {
        if !xdg.trim().is_empty() {
            return PathBuf::from(xdg).join("spektrafilm");
        }
    }
    let home = std::env::var("HOME").unwrap_or_else(|_| ".".into());
    PathBuf::from(home).join(".config").join("spektrafilm")
}

pub fn default_state_path() -> PathBuf {
    config_dir().join(DEFAULT_STATE_FILENAME)
}

pub fn default_state_candidates() -> Vec<PathBuf> {
    let mut candidates = vec![default_state_path()];
    if let Ok(xdg) = std::env::var("XDG_CONFIG_HOME") {
        if !xdg.trim().is_empty() {
            let base = PathBuf::from(xdg);
            candidates.push(base.join(DEFAULT_STATE_FILENAME));
            candidates.push(base.join("spektrafilm").join(DEFAULT_STATE_FILENAME));
            candidates.push(base.join("python").join(DEFAULT_STATE_FILENAME));
            candidates.push(base.join("napari").join(DEFAULT_STATE_FILENAME));
        }
    }
    if let Ok(home) = std::env::var("HOME") {
        if !home.trim().is_empty() {
            let base = PathBuf::from(home).join(".config");
            candidates.push(base.join(DEFAULT_STATE_FILENAME));
            candidates.push(base.join("spektrafilm").join(DEFAULT_STATE_FILENAME));
            candidates.push(base.join("spektrafilm-gui").join(DEFAULT_STATE_FILENAME));
            candidates.push(base.join("python").join(DEFAULT_STATE_FILENAME));
            candidates.push(base.join("napari").join(DEFAULT_STATE_FILENAME));
        }
    }
    let mut seen = BTreeSet::new();
    candidates.retain(|path| seen.insert(path.clone()));
    candidates
}

pub fn load_default_state() -> GuiState {
    for path in default_state_candidates() {
        if path.exists() {
            if let Ok(state) = load_state_from_path(&path) {
                return state;
            }
        }
    }
    GuiState::factory_default()
}

pub fn load_state_from_path(path: impl AsRef<Path>) -> Result<GuiState, String> {
    let text = std::fs::read_to_string(path).map_err(|e| e.to_string())?;
    GuiState::from_json_str(&text)
}

pub fn save_state_to_path(state: &GuiState, path: impl AsRef<Path>) -> Result<(), String> {
    let path = path.as_ref();
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    let text = state.to_pretty_json()?;
    std::fs::write(path, text).map_err(|e| e.to_string())
}

pub fn save_default_state(state: &GuiState) -> Result<PathBuf, String> {
    let path = default_state_path();
    save_state_to_path(state, &path)?;
    Ok(path)
}

pub fn clear_default_state() -> Result<(), String> {
    let path = default_state_path();
    if path.exists() {
        std::fs::remove_file(path).map_err(|e| e.to_string())?;
    }
    Ok(())
}

/// Section names in the same order as the Python GUI bridge.
pub const GUI_STATE_SECTION_NAMES: &[&str] = &[
    "display",
    "input_image",
    "load_raw",
    "grain",
    "preflashing",
    "halation",
    "couplers",
    "chemistry",
    "camera",
    "enlarger_diffusion",
    "camera_diffusion",
    "glare",
    "scanner",
    "input_gamut_compress",
    "output_gamut_compress",
    "special",
    "simulation",
];

/// Section names that Python's profile sync drives from the digested params.
pub const PROFILE_SYNC_SECTION_NAMES: &[&str] = &[
    "grain",
    "halation",
    "couplers",
    "chemistry",
    "glare",
    "special",
    "simulation",
    "camera",
    "preflashing",
    "enlarger_diffusion",
    "camera_diffusion",
    "scanner",
    "input_image",
];

/// Reads the flat leaf values of all input_image specs.  Used by tests.
pub fn input_image_leaf_names() -> BTreeSet<&'static str> {
    input_image_specs().iter().map(|s| s.flat_key()).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pipeline;
    use spektrafilm::image::RgbImage;

    const PYTHON_DEFAULT: &str = include_str!("../tests/fixtures/python_default_state.json");
    const PYTHON_PARAMS: &str = include_str!("../tests/fixtures/python_default_params.json");

    #[test]
    fn loads_python_default_state() {
        let state = GuiState::from_json_str(PYTHON_DEFAULT).expect("python state loads");
        assert_eq!(state.film_stock(), DEFAULT_FILM);
        assert_eq!(state.print_paper(), DEFAULT_PAPER);
        assert_eq!(
            state.get_string("input_image", "io.input_color_space"),
            "ProPhoto RGB"
        );
        assert!(!state.get_bool("input_image", "io.input_cctf_decoding"));
        assert_eq!(
            state.get_string("input_image", "settings.rgb_to_raw_method"),
            "hanatos2025"
        );
        assert_eq!(state.display_preview_max_size(), 640);
        assert!(state.gray_18_canvas());
        assert!(state.use_display_transform());
        assert!((state.white_padding() - 0.03).abs() < 1e-12);
        assert_eq!(
            state.get_f64_at("special", "film_channel_swap", 0).unwrap(),
            0.0
        );
        assert!(
            (state
                .get_f64_at("halation", "halation_strength", 0)
                .unwrap()
                - 0.08)
                .abs()
                < 1e-9
        );
        assert!(
            (state
                .get_f64_at("halation", "halation_strength", 1)
                .unwrap()
                - 0.02)
                .abs()
                < 1e-9
        );
        assert!(
            (state.get_f64("preflashing", "y_filter_neutral").unwrap() - 58.5840694289496).abs()
                < 1e-9
        );
    }

    #[test]
    fn saved_state_matches_python_fixture() {
        let expected: Value = serde_json::from_str(PYTHON_DEFAULT).unwrap();
        let actual = GuiState::from_value(expected.clone()).to_python_value();
        assert_json_subset(&actual, &expected, 1e-12);
        let factory = GuiState::factory_default().to_python_value();
        assert_json_subset(&factory, &expected, 1e-12);
    }

    #[test]
    fn python_state_round_trips() {
        let state = GuiState::from_json_str(PYTHON_DEFAULT).expect("python state loads");
        let value = state.to_python_value();
        let reloaded = GuiState::from_value(value.clone());
        let value_again = reloaded.to_python_value();
        assert_eq!(value, value_again);
    }

    #[test]
    fn factory_default_matches_python_default_core_values() {
        let state = GuiState::factory_default();
        assert_eq!(state.film_stock(), DEFAULT_FILM);
        assert_eq!(state.print_paper(), DEFAULT_PAPER);
        assert!(!state.scan_film(), "gold 200 is a negative film");
        assert_eq!(state.display_preview_max_size(), 640);
        assert!(
            (state
                .get_f64("halation", "halation_strength")
                .unwrap_or(0.0)
                - 0.0)
                .abs()
                < 1.0
        );
        assert!(
            (state
                .get_f64_at("halation", "halation_strength", 0)
                .unwrap()
                - 0.08)
                .abs()
                < 1e-6
        );
    }

    #[test]
    fn builds_runtime_params_from_state() {
        let state = GuiState::factory_default();
        let params = pipeline::build_params(&state, true, true).expect("params build");
        assert_eq!(params.film.stock(), DEFAULT_FILM);
        assert_eq!(params.print.stock(), DEFAULT_PAPER);
        assert!(params.settings.preview_mode);
        assert!(params.settings.use_enlarger_lut);
        assert!(params.settings.use_scanner_lut);
        assert_eq!(params.settings.lut_resolution, 17);
        assert_eq!(params.io.output_color_space, "sRGB");
        assert!(params.io.output_cctf_encoding);
    }

    #[test]
    fn normalizes_legacy_flat_sections() {
        let legacy = json!({
            "input_image": {
                "apply_cctf_decoding": true,
                "spectral_upsampling_method": "mallett2019",
                "input_color_space": "Adobe RGB (1998)"
            },
            "special": {
                "film_gamma_factor": 0.9,
                "film_channel_swap": [2, 1, 0]
            },
            "simulation": {
                "film_stock": "kodak_portra_400",
                "print_paper": "kodak_portra_endura",
                "print_illuminant": "TH-KG3",
                "print_exposure": 1.25,
                "output_color_space": "Display P3",
                "saving_color_space": "sRGB",
                "saving_cctf_encoding": false,
                "auto_preview": false,
                "scan_film": true
            },
            "display": {
                "preview_max_size": 320,
                "gray_18_canvas": false
            }
        });
        let state = GuiState::from_value(legacy);
        assert!(state.get_bool("input_image", "io.input_cctf_decoding"));
        assert_eq!(
            state.get_string("input_image", "settings.rgb_to_raw_method"),
            "mallett2019"
        );
        assert_eq!(
            state.get_string("input_image", "io.input_color_space"),
            "Adobe RGB (1998)"
        );
        assert!(
            (state
                .get_f64("special", "film_render.density_curve_gamma")
                .unwrap()
                - 0.9)
                .abs()
                < 1e-12
        );
        assert_eq!(
            state.get_f64_at("special", "film_channel_swap", 0),
            Some(2.0)
        );
        assert_eq!(state.film_stock(), "kodak_portra_400");
        assert_eq!(state.print_paper(), "kodak_portra_endura");
        assert!(!state.auto_preview());
        assert!(state.scan_film());
        assert_eq!(state.display_preview_max_size(), 320);
        assert!(!state.gray_18_canvas());
        assert_eq!(state.saving_color_space(), "sRGB");
        assert!(!state.saving_cctf_encoding());
    }

    #[test]
    fn default_params_match_python_mapping() {
        let expected: Value = serde_json::from_str(PYTHON_PARAMS).unwrap();
        let params = pipeline::build_params(&GuiState::factory_default(), false, true).unwrap();
        let actual = json!({
            "io": params.io,
            "camera": params.camera,
            "enlarger": params.enlarger,
            "scanner": params.scanner,
            "film_render": params.film_render,
            "print_render": params.print_render,
            "settings": params.settings,
        });
        assert_json_subset(&actual, &expected, 1e-9);
    }

    fn assert_json_subset(actual: &Value, expected: &Value, tolerance: f64) {
        match (actual, expected) {
            (Value::Object(actual), Value::Object(expected)) => {
                for (key, expected_value) in expected {
                    let actual_value = actual
                        .get(key)
                        .unwrap_or_else(|| panic!("missing key {key}"));
                    assert_json_subset(actual_value, expected_value, tolerance);
                }
            }
            (Value::Array(actual), Value::Array(expected)) => {
                assert_eq!(actual.len(), expected.len(), "array length mismatch");
                for (actual_value, expected_value) in actual.iter().zip(expected) {
                    assert_json_subset(actual_value, expected_value, tolerance);
                }
            }
            (Value::Number(actual), Value::Number(expected)) => {
                let actual = actual.as_f64().unwrap();
                let expected = expected.as_f64().unwrap();
                assert!(
                    (actual - expected).abs() <= tolerance,
                    "numeric mismatch: {actual} vs {expected}"
                );
            }
            _ => assert_eq!(actual, expected),
        }
    }

    #[test]
    fn profile_choices_are_ordered_and_filtered() {
        let films = pipeline::profile_choices(true);
        let papers = pipeline::profile_choices(false);
        assert!(!films.is_empty());
        assert!(!papers.is_empty());
        assert_eq!(films[0].value, "kodak_ektar_100");
        assert_eq!(papers[0].value, "kodak_ultra_endura");
        assert!(films.iter().any(|choice| choice.value == DEFAULT_FILM));
        assert!(papers.iter().any(|choice| choice.value == DEFAULT_PAPER));
        assert!(films.iter().all(
            |choice| choice.title.starts_with("still /") || choice.title.starts_with("cine /")
        ));
    }

    #[test]
    fn stock_specifics_flag_preserves_user_edits() {
        let mut state = GuiState::factory_default();
        state.set_number("halation", "halation_strength", 0.9, Some(0));
        let edited = pipeline::build_params(&state, false, false).expect("params build");
        assert!((edited.film_render.halation.halation_strength[0] - 0.9).abs() < 1e-12);
        let stock = pipeline::build_params(&state, false, true).expect("params build");
        assert!((stock.film_render.halation.halation_strength[0] - 0.08).abs() < 1e-12);
    }

    #[test]
    fn rotates_quarter_turns() {
        let image = RgbImage::filled(3, 2, [1.0, 0.0, 0.0]);
        let ccw = pipeline::rotate_image(&image, 1);
        assert_eq!((ccw.width, ccw.height), (2, 3));
        let cw = pipeline::rotate_image(&image, -1);
        assert_eq!((cw.width, cw.height), (2, 3));
        let twice = pipeline::rotate_image(&image, 2);
        assert_eq!((twice.width, twice.height), (3, 2));
    }
}
