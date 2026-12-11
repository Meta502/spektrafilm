//! Profile data pack I/O.
//!
//! The JSON schema is intentionally the same as the Python package's
//! `spektrafilm.profiles.io` schema, including the legacy keys that older
//! packs may still carry.  Unknown keys are ignored, missing optional keys
//! fall back to the Python dataclass defaults.

use std::collections::BTreeMap;
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::error::{Error, Result};
use crate::generated_data::PROFILE_JSON;

mod nan_serde {
    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    pub fn de_vec_f64<'de, D: Deserializer<'de>>(d: D) -> Result<Vec<f64>, D::Error> {
        let v = Option::<Vec<Option<f64>>>::deserialize(d)?.unwrap_or_default();
        Ok(v.into_iter().map(|x| x.unwrap_or(f64::NAN)).collect())
    }

    pub fn de_vec_vec_f64<'de, D: Deserializer<'de>>(d: D) -> Result<Vec<Vec<f64>>, D::Error> {
        let v = Option::<Vec<Vec<Option<f64>>>>::deserialize(d)?.unwrap_or_default();
        Ok(v.into_iter()
            .map(|row| row.into_iter().map(|x| x.unwrap_or(f64::NAN)).collect())
            .collect())
    }

    /// Colour packs store one scalar per wavelength; monochrome packs may wrap
    /// one or more development-family density values in a channel array.
    pub fn de_flat_or_single_channel_vec<'de, D: Deserializer<'de>>(
        d: D,
    ) -> Result<Vec<f64>, D::Error> {
        #[derive(Deserialize)]
        #[serde(untagged)]
        enum Values {
            Flat(Vec<Option<f64>>),
            SingleChannel(Vec<Vec<Option<f64>>>),
        }
        match Option::<Values>::deserialize(d)?.unwrap_or(Values::Flat(Vec::new())) {
            Values::Flat(values) => Ok(values
                .into_iter()
                .map(|value| value.unwrap_or(f64::NAN))
                .collect()),
            Values::SingleChannel(rows) => Ok(rows
                .into_iter()
                // Match the representative middle development selected below.
                .map(|row| {
                    let index = row.len().saturating_sub(1) / 2;
                    row.into_iter()
                        .nth(index)
                        .unwrap_or(None)
                        .unwrap_or(f64::NAN)
                })
                .collect()),
        }
    }

    pub fn de_vec_vec_vec_f64<'de, D: Deserializer<'de>>(
        d: D,
    ) -> Result<Vec<Vec<Vec<f64>>>, D::Error> {
        let v = Option::<Vec<Vec<Vec<Option<f64>>>>>::deserialize(d)?.unwrap_or_default();
        Ok(v.into_iter()
            .map(|a| {
                a.into_iter()
                    .map(|row| row.into_iter().map(|x| x.unwrap_or(f64::NAN)).collect())
                    .collect()
            })
            .collect())
    }

    pub fn ser_vec_f64<S: Serializer>(v: &Vec<f64>, s: S) -> Result<S::Ok, S::Error> {
        let out: Vec<Option<f64>> = v
            .iter()
            .map(|x| if x.is_nan() { None } else { Some(*x) })
            .collect();
        out.serialize(s)
    }

    pub fn ser_vec_vec_f64<S: Serializer>(v: &Vec<Vec<f64>>, s: S) -> Result<S::Ok, S::Error> {
        let out: Vec<Vec<Option<f64>>> = v
            .iter()
            .map(|row| {
                row.iter()
                    .map(|x| if x.is_nan() { None } else { Some(*x) })
                    .collect()
            })
            .collect();
        out.serialize(s)
    }

    pub fn ser_vec_vec_vec_f64<S: Serializer>(
        v: &Vec<Vec<Vec<f64>>>,
        s: S,
    ) -> Result<S::Ok, S::Error> {
        let out: Vec<Vec<Vec<Option<f64>>>> = v
            .iter()
            .map(|a| {
                a.iter()
                    .map(|row| {
                        row.iter()
                            .map(|x| if x.is_nan() { None } else { Some(*x) })
                            .collect()
                    })
                    .collect()
            })
            .collect();
        out.serialize(s)
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct DensityCurvesModel {
    pub model_type: String,
    #[serde(
        default,
        deserialize_with = "nan_serde::de_vec_vec_f64",
        serialize_with = "nan_serde::ser_vec_vec_f64"
    )]
    pub centers: Vec<Vec<f64>>,
    #[serde(
        default,
        deserialize_with = "nan_serde::de_vec_vec_f64",
        serialize_with = "nan_serde::ser_vec_vec_f64"
    )]
    pub amplitudes: Vec<Vec<f64>>,
    #[serde(
        default,
        deserialize_with = "nan_serde::de_vec_vec_f64",
        serialize_with = "nan_serde::ser_vec_vec_f64"
    )]
    pub sigmas: Vec<Vec<f64>>,
}

impl DensityCurvesModel {
    pub fn new() -> Self {
        Self {
            model_type: "cdfs".to_string(),
            centers: Vec::new(),
            amplitudes: Vec::new(),
            sigmas: Vec::new(),
        }
    }

    pub fn n_channels(&self) -> usize {
        self.centers.len()
    }

    pub fn n_layers(&self) -> usize {
        self.centers.first().map_or(0, Vec::len)
    }

    /// Python's `DensityCurvesModel.__post_init__` lets a mapping carry
    /// partial arrays; missing arrays become 3x0 matrices.
    pub fn normalized(mut self) -> Self {
        if self.model_type.is_empty() {
            self.model_type = "cdfs".to_string();
        }
        self
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct ProfileMetadata {
    pub version: String,
    pub copyright: String,
    pub created: String,
    pub license: String,
    pub citation: String,
    pub datasource: String,
}

impl Default for ProfileMetadata {
    fn default() -> Self {
        Self {
            version: env!("CARGO_PKG_VERSION").to_string(),
            copyright: String::new(),
            created: String::new(),
            license: String::new(),
            citation: String::new(),
            datasource: String::new(),
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct ProfileInfo {
    pub stock: Option<String>,
    pub name: Option<String>,
    #[serde(rename = "type")]
    pub kind: String,
    pub support: String,
    pub stage: String,
    #[serde(rename = "use")]
    pub use_: String,
    pub antihalation: String,
    pub target_print: Option<String>,
    pub channel_model: String,
    pub densitometer: String,
    pub log_sensitivity_density_over_min: f64,
    pub reference_illuminant: String,
    pub viewing_illuminant: String,
}

impl Default for ProfileInfo {
    fn default() -> Self {
        Self {
            stock: None,
            name: None,
            kind: "negative".to_string(),
            support: "film".to_string(),
            stage: "filming".to_string(),
            use_: "still".to_string(),
            antihalation: "weak".to_string(),
            target_print: None,
            channel_model: "color".to_string(),
            densitometer: "status_M".to_string(),
            log_sensitivity_density_over_min: 0.2,
            reference_illuminant: "D55".to_string(),
            viewing_illuminant: "D50".to_string(),
        }
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct ProfileData {
    #[serde(
        default,
        deserialize_with = "nan_serde::de_vec_f64",
        serialize_with = "nan_serde::ser_vec_f64"
    )]
    pub wavelengths: Vec<f64>,
    #[serde(
        default,
        deserialize_with = "nan_serde::de_vec_vec_f64",
        serialize_with = "nan_serde::ser_vec_vec_f64"
    )]
    pub log_sensitivity: Vec<Vec<f64>>,
    #[serde(
        default,
        deserialize_with = "nan_serde::de_vec_f64",
        serialize_with = "nan_serde::ser_vec_f64"
    )]
    pub hanatos2025_adaptation_window_params: Vec<f64>,
    #[serde(
        default,
        deserialize_with = "nan_serde::de_vec_vec_f64",
        serialize_with = "nan_serde::ser_vec_vec_f64"
    )]
    pub hanatos2025_adaptation_surface_params: Vec<Vec<f64>>,
    #[serde(
        default,
        deserialize_with = "nan_serde::de_vec_vec_f64",
        serialize_with = "nan_serde::ser_vec_vec_f64"
    )]
    pub channel_density: Vec<Vec<f64>>,
    #[serde(
        default,
        deserialize_with = "nan_serde::de_flat_or_single_channel_vec",
        serialize_with = "nan_serde::ser_vec_f64"
    )]
    pub base_density: Vec<f64>,
    #[serde(
        default,
        deserialize_with = "nan_serde::de_flat_or_single_channel_vec",
        serialize_with = "nan_serde::ser_vec_f64"
    )]
    pub midscale_neutral_density: Vec<f64>,
    #[serde(
        default,
        deserialize_with = "nan_serde::de_vec_f64",
        serialize_with = "nan_serde::ser_vec_f64"
    )]
    pub log_exposure: Vec<f64>,
    #[serde(
        default,
        deserialize_with = "nan_serde::de_vec_vec_f64",
        serialize_with = "nan_serde::ser_vec_vec_f64"
    )]
    pub density_curves: Vec<Vec<f64>>,
    /// One development time per density-curve/model column for monochrome packs.
    pub development_time: Vec<f64>,
    #[serde(
        default,
        deserialize_with = "nan_serde::de_vec_vec_vec_f64",
        serialize_with = "nan_serde::ser_vec_vec_vec_f64"
    )]
    pub density_curves_layers: Vec<Vec<Vec<f64>>>,
    pub density_curves_model: DensityCurvesModel,
}

impl ProfileData {
    pub fn n_channels(&self) -> usize {
        self.log_sensitivity.first().map_or(0, Vec::len)
    }

    pub fn density_channels(&self) -> usize {
        self.density_curves.first().map_or(0, Vec::len)
    }

    pub fn density_rows(&self) -> usize {
        self.density_curves.len()
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct Profile {
    pub metadata: ProfileMetadata,
    pub info: ProfileInfo,
    pub data: ProfileData,
}

impl Profile {
    pub fn stock(&self) -> &str {
        self.info.stock.as_deref().unwrap_or("")
    }

    pub fn is_positive(&self) -> bool {
        self.info.kind == "positive"
    }
    pub fn is_negative(&self) -> bool {
        self.info.kind == "negative"
    }
    pub fn is_paper(&self) -> bool {
        self.info.support == "paper"
    }
    pub fn is_film(&self) -> bool {
        self.info.support == "film"
    }
    pub fn is_color(&self) -> bool {
        self.info.channel_model == "color"
    }
    pub fn is_bw(&self) -> bool {
        self.info.channel_model == "bw"
    }
    pub fn is_filming(&self) -> bool {
        self.info.stage == "filming"
    }
    pub fn is_printing(&self) -> bool {
        self.info.stage == "printing"
    }
    pub fn is_still(&self) -> bool {
        self.info.use_ == "still"
    }
    pub fn is_cine(&self) -> bool {
        self.info.use_ == "cine"
    }

    /// `profile.info.type` uses the Python attribute name `type`; `kind`
    /// exists in Rust because `type` is a keyword.  The serde rename keeps
    /// the wire format identical.
    pub fn profile_type(&self) -> &str {
        &self.info.kind
    }

    pub fn validate(&self, stock: &str) -> Result<()> {
        let info = &self.info;
        for (name, value, allowed) in [
            (
                "type",
                info.kind.as_str(),
                ["negative", "positive"].as_slice(),
            ),
            (
                "support",
                info.support.as_str(),
                ["film", "paper"].as_slice(),
            ),
            (
                "stage",
                info.stage.as_str(),
                ["filming", "printing"].as_slice(),
            ),
            ("use", info.use_.as_str(), ["still", "cine"].as_slice()),
            (
                "antihalation",
                info.antihalation.as_str(),
                ["strong", "weak", "no"].as_slice(),
            ),
            (
                "channel_model",
                info.channel_model.as_str(),
                ["color", "bw"].as_slice(),
            ),
        ] {
            if !allowed.contains(&value) {
                return Err(Error::InvalidProfile(format!(
                    "Invalid profile '{stock}': unsupported {name}={value:?}"
                )));
            }
        }

        let data = &self.data;
        let n = data.wavelengths.len();
        let ch = data.n_channels();
        let rows = data.density_rows();
        let valid = ch == 3
            && n > 0
            && data.log_sensitivity.len() == n
            && data.density_curves.len() == data.log_exposure.len()
            && data.density_channels() == 3
            && data.channel_density.len() == n
            && data.channel_density.iter().all(|r| r.len() == 3)
            && data.base_density.len() == n
            && (data.midscale_neutral_density.len() == n
                || (self.is_bw() && data.midscale_neutral_density.is_empty()))
            && rows != 0;
        if !valid {
            return Err(Error::InvalidProfile(format!("Invalid profile '{stock}'")));
        }
        Ok(())
    }
}

/// One bundled profile as the recipe picker lists it.
///
/// The wire shape is frozen: the Android picker reads `slug`, `name`, `stage`,
/// `type`, `use` and `targetPrint`. `is_positive` rides along in-process so
/// callers can apply the scan-film law without reloading the profile.
#[derive(Clone, Debug, Serialize)]
pub struct CatalogEntry {
    pub slug: String,
    #[serde(rename = "name")]
    pub display_name: String,
    pub stage: String,
    #[serde(rename = "type")]
    pub kind: String,
    #[serde(rename = "use")]
    pub use_: String,
    #[serde(rename = "targetPrint")]
    pub target_print: Option<String>,
    #[serde(skip)]
    pub is_positive: bool,
}

impl CatalogEntry {
    fn from_profile(slug: &str, profile: &Profile) -> Self {
        let info = &profile.info;
        Self {
            slug: slug.to_string(),
            display_name: info.name.clone().unwrap_or_else(|| slug.to_string()),
            stage: info.stage.clone(),
            kind: info.kind.clone(),
            use_: info.use_.clone(),
            target_print: info.target_print.clone(),
            is_positive: profile.is_positive(),
        }
    }
}

/// Bundled profiles split into the filming and printing stages.
#[derive(Clone, Debug, Default, Serialize)]
pub struct ProfileCatalog {
    pub films: Vec<CatalogEntry>,
    pub prints: Vec<CatalogEntry>,
}

/// Classify every bundled profile by its pipeline stage.
pub fn profiles_catalog() -> ProfileCatalog {
    let mut catalog = ProfileCatalog::default();
    for slug in list_profiles() {
        let Ok(profile) = load_profile(&slug) else {
            continue;
        };
        let entry = CatalogEntry::from_profile(&slug, &profile);
        match entry.stage.as_str() {
            "filming" => catalog.films.push(entry),
            "printing" => catalog.prints.push(entry),
            _ => {}
        }
    }
    catalog
}

/// Load a bundled profile by stock slug.
pub fn load_profile(stock: &str) -> Result<Profile> {
    let text = PROFILE_JSON
        .iter()
        .find_map(|(name, text)| (*name == stock).then_some(*text))
        .ok_or_else(|| Error::UnknownProfile(stock.to_string()))?;
    load_profile_from_str(text, stock)
}

fn repeat_channels<T: Clone>(rows: &mut [Vec<T>]) {
    for row in rows {
        if row.len() == 1 {
            let value = row[0].clone();
            row.extend([value.clone(), value]);
        }
    }
}

fn repeat_model_channels<T: Clone>(values: &mut Vec<T>) {
    if values.len() == 1 {
        let value = values[0].clone();
        values.extend([value.clone(), value]);
    }
}

/// Convert a single-channel photographic profile to the three-channel tensors
/// used by the Rust runtime. Repeated channels are mathematically neutral and
/// preserve the source profile; no saturation or colour-look approximation is
/// introduced. Development-family packs use upstream's default representative
/// middle development when no explicit time is selected.
fn normalize_monochrome_profile(profile: &mut Profile) {
    if !profile.is_bw() {
        return;
    }
    let data = &mut profile.data;
    let single_channel_density = data
        .channel_density
        .first()
        .is_some_and(|row| row.len() == 1);
    // Current experimental defaults use the representative middle development
    // when no explicit development time is selected: floor((N - 1) / 2).
    let development_index = (data.development_time.len().saturating_sub(1)) / 2;

    for row in &mut data.density_curves {
        if row.len() > 1 {
            let selected = row[development_index.min(row.len() - 1)];
            *row = vec![selected];
        }
    }
    for row in &mut data.density_curves_layers {
        for layer in row {
            if layer.len() > 1 {
                let selected = layer[development_index.min(layer.len() - 1)];
                *layer = vec![selected];
            }
        }
    }
    let model = &mut data.density_curves_model;
    let selects_development_family =
        model.centers.len() > 1 && model.centers.len() == data.development_time.len();
    if selects_development_family {
        model.centers = vec![model.centers[development_index].clone()];
        model.amplitudes = vec![model.amplitudes[development_index].clone()];
        model.sigmas = vec![model.sigmas[development_index].clone()];
    }

    repeat_channels(&mut data.log_sensitivity);
    repeat_channels(&mut data.channel_density);
    if single_channel_density {
        // Optical density adds across CMY. Three duplicated channels must sum
        // to the original one-channel spectrum, not triple it. On serialized
        // round-trips the source is already three-channel, so scale only once.
        for row in &mut data.channel_density {
            for value in row {
                *value /= 3.0;
            }
        }
    }
    repeat_channels(&mut data.density_curves);
    for row in &mut data.density_curves_layers {
        for layer in row {
            if layer.len() == 1 {
                let value = layer[0];
                layer.extend([value, value]);
            }
        }
    }
    repeat_model_channels(&mut data.density_curves_model.centers);
    repeat_model_channels(&mut data.density_curves_model.amplitudes);
    repeat_model_channels(&mut data.density_curves_model.sigmas);
}

pub fn load_profile_from_str(text: &str, stock: &str) -> Result<Profile> {
    let profile: Profile = serde_json::from_str(text)?;
    let mut profile = Profile {
        data: ProfileData {
            density_curves_model: profile.data.density_curves_model.normalized(),
            ..profile.data
        },
        ..profile
    };
    normalize_monochrome_profile(&mut profile);
    profile.validate(stock)?;
    Ok(profile)
}

/// Load a profile from an arbitrary path.  This is the entry point for
/// external data packs produced for the Python implementation.
pub fn load_profile_path(path: impl AsRef<Path>) -> Result<Profile> {
    let path = path.as_ref();
    let text = std::fs::read_to_string(path)?;
    let stock = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("<external>");
    load_profile_from_str(&text, stock)
}

/// Load `<dir>/<stock>.json`, matching the Python package's profile layout.
pub fn load_profile_from_dir(dir: impl AsRef<Path>, stock: &str) -> Result<Profile> {
    load_profile_path(dir.as_ref().join(format!("{stock}.json")))
}

/// Sorted profile slugs in an external data-pack directory.
pub fn list_profiles_in_dir(dir: impl AsRef<Path>) -> Result<Vec<String>> {
    let mut out = Vec::new();
    for entry in std::fs::read_dir(dir)? {
        let entry = entry?;
        let path = entry.path();
        if path.extension().and_then(|s| s.to_str()) == Some("json") {
            if let Some(stem) = path.file_stem().and_then(|s| s.to_str()) {
                out.push(stem.to_string());
            }
        }
    }
    out.sort();
    Ok(out)
}

/// Sorted slugs of all bundled profiles.
pub fn list_profiles() -> Vec<String> {
    let mut out: Vec<String> = PROFILE_JSON.iter().map(|(n, _)| (*n).to_string()).collect();
    out.sort();
    out
}

/// Sorted (slug -> JSON path) map of bundled profiles, matching the Python
/// `list_profiles` helper's ordering.
pub fn bundled_profiles() -> BTreeMap<String, &'static str> {
    PROFILE_JSON
        .iter()
        .map(|(name, text)| ((*name).to_string(), *text))
        .collect()
}
