use crate::error::{Error, Result};
use crate::generated_data::{FILTER_GRIDS, ILLUMINANTS, SPECTRAL_WAVELENGTHS};

const C1: f64 = 3.741771e-16;
const C2: f64 = 0.014388;

#[inline]
pub fn track_spectrum() -> &'static [f64; 81] {
    &SPECTRAL_WAVELENGTHS
}

pub fn blackbody_spectrum(temperature: f64) -> [f64; 81] {
    let mut out = [0.0; 81];
    for (i, wl_nm) in SPECTRAL_WAVELENGTHS.iter().enumerate() {
        let l = wl_nm * 1e-9;
        let d = 1.0 / ((C2 / (l * temperature)).exp() - 1.0);
        out[i] = (C1 * l.powi(-5) / std::f64::consts::PI) * d;
    }
    out
}

pub fn filter_grid(name: &str) -> Option<&'static [f64; 81]> {
    FILTER_GRIDS
        .iter()
        .find(|(n, _)| *n == name)
        .map(|(_, v)| v)
}

fn normalize(values: &mut [f64; 81]) {
    let mean = values.iter().sum::<f64>() / values.len() as f64;
    if mean != 0.0 {
        for v in values.iter_mut() {
            *v /= mean;
        }
    }
}

/// Mirror of `spektrafilm.model.illuminants.standard_illuminant`.
pub fn standard_illuminant(name: &str) -> Result<[f64; 81]> {
    if let Some(rest) = name.strip_prefix("BB") {
        let t = rest.parse::<f64>().map_err(|_| {
            Error::InvalidParameter(format!("invalid blackbody illuminant {name:?}"))
        })?;
        let mut values = blackbody_spectrum(t);
        normalize(&mut values);
        return Ok(values);
    }
    match name {
        "TH-KG3" | "TH-KG3-L" => {
            let mut values = blackbody_spectrum(3400.0);
            let kg3 = filter_grid("heat_absorbing/schott/KG3.csv")
                .ok_or_else(|| Error::Internal("missing KG3 filter data".to_string()))?;
            for i in 0..81 {
                values[i] *= kg3[i];
            }
            if name == "TH-KG3-L" {
                let lens = filter_grid("lens_transmission/canon/canon_24_f28_is.csv")
                    .ok_or_else(|| Error::Internal("missing lens filter data".to_string()))?;
                for i in 0..81 {
                    values[i] *= lens[i];
                }
            }
            normalize(&mut values);
            Ok(values)
        }
        _ => ILLUMINANTS
            .iter()
            .find(|(n, _)| *n == name)
            .map(|(_, v)| *v)
            .ok_or_else(|| Error::InvalidParameter(format!("unknown illuminant {name:?}"))),
    }
}

/// `colour.SpectralDistribution.__getitem__` style access is just the array.
pub fn illuminant_values(name: &str) -> Result<[f64; 81]> {
    standard_illuminant(name)
}
