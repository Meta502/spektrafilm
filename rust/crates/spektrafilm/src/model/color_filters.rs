use crate::error::{Error, Result};
use crate::generated_data::SPECTRAL_WAVELENGTHS;

fn filter_values(name: &str) -> Result<&'static [f64; 81]> {
    crate::model::illuminants::filter_grid(name)
        .ok_or_else(|| Error::Internal(format!("missing filter data: {name}")))
}

/// CMY dichroic enlarger filter set.
pub struct DichroicFilters {
    pub filters: [[f64; 3]; 81],
}

impl DichroicFilters {
    pub fn new(brand: &str) -> Result<Self> {
        let mut filters = [[0.0; 3]; 81];
        if brand == "custom" {
            for (ch, suffix) in ["c", "m", "y"].iter().enumerate() {
                let values = filter_values(&format!("dichroics/custom/filter_{suffix}"))?;
                for i in 0..81 {
                    filters[i][ch] = values[i];
                }
            }
            return Ok(Self { filters });
        }
        for (ch, suffix) in ["c", "m", "y"].iter().enumerate() {
            let values = filter_values(&format!("dichroics/{brand}/filter_{suffix}.csv"))?;
            for i in 0..81 {
                filters[i][ch] = values[i];
            }
        }
        Ok(Self { filters })
    }

    pub fn apply(&self, illuminant: &[f64; 81], filter_transmittance: [f64; 3]) -> [f64; 81] {
        let mut out = [0.0; 81];
        for i in 0..81 {
            let mut total = 1.0;
            for c in 0..3 {
                let dimmed = 1.0 - (1.0 - self.filters[i][c]) * (1.0 - filter_transmittance[c]);
                total *= dimmed;
            }
            out[i] = illuminant[i] * total;
        }
        out
    }

    pub fn apply_cc(&self, illuminant: &[f64; 81], cc: [f64; 3]) -> [f64; 81] {
        let t = [
            10.0_f64.powf(-cc[0] / 100.0),
            10.0_f64.powf(-cc[1] / 100.0),
            10.0_f64.powf(-cc[2] / 100.0),
        ];
        self.apply(illuminant, t)
    }
}

/// Schott / lens transmission curve helper.
pub struct GenericFilter {
    pub transmittance: [f64; 81],
}

impl GenericFilter {
    pub fn new(name: &str, filter_type: &str, brand: &str) -> Result<Self> {
        let key = format!("{filter_type}/{brand}/{name}.csv");
        let t = filter_values(&key)?;
        Ok(Self { transmittance: *t })
    }

    pub fn apply(&self, illuminant: &[f64; 81], value: f64) -> [f64; 81] {
        let mut out = [0.0; 81];
        for i in 0..81 {
            out[i] = illuminant[i] * (1.0 - (1.0 - self.transmittance[i]) * value);
        }
        out
    }
}

/// UV/IR band-pass filter from the camera parameters.
pub fn compute_band_pass_filter(filter_uv: [f64; 3], filter_ir: [f64; 3]) -> [f64; 81] {
    let amp_uv = filter_uv[0].clamp(0.0, 1.0);
    let wl_uv = filter_uv[1];
    let width_uv = filter_uv[2];
    let amp_ir = filter_ir[0].clamp(0.0, 1.0);
    let wl_ir = filter_ir[1];
    let width_ir = filter_ir[2];
    let mut out = [0.0; 81];
    for (i, wl) in SPECTRAL_WAVELENGTHS.iter().enumerate() {
        let uv = 0.5 * (1.0 + libm::erf((wl - wl_uv) / width_uv));
        let ir = 0.5 * (1.0 + libm::erf((wl - wl_ir) / (-width_ir)));
        out[i] = (1.0 - amp_uv + amp_uv * uv) * (1.0 - amp_ir + amp_ir * ir);
    }
    out
}

/// Default `color_enlarger` uses the synthetic custom dichroic set.
pub fn color_enlarger(light_source: &[f64; 81], filter_cc: [f64; 3]) -> [f64; 81] {
    static CUSTOM: std::sync::OnceLock<DichroicFilters> = std::sync::OnceLock::new();
    let filters = CUSTOM.get_or_init(|| DichroicFilters::new("custom").expect("custom filters"));
    filters.apply_cc(light_source, filter_cc)
}
