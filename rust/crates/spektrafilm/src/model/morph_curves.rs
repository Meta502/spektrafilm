use crate::params::PrintCurvesMorphParams;
use crate::profile::DensityCurvesModel;

const SIGMA_FLOOR: f64 = 0.05;
const GUMBEL_LOCATION: f64 = 0.36651292058166435;
const GUMBEL_WIDTH: f64 = 0.8687311606361591;

fn normal_cdf(z: f64) -> f64 {
    0.5 * (1.0 + libm::erf(z / std::f64::consts::SQRT_2))
}

fn gumbel_matched_cdf(z: f64) -> f64 {
    (-(-(z / GUMBEL_WIDTH + GUMBEL_LOCATION)).exp()).exp()
}

fn layer_cdf(z: f64, profile_type: &str, gumbel_mix: f64) -> f64 {
    let z = if profile_type == "positive" { -z } else { z };
    let cdf = normal_cdf(z);
    if gumbel_mix > 0.0 {
        (1.0 - gumbel_mix) * cdf + gumbel_mix * gumbel_matched_cdf(z)
    } else {
        cdf
    }
}

fn evaluate_channel_density(
    log_exposure: &[f64],
    centers: &[f64],
    amplitudes: &[f64],
    sigmas: &[f64],
    profile_type: &str,
    gumbel: &[f64],
) -> Vec<f64> {
    let mut total = vec![0.0; log_exposure.len()];
    for i in 0..centers.len() {
        for (o, x) in total.iter_mut().zip(log_exposure) {
            let z = (x - centers[i]) / sigmas[i];
            *o += amplitudes[i] * layer_cdf(z, profile_type, gumbel[i]);
        }
    }
    total
}

pub fn evaluate_fitted_density(
    log_exposure: &[f64],
    model: &DensityCurvesModel,
    profile_type: &str,
) -> Vec<[f64; 3]> {
    let n = model.n_channels();
    let mut out = vec![[0.0; 3]; log_exposure.len()];
    for ch in 0..n.min(3) {
        let g = vec![0.0; model.centers[ch].len()];
        let vals = evaluate_channel_density(
            log_exposure,
            &model.centers[ch],
            &model.amplitudes[ch],
            &model.sigmas[ch],
            profile_type,
            &g,
        );
        for (o, v) in out.iter_mut().zip(vals) {
            o[ch] = v;
        }
    }
    out
}

fn speed_layer_indices(centers: &[f64]) -> (usize, usize, usize) {
    let mut order: Vec<usize> = (0..centers.len()).collect();
    order.sort_by(|a, b| {
        centers[*a]
            .partial_cmp(&centers[*b])
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let n = order.len();
    (order[0], order[n / 2], order[n - 1])
}

fn channel_gamma_factor(p: &PrintCurvesMorphParams, channel: usize) -> f64 {
    match channel {
        0 => p.gamma_factor_red,
        1 => p.gamma_factor_green,
        _ => p.gamma_factor_blue,
    }
}

fn developer_exhaustion_center_offset(
    centers: &[f64],
    amplitudes: &[f64],
    sigmas: &[f64],
    profile_type: &str,
    gumbel: &[f64],
) -> f64 {
    if gumbel.iter().all(|v| *v == 0.0) {
        return 0.0;
    }
    let zero = [0.0];
    let zeros = vec![0.0; gumbel.len()];
    let target =
        evaluate_channel_density(&zero, centers, amplitudes, sigmas, profile_type, &zeros)[0];
    let residual = |offset: f64| {
        let shifted: Vec<f64> = centers.iter().map(|c| c + offset).collect();
        evaluate_channel_density(&zero, &shifted, amplitudes, sigmas, profile_type, gumbel)[0]
            - target
    };
    let r_zero = residual(0.0);
    if r_zero.abs() <= 1e-12 {
        return 0.0;
    }
    let mut lo = -0.25;
    let mut hi = 0.25;
    let mut r_lo = residual(lo);
    let mut r_hi = residual(hi);
    for _ in 0..12 {
        if r_lo == 0.0 {
            return lo;
        }
        if r_hi == 0.0 {
            return hi;
        }
        if r_lo * r_hi < 0.0 {
            // Bisection is deterministic and reaches the same root as brentq
            // to well below the 1e-10 tolerance used by the Python code.
            let mut a = lo;
            let mut b = hi;
            let mut fa = r_lo;
            for _ in 0..80 {
                let m = 0.5 * (a + b);
                let fm = residual(m);
                if fm == 0.0 {
                    return m;
                }
                if fa * fm < 0.0 {
                    b = m;
                } else {
                    a = m;
                    fa = fm;
                }
            }
            return 0.5 * (a + b);
        }
        lo *= 2.0;
        hi *= 2.0;
        r_lo = residual(lo);
        r_hi = residual(hi);
    }
    0.0
}

fn morph_channel(
    model: &DensityCurvesModel,
    p: &PrintCurvesMorphParams,
    ch: usize,
    profile_type: &str,
) -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
    let mut centers = model.centers[ch].clone();
    let amplitudes = model.amplitudes[ch].clone();
    let mut sigmas = model.sigmas[ch].clone();
    let (i_fast, i_mid, i_slow) = speed_layer_indices(&centers);
    let cgf = channel_gamma_factor(p, ch);
    let g_fast = p.gamma_factor * cgf * p.gamma_factor_fast;
    let g_mid = p.gamma_factor * cgf * p.gamma_factor_slow;
    let g_slow = p.gamma_factor * cgf * p.gamma_factor_slow;
    sigmas[i_fast] = (sigmas[i_fast] / g_fast).max(SIGMA_FLOOR);
    centers[i_fast] /= g_fast;
    sigmas[i_mid] = (sigmas[i_mid] / g_mid).max(SIGMA_FLOOR);
    centers[i_mid] /= g_mid;
    sigmas[i_slow] = (sigmas[i_slow] / g_slow).max(SIGMA_FLOOR);
    centers[i_slow] /= g_slow;
    let gumbel = vec![p.developer_exhaustion; centers.len()];
    let offset =
        developer_exhaustion_center_offset(&centers, &amplitudes, &sigmas, profile_type, &gumbel);
    for c in &mut centers {
        *c += offset;
    }
    (centers, amplitudes, sigmas, gumbel)
}

pub fn apply_print_curves_morph(
    log_exposure: &[f64],
    model: &DensityCurvesModel,
    p: &PrintCurvesMorphParams,
    profile_type: &str,
) -> Vec<[f64; 3]> {
    if !p.active {
        return evaluate_fitted_density(log_exposure, model, profile_type);
    }
    if model.n_layers() == 0 {
        panic!("s023 morph requires a fitted density_curves_model");
    }
    for v in [
        p.gamma_factor,
        p.gamma_factor_fast,
        p.gamma_factor_slow,
        p.gamma_factor_red,
        p.gamma_factor_green,
        p.gamma_factor_blue,
    ] {
        assert!(v > 0.0, "gamma factors must be positive");
    }
    assert!(
        (0.0..=1.0).contains(&p.developer_exhaustion),
        "developer_exhaustion must be in [0, 1]"
    );
    let n = model.n_channels().min(3);
    let mut out = vec![[0.0; 3]; log_exposure.len()];
    for ch in 0..n {
        let (centers, amplitudes, sigmas, gumbel) = morph_channel(model, p, ch, profile_type);
        let vals = evaluate_channel_density(
            log_exposure,
            &centers,
            &amplitudes,
            &sigmas,
            profile_type,
            &gumbel,
        );
        for (o, v) in out.iter_mut().zip(vals) {
            o[ch] = v;
        }
    }
    out
}
