//! Input/output gamut compression, mirroring
//! `spektrafilm.utils.gamut_compression`.

use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};

use crate::color::cam16::Cam16Context;
use crate::color::jzazbz::{jzazbz_to_xyz, xyz_to_jzazbz};
use crate::color::oklab::{oklab_to_xyz, xyz_to_oklab};
use crate::color::{
    find_rgb_space, mat_vec, rgb_to_xyz, spectral_locus_xy, xy_to_xyz, xyz_to_rgb, xyz_to_xy, Vec3,
};
use crate::error::{Error, Result};
use crate::image::RgbImage;
use crate::params::{InputGamutCompressSpec, OutputGamutCompressSpec};
use crate::util::spectral_upsampling::{quad2tri, tri2quad};

#[inline]
pub fn reinhard_knee(d: f64, threshold: f64, limit: f64, power: f64) -> f64 {
    if d > threshold {
        let scale = limit - threshold;
        let x = (d - threshold) / scale;
        threshold + scale * x / (1.0 + x.powf(power)).powf(1.0 / power)
    } else {
        d
    }
}

fn ray_polygon_distance(origin: [f64; 2], dir: [f64; 2], polygon: &[[f64; 2]]) -> f64 {
    let mut t_min = f64::INFINITY;
    for k in 0..polygon.len() - 1 {
        let a = polygon[k];
        let b = polygon[k + 1];
        let ex = b[0] - a[0];
        let ey = b[1] - a[1];
        let dx = dir[0];
        let dy = dir[1];
        let denom = dx * ey - dy * ex;
        if denom.abs() <= 1e-12 {
            continue;
        }
        let ox = origin[0] - a[0];
        let oy = origin[1] - a[1];
        let t = (-ox * ey + oy * ex) / denom;
        let s = (-ox * dy + oy * dx) / denom;
        if t > 1e-9 && (0.0..=1.0).contains(&s) && t < t_min {
            t_min = t;
        }
    }
    t_min
}

pub fn compress_xy_radial(
    xy: [f64; 2],
    white: [f64; 2],
    threshold: f64,
    limit: f64,
    power: f64,
    locus: &[[f64; 2]],
) -> [f64; 2] {
    let delta = [xy[0] - white[0], xy[1] - white[1]];
    let dist = (delta[0] * delta[0] + delta[1] * delta[1]).sqrt();
    if dist < 1e-9 {
        return xy;
    }
    let direction = [delta[0] / dist, delta[1] / dist];
    let boundary = ray_polygon_distance(white, direction, locus).max(1e-12);
    let d_norm = dist / boundary;
    let d_comp = reinhard_knee(d_norm, threshold, limit, power);
    [
        white[0] + direction[0] * d_comp * boundary,
        white[1] + direction[1] * d_comp * boundary,
    ]
}

fn point_in_polygon(p: [f64; 2], polygon: &[[f64; 2]]) -> bool {
    let mut inside = false;
    let mut j = polygon.len() - 1;
    for i in 0..polygon.len() {
        let pi = polygon[i];
        let pj = polygon[j];
        if ((pi[1] > p[1]) != (pj[1] > p[1]))
            && (p[0] < (pj[0] - pi[0]) * (p[1] - pi[1]) / (pj[1] - pi[1] + 1e-30) + pi[0])
        {
            inside = !inside;
        }
        j = i;
    }
    inside
}

// ---------------------------------------------------------------------------
// Oklch C_max tables
// ---------------------------------------------------------------------------

const TABLE_N_L: usize = 64;
const TABLE_N_H: usize = 720;
const TABLE_N_BISECT: usize = 18;

struct CMaxTable {
    l_grid: Vec<f64>,
    h_grid: Vec<f64>,
    table: Vec<f64>,
}

fn build_oklch_locus_table(locus: &[[f64; 2]]) -> CMaxTable {
    let n_l = TABLE_N_L;
    let n_h = TABLE_N_H;
    let l_grid: Vec<f64> = (0..n_l)
        .map(|i| 0.05 + (1.0 - 0.05) * i as f64 / (n_l - 1) as f64)
        .collect();
    let h_grid: Vec<f64> = (0..n_h)
        .map(|i| -std::f64::consts::PI + 2.0 * std::f64::consts::PI * i as f64 / n_h as f64)
        .collect();
    let mut lo = vec![0.0; n_l * n_h];
    let mut hi = vec![0.5; n_l * n_h];
    for _ in 0..TABLE_N_BISECT {
        for li in 0..n_l {
            for hi_ in 0..n_h {
                let idx = li * n_h + hi_;
                let mid = 0.5 * (lo[idx] + hi[idx]);
                let a = mid * h_grid[hi_].cos();
                let b = mid * h_grid[hi_].sin();
                let xyz = oklab_to_xyz([l_grid[li], a, b]);
                let xy = xyz_to_xy(xyz);
                if point_in_polygon(xy, locus) {
                    lo[idx] = mid;
                } else {
                    hi[idx] = mid;
                }
            }
        }
    }
    CMaxTable {
        l_grid,
        h_grid,
        table: lo,
    }
}

fn oklch_locus_table(locus: &[[f64; 2]]) -> std::sync::Arc<CMaxTable> {
    static TABLES: OnceLock<Mutex<HashMap<usize, std::sync::Arc<CMaxTable>>>> = OnceLock::new();
    let map = TABLES.get_or_init(|| Mutex::new(HashMap::new()));
    let key = locus.as_ptr() as usize;
    let mut guard = map.lock().unwrap();
    if let Some(t) = guard.get(&key) {
        return t.clone();
    }
    let table = std::sync::Arc::new(build_oklch_locus_table(locus));
    guard.insert(key, table.clone());
    table
}

fn cmax_lookup(l: f64, h: f64, t: &CMaxTable) -> f64 {
    let l = l.clamp(t.l_grid[0], t.l_grid[t.l_grid.len() - 1]);
    let h_step = t.h_grid[1] - t.h_grid[0];
    let h_idx = (h - t.h_grid[0]) / h_step;
    let h_floor = h_idx.floor();
    let h_lo = (h_floor as isize).rem_euclid(t.h_grid.len() as isize) as usize;
    let h_hi = (h_lo + 1) % t.h_grid.len();
    let h_frac = h_idx - h_floor;
    let l_idx = (l - t.l_grid[0]) / (t.l_grid[t.l_grid.len() - 1] - t.l_grid[0])
        * (t.l_grid.len() - 1) as f64;
    let l_lo = (l_idx.floor() as isize).clamp(0, t.l_grid.len() as isize - 2) as usize;
    let l_hi = l_lo + 1;
    let l_frac = l_idx - l_lo as f64;
    let v00 = t.table[l_lo * t.h_grid.len() + h_lo];
    let v01 = t.table[l_lo * t.h_grid.len() + h_hi];
    let v10 = t.table[l_hi * t.h_grid.len() + h_lo];
    let v11 = t.table[l_hi * t.h_grid.len() + h_hi];
    v00 * (1.0 - l_frac) * (1.0 - h_frac)
        + v01 * (1.0 - l_frac) * h_frac
        + v10 * l_frac * (1.0 - h_frac)
        + v11 * l_frac * h_frac
}

fn compress_oklch_input(
    xy: [f64; 2],
    threshold: f64,
    limit: f64,
    power: f64,
    locus: &[[f64; 2]],
) -> [f64; 2] {
    let table = oklch_locus_table(locus);
    let xyz = xy_to_xyz(xy);
    let lab = xyz_to_oklab(xyz);
    let l = lab[0];
    let a = lab[1];
    let b = lab[2];
    let c = (a * a + b * b).sqrt();
    let h = b.atan2(a);
    let cmax = cmax_lookup(l, h, &table).max(1e-9);
    let dn = c / cmax;
    let dc = reinhard_knee(dn, threshold, limit, power);
    let cnew = dc * cmax;
    let lab_new = [l, cnew * h.cos(), cnew * h.sin()];
    xyz_to_xy(oklab_to_xyz(lab_new))
}

pub fn compress_xy(
    xy: [f64; 2],
    white: [f64; 2],
    spec: &InputGamutCompressSpec,
    locus: Option<&[[f64; 2]]>,
) -> Result<[f64; 2]> {
    if !spec.active {
        return Ok(xy);
    }
    let fallback;
    let locus = match locus {
        Some(l) => l,
        None => {
            fallback = spectral_locus_xy();
            &fallback
        }
    };
    let [t, l, p] = spec.knee;
    match spec.algorithm.as_str() {
        "xy" => Ok(compress_xy_radial(xy, white, t, l, p, locus)),
        "oklch" => Ok(compress_oklch_input(xy, t, l, p, locus)),
        other => Err(Error::InvalidParameter(format!(
            "unknown input algorithm {other:?}"
        ))),
    }
}

// ---------------------------------------------------------------------------
// Output-side
// ---------------------------------------------------------------------------

fn output_whitepoint_xyz(output_color_space: &str) -> Result<Vec3> {
    let cs = find_rgb_space(output_color_space)?;
    Ok(xy_to_xyz(cs.whitepoint))
}

fn build_output_table(kind: &str, output_color_space: &str) -> Result<CMaxTable> {
    let (l_min, l_max, chroma_upper) = match kind {
        "oklch" => (0.02, 1.0, 0.5),
        "oklrab" => (0.02, 1.0, 0.5),
        "jzazbz" => (0.002, 0.18, 0.3),
        "cam16ucs" => (1.0, 110.0, 150.0),
        _ => {
            return Err(Error::InvalidParameter(format!(
                "unknown perceptual space {kind:?}"
            )))
        }
    };
    let n_l = TABLE_N_L;
    let n_h = TABLE_N_H;
    let l_grid: Vec<f64> = (0..n_l)
        .map(|i| l_min + (l_max - l_min) * i as f64 / (n_l - 1) as f64)
        .collect();
    let h_grid: Vec<f64> = (0..n_h)
        .map(|i| -std::f64::consts::PI + 2.0 * std::f64::consts::PI * i as f64 / n_h as f64)
        .collect();
    let cs = find_rgb_space(output_color_space)?;
    let white = cs.whitepoint;
    let cam_ctx = if kind == "cam16ucs" {
        Some(Cam16Context::new(
            output_whitepoint_xyz(output_color_space)?,
            64.0,
            20.0,
        ))
    } else {
        None
    };
    let mut lo = vec![0.0; n_l * n_h];
    let mut hi = vec![chroma_upper; n_l * n_h];
    for _ in 0..TABLE_N_BISECT {
        for li in 0..n_l {
            for hi_ in 0..n_h {
                let idx = li * n_h + hi_;
                let mid = 0.5 * (lo[idx] + hi[idx]);
                let a = mid * h_grid[hi_].cos();
                let b = mid * h_grid[hi_].sin();
                let lab = [l_grid[li], a, b];
                let xyz_unit: Vec3 = match kind {
                    "oklch" => oklab_to_xyz(lab),
                    "oklrab" => {
                        let lr = lab[0];
                        let l = oklrab_lr_to_oklab(lr);
                        oklab_to_xyz([l, lab[1], lab[2]])
                    }
                    "jzazbz" => {
                        let xyz = jzazbz_to_xyz(lab);
                        [xyz[0] / 100.0, xyz[1] / 100.0, xyz[2] / 100.0]
                    }
                    "cam16ucs" => cam_ctx.as_ref().unwrap().ucs_to_xyz(lab),
                    _ => unreachable!(),
                };
                let rgb = xyz_to_rgb(xyz_unit, cs, Some(white), Some("CAT02"))?;
                let in_gamut = rgb.iter().all(|v| *v >= -1e-6 && *v <= 1.0 + 1e-6);
                if in_gamut {
                    lo[idx] = mid;
                } else {
                    hi[idx] = mid;
                }
            }
        }
    }
    Ok(CMaxTable {
        l_grid,
        h_grid,
        table: lo,
    })
}

static OUTPUT_TABLES: OnceLock<Mutex<HashMap<(String, String), std::sync::Arc<CMaxTable>>>> =
    OnceLock::new();

fn output_table(kind: &str, space: &str) -> Result<std::sync::Arc<CMaxTable>> {
    let map = OUTPUT_TABLES.get_or_init(|| Mutex::new(HashMap::new()));
    let key = (kind.to_string(), space.to_string());
    let mut guard = map.lock().unwrap();
    if let Some(t) = guard.get(&key) {
        return Ok(t.clone());
    }
    let table = std::sync::Arc::new(build_output_table(kind, space)?);
    guard.insert(key, table.clone());
    Ok(table)
}

const OKLRAB_K1: f64 = 0.206;
const OKLRAB_K2: f64 = 0.03;
const OKLRAB_K3: f64 = (1.0 + OKLRAB_K1) / (1.0 + OKLRAB_K2);

fn oklab_l_to_oklrab_lr(l: f64) -> f64 {
    let t = OKLRAB_K3 * l - OKLRAB_K1;
    0.5 * (t + (t * t + 4.0 * OKLRAB_K2 * OKLRAB_K3 * l).sqrt())
}

fn oklrab_lr_to_oklab(lr: f64) -> f64 {
    (lr * (lr + OKLRAB_K1)) / (OKLRAB_K3 * (lr + OKLRAB_K2))
}

fn compress_lightness(l: f64, params: [f64; 3], l_white: f64) -> f64 {
    let [t, lim, p] = params;
    let ln = l / l_white;
    reinhard_knee(ln, t, lim, p) * l_white
}

fn jzazbz_white_jz(space: &str) -> Result<f64> {
    let xyz = output_whitepoint_xyz(space)?;
    Ok(xyz_to_jzazbz([xyz[0] * 100.0, xyz[1] * 100.0, xyz[2] * 100.0])[0])
}

fn cam16_white_jp(space: &str) -> Result<f64> {
    let xyz = output_whitepoint_xyz(space)?;
    let ctx = Cam16Context::new(xyz, 64.0, 20.0);
    Ok(ctx.xyz_to_ucs(xyz)[0])
}

/// A per-image output gamut compressor.  All colour spaces, C_max tables and
/// CAM16 contexts are resolved once; the per-pixel path only does the actual
/// colour arithmetic.
enum OutputCompressor {
    Aces {
        threshold: f64,
        limit: f64,
        power: f64,
    },
    Oklch {
        space: &'static crate::generated_data::RgbSpace,
        table: std::sync::Arc<CMaxTable>,
        knee: [f64; 3],
        lightness: Option<[f64; 3]>,
    },
    Oklrab {
        space: &'static crate::generated_data::RgbSpace,
        table: std::sync::Arc<CMaxTable>,
        knee: [f64; 3],
        lightness: Option<[f64; 3]>,
    },
    Jzazbz {
        space: &'static crate::generated_data::RgbSpace,
        table: std::sync::Arc<CMaxTable>,
        jz_white: f64,
        knee: [f64; 3],
        lightness: Option<[f64; 3]>,
    },
    Cam16ucs {
        space: &'static crate::generated_data::RgbSpace,
        context: Cam16Context,
        table: std::sync::Arc<CMaxTable>,
        jp_white: f64,
        knee: [f64; 3],
        lightness: Option<[f64; 3]>,
    },
}

impl OutputCompressor {
    fn new(spec: &OutputGamutCompressSpec, output_color_space: &str) -> Result<Self> {
        let space = find_rgb_space(output_color_space)?;
        let [threshold, limit, power] = spec.knee;
        Ok(match spec.algorithm.as_str() {
            "aces_rgc" => Self::Aces {
                threshold,
                limit,
                power,
            },
            "oklch" => Self::Oklch {
                space,
                table: output_table("oklch", output_color_space)?,
                knee: spec.knee,
                lightness: spec.lightness_compression,
            },
            "oklrab" => Self::Oklrab {
                space,
                table: output_table("oklrab", output_color_space)?,
                knee: spec.knee,
                lightness: spec.lightness_compression,
            },
            "jzazbz" => Self::Jzazbz {
                space,
                table: output_table("jzazbz", output_color_space)?,
                jz_white: jzazbz_white_jz(output_color_space)?,
                knee: spec.knee,
                lightness: spec.lightness_compression,
            },
            "cam16ucs" => {
                let white = output_whitepoint_xyz(output_color_space)?;
                let context = Cam16Context::new(white, 64.0, 20.0);
                let jp_white = context.xyz_to_ucs(white)[0];
                Self::Cam16ucs {
                    space,
                    context,
                    table: output_table("cam16ucs", output_color_space)?,
                    jp_white,
                    knee: spec.knee,
                    lightness: spec.lightness_compression,
                }
            }
            other => {
                return Err(Error::InvalidParameter(format!(
                    "unknown output algorithm {other:?}"
                )))
            }
        })
    }

    #[inline]
    fn apply(&self, rgb: Vec3) -> Vec3 {
        match self {
            Self::Aces {
                threshold,
                limit,
                power,
            } => compress_rgb_aces_rgc(rgb, *threshold, *limit, *power),
            Self::Oklch {
                space,
                table,
                knee,
                lightness,
            } => {
                let xyz = mat_vec(&space.matrix_rgb_to_xyz, &rgb);
                let lab = xyz_to_oklab(xyz);
                let mut l = lab[0];
                let a = lab[1];
                let b = lab[2];
                if let Some(lp) = lightness {
                    l = compress_lightness(l, *lp, 1.0);
                }
                let c = (a * a + b * b).sqrt();
                let h = b.atan2(a);
                let cmax = cmax_lookup(l, h, table).max(1e-9);
                let dc = reinhard_knee(c / cmax, knee[0], knee[1], knee[2]);
                let cnew = dc * cmax;
                let lab_new = [l, cnew * h.cos(), cnew * h.sin()];
                mat_vec(&space.matrix_xyz_to_rgb, &oklab_to_xyz(lab_new))
            }
            Self::Oklrab {
                space,
                table,
                knee,
                lightness,
            } => {
                let xyz = mat_vec(&space.matrix_rgb_to_xyz, &rgb);
                let lab = xyz_to_oklab(xyz);
                let mut l = lab[0];
                let a = lab[1];
                let b = lab[2];
                if let Some(lp) = lightness {
                    l = compress_lightness(l, *lp, 1.0);
                }
                let lr = oklab_l_to_oklrab_lr(l);
                let c = (a * a + b * b).sqrt();
                let h = b.atan2(a);
                let cmax = cmax_lookup(lr, h, table).max(1e-9);
                let dc = reinhard_knee(c / cmax, knee[0], knee[1], knee[2]);
                let cnew = dc * cmax;
                let lab_new = [l, cnew * h.cos(), cnew * h.sin()];
                mat_vec(&space.matrix_xyz_to_rgb, &oklab_to_xyz(lab_new))
            }
            Self::Jzazbz {
                space,
                table,
                jz_white,
                knee,
                lightness,
            } => {
                let xyz = mat_vec(&space.matrix_rgb_to_xyz, &rgb);
                let jab = xyz_to_jzazbz([xyz[0] * 100.0, xyz[1] * 100.0, xyz[2] * 100.0]);
                let mut jz = jab[0];
                let az = jab[1];
                let bz = jab[2];
                if let Some(lp) = lightness {
                    jz = compress_lightness(jz, *lp, *jz_white);
                }
                let cz = (az * az + bz * bz).sqrt();
                let hz = bz.atan2(az);
                let cmax = cmax_lookup(jz, hz, table).max(1e-9);
                let dc = reinhard_knee(cz / cmax, knee[0], knee[1], knee[2]);
                let cnew = dc * cmax;
                let jab_new = [jz, cnew * hz.cos(), cnew * hz.sin()];
                let xyz_new = jzazbz_to_xyz(jab_new);
                mat_vec(
                    &space.matrix_xyz_to_rgb,
                    &[xyz_new[0] / 100.0, xyz_new[1] / 100.0, xyz_new[2] / 100.0],
                )
            }
            Self::Cam16ucs {
                space,
                context,
                table,
                jp_white,
                knee,
                lightness,
            } => {
                let xyz = mat_vec(&space.matrix_rgb_to_xyz, &rgb);
                let jab = context.xyz_to_ucs(xyz);
                let mut jp = jab[0];
                let ap = jab[1];
                let bp = jab[2];
                if let Some(lp) = lightness {
                    jp = compress_lightness(jp, *lp, *jp_white);
                }
                let cp = (ap * ap + bp * bp).sqrt();
                let hp = bp.atan2(ap);
                let cmax = cmax_lookup(jp, hp, table).max(1e-9);
                let dc = reinhard_knee(cp / cmax, knee[0], knee[1], knee[2]);
                let cnew = dc * cmax;
                let jab_new = [jp, cnew * hp.cos(), cnew * hp.sin()];
                mat_vec(&space.matrix_xyz_to_rgb, &context.ucs_to_xyz(jab_new))
            }
        }
    }
}

pub fn compress_rgb_aces_rgc(rgb: Vec3, threshold: f64, limit: f64, power: f64) -> Vec3 {
    let ach = rgb[0].max(rgb[1]).max(rgb[2]);
    if ach <= 1e-12 {
        return rgb;
    }
    let mut out = [0.0; 3];
    for c in 0..3 {
        let d = (ach - rgb[c]) / ach;
        let dc = reinhard_knee(d, threshold, limit, power);
        out[c] = ach * (1.0 - dc);
    }
    out
}

pub fn compress_rgb_oklch(
    rgb: Vec3,
    space: &str,
    knee: [f64; 3],
    lightness: Option<[f64; 3]>,
) -> Result<Vec3> {
    let cs = find_rgb_space(space)?;
    let xyz = rgb_to_xyz(rgb, cs, Some(cs.whitepoint), Some("CAT02"))?;
    let lab = xyz_to_oklab(xyz);
    let mut l = lab[0];
    let a = lab[1];
    let b = lab[2];
    if let Some(lp) = lightness {
        l = compress_lightness(l, lp, 1.0);
    }
    let c = (a * a + b * b).sqrt();
    let h = b.atan2(a);
    let table = output_table("oklch", space)?;
    let cmax = cmax_lookup(l, h, &table).max(1e-9);
    let dc = reinhard_knee(c / cmax, knee[0], knee[1], knee[2]);
    let cnew = dc * cmax;
    let lab_new = [l, cnew * h.cos(), cnew * h.sin()];
    xyz_to_rgb(
        oklab_to_xyz(lab_new),
        cs,
        Some(cs.whitepoint),
        Some("CAT02"),
    )
}

pub fn compress_rgb_oklrab(
    rgb: Vec3,
    space: &str,
    knee: [f64; 3],
    lightness: Option<[f64; 3]>,
) -> Result<Vec3> {
    let cs = find_rgb_space(space)?;
    let xyz = rgb_to_xyz(rgb, cs, Some(cs.whitepoint), Some("CAT02"))?;
    let lab = xyz_to_oklab(xyz);
    let mut l = lab[0];
    let a = lab[1];
    let b = lab[2];
    if let Some(lp) = lightness {
        l = compress_lightness(l, lp, 1.0);
    }
    let lr = oklab_l_to_oklrab_lr(l);
    let c = (a * a + b * b).sqrt();
    let h = b.atan2(a);
    let table = output_table("oklrab", space)?;
    let cmax = cmax_lookup(lr, h, &table).max(1e-9);
    let dc = reinhard_knee(c / cmax, knee[0], knee[1], knee[2]);
    let cnew = dc * cmax;
    let lab_new = [l, cnew * h.cos(), cnew * h.sin()];
    xyz_to_rgb(
        oklab_to_xyz(lab_new),
        cs,
        Some(cs.whitepoint),
        Some("CAT02"),
    )
}

pub fn compress_rgb_jzazbz(
    rgb: Vec3,
    space: &str,
    knee: [f64; 3],
    lightness: Option<[f64; 3]>,
) -> Result<Vec3> {
    let cs = find_rgb_space(space)?;
    let xyz = rgb_to_xyz(rgb, cs, Some(cs.whitepoint), Some("CAT02"))?;
    let jab = xyz_to_jzazbz([xyz[0] * 100.0, xyz[1] * 100.0, xyz[2] * 100.0]);
    let mut jz = jab[0];
    let az = jab[1];
    let bz = jab[2];
    if let Some(lp) = lightness {
        jz = compress_lightness(jz, lp, jzazbz_white_jz(space)?);
    }
    let cz = (az * az + bz * bz).sqrt();
    let hz = bz.atan2(az);
    let table = output_table("jzazbz", space)?;
    let cmax = cmax_lookup(jz, hz, &table).max(1e-9);
    let dc = reinhard_knee(cz / cmax, knee[0], knee[1], knee[2]);
    let cnew = dc * cmax;
    let jab_new = [jz, cnew * hz.cos(), cnew * hz.sin()];
    let xyz_new = jzazbz_to_xyz(jab_new);
    xyz_to_rgb(
        [xyz_new[0] / 100.0, xyz_new[1] / 100.0, xyz_new[2] / 100.0],
        cs,
        Some(cs.whitepoint),
        Some("CAT02"),
    )
}

pub fn compress_rgb_cam16ucs(
    rgb: Vec3,
    space: &str,
    knee: [f64; 3],
    lightness: Option<[f64; 3]>,
) -> Result<Vec3> {
    let cs = find_rgb_space(space)?;
    let xyz = rgb_to_xyz(rgb, cs, Some(cs.whitepoint), Some("CAT02"))?;
    let ctx = Cam16Context::new(output_whitepoint_xyz(space)?, 64.0, 20.0);
    let jab = ctx.xyz_to_ucs(xyz);
    let mut jp = jab[0];
    let ap = jab[1];
    let bp = jab[2];
    if let Some(lp) = lightness {
        jp = compress_lightness(jp, lp, cam16_white_jp(space)?);
    }
    let cp = (ap * ap + bp * bp).sqrt();
    let hp = bp.atan2(ap);
    let table = output_table("cam16ucs", space)?;
    let cmax = cmax_lookup(jp, hp, &table).max(1e-9);
    let dc = reinhard_knee(cp / cmax, knee[0], knee[1], knee[2]);
    let cnew = dc * cmax;
    let jab_new = [jp, cnew * hp.cos(), cnew * hp.sin()];
    let xyz_new = ctx.ucs_to_xyz(jab_new);
    xyz_to_rgb(xyz_new, cs, Some(cs.whitepoint), Some("CAT02"))
}

pub fn compress_rgb(
    rgb: &RgbImage,
    spec: &OutputGamutCompressSpec,
    output_color_space: &str,
) -> Result<RgbImage> {
    if spec.algorithm == "off" {
        return Ok(rgb.clone());
    }
    let compressor = OutputCompressor::new(spec, output_color_space)?;
    Ok(rgb.map_pixels(|px| compressor.apply(px)))
}

pub fn remap_tc_lut_for_compression(
    tc_lut: &[f64],
    reference_xy: [f64; 2],
    spec: &InputGamutCompressSpec,
) -> Result<Vec<f64>> {
    if !spec.active {
        return Ok(tc_lut.to_vec());
    }
    let size = ((tc_lut.len() / 3) as f64).sqrt() as usize;
    let mut new_lut = vec![0.0; tc_lut.len()];
    for i in 0..size {
        for j in 0..size {
            let tc = [i as f64 / (size - 1) as f64, j as f64 / (size - 1) as f64];
            let xy = quad2tri(tc);
            let xy_c = compress_xy(xy, reference_xy, spec, None)?;
            let tc_c = tri2quad(xy_c);
            let ci = tc_c[0] * (size - 1) as f64;
            let cj = tc_c[1] * (size - 1) as f64;
            let ci = ci.clamp(0.0, (size - 1) as f64);
            let cj = cj.clamp(0.0, (size - 1) as f64);
            let i0 = ci.floor() as usize;
            let j0 = cj.floor() as usize;
            let i1 = (i0 + 1).min(size - 1);
            let j1 = (j0 + 1).min(size - 1);
            let ti = ci - i0 as f64;
            let tj = cj - j0 as f64;
            for c in 0..3 {
                let v00 = tc_lut[(i0 * size + j0) * 3 + c];
                let v10 = tc_lut[(i1 * size + j0) * 3 + c];
                let v01 = tc_lut[(i0 * size + j1) * 3 + c];
                let v11 = tc_lut[(i1 * size + j1) * 3 + c];
                new_lut[(i * size + j) * 3 + c] =
                    (1.0 - tj) * ((1.0 - ti) * v00 + ti * v10) + tj * ((1.0 - ti) * v01 + ti * v11);
            }
        }
    }
    Ok(new_lut)
}
