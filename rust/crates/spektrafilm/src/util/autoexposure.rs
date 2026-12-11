use crate::color::transfer::decode_rgb;
use crate::color::{find_rgb_space, rgb_to_xyz};
use crate::error::Result;
use crate::image::RgbImage;

fn luminance(image: &RgbImage, color_space: &str, decode: bool) -> Result<Vec<f64>> {
    let space = find_rgb_space(color_space)?;
    let mut out = Vec::with_capacity(image.width * image.height);
    for px in image.data.chunks_exact(3) {
        let rgb = if decode {
            decode_rgb([px[0], px[1], px[2]], space.cctf_decoding)
        } else {
            [px[0], px[1], px[2]]
        };
        let xyz = rgb_to_xyz(rgb, space, None, Some("CAT02"))?;
        out.push(xyz[1]);
    }
    Ok(out)
}

fn normalized_coords(width: usize, height: usize) -> (Vec<f64>, Vec<f64>) {
    let max_dim = width.max(height) as f64;
    let nx = width as f64 / max_dim;
    let ny = height as f64 / max_dim;
    let x = (0..width)
        .map(|i| (i as f64 / width as f64 - 0.5) * nx)
        .collect();
    let y = (0..height)
        .map(|i| (i as f64 / height as f64 - 0.5) * ny)
        .collect();
    (x, y)
}

pub fn measure_autoexposure_ev(
    image: &RgbImage,
    color_space: &str,
    apply_cctf_decoding: bool,
    method: &str,
) -> Result<f64> {
    let y = luminance(image, color_space, apply_cctf_decoding)?;
    let h = image.height;
    let w = image.width;
    #[allow(unused_assignments)]
    let mut exposure: f64 = 1.0;
    match method {
        "average" => exposure = y.iter().sum::<f64>() / y.len() as f64 / 0.184,
        "median" => {
            let mut s = y.clone();
            s.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            let n = s.len();
            let med = if n % 2 == 0 {
                0.5 * (s[n / 2 - 1] + s[n / 2])
            } else {
                s[n / 2]
            };
            exposure = med / 0.184;
        }
        "center_weighted" => {
            let (x, yy) = normalized_coords(w, h);
            let sigma = 0.2;
            let mut mask = vec![0.0; w * h];
            let mut total = 0.0;
            for j in 0..h {
                for i in 0..w {
                    let v = (-(x[i] * x[i] + yy[j] * yy[j]) / (2.0 * sigma * sigma)).exp();
                    mask[j * w + i] = v;
                    total += v;
                }
            }
            let mut sum = 0.0;
            for k in 0..w * h {
                sum += y[k] * (mask[k] / total);
            }
            exposure = sum / 0.184;
        }
        "partial" => {
            let (x, yy) = normalized_coords(w, h);
            let mut sum = 0.0;
            let mut count = 0;
            for j in 0..h {
                for i in 0..w {
                    if (x[i] * x[i] + yy[j] * yy[j]).sqrt() < 0.15 {
                        sum += y[j * w + i];
                        count += 1;
                    }
                }
            }
            if count == 0 {
                exposure = y.iter().sum::<f64>() / y.len() as f64 / 0.184;
            } else {
                exposure = sum / count as f64 / 0.184;
            }
        }
        "matrix" => {
            let rows = 5;
            let cols = 5;
            let cell_h = h / rows;
            let cell_w = w / cols;
            let mut means = Vec::new();
            let mut weights = Vec::new();
            for r in 0..rows {
                for c in 0..cols {
                    let mut sum = 0.0;
                    let mut count = 0;
                    for j in r * cell_h..(r + 1) * cell_h {
                        for i in c * cell_w..(c + 1) * cell_w {
                            sum += y[j * w + i];
                            count += 1;
                        }
                    }
                    if count == 0 {
                        continue;
                    }
                    means.push(sum / count as f64);
                    let dy = (r as f64 - (rows - 1) as f64 / 2.0) / ((rows - 1) as f64 / 2.0);
                    let dx = (c as f64 - (cols - 1) as f64 / 2.0) / ((cols - 1) as f64 / 2.0);
                    let dist = (dx * dx + dy * dy).sqrt() / 2.0_f64.sqrt();
                    weights.push(0.5 * (1.0 + (std::f64::consts::PI * dist).cos()));
                }
            }
            let total: f64 = weights.iter().sum();
            let weighted: f64 = means.iter().zip(&weights).map(|(m, w)| m * w).sum::<f64>() / total;
            exposure = weighted / 0.184;
        }
        "multi_zone" => {
            let (x, yy) = normalized_coords(w, h);
            let rings = [(0.0, 0.05, 0.50), (0.05, 0.25, 0.30), (0.25, 0.50, 0.20)];
            let mut weighted_sum = 0.0;
            let mut weight_total = 0.0;
            for (r_min, r_max, weight) in rings {
                let mut sum = 0.0;
                let mut count = 0;
                for j in 0..h {
                    for i in 0..w {
                        let r = (x[i] * x[i] + yy[j] * yy[j]).sqrt();
                        if r >= r_min && r < r_max {
                            sum += y[j * w + i];
                            count += 1;
                        }
                    }
                }
                if count > 0 {
                    weighted_sum += weight * (sum / count as f64);
                    weight_total += weight;
                }
            }
            exposure = if weight_total > 0.0 {
                weighted_sum / weight_total / 0.184
            } else {
                y.iter().sum::<f64>() / y.len() as f64 / 0.184
            };
        }
        "highlight_weighted" => {
            let mut weights: Vec<f64> = y.iter().map(|v| v * v).collect();
            let mut total: f64 = weights.iter().sum();
            if total < 1e-12 {
                weights = vec![1.0; y.len()];
                total = weights.iter().sum();
            }
            let sum: f64 = y.iter().zip(&weights).map(|(a, b)| a * b).sum();
            exposure = sum / total / 0.184;
        }
        _ => exposure = 1.0,
    }
    let mut ev = -exposure.log2();
    if ev.is_infinite() || ev.is_nan() {
        ev = 0.0;
        eprintln!("Warning: Autoexposure is Inf. Setting autoexposure compensation to 0 EV.");
    }
    Ok(ev)
}
