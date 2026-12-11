//! LUT interpolation.  Mirrors `spektrafilm.utils.fast_interp_lut`.

use crate::image::RgbImage;
use rayon::prelude::*;

#[inline]
pub fn mitchell(t: f64) -> f64 {
    let b = 1.0 / 3.0;
    let c = 1.0 / 3.0;
    let x = t.abs();
    if x < 1.0 {
        (1.0 / 6.0)
            * ((12.0 - 9.0 * b - 6.0 * c) * x.powi(3)
                + (-18.0 + 12.0 * b + 6.0 * c) * x.powi(2)
                + (6.0 - 2.0 * b))
    } else if x < 2.0 {
        (1.0 / 6.0)
            * ((-b - 6.0 * c) * x.powi(3)
                + (6.0 * b + 30.0 * c) * x.powi(2)
                + (-12.0 * b - 48.0 * c) * x
                + (8.0 * b + 24.0 * c))
    } else {
        0.0
    }
}

#[inline]
fn safe_index(idx: isize, l: usize) -> usize {
    if idx < 0 {
        (-idx) as usize
    } else if idx >= l as isize {
        (2 * (l as isize - 1) - idx) as usize
    } else {
        idx as usize
    }
}

#[inline]
fn clamp_coordinate(coord: f64, l: usize) -> f64 {
    if coord <= 0.0 {
        0.0
    } else {
        let upper = (l - 1) as f64;
        if coord >= upper {
            upper
        } else {
            coord
        }
    }
}

#[inline]
fn cubic_base_fraction(coord: f64, l: usize) -> (usize, f64) {
    let coord = clamp_coordinate(coord, l);
    if coord >= (l - 1) as f64 {
        return (l - 2, 1.0);
    }
    let base = coord.floor() as usize;
    (base, coord - base as f64)
}

fn linear_interp_2d(lut: &[f64], size: usize, channels: usize, x: f64, y: f64) -> Vec<f64> {
    let x = clamp_coordinate(x, size);
    let y = clamp_coordinate(y, size);
    let x0 = x.floor() as usize;
    let y0 = y.floor() as usize;
    let x1 = (x0 + 1).min(size - 1);
    let y1 = (y0 + 1).min(size - 1);
    let tx = x - x0 as f64;
    let ty = y - y0 as f64;
    let mut out = vec![0.0; channels];
    for (xi, wx) in [(x0, 1.0 - tx), (x1, tx)] {
        for (yj, wy) in [(y0, 1.0 - ty), (y1, ty)] {
            let w = wx * wy;
            for c in 0..channels {
                out[c] += w * lut[(xi * size + yj) * channels + c];
            }
        }
    }
    out
}

pub fn apply_lut_cubic_2d(
    lut: &[f64],
    coords: &[[f64; 2]],
    width: usize,
    height: usize,
) -> RgbImage {
    let size = ((lut.len() / 3) as f64).sqrt() as usize;
    let mut out = RgbImage::zeros(width, height);
    if size < 2 {
        coords
            .par_iter()
            .zip(out.data.par_chunks_exact_mut(3))
            .for_each(|(t, dst)| {
                let v = linear_interp_2d(lut, size.max(1), 3, t[0], t[1]);
                dst.copy_from_slice(&v);
            });
        return out;
    }
    let scale = (size - 1) as f64;
    coords
        .par_iter()
        .zip(out.data.par_chunks_exact_mut(3))
        .for_each(|(t, dst)| {
            let (x_base, x_frac) = cubic_base_fraction(t[0] * scale, size);
            let (y_base, y_frac) = cubic_base_fraction(t[1] * scale, size);
            let wx = [
                mitchell(x_frac + 1.0),
                mitchell(x_frac),
                mitchell(x_frac - 1.0),
                mitchell(x_frac - 2.0),
            ];
            let wy = [
                mitchell(y_frac + 1.0),
                mitchell(y_frac),
                mitchell(y_frac - 1.0),
                mitchell(y_frac - 2.0),
            ];
            let mut accum = [0.0; 3];
            let mut wsum = 0.0;
            for i in 0..4 {
                let xi = safe_index(x_base as isize - 1 + i as isize, size);
                for j in 0..4 {
                    let yj = safe_index(y_base as isize - 1 + j as isize, size);
                    let w = wx[i] * wy[j];
                    wsum += w;
                    for c in 0..3 {
                        accum[c] += w * lut[(xi * size + yj) * 3 + c];
                    }
                }
            }
            if wsum != 0.0 {
                for c in 0..3 {
                    accum[c] /= wsum;
                }
            }
            dst.copy_from_slice(&accum);
        });
    out
}

// ---------------------------------------------------------------------------
// 3D LUT PCHIP
// ---------------------------------------------------------------------------

fn fill_monotone_slopes_1d(values: &[f64], slopes: &mut [f64]) {
    let size = values.len();
    if size == 1 {
        slopes[0] = 0.0;
        return;
    }
    let mut deltas = vec![0.0; size - 1];
    for i in 0..size - 1 {
        deltas[i] = values[i + 1] - values[i];
    }
    if size == 2 {
        slopes[0] = deltas[0];
        slopes[1] = deltas[0];
        return;
    }
    let mut left = 0.5 * (3.0 * deltas[0] - deltas[1]);
    if left * deltas[0] <= 0.0 {
        left = 0.0;
    } else if deltas[0] * deltas[1] < 0.0 && left.abs() > (3.0 * deltas[0]).abs() {
        left = 3.0 * deltas[0];
    }
    slopes[0] = left;
    for i in 1..size - 1 {
        let dp = deltas[i - 1];
        let dn = deltas[i];
        if dp == 0.0 || dn == 0.0 || dp * dn <= 0.0 {
            slopes[i] = 0.0;
        } else {
            slopes[i] = 2.0 * dp * dn / (dp + dn);
        }
    }
    let mut right = 0.5 * (3.0 * deltas[size - 2] - deltas[size - 3]);
    if right * deltas[size - 2] <= 0.0 {
        right = 0.0;
    } else if deltas[size - 2] * deltas[size - 3] < 0.0
        && right.abs() > (3.0 * deltas[size - 2]).abs()
    {
        right = 3.0 * deltas[size - 2];
    }
    slopes[size - 1] = right;
}

pub struct PchipLut {
    pub lut: Vec<f64>,
    pub slope_x: Vec<f64>,
    pub slope_y: Vec<f64>,
    pub slope_z: Vec<f64>,
    pub cell_min: Vec<f64>,
    pub cell_max: Vec<f64>,
    pub size: usize,
}

impl PchipLut {
    pub fn prepare(lut: &[f64]) -> Self {
        let size = ((lut.len() / 3) as f64).cbrt().round() as usize;
        let n = size * size * size * 3;
        let mut slope_x = vec![0.0; n];
        let mut slope_y = vec![0.0; n];
        let mut slope_z = vec![0.0; n];
        let mut cell_min = vec![0.0; (size - 1) * (size - 1) * (size - 1) * 3];
        let mut cell_max = cell_min.clone();
        let idx = |i: usize, j: usize, k: usize, c: usize| ((i * size + j) * size + k) * 3 + c;
        let mut line = vec![0.0; size];
        let mut slopes = vec![0.0; size];
        for j in 0..size {
            for k in 0..size {
                for c in 0..3 {
                    for i in 0..size {
                        line[i] = lut[idx(i, j, k, c)];
                    }
                    fill_monotone_slopes_1d(&line, &mut slopes);
                    for i in 0..size {
                        slope_x[idx(i, j, k, c)] = slopes[i];
                    }
                }
            }
        }
        for i in 0..size {
            for k in 0..size {
                for c in 0..3 {
                    for j in 0..size {
                        line[j] = lut[idx(i, j, k, c)];
                    }
                    fill_monotone_slopes_1d(&line, &mut slopes);
                    for j in 0..size {
                        slope_y[idx(i, j, k, c)] = slopes[j];
                    }
                }
            }
        }
        for i in 0..size {
            for j in 0..size {
                for c in 0..3 {
                    for k in 0..size {
                        line[k] = lut[idx(i, j, k, c)];
                    }
                    fill_monotone_slopes_1d(&line, &mut slopes);
                    for k in 0..size {
                        slope_z[idx(i, j, k, c)] = slopes[k];
                    }
                }
            }
        }
        let cidx = |i: usize, j: usize, k: usize, c: usize| {
            ((i * (size - 1) + j) * (size - 1) + k) * 3 + c
        };
        for i in 0..size - 1 {
            for j in 0..size - 1 {
                for k in 0..size - 1 {
                    for c in 0..3 {
                        let mut mn = lut[idx(i, j, k, c)];
                        let mut mx = mn;
                        for di in 0..2 {
                            for dj in 0..2 {
                                for dk in 0..2 {
                                    let v = lut[idx(i + di, j + dj, k + dk, c)];
                                    if v < mn {
                                        mn = v;
                                    } else if v > mx {
                                        mx = v;
                                    }
                                }
                            }
                        }
                        cell_min[cidx(i, j, k, c)] = mn;
                        cell_max[cidx(i, j, k, c)] = mx;
                    }
                }
            }
        }
        Self {
            lut: lut.to_vec(),
            slope_x,
            slope_y,
            slope_z,
            cell_min,
            cell_max,
            size,
        }
    }

    fn sample(&self, r: f64, g: f64, b: f64) -> [f64; 3] {
        let (i, tr) = cubic_base_fraction(r, self.size);
        let (j, tg) = cubic_base_fraction(g, self.size);
        let (k, tb) = cubic_base_fraction(b, self.size);
        let size = self.size;
        let stride_i = size * size * 3;
        let stride_j = size * 3;
        let stride_k = 3;
        let base = i * stride_i + j * stride_j + k * stride_k;
        let cell_size = size - 1;
        let cell_base = ((i * cell_size + j) * cell_size + k) * 3;
        let lut = &self.lut;
        let sx = &self.slope_x;
        let sy = &self.slope_y;
        let sz = &self.slope_z;
        let mut out = [0.0; 3];
        for c in 0..3 {
            let p = base + c;
            let p100 = p + stride_i;
            let p010 = p + stride_j;
            let p110 = p100 + stride_j;
            let p001 = p + stride_k;
            let p101 = p100 + stride_k;
            let p011 = p010 + stride_k;
            let p111 = p110 + stride_k;
            let v000 = hermite(lut[p], lut[p100], sx[p], sx[p100], tr);
            let v010 = hermite(lut[p010], lut[p110], sx[p010], sx[p110], tr);
            let v001 = hermite(lut[p001], lut[p101], sx[p001], sx[p101], tr);
            let v011 = hermite(lut[p011], lut[p111], sx[p011], sx[p111], tr);
            let sy00 = lerp(sy[p], sy[p100], tr);
            let sy10 = lerp(sy[p010], sy[p110], tr);
            let sy01 = lerp(sy[p001], sy[p101], tr);
            let sy11 = lerp(sy[p011], sy[p111], tr);
            let vz0 = hermite(v000, v010, sy00, sy10, tg);
            let vz1 = hermite(v001, v011, sy01, sy11, tg);
            let sz0 = bilinear(sz[p], sz[p100], sz[p010], sz[p110], tr, tg);
            let sz1 = bilinear(sz[p001], sz[p101], sz[p011], sz[p111], tr, tg);
            let v = hermite(vz0, vz1, sz0, sz1, tb);
            let ci = cell_base + c;
            out[c] = v.clamp(self.cell_min[ci], self.cell_max[ci]);
        }
        out
    }

    pub fn apply(&self, image: &RgbImage) -> RgbImage {
        let scale = (self.size - 1) as f64;
        let mut out = RgbImage::zeros(image.width, image.height);
        out.data
            .par_chunks_exact_mut(3)
            .zip(image.data.par_chunks_exact(3))
            .for_each(|(dst, px)| {
                let v = self.sample(px[0] * scale, px[1] * scale, px[2] * scale);
                dst.copy_from_slice(&v);
            });
        out
    }
}

#[inline]
fn hermite(y0: f64, y1: f64, m0: f64, m1: f64, t: f64) -> f64 {
    let t2 = t * t;
    let t3 = t2 * t;
    (2.0 * t3 - 3.0 * t2 + 1.0) * y0
        + (t3 - 2.0 * t2 + t) * m0
        + (-2.0 * t3 + 3.0 * t2) * y1
        + (t3 - t2) * m1
}

#[inline]
fn lerp(a: f64, b: f64, t: f64) -> f64 {
    a + t * (b - a)
}

#[inline]
fn bilinear(v00: f64, v10: f64, v01: f64, v11: f64, tx: f64, ty: f64) -> f64 {
    lerp(lerp(v00, v10, tx), lerp(v01, v11, tx), ty)
}

pub fn apply_lut_3d(lut: &[f64], image: &RgbImage, method: &str) -> RgbImage {
    if method == "pchip" {
        PchipLut::prepare(lut).apply(image)
    } else {
        // Mitchell cubic 3D.  The runtime currently uses PCHIP by default;
        // the cubic path is kept for API compatibility.
        let size = ((lut.len() / 3) as f64).cbrt().round() as usize;
        let scale = (size - 1) as f64;
        let mut out = RgbImage::zeros(image.width, image.height);
        out.data
            .par_chunks_exact_mut(3)
            .zip(image.data.par_chunks_exact(3))
            .for_each(|(dst, px)| {
                let r = px[0] * scale;
                let g = px[1] * scale;
                let b = px[2] * scale;
                let (rb, rf) = cubic_base_fraction(r, size);
                let (gb, gf) = cubic_base_fraction(g, size);
                let (bb, bf) = cubic_base_fraction(b, size);
                let wr = [
                    mitchell(rf + 1.0),
                    mitchell(rf),
                    mitchell(rf - 1.0),
                    mitchell(rf - 2.0),
                ];
                let wg = [
                    mitchell(gf + 1.0),
                    mitchell(gf),
                    mitchell(gf - 1.0),
                    mitchell(gf - 2.0),
                ];
                let wb = [
                    mitchell(bf + 1.0),
                    mitchell(bf),
                    mitchell(bf - 1.0),
                    mitchell(bf - 2.0),
                ];
                let mut accum = [0.0; 3];
                let mut ws = 0.0;
                for i in 0..4 {
                    let ri = safe_index(rb as isize - 1 + i as isize, size);
                    for j in 0..4 {
                        let gj = safe_index(gb as isize - 1 + j as isize, size);
                        for k in 0..4 {
                            let bk = safe_index(bb as isize - 1 + k as isize, size);
                            let w = wr[i] * wg[j] * wb[k];
                            ws += w;
                            for c in 0..3 {
                                accum[c] += w * lut[((ri * size + gj) * size + bk) * 3 + c];
                            }
                        }
                    }
                }
                if ws != 0.0 {
                    for c in 0..3 {
                        accum[c] /= ws;
                    }
                }
                dst.copy_from_slice(&accum);
            });
        out
    }
}
