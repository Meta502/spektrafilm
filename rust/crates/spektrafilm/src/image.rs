use crate::error::{Error, Result};

/// Dense interleaved linear RGB image, always three channels.
///
/// Data is stored row-major as `[r, g, b, r, g, b, ...]`.  All simulation
/// arithmetic is `f64`, matching the Python reference implementation.
#[derive(Clone, Debug, PartialEq)]
pub struct RgbImage {
    pub width: usize,
    pub height: usize,
    pub data: Vec<f64>,
}

impl RgbImage {
    pub fn new(width: usize, height: usize, data: Vec<f64>) -> Result<Self> {
        if data.len() != width * height * 3 {
            return Err(Error::Image(format!(
                "expected {} samples, got {}",
                width * height * 3,
                data.len()
            )));
        }
        Ok(Self {
            width,
            height,
            data,
        })
    }

    pub fn zeros(width: usize, height: usize) -> Self {
        Self {
            width,
            height,
            data: vec![0.0; width * height * 3],
        }
    }

    pub fn filled(width: usize, height: usize, rgb: [f64; 3]) -> Self {
        let mut out = Self::zeros(width, height);
        for px in out.data.chunks_exact_mut(3) {
            px.copy_from_slice(&rgb);
        }
        out
    }

    #[inline]
    pub fn index(&self, x: usize, y: usize) -> usize {
        (y * self.width + x) * 3
    }

    #[inline]
    pub fn pixel(&self, x: usize, y: usize) -> [f64; 3] {
        let i = self.index(x, y);
        [self.data[i], self.data[i + 1], self.data[i + 2]]
    }

    #[inline]
    pub fn set_pixel(&mut self, x: usize, y: usize, rgb: [f64; 3]) {
        let i = self.index(x, y);
        self.data[i..i + 3].copy_from_slice(&rgb);
    }

    #[inline]
    pub fn pixels(&self) -> impl Iterator<Item = &[f64]> {
        self.data.chunks_exact(3)
    }

    #[inline]
    pub fn pixels_mut(&mut self) -> impl Iterator<Item = &mut [f64]> {
        self.data.chunks_exact_mut(3)
    }

    pub fn map_pixels<F>(&self, f: F) -> Self
    where
        F: Fn([f64; 3]) -> [f64; 3] + Sync + Send,
    {
        use rayon::prelude::*;
        let data: Vec<f64> = self
            .data
            .par_chunks_exact(3)
            .flat_map_iter(|p| f([p[0], p[1], p[2]]))
            .collect();
        Self {
            width: self.width,
            height: self.height,
            data,
        }
    }

    pub fn map_pixels_mut<F>(&mut self, f: F)
    where
        F: Fn([f64; 3]) -> [f64; 3] + Sync + Send,
    {
        use rayon::prelude::*;
        self.data.par_chunks_exact_mut(3).for_each(|p| {
            let out = f([p[0], p[1], p[2]]);
            p.copy_from_slice(&out);
        });
    }

    /// Channel view used by spatial filters.  The returned images own their
    /// buffers, which keeps the filter implementations simple and safe.
    pub fn channel(&self, ch: usize) -> Vec<f64> {
        use rayon::prelude::*;
        self.data.par_chunks_exact(3).map(|p| p[ch]).collect()
    }

    pub fn set_channel(&mut self, ch: usize, values: &[f64]) {
        use rayon::prelude::*;
        debug_assert_eq!(values.len(), self.width * self.height);
        self.data
            .par_chunks_exact_mut(3)
            .zip(values.par_iter())
            .for_each(|(dst, src)| dst[ch] = *src);
    }

    pub fn from_fn<F>(width: usize, height: usize, mut f: F) -> Self
    where
        F: FnMut(usize, usize) -> [f64; 3],
    {
        let mut image = Self::zeros(width, height);
        for y in 0..height {
            for x in 0..width {
                image.set_pixel(x, y, f(x, y));
            }
        }
        image
    }

    pub fn clamp01(&mut self) {
        for v in &mut self.data {
            *v = v.clamp(0.0, 1.0);
        }
    }

    /// Rotate the image clockwise by `quarter_turns * 90` degrees.
    pub fn rotate_quarter_turns(&self, quarter_turns: i32) -> Self {
        let turns = quarter_turns.rem_euclid(4);
        match turns {
            0 => self.clone(),
            1 => {
                // dst(x, y) = src(y, height - 1 - x)
                let mut out = Self::zeros(self.height, self.width);
                for y in 0..self.height {
                    for x in 0..self.width {
                        out.set_pixel(self.height - 1 - y, x, self.pixel(x, y));
                    }
                }
                out
            }
            2 => {
                let mut out = Self::zeros(self.width, self.height);
                for y in 0..self.height {
                    for x in 0..self.width {
                        out.set_pixel(self.width - 1 - x, self.height - 1 - y, self.pixel(x, y));
                    }
                }
                out
            }
            3 => {
                // dst(x, y) = src(width - 1 - y, x)
                let mut out = Self::zeros(self.height, self.width);
                for y in 0..self.height {
                    for x in 0..self.width {
                        out.set_pixel(y, self.width - 1 - x, self.pixel(x, y));
                    }
                }
                out
            }
            _ => unreachable!(),
        }
    }
}

/// Dense interleaved 81-band spectral image used between the density and
/// light stages.
#[derive(Clone, Debug, PartialEq)]
pub struct SpectralImage {
    pub width: usize,
    pub height: usize,
    pub data: Vec<f64>,
}

impl SpectralImage {
    pub const BANDS: usize = 81;

    pub fn zeros(width: usize, height: usize) -> Self {
        Self {
            width,
            height,
            data: vec![0.0; width * height * Self::BANDS],
        }
    }

    #[inline]
    pub fn spectrum(&self, pixel: usize) -> &[f64] {
        let i = pixel * Self::BANDS;
        &self.data[i..i + Self::BANDS]
    }

    #[inline]
    pub fn spectrum_mut(&mut self, pixel: usize) -> &mut [f64] {
        let i = pixel * Self::BANDS;
        &mut self.data[i..i + Self::BANDS]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample() -> RgbImage {
        RgbImage::from_fn(3, 2, |x, y| [x as f64, y as f64, (x + y) as f64])
    }

    #[test]
    fn rotate_quarter_turns_maps_corners() {
        let image = sample();
        let rotated = image.rotate_quarter_turns(1);
        assert_eq!((rotated.width, rotated.height), (2, 3));
        assert_eq!(rotated.pixel(0, 0), image.pixel(0, 1));
        assert_eq!(rotated.pixel(1, 0), image.pixel(0, 0));
        assert_eq!(rotated.pixel(0, 1), image.pixel(1, 1));
        assert_eq!(rotated.pixel(1, 2), image.pixel(2, 0));
    }

    #[test]
    fn four_quarter_turns_are_identity() {
        let image = sample();
        assert_eq!(image.rotate_quarter_turns(4), image);
        assert_eq!(image.rotate_quarter_turns(-4), image);
        assert_eq!(image.rotate_quarter_turns(1).rotate_quarter_turns(3), image);
    }
}
