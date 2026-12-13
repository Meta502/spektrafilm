use crate::image::RgbImage;

/// Top-left offset of [`crop_image`] in the original pixel grid.
///
/// Kept identical to the crop arithmetic so absolute-coordinate stochastic
/// fields retain the original frame's film coordinates after a crop.
pub fn crop_origin(image: &RgbImage, center: [f64; 2], size: [f64; 2]) -> [usize; 2] {
    let mut center = [center[1], center[0]];
    center[0] = (image.height as f64 * center[0]).round();
    center[1] = (image.width as f64 * center[1]).round();
    let long = image.width.max(image.height) as f64;
    let mut sz = [(long * size[1]).round(), (long * size[0]).round()];
    let mut x0 = [
        (center[0] - sz[0] / 2.0).round(),
        (center[1] - sz[1] / 2.0).round(),
    ];
    sz[0] = sz[0].max(1.0);
    sz[1] = sz[1].max(1.0);
    x0[0] = x0[0].max(0.0);
    x0[1] = x0[1].max(0.0);
    if x0[0] + sz[0] > image.height as f64 {
        x0[0] = image.height as f64 - sz[0];
    }
    if x0[1] + sz[1] > image.width as f64 {
        x0[1] = image.width as f64 - sz[1];
    }
    [x0[0].max(0.0) as usize, x0[1].max(0.0) as usize]
}

/// Port of `spektrafilm.utils.crop_resize.crop_image`.
pub fn crop_image(image: &RgbImage, center: [f64; 2], size: [f64; 2]) -> RgbImage {
    let [y0, x0i] = crop_origin(image, center, size);
    let long = image.width.max(image.height) as f64;
    let sz = [(long * size[1]).round(), (long * size[0]).round()];
    let h = (sz[0].max(1.0) as usize).min(image.height - y0);
    let w = (sz[1].max(1.0) as usize).min(image.width - x0i);
    let mut out = RgbImage::zeros(w, h);
    for y in 0..h {
        for x in 0..w {
            out.set_pixel(x, y, image.pixel(x0i + x, y0 + y));
        }
    }
    out
}

fn cubic_kernel(x: f64) -> f64 {
    // Keys cubic (Catmull-Rom) used by scikit-image order=3.
    let a = -0.5;
    let x = x.abs();
    if x < 1.0 {
        (a + 2.0) * x.powi(3) - (a + 3.0) * x.powi(2) + 1.0
    } else if x < 2.0 {
        a * x.powi(3) - 5.0 * a * x.powi(2) + 8.0 * a * x - 4.0 * a
    } else {
        0.0
    }
}

fn resize_channel(
    input: &[f64],
    width: usize,
    height: usize,
    out_w: usize,
    out_h: usize,
    order: u8,
) -> Vec<f64> {
    let mut out = vec![0.0; out_w * out_h];
    let sy = height as f64 / out_h as f64;
    let sx = width as f64 / out_w as f64;
    for y in 0..out_h {
        let fy = (y as f64 + 0.5) * sy - 0.5;
        let y0 = fy.floor() as isize;
        for x in 0..out_w {
            let fx = (x as f64 + 0.5) * sx - 0.5;
            let x0 = fx.floor() as isize;
            let mut v = 0.0;
            if order == 0 {
                let yy = y0.clamp(0, height as isize - 1) as usize;
                let xx = x0.clamp(0, width as isize - 1) as usize;
                v = input[yy * width + xx];
            } else {
                let mut total = 0.0;
                for ky in -1..=2 {
                    let yy = (y0 + ky).clamp(0, height as isize - 1) as usize;
                    let wy = cubic_kernel(fy - (y0 + ky) as f64);
                    for kx in -1..=2 {
                        let xx = (x0 + kx).clamp(0, width as isize - 1) as usize;
                        let wx = cubic_kernel(fx - (x0 + kx) as f64);
                        let w = wx * wy;
                        v += input[yy * width + xx] * w;
                        total += w;
                    }
                }
                if total != 0.0 {
                    v /= total;
                }
            }
            out[y * out_w + x] = v;
        }
    }
    out
}

/// Bicubic rescale with `channel_axis=2`, approximating
/// `skimage.transform.rescale(..., order=3)`.
pub fn rescale(image: &RgbImage, factor: f64) -> RgbImage {
    let out_w = (image.width as f64 * factor).round().max(1.0) as usize;
    let out_h = (image.height as f64 * factor).round().max(1.0) as usize;
    let mut out = RgbImage::zeros(out_w, out_h);
    for ch in 0..3 {
        let input = image.channel(ch);
        let resized = resize_channel(&input, image.width, image.height, out_w, out_h, 3);
        out.set_channel(ch, &resized);
    }
    out
}

pub fn small_preview(image: &RgbImage, max_size: usize) -> RgbImage {
    let m = image.width.max(image.height);
    if m > max_size {
        let factor = max_size as f64 / m as f64;
        let out_w = (image.width as f64 * factor).round().max(1.0) as usize;
        let out_h = (image.height as f64 * factor).round().max(1.0) as usize;
        let mut out = RgbImage::zeros(out_w, out_h);
        for ch in 0..3 {
            let input = image.channel(ch);
            let resized = resize_channel(&input, image.width, image.height, out_w, out_h, 0);
            out.set_channel(ch, &resized);
        }
        out
    } else {
        image.clone()
    }
}

pub fn resize_for_preview(image: &RgbImage, max_size: usize) -> RgbImage {
    let m = image.width.max(image.height);
    if m > max_size {
        let factor = max_size as f64 / m as f64;
        let out_w = (image.width as f64 * factor).max(1.0) as usize;
        let out_h = (image.height as f64 * factor).max(1.0) as usize;
        let mut out = RgbImage::zeros(out_w, out_h);
        for ch in 0..3 {
            let input = image.channel(ch);
            let resized = resize_channel(&input, image.width, image.height, out_w, out_h, 1);
            out.set_channel(ch, &resized);
        }
        out
    } else {
        image.clone()
    }
}
