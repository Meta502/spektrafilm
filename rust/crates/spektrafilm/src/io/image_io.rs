use std::fs::File;
use std::path::Path;

use crate::error::{Error, Result};
use crate::image::RgbImage;

pub fn load_image(path: impl AsRef<Path>) -> Result<RgbImage> {
    let path = path.as_ref();
    let ext = path
        .extension()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    match ext.as_str() {
        "tif" | "tiff" => load_tiff(path),
        "exr" => load_exr(path),
        _ => load_image_crate(path),
    }
}

fn load_image_crate(path: &Path) -> Result<RgbImage> {
    let img = image::open(path).map_err(|e| Error::Image(e.to_string()))?;
    let rgb = img.to_rgb32f();
    let (w, h) = rgb.dimensions();
    let mut out = RgbImage::zeros(w as usize, h as usize);
    for (i, p) in rgb.pixels().enumerate() {
        out.data[i * 3] = p[0] as f64;
        out.data[i * 3 + 1] = p[1] as f64;
        out.data[i * 3 + 2] = p[2] as f64;
    }
    Ok(out)
}

fn load_tiff(path: &Path) -> Result<RgbImage> {
    let file = File::open(path)?;
    // The tiff crate's default 256 MiB decoding cap rejects large camera
    // scans (a 24 MP 32-bit RGB TIFF is already ~288 MiB).  Raise the cap while
    // still bounding obviously hostile inputs.
    let mut limits = tiff::decoder::Limits::unlimited();
    limits.decoding_buffer_size = 4 * 1024 * 1024 * 1024;
    limits.intermediate_buffer_size = 512 * 1024 * 1024;
    limits.ifd_value_size = 64 * 1024 * 1024;
    let mut decoder = tiff::decoder::Decoder::new(file)
        .map_err(|e| Error::Image(e.to_string()))?
        .with_limits(limits);
    let (w, h) = decoder
        .dimensions()
        .map_err(|e| Error::Image(e.to_string()))?;
    let color = decoder
        .colortype()
        .map_err(|e| Error::Image(e.to_string()))?;
    let channels = match color {
        tiff::ColorType::Gray(_) => 1,
        tiff::ColorType::GrayA(_) => 2,
        tiff::ColorType::RGB(_) => 3,
        tiff::ColorType::RGBA(_) => 4,
        other => {
            return Err(Error::Image(format!(
                "unsupported TIFF colour type {other:?}"
            )))
        }
    };
    let image = decoder
        .read_image()
        .map_err(|e| Error::Image(e.to_string()))?;
    let mut out = RgbImage::zeros(w as usize, h as usize);
    match image {
        tiff::decoder::DecodingResult::U8(buf) => {
            fill_from(&mut out, &buf, channels, |v| v as f64 / 255.0);
        }
        tiff::decoder::DecodingResult::U16(buf) => {
            fill_from(&mut out, &buf, channels, |v| v as f64 / 65535.0);
        }
        tiff::decoder::DecodingResult::F32(buf) => {
            fill_from(&mut out, &buf, channels, |v| v as f64);
        }
        tiff::decoder::DecodingResult::F64(buf) => {
            fill_from(&mut out, &buf, channels, |v| v);
        }
        other => {
            return Err(Error::Image(format!(
                "unsupported TIFF sample format: {other:?}"
            )))
        }
    }
    Ok(out)
}

fn fill_from<T: Copy>(out: &mut RgbImage, buf: &[T], channels: usize, f: impl Fn(T) -> f64) {
    for (p, chunk) in buf.chunks_exact(channels).enumerate() {
        let v = |i: usize| f(chunk[i.min(channels - 1)]);
        out.data[p * 3] = v(0);
        out.data[p * 3 + 1] = v(1);
        out.data[p * 3 + 2] = v(2);
    }
}

fn load_exr(path: &Path) -> Result<RgbImage> {
    use exr::prelude::*;
    let image = read_first_rgba_layer_from_file::<f32, f32, f32, f32, _, _, _>(
        path,
        |size, _channels| (size, vec![[0.0f32; 3]; size.width() * size.height()]),
        |(size, pixels): &mut (Vec2<usize>, Vec<[f32; 3]>), position, (r, g, b, _a)| {
            let idx = position.y() * size.width() + position.x();
            pixels[idx] = [r, g, b];
        },
    )
    .map_err(|e| crate::error::Error::Image(format!("{e}")))?;
    let (size, pixels) = image.layer_data.channel_data.pixels;
    let mut out = RgbImage::zeros(size.width(), size.height());
    for (i, p) in pixels.iter().enumerate() {
        out.data[i * 3] = p[0] as f64;
        out.data[i * 3 + 1] = p[1] as f64;
        out.data[i * 3 + 2] = p[2] as f64;
    }
    Ok(out)
}

pub fn save_image(path: impl AsRef<Path>, image: &RgbImage, bit_depth: u8) -> Result<()> {
    let path = path.as_ref();
    let ext = path
        .extension()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    match ext.as_str() {
        "tif" | "tiff" => save_tiff(path, image, bit_depth),
        "exr" => save_exr(path, image, bit_depth),
        "png" | "jpg" | "jpeg" => save_image_crate(path, image),
        _ => Err(Error::Unsupported(format!(
            "unsupported output extension {ext:?}"
        ))),
    }
}

fn save_image_crate(path: &Path, image: &RgbImage) -> Result<()> {
    let mut buf = image::RgbImage::new(image.width as u32, image.height as u32);
    for (i, px) in image.data.chunks_exact(3).enumerate() {
        let x = (i as u32) % image.width as u32;
        let y = (i as u32) / image.width as u32;
        buf.put_pixel(
            x,
            y,
            image::Rgb([
                (px[0].clamp(0.0, 1.0) * 255.0).round() as u8,
                (px[1].clamp(0.0, 1.0) * 255.0).round() as u8,
                (px[2].clamp(0.0, 1.0) * 255.0).round() as u8,
            ]),
        );
    }
    buf.save(path).map_err(|e| Error::Image(e.to_string()))
}

fn save_tiff(path: &Path, image: &RgbImage, bit_depth: u8) -> Result<()> {
    use tiff::encoder::{colortype, TiffEncoder};
    let file = File::create(path)?;
    let mut encoder = TiffEncoder::new(file).map_err(|e| Error::Image(e.to_string()))?;
    match bit_depth {
        8 => {
            let data: Vec<u8> = image
                .data
                .iter()
                .map(|v| (v.clamp(0.0, 1.0) * 255.0).round() as u8)
                .collect();
            encoder
                .write_image::<colortype::RGB8>(image.width as u32, image.height as u32, &data)
                .map_err(|e| Error::Image(e.to_string()))?;
        }
        16 => {
            let data: Vec<u16> = image
                .data
                .iter()
                .map(|v| (v.clamp(0.0, 1.0) * 65535.0).round() as u16)
                .collect();
            encoder
                .write_image::<colortype::RGB16>(image.width as u32, image.height as u32, &data)
                .map_err(|e| Error::Image(e.to_string()))?;
        }
        _ => {
            let data: Vec<f32> = image.data.iter().map(|v| *v as f32).collect();
            encoder
                .write_image::<colortype::RGB32Float>(
                    image.width as u32,
                    image.height as u32,
                    &data,
                )
                .map_err(|e| Error::Image(e.to_string()))?;
        }
    }
    Ok(())
}

fn save_exr(path: &Path, image: &RgbImage, _bit_depth: u8) -> Result<()> {
    use exr::prelude::*;
    let pixels: Vec<[f32; 3]> = image
        .data
        .chunks_exact(3)
        .map(|p| [p[0] as f32, p[1] as f32, p[2] as f32])
        .collect();
    write_rgb_file(path, image.width, image.height, |x, y| {
        let p = pixels[y * image.width + x];
        (p[0], p[1], p[2])
    })
    .map_err(|e| crate::error::Error::Image(format!("{e}")))?;
    Ok(())
}
