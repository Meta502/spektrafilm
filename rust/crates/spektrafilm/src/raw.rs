//! Direct camera RAW import through the system LibRaw runtime.
//!
//! LibRaw is loaded dynamically with [`libloading`], so the Rust build has no
//! hard dependency on LibRaw headers or link-time libraries.  At runtime the
//! loader probes the usual library names (`libraw.so.23`, `libraw.dylib`,
//! `libraw.dll`, ...) and returns a clear error when none is available.
//!
//! The decoded image is returned as **linear ProPhoto RGB** with as-shot white
//! balance (or LibRaw's daylight balance).  Feed it to the runtime with
//! `io.input_color_space = "ProPhoto RGB"` and CCTF decoding disabled.
//!
//! ```no_run
//! let image = spektrafilm::raw::load_raw("photo.dng")?;
//! let mut params = spektrafilm::init_params("kodak_portra_400", "kodak_portra_endura")?;
//! params.io.input_color_space = "ProPhoto RGB".to_string();
//! params.io.input_cctf_decoding = false;
//! let out = spektrafilm::simulate(&image, &params)?;
//! # Ok::<(), spektrafilm::Error>(())
//! ```

use std::ffi::{c_char, c_int, c_uint, c_ushort, c_void, CStr, CString};
use std::path::Path;
use std::sync::OnceLock;

use crate::error::{Error, Result};
use crate::image::RgbImage;

/// Camera RAW extensions accepted by [`is_raw_path`].
pub const RAW_EXTENSIONS: &[&str] = &[
    "3fr", "ari", "arw", "bay", "cr2", "cr3", "crw", "dc2", "dcr", "dng", "erf", "fff", "ia",
    "iiq", "k25", "kc2", "kdc", "mdc", "mef", "mos", "mrw", "nef", "nrw", "orf", "ori", "pef",
    "raf", "raw", "rw2", "rwl", "sr2", "srf", "srw", "sti", "x3f",
];

/// White-balance mode for RAW development.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum RawWhiteBalance {
    /// Use the camera's as-shot multipliers.
    AsShot,
    /// Let LibRaw use its daylight-balanced defaults.
    Daylight,
    /// Chromatic adaptation from tungsten to daylight (not implemented yet).
    Tungsten,
    /// Chromatic adaptation from a custom temperature/tint (not implemented yet).
    Custom { temperature: u32, tint: f32 },
}

impl Default for RawWhiteBalance {
    fn default() -> Self {
        Self::AsShot
    }
}

/// Demosaic algorithm passed to LibRaw.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RawDemosaic {
    Linear,
    Vng,
    Ppg,
    Ahd,
    Dcb,
}

impl RawDemosaic {
    fn value(self) -> c_int {
        match self {
            Self::Linear => 0,
            Self::Vng => 1,
            Self::Ppg => 2,
            Self::Ahd => 3,
            Self::Dcb => 4,
        }
    }
}

/// Options for [`load_raw_with`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RawOptions {
    pub white_balance: RawWhiteBalance,
    pub demosaic: RawDemosaic,
}

impl Default for RawOptions {
    fn default() -> Self {
        Self {
            white_balance: RawWhiteBalance::AsShot,
            demosaic: RawDemosaic::Ahd,
        }
    }
}

/// True when `path` has a camera-RAW extension known to LibRaw.
pub fn is_raw_path(path: impl AsRef<Path>) -> bool {
    path.as_ref()
        .extension()
        .and_then(|ext| ext.to_str())
        .map(|ext| {
            RAW_EXTENSIONS
                .iter()
                .any(|candidate| candidate.eq_ignore_ascii_case(ext))
        })
        .unwrap_or(false)
}

/// True when `path` has the Digital Negative extension accepted by the ordinary
/// mobile DNG ingestion contract.
pub fn is_dng_path(path: impl AsRef<Path>) -> bool {
    path.as_ref()
        .extension()
        .and_then(|ext| ext.to_str())
        .is_some_and(|ext| ext.eq_ignore_ascii_case("dng"))
}

/// Decode a camera RAW file to linear ProPhoto RGB with as-shot white balance.
pub fn load_raw(path: impl AsRef<Path>) -> Result<RgbImage> {
    load_raw_with(path, RawOptions::default())
}

/// Decode a camera RAW file to linear ProPhoto RGB.
pub fn load_raw_with(path: impl AsRef<Path>, options: RawOptions) -> Result<RgbImage> {
    load_raw_scaled(path, options, 0)
}

/// Decode a camera RAW file and downscale it so its longest edge is at most
/// `max_dimension`.  Pass `0` (or a value larger than the source) for the full
/// resolution.
///
/// The downscale is a box filter applied directly to LibRaw's decoded buffer;
/// it avoids materialising a full-resolution `f64` image, which matters on
/// memory-constrained devices.
pub fn load_raw_scaled(
    path: impl AsRef<Path>,
    options: RawOptions,
    max_dimension: usize,
) -> Result<RgbImage> {
    let api = api()?;
    let path = path.as_ref();
    let c_path = CString::new(path.to_string_lossy().as_bytes())
        .map_err(|_| Error::InvalidParameter("RAW path contains a NUL byte".to_string()))?;

    // LibRaw's public enum values: sRGB=1, Adobe=2, Wide=3, ProPhoto=4, ...
    const LIBRAW_COLORSPACE_PROPHOTO: c_int = 4;

    let raw = unsafe { (api.init)(0) };
    if raw.is_null() {
        return Err(Error::Image("LibRaw initialisation failed".to_string()));
    }
    let raw = RawHandle { api, ptr: raw };

    check(
        api,
        unsafe { (api.open_file)(raw.ptr, c_path.as_ptr()) },
        "open",
    )?;
    check(api, unsafe { (api.unpack)(raw.ptr) }, "unpack")?;
    let visible_w = unsafe { (api.get_iwidth)(raw.ptr) };
    let visible_h = unsafe { (api.get_iheight)(raw.ptr) };
    let raw_w = unsafe { (api.get_raw_width)(raw.ptr) };
    let raw_h = unsafe { (api.get_raw_height)(raw.ptr) };
    log::info!(
        "raw: unpacked {} (visible {}x{}, raw {}x{})",
        path.display(),
        visible_w,
        visible_h,
        raw_w,
        raw_h
    );

    match options.white_balance {
        RawWhiteBalance::AsShot => {
            for channel in 0..4 {
                let multiplier = unsafe { (api.get_cam_mul)(raw.ptr, channel) };
                if multiplier.is_finite() && multiplier > 0.0 {
                    unsafe { (api.set_user_mul)(raw.ptr, channel, multiplier) };
                }
            }
        }
        RawWhiteBalance::Daylight => {}
        RawWhiteBalance::Tungsten => {
            return Err(Error::Unsupported(
                "RAW tungsten white balance is not implemented yet; use as_shot or daylight"
                    .to_string(),
            ));
        }
        RawWhiteBalance::Custom { .. } => {
            return Err(Error::Unsupported(
                "RAW custom white balance is not implemented yet; use as_shot or daylight"
                    .to_string(),
            ));
        }
    }

    unsafe {
        (api.set_output_color)(raw.ptr, LIBRAW_COLORSPACE_PROPHOTO);
        (api.set_output_bps)(raw.ptr, 16);
        (api.set_no_auto_bright)(raw.ptr, 1);
        (api.set_gamma)(raw.ptr, 0, 1.0);
        (api.set_gamma)(raw.ptr, 1, 1.0);
        (api.set_demosaic)(raw.ptr, options.demosaic.value());
    }

    log::info!("raw: dcraw_process start");
    check(api, unsafe { (api.dcraw_process)(raw.ptr) }, "process")?;
    log::info!("raw: dcraw_process done");

    let mut error = 0;
    let image = unsafe { (api.make_mem_image)(raw.ptr, &mut error) };
    check(api, error, "make_mem_image")?;
    if image.is_null() {
        return Err(Error::Image("LibRaw returned no image".to_string()));
    }
    let image = ProcessedImage { api, ptr: image };
    // The processed image owns its pixel allocation independently of the
    // decoder. Retire the much larger RAW/demosaic state before allocating the
    // final f64 RGB image; `dcraw_clear_mem` remains responsible for `image`.
    drop(raw);
    let header = unsafe { &*image.ptr };
    log::info!(
        "raw: mem image {}x{} colors={} bits={}",
        header.width,
        header.height,
        header.colors,
        header.bits
    );

    let width = header.width as usize;
    let height = header.height as usize;
    let colors = header.colors as usize;
    let bits = header.bits as usize;
    if width == 0 || height == 0 {
        return Err(Error::Image("LibRaw returned an empty image".to_string()));
    }
    if colors < 3 || !(bits == 8 || bits == 16) {
        return Err(Error::Image(format!(
            "unsupported LibRaw output ({width}x{height}, {colors} channels, {bits} bits)"
        )));
    }

    let bytes = bits / 8;
    let expected = width
        .checked_mul(height)
        .and_then(|n| n.checked_mul(colors))
        .and_then(|n| n.checked_mul(bytes))
        .ok_or_else(|| Error::Image("LibRaw image is too large".to_string()))?;
    let data_size = header.data_size as usize;
    if data_size < expected {
        return Err(Error::Image(format!(
            "LibRaw image buffer is truncated ({data_size} < {expected})"
        )));
    }
    let data = unsafe { std::slice::from_raw_parts(header.data.as_ptr(), data_size) };

    decode_processed_rgb(width, height, colors, bits, data, max_dimension)
}

struct RgbSamples<'a> {
    width: usize,
    colors: usize,
    bits: usize,
    data: &'a [u8],
}

impl RgbSamples<'_> {
    #[inline]
    fn get(&self, x: usize, y: usize, channel: usize) -> f64 {
        let bytes = self.bits / 8;
        let offset = (y * self.width + x) * self.colors * bytes + channel * bytes;
        if self.bits == 16 {
            let value = u16::from_ne_bytes([self.data[offset], self.data[offset + 1]]);
            value as f64 / 65535.0
        } else {
            self.data[offset] as f64 / 255.0
        }
    }
}

fn scaled_dimensions(width: usize, height: usize, max_dimension: usize) -> (usize, usize) {
    let longest = width.max(height);
    if max_dimension == 0 || max_dimension >= longest {
        return (width, height);
    }
    let scale = max_dimension as f64 / longest as f64;
    let out_width = ((width as f64 * scale).round() as usize).clamp(1, width);
    let out_height = ((height as f64 * scale).round() as usize).clamp(1, height);
    (out_width, out_height)
}

fn decode_processed_rgb(
    width: usize,
    height: usize,
    colors: usize,
    bits: usize,
    data: &[u8],
    max_dimension: usize,
) -> Result<RgbImage> {
    let (out_width, out_height) = scaled_dimensions(width, height, max_dimension);
    log::info!(
        "raw: decode {}x{} -> {}x{}",
        width,
        height,
        out_width,
        out_height
    );
    let samples = RgbSamples {
        width,
        colors,
        bits,
        data,
    };

    if out_width == width && out_height == height {
        let mut out = RgbImage::zeros(width, height);
        for y in 0..height {
            for x in 0..width {
                out.set_pixel(
                    x,
                    y,
                    [
                        samples.get(x, y, 0),
                        samples.get(x, y, 1),
                        samples.get(x, y, 2),
                    ],
                );
            }
        }
        return Ok(out);
    }

    // Area-average (box filter) directly from the decoded buffer.  The source
    // rectangles are non-overlapping, so the total work stays proportional to
    // the source pixel count.
    let mut out = RgbImage::zeros(out_width, out_height);
    for out_y in 0..out_height {
        let y0 = out_y * height / out_height;
        let y1 = (((out_y + 1) * height) / out_height)
            .max(y0 + 1)
            .min(height);
        for out_x in 0..out_width {
            let x0 = out_x * width / out_width;
            let x1 = (((out_x + 1) * width) / out_width).max(x0 + 1).min(width);
            let mut sum = [0.0f64; 3];
            let mut count = 0.0f64;
            for y in y0..y1 {
                for x in x0..x1 {
                    sum[0] += samples.get(x, y, 0);
                    sum[1] += samples.get(x, y, 1);
                    sum[2] += samples.get(x, y, 2);
                    count += 1.0;
                }
            }
            out.set_pixel(
                out_x,
                out_y,
                [sum[0] / count, sum[1] / count, sum[2] / count],
            );
        }
    }
    Ok(out)
}

fn check(api: &LibRawApi, code: c_int, operation: &str) -> Result<()> {
    if code == 0 {
        return Ok(());
    }
    let message = unsafe { CStr::from_ptr((api.strerror)(code)) }
        .to_string_lossy()
        .into_owned();
    Err(Error::Image(format!(
        "LibRaw {operation} failed ({code}): {message}"
    )))
}

static API: OnceLock<std::result::Result<LibRawApi, String>> = OnceLock::new();

fn api() -> Result<&'static LibRawApi> {
    match API.get_or_init(LibRawApi::load) {
        Ok(api) => Ok(api),
        Err(error) => Err(Error::Unsupported(format!(
            "RAW import requires LibRaw ({error}); install libraw or convert the file to TIFF/EXR"
        ))),
    }
}

type InitFn = unsafe extern "C" fn(c_uint) -> *mut c_void;
type OpenFileFn = unsafe extern "C" fn(*mut c_void, *const c_char) -> c_int;
type UnpackFn = unsafe extern "C" fn(*mut c_void) -> c_int;
type CloseFn = unsafe extern "C" fn(*mut c_void);
type SetIntFn = unsafe extern "C" fn(*mut c_void, c_int);
type SetGammaFn = unsafe extern "C" fn(*mut c_void, c_int, f32);
type GetFloatFn = unsafe extern "C" fn(*mut c_void, c_int) -> f32;
type GetIntFn = unsafe extern "C" fn(*mut c_void) -> c_int;
type SetFloatFn = unsafe extern "C" fn(*mut c_void, c_int, f32);
type ProcessFn = unsafe extern "C" fn(*mut c_void) -> c_int;
type MakeImageFn = unsafe extern "C" fn(*mut c_void, *mut c_int) -> *mut LibRawProcessedImage;
type ClearImageFn = unsafe extern "C" fn(*mut LibRawProcessedImage);
type StrErrorFn = unsafe extern "C" fn(c_int) -> *const c_char;

struct LibRawApi {
    /// Kept alive for the lifetime of the process; all function pointers below
    /// point into this library.
    _library: libloading::Library,
    init: InitFn,
    open_file: OpenFileFn,
    unpack: UnpackFn,
    close: CloseFn,
    set_output_color: SetIntFn,
    set_output_bps: SetIntFn,
    set_no_auto_bright: SetIntFn,
    set_gamma: SetGammaFn,
    set_demosaic: SetIntFn,
    get_cam_mul: GetFloatFn,
    get_iwidth: GetIntFn,
    get_iheight: GetIntFn,
    get_raw_width: GetIntFn,
    get_raw_height: GetIntFn,
    set_user_mul: SetFloatFn,
    dcraw_process: ProcessFn,
    make_mem_image: MakeImageFn,
    dcraw_clear_mem: ClearImageFn,
    strerror: StrErrorFn,
}

impl LibRawApi {
    fn load() -> std::result::Result<Self, String> {
        let mut last_error = String::from("no LibRaw library was found");
        for name in library_names() {
            let library = match unsafe { libloading::Library::new(name) } {
                Ok(library) => library,
                Err(error) => {
                    last_error = format!("{name}: {error}");
                    continue;
                }
            };

            macro_rules! symbol {
                ($name:literal, $ty:ty) => {{
                    let symbol: libloading::Symbol<'_, $ty> = unsafe { library.get($name) }
                        .map_err(|error| format!("{name}: missing {error}"))?;
                    *symbol
                }};
            }

            return Ok(Self {
                init: symbol!(b"libraw_init", InitFn),
                open_file: symbol!(b"libraw_open_file", OpenFileFn),
                unpack: symbol!(b"libraw_unpack", UnpackFn),
                close: symbol!(b"libraw_close", CloseFn),
                set_output_color: symbol!(b"libraw_set_output_color", SetIntFn),
                set_output_bps: symbol!(b"libraw_set_output_bps", SetIntFn),
                set_no_auto_bright: symbol!(b"libraw_set_no_auto_bright", SetIntFn),
                set_gamma: symbol!(b"libraw_set_gamma", SetGammaFn),
                set_demosaic: symbol!(b"libraw_set_demosaic", SetIntFn),
                get_cam_mul: symbol!(b"libraw_get_cam_mul", GetFloatFn),
                get_iwidth: symbol!(b"libraw_get_iwidth", GetIntFn),
                get_iheight: symbol!(b"libraw_get_iheight", GetIntFn),
                get_raw_width: symbol!(b"libraw_get_raw_width", GetIntFn),
                get_raw_height: symbol!(b"libraw_get_raw_height", GetIntFn),
                set_user_mul: symbol!(b"libraw_set_user_mul", SetFloatFn),
                dcraw_process: symbol!(b"libraw_dcraw_process", ProcessFn),
                make_mem_image: symbol!(b"libraw_dcraw_make_mem_image", MakeImageFn),
                dcraw_clear_mem: symbol!(b"libraw_dcraw_clear_mem", ClearImageFn),
                strerror: symbol!(b"libraw_strerror", StrErrorFn),
                _library: library,
            });
        }
        Err(last_error)
    }
}

fn library_names() -> &'static [&'static str] {
    #[cfg(target_os = "linux")]
    {
        &["libraw.so.23", "libraw.so.22", "libraw.so.21", "libraw.so"]
    }
    #[cfg(target_os = "macos")]
    {
        &[
            "libraw.23.dylib",
            "libraw.22.dylib",
            "libraw.21.dylib",
            "libraw.dylib",
        ]
    }
    #[cfg(target_os = "windows")]
    {
        &["libraw.dll", "libraw-23.dll", "raw.dll"]
    }
    #[cfg(not(any(target_os = "linux", target_os = "macos", target_os = "windows")))]
    {
        &["libraw.so", "libraw.dylib", "libraw.dll"]
    }
}

#[repr(C)]
struct LibRawProcessedImage {
    /// `enum LibRaw_image_formats` is a C enum, i.e. an `int`.
    image_type: c_int,
    height: c_ushort,
    width: c_ushort,
    colors: c_ushort,
    bits: c_ushort,
    data_size: c_uint,
    data: [u8; 1],
}

struct RawHandle {
    api: &'static LibRawApi,
    ptr: *mut c_void,
}

impl Drop for RawHandle {
    fn drop(&mut self) {
        unsafe { (self.api.close)(self.ptr) };
    }
}

struct ProcessedImage {
    api: &'static LibRawApi,
    ptr: *mut LibRawProcessedImage,
}

impl Drop for ProcessedImage {
    fn drop(&mut self) {
        unsafe { (self.api.dcraw_clear_mem)(self.ptr) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recognizes_raw_extensions() {
        assert!(is_raw_path("photo.dng"));
        assert!(is_raw_path("photo.CR2"));
        assert!(is_raw_path("photo.NEF"));
        assert!(!is_raw_path("photo.tif"));
        assert!(!is_raw_path("photo.jpg"));
        assert!(is_dng_path("photo.dng"));
        assert!(is_dng_path("photo.DNG"));
        assert!(!is_dng_path("photo.NEF"));
        assert!(!is_dng_path("photo.jpg"));
    }

    #[test]
    fn missing_raw_file_reports_an_error() {
        let error = load_raw("/definitely/not/a/photo.dng").unwrap_err();
        let message = error.to_string();
        assert!(
            message.contains("LibRaw") || message.contains("RAW"),
            "unexpected error: {message}"
        );
    }

    #[test]
    fn scaled_dimensions_keep_aspect_ratio() {
        assert_eq!(scaled_dimensions(4000, 3000, 0), (4000, 3000));
        assert_eq!(scaled_dimensions(4000, 3000, 5000), (4000, 3000));
        assert_eq!(scaled_dimensions(4000, 3000, 2000), (2000, 1500));
        assert_eq!(scaled_dimensions(3000, 4000, 2000), (1500, 2000));
        assert_eq!(scaled_dimensions(10, 1, 3), (3, 1));
    }

    /// Decode a real fixture when one is supplied by the caller:
    /// `SPEKTRAFILM_RAW_FIXTURE=/path/to/photo.dng cargo test -p spektrafilm raw::`
    #[test]
    fn optional_raw_fixture_decodes() {
        let Ok(path) = std::env::var("SPEKTRAFILM_RAW_FIXTURE") else {
            return;
        };
        if !is_raw_path(&path) {
            return;
        }
        let image = load_raw(&path).expect("fixture should decode");
        assert!(image.width > 0 && image.height > 0);
        assert!(image.data.iter().all(|value| value.is_finite()));
        assert!(image.data.iter().any(|value| *value > 0.0));

        let scaled = load_raw_scaled(&path, RawOptions::default(), 512)
            .expect("fixture should decode scaled");
        assert!(scaled.width.max(scaled.height) <= 512);
        assert!(scaled.data.iter().all(|value| value.is_finite()));
        assert!(scaled.data.iter().any(|value| *value > 0.0));
    }
}
