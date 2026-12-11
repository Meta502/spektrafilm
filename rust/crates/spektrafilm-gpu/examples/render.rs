//! Render one image with the GPU backend and a CPU fallback.
//!
//! ```text
//! cargo run --release -p spektrafilm-gpu --example render -- input.tif out.tif
//! cargo run --release -p spektrafilm-gpu --example render -- input.jpg out.tif \
//!     --input-color-space sRGB --input-cctf-decoding --lut 97
//! cargo run --release -p spektrafilm-gpu --example render -- input.tif out.tif --cpu
//! ```
//!
//! All supported runs use the unified GPU simulation when an adapter is
//! available. `--full` leaves spatial/stochastic effects enabled. Unsupported
//! configurations are reported explicitly by `--gpu`, or use the requested
//! automatic CPU fallback otherwise.

use std::process::ExitCode;
use std::time::Instant;

use spektrafilm::io::{load_image, save_image};
use spektrafilm::{init_params, RuntimePhotoParams};

use spektrafilm_gpu::{simulate_with_backend, Backend, BackendUsed, GpuContext, GpuOptions};

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("error: {error}");
            ExitCode::FAILURE
        }
    }
}

fn usage() -> &'static str {
    "usage: render INPUT OUTPUT [options]

Options:
  --cpu                          Force the CPU reference path
  --gpu                          Force the GPU path (no CPU fallback)
  --full                         Keep spatial/stochastic effects
  --lut N                        Native enlarger/scanner LUT size 2..64 (default 17)
  --film NAME                    Film profile slug
  --print NAME                   Print profile slug
  --input-color-space NAME       Input colour space (default ProPhoto RGB)
  --output-color-space NAME      Output colour space (default sRGB)
  --input-cctf-decoding          Decode the input transfer function (use for JPEG/PNG)
  --no-output-cctf-encoding      Write linear output
  --output-gamut ALGORITHM       off | aces_rgc | oklch | oklrab | jzazbz | cam16ucs
  --input-gamut ALGORITHM        off | xy | oklch
  --scan-film                    Scan the negative instead of printing
  --exposure-compensation-ev N   Camera exposure compensation
  --print-exposure N             Enlarger exposure
  --y-filter-shift N             Enlarger yellow filter shift
  --m-filter-shift N             Enlarger magenta filter shift
  --diffusion N                  Camera diffusion strength (0 disables, e.g. 0.5)
  --diffusion-family NAME        glimmerglass | black_pro_mist | pro_mist | cinebloom
  --diffusion-scale N            Diffusion spatial scale (default 1.0)
  --halation N                   Halation strength multiplier (default 1.0)
  --halation-scale N             Halation spatial scale multiplier (default 1.0)
  --glare                        Enable print glare
  --no-grain                     Disable film grain
  --no-auto-exposure             Disable automatic exposure
"
}

fn run() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() < 2 || args.iter().any(|a| a == "-h" || a == "--help") {
        print!("{}", usage());
        return Ok(());
    }
    let input = &args[0];
    let output = &args[1];
    let mut backend = Backend::Auto;
    let mut strict_gpu = false;
    let mut full = false;
    let mut lut_size = 17usize;
    let mut film = "kodak_portra_400".to_string();
    let mut print = "kodak_portra_endura".to_string();
    let mut input_color_space = "ProPhoto RGB".to_string();
    let mut output_color_space = "sRGB".to_string();
    let mut input_cctf_decoding = false;
    let mut output_cctf_encoding = true;
    let mut output_gamut = "cam16ucs".to_string();
    let mut input_gamut = "xy".to_string();
    let mut scan_film = false;
    let mut exposure_compensation_ev = 0.0f64;
    let mut print_exposure = 1.0f64;
    let mut y_filter_shift = 0.0f64;
    let mut m_filter_shift = 0.0f64;
    let mut diffusion = 0.0f64;
    let mut diffusion_family = "black_pro_mist".to_string();
    let mut diffusion_scale = 1.0f64;
    let mut halation = 1.0f64;
    let mut halation_scale = 1.0f64;
    let mut glare = false;
    let mut grain = true;
    let mut auto_exposure = true;

    let mut i = 2;
    while i < args.len() {
        match args[i].as_str() {
            "--cpu" => backend = Backend::Cpu,
            "--gpu" => {
                backend = Backend::Gpu;
                strict_gpu = true;
            }
            "--full" => full = true,
            "--lut" => {
                i += 1;
                lut_size = args
                    .get(i)
                    .ok_or("--lut needs a value")?
                    .parse()
                    .map_err(|_| "--lut expects an integer")?;
            }
            "--film" => {
                i += 1;
                film = args.get(i).ok_or("--film needs a value")?.clone();
            }
            "--print" => {
                i += 1;
                print = args.get(i).ok_or("--print needs a value")?.clone();
            }
            "--input-color-space" => {
                i += 1;
                input_color_space = args
                    .get(i)
                    .ok_or("--input-color-space needs a value")?
                    .clone();
            }
            "--output-color-space" => {
                i += 1;
                output_color_space = args
                    .get(i)
                    .ok_or("--output-color-space needs a value")?
                    .clone();
            }
            "--input-cctf-decoding" => input_cctf_decoding = true,
            "--no-output-cctf-encoding" => output_cctf_encoding = false,
            "--output-gamut" => {
                i += 1;
                output_gamut = args.get(i).ok_or("--output-gamut needs a value")?.clone();
            }
            "--input-gamut" => {
                i += 1;
                input_gamut = args.get(i).ok_or("--input-gamut needs a value")?.clone();
            }
            "--scan-film" => scan_film = true,
            "--exposure-compensation-ev" => {
                i += 1;
                exposure_compensation_ev = args
                    .get(i)
                    .ok_or("--exposure-compensation-ev needs a value")?
                    .parse()
                    .map_err(|_| "--exposure-compensation-ev expects a number")?;
            }
            "--print-exposure" => {
                i += 1;
                print_exposure = args
                    .get(i)
                    .ok_or("--print-exposure needs a value")?
                    .parse()
                    .map_err(|_| "--print-exposure expects a number")?;
            }
            "--y-filter-shift" => {
                i += 1;
                y_filter_shift = args
                    .get(i)
                    .ok_or("--y-filter-shift needs a value")?
                    .parse()
                    .map_err(|_| "--y-filter-shift expects a number")?;
            }
            "--m-filter-shift" => {
                i += 1;
                m_filter_shift = args
                    .get(i)
                    .ok_or("--m-filter-shift needs a value")?
                    .parse()
                    .map_err(|_| "--m-filter-shift expects a number")?;
            }
            "--diffusion" => {
                i += 1;
                diffusion = args
                    .get(i)
                    .ok_or("--diffusion needs a value")?
                    .parse()
                    .map_err(|_| "--diffusion expects a number")?;
            }
            "--diffusion-family" => {
                i += 1;
                diffusion_family = args
                    .get(i)
                    .ok_or("--diffusion-family needs a value")?
                    .clone();
            }
            "--diffusion-scale" => {
                i += 1;
                diffusion_scale = args
                    .get(i)
                    .ok_or("--diffusion-scale needs a value")?
                    .parse()
                    .map_err(|_| "--diffusion-scale expects a number")?;
            }
            "--halation" => {
                i += 1;
                halation = args
                    .get(i)
                    .ok_or("--halation needs a value")?
                    .parse()
                    .map_err(|_| "--halation expects a number")?;
            }
            "--halation-scale" => {
                i += 1;
                halation_scale = args
                    .get(i)
                    .ok_or("--halation-scale needs a value")?
                    .parse()
                    .map_err(|_| "--halation-scale expects a number")?;
            }
            "--glare" => glare = true,
            "--no-grain" => grain = false,
            "--no-auto-exposure" => auto_exposure = false,
            other => return Err(format!("unknown option {other}").into()),
        }
        i += 1;
    }

    if diffusion > 0.0 || halation != 1.0 || halation_scale != 1.0 {
        full = true;
    }

    let mut params: RuntimePhotoParams = init_params(&film, &print)?;
    params.io.input_color_space = input_color_space;
    params.io.output_color_space = output_color_space;
    params.io.input_cctf_decoding = input_cctf_decoding;
    params.io.output_cctf_encoding = output_cctf_encoding;
    params.io.output_gamut_compress.algorithm = output_gamut;
    params.io.input_gamut_compress.algorithm = input_gamut;
    params.io.scan_film = scan_film;
    params.camera.exposure_compensation_ev = exposure_compensation_ev;
    params.camera.auto_exposure = auto_exposure;
    params.enlarger.print_exposure = print_exposure;
    params.enlarger.y_filter_shift = y_filter_shift;
    params.enlarger.m_filter_shift = m_filter_shift;
    params.camera.diffusion_filter.active = diffusion > 0.0;
    params.camera.diffusion_filter.strength = diffusion;
    params.camera.diffusion_filter.filter_family = diffusion_family;
    params.camera.diffusion_filter.spatial_scale = diffusion_scale;
    if glare {
        params.print_render.glare.active = true;
    }
    if !grain {
        params.film_render.grain.active = false;
    }
    params.film_render.halation.halation_amount = halation;
    params.film_render.halation.halation_spatial_scale = halation_scale;
    params.settings.use_enlarger_lut = true;
    params.settings.use_scanner_lut = true;
    params.settings.use_fast_stats = true;
    params.settings.lut_resolution = lut_size;
    if !full {
        params.debug.deactivate_spatial_effects = true;
        params.debug.deactivate_stochastic_effects = true;
    }

    if let Some(context) = GpuContext::new() {
        let info = context.info();
        eprintln!(
            "gpu: {} ({:?}, {:?})",
            info.name, info.backend, info.device_type
        );
    } else {
        eprintln!("gpu: no suitable adapter; CPU fallback only");
    }

    let image = if spektrafilm::raw::is_raw_path(input) {
        params.io.input_color_space = "ProPhoto RGB".to_string();
        params.io.input_cctf_decoding = false;
        eprintln!("raw: LibRaw -> linear ProPhoto RGB");
        spektrafilm::raw::load_raw(input)?
    } else {
        load_image(input)?
    };
    eprintln!(
        "input: {}x{} {input} (film {}, print {})",
        image.width,
        image.height,
        params.film.stock(),
        params.print.stock()
    );
    let options = GpuOptions {
        backend,
        fallback_to_cpu: !strict_gpu,
        ..GpuOptions::default()
    };

    let start = Instant::now();
    let (result, used) = simulate_with_backend(&image, &params, &options)?;
    let elapsed = start.elapsed();
    save_image(output, &result, 16)?;
    eprintln!(
        "{}x{} rendered with {used:?} in {elapsed:.2?} (native LUT {lut_size}³) -> {output}",
        result.width, result.height
    );
    if used == BackendUsed::Cpu && backend != Backend::Cpu && !full {
        eprintln!("note: GPU execution failed; the CPU reference path was used");
    }
    Ok(())
}
