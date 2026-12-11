use std::process::ExitCode;

use spektrafilm::error::{Error, Result};
use spektrafilm::io::{load_image, save_image};
use spektrafilm::raw::{is_raw_path, load_raw_with, RawOptions, RawWhiteBalance};
use spektrafilm::{init_params, list_profiles, simulate, Profile};

fn usage() -> &'static str {
    "spektrafilm — spectral film simulation

Usage:
  spektrafilm INPUT OUTPUT [options]
  spektrafilm --list-profiles

Options:
  --film NAME                  Film profile slug (default: kodak_portra_400)
  --print NAME                 Print paper profile slug (default: kodak_portra_endura)
  --film-file PATH             Load the film profile from an external JSON data pack
  --print-file PATH            Load the print profile from an external JSON data pack
  --profiles-dir PATH          Resolve --film/--print slugs from this profile directory
  --input-color-space NAME     Input colour space (default: ProPhoto RGB)
  --output-color-space NAME    Output colour space (default: sRGB)
  --input-cctf-decoding        Decode the input transfer function
  --no-output-cctf-encoding    Skip the output transfer function
  --output-gamut ALGORITHM     off | aces_rgc | oklch | oklrab | jzazbz | cam16ucs
  --input-gamut ALGORITHM      off | xy | oklch
  --scan-film                  Scan the negative instead of printing
  --exposure-compensation-ev N Camera exposure compensation (default: 0)
  --print-exposure N           Enlarger exposure (default: 1)
  --y-filter-shift N           Enlarger yellow filter shift (default: 0)
  --m-filter-shift N           Enlarger magenta filter shift (default: 0)
  --no-auto-exposure           Disable automatic exposure
  --raw-white-balance MODE     RAW white balance: as_shot | daylight (default: as_shot)
  --tiled                      Use the bounded-memory tiled engine
  --full-frame                 Force the full-frame reference engine
  --tile-size N                Tiled engine tile size (default: 384)
  --tile-workers N             Limit concurrent tiled workers
  --lut-mode                   Deterministic per-pixel transform (disables spatial/stochastic effects)
  --bit-depth N                Output TIFF/EXR bit depth (default: 16)
"
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}

fn parse_value(args: &[String], i: &mut usize) -> Result<String> {
    *i += 1;
    args.get(*i)
        .cloned()
        .ok_or_else(|| Error::InvalidParameter("missing option value".to_string()))
}

fn parse_f64(args: &[String], i: &mut usize) -> Result<f64> {
    parse_value(args, i)?
        .parse()
        .map_err(|_| Error::InvalidParameter("expected a number".to_string()))
}

fn run() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() || args.iter().any(|a| a == "-h" || a == "--help") {
        print!("{}", usage());
        return Ok(());
    }
    if args.iter().any(|a| a == "--list-profiles") {
        for p in list_profiles() {
            println!("{p}");
        }
        return Ok(());
    }

    let mut film = "kodak_portra_400".to_string();
    let mut print = "kodak_portra_endura".to_string();
    let mut film_file: Option<String> = None;
    let mut print_file: Option<String> = None;
    let mut profiles_dir: Option<String> = None;
    let mut input_color_space = "ProPhoto RGB".to_string();
    let mut output_color_space = "sRGB".to_string();
    let mut input_cctf_decoding = false;
    let mut output_cctf_encoding = true;
    let mut output_gamut = "cam16ucs".to_string();
    let mut input_gamut = "xy".to_string();
    let mut scan_film = false;
    let mut exposure_compensation_ev = 0.0;
    let mut print_exposure = 1.0;
    let mut y_filter_shift = 0.0;
    let mut m_filter_shift = 0.0;
    let mut auto_exposure = true;
    let mut raw_white_balance = RawWhiteBalance::AsShot;
    let mut tiled = false;
    let mut tiled_explicit = false;
    let mut tile_size = 384usize;
    let mut tile_workers: Option<usize> = None;
    let mut lut_mode = false;
    let mut bit_depth = 16u8;

    let mut positional: Vec<String> = Vec::new();
    let mut i = 0;
    while i < args.len() {
        let arg = &args[i];
        match arg.as_str() {
            "--film" => film = parse_value(&args, &mut i)?,
            "--print" => print = parse_value(&args, &mut i)?,
            "--film-file" => film_file = Some(parse_value(&args, &mut i)?),
            "--print-file" => print_file = Some(parse_value(&args, &mut i)?),
            "--profiles-dir" => profiles_dir = Some(parse_value(&args, &mut i)?),
            "--input-color-space" => input_color_space = parse_value(&args, &mut i)?,
            "--output-color-space" => output_color_space = parse_value(&args, &mut i)?,
            "--input-cctf-decoding" => input_cctf_decoding = true,
            "--no-output-cctf-encoding" => output_cctf_encoding = false,
            "--output-gamut" => output_gamut = parse_value(&args, &mut i)?,
            "--input-gamut" => input_gamut = parse_value(&args, &mut i)?,
            "--scan-film" => scan_film = true,
            "--exposure-compensation-ev" => exposure_compensation_ev = parse_f64(&args, &mut i)?,
            "--print-exposure" => print_exposure = parse_f64(&args, &mut i)?,
            "--y-filter-shift" => y_filter_shift = parse_f64(&args, &mut i)?,
            "--m-filter-shift" => m_filter_shift = parse_f64(&args, &mut i)?,
            "--no-auto-exposure" => auto_exposure = false,
            "--raw-white-balance" => {
                raw_white_balance = match parse_value(&args, &mut i)?.as_str() {
                    "as_shot" => RawWhiteBalance::AsShot,
                    "daylight" => RawWhiteBalance::Daylight,
                    other => {
                        return Err(Error::InvalidParameter(format!(
                            "unknown RAW white balance '{other}' (expected as_shot or daylight)"
                        )))
                    }
                };
            }
            "--tiled" => {
                tiled = true;
                tiled_explicit = true;
            }
            "--full-frame" => {
                tiled = false;
                tiled_explicit = true;
            }
            "--tile-size" => {
                tile_size = parse_value(&args, &mut i)?
                    .parse()
                    .map_err(|_| Error::InvalidParameter("expected a tile size".to_string()))?;
            }
            "--tile-workers" => {
                tile_workers =
                    Some(parse_value(&args, &mut i)?.parse().map_err(|_| {
                        Error::InvalidParameter("expected a worker count".to_string())
                    })?);
            }
            "--lut-mode" => lut_mode = true,
            "--bit-depth" => bit_depth = parse_value(&args, &mut i)?.parse().unwrap_or(16),
            other if other.starts_with('-') => {
                return Err(Error::InvalidParameter(format!("unknown option {other}")))
            }
            other => positional.push(other.to_string()),
        }
        i += 1;
    }
    if positional.len() != 2 {
        return Err(Error::InvalidParameter(
            "expected INPUT and OUTPUT paths".to_string(),
        ));
    }
    let input = &positional[0];
    let output = &positional[1];

    let mut params = match &profiles_dir {
        Some(dir) => spektrafilm::RuntimePhotoParams::new(
            spektrafilm::io::load_profile_from_dir(dir, &film)?,
            spektrafilm::io::load_profile_from_dir(dir, &print)?,
        ),
        None => init_params(&film, &print)?,
    };
    if let Some(path) = film_file {
        params.film = spektrafilm::io::load_profile_path(path)?;
    }
    if let Some(path) = print_file {
        params.print = spektrafilm::io::load_profile_path(path)?;
    }
    params.io.input_color_space = input_color_space.clone();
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
    params.debug.lut_mode = lut_mode;

    let raw_input = is_raw_path(input);
    let image = if raw_input {
        if input_color_space != "ProPhoto RGB" {
            eprintln!(
                "spektrafilm: RAW input is decoded to linear ProPhoto RGB; ignoring --input-color-space {}",
                input_color_space
            );
        }
        params.io.input_color_space = "ProPhoto RGB".to_string();
        params.io.input_cctf_decoding = false;
        eprintln!("spektrafilm: decoding RAW with LibRaw -> linear ProPhoto RGB");
        load_raw_with(
            input,
            RawOptions {
                white_balance: raw_white_balance,
                ..RawOptions::default()
            },
        )?
    } else {
        load_image(input)?
    };
    eprintln!(
        "spektrafilm: {}x{} {} -> {} (film {}, print {})",
        image.width,
        image.height,
        input,
        output,
        params.film.stock(),
        params.print.stock()
    );
    let use_tiled = if tiled_explicit { tiled } else { raw_input };
    if use_tiled {
        params.settings.use_enlarger_lut = true;
        params.settings.use_scanner_lut = true;
        params.settings.use_fast_stats = true;
    }
    let out = if use_tiled {
        eprintln!(
            "spektrafilm: using the tiled engine ({} px tiles)",
            tile_size
        );
        let mut options = spektrafilm::TiledOptions::default()
            .with_tile_size(tile_size)
            .with_precision(spektrafilm::Precision::F32);
        if let Some(workers) = tile_workers {
            options = options.with_workers(workers);
        }
        spektrafilm::simulate_tiled_owned(image, &params, &options)?
    } else {
        simulate(&image, &params)?
    };
    save_image(output, &out, bit_depth)?;
    eprintln!("spektrafilm: wrote {}", output);
    Ok(())
}

#[allow(dead_code)]
fn _profile_type(p: &Profile) -> &str {
    p.profile_type()
}
