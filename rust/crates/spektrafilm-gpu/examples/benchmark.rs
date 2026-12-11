//! Bounded full-pipeline benchmark with allocation telemetry.
//!
//! ```text
//! cargo run --release -p spektrafilm-gpu --example benchmark
//! cargo run --release -p spektrafilm-gpu --example benchmark -- --sizes 256,512,768,1024
//! ```
//!
//! Do not use unbounded sizes to diagnose a full-resolution freeze. Every case
//! requires the unified GPU path (never CPU fallback), and the sweep stops on
//! an error or a 3 GiB buffer high-water mark.

use std::process::ExitCode;
use std::time::Instant;

use spektrafilm::{init_params, RgbImage, RuntimePhotoParams};
use spektrafilm_gpu::{simulate_gpu, Backend, GpuContext, GpuOptions};

const DEFAULT_SIZES: [usize; 4] = [256, 512, 768, 1024];
macro_rules! success_columns {
    () => {
        "{long_edge}_{megapixels:.4},{:.3},{:.4},{},{:.2},{:.2},{}"
    };
}
const PEAK_ABORT_BYTES: u64 = 3 * 1024 * 1024 * 1024;

fn peak_rss_bytes() -> Option<u64> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    let line = status.lines().find(|line| line.starts_with("VmHWM:"))?;
    let kib = line.split_whitespace().nth(1)?.parse::<u64>().ok()?;
    Some(kib * 1024)
}

fn format_rss_mib(bytes: Option<u64>) -> String {
    bytes.map_or_else(
        || "unknown".to_string(),
        |value| format!("{:.2}", value as f64 / (1024.0 * 1024.0)),
    )
}

fn format_rss_bytes(bytes: Option<u64>) -> String {
    bytes.map_or_else(|| "unknown".to_string(), |value| value.to_string())
}

fn full_parameters() -> RuntimePhotoParams {
    let mut params = init_params("kodak_gold_200", "kodak_portra_endura").unwrap();
    params.settings.use_enlarger_lut = true;
    params.settings.use_scanner_lut = true;
    params.settings.lut_resolution = 9;
    params.settings.use_fast_stats = true;
    params.io.output_gamut_compress.algorithm = "cam16ucs".to_string();
    params.camera.diffusion_filter.active = true;
    params.camera.diffusion_filter.strength = 0.5;
    params.camera.diffusion_filter.filter_family = "black_pro_mist".to_string();
    params.enlarger.diffusion_filter.active = true;
    params.enlarger.diffusion_filter.strength = 0.25;
    params.enlarger.diffusion_filter.filter_family = "black_pro_mist".to_string();
    params
}

fn main() -> ExitCode {
    run(std::env::args().skip(1).collect())
}

fn run(arguments: Vec<String>) -> ExitCode {
    let mut no_diffusion = false;
    let mut allow_large = false;
    let mut max_live_gib = None;
    let mut sizes = DEFAULT_SIZES.to_vec();
    let mut index = 0;
    while index < arguments.len() {
        match arguments[index].as_str() {
            "--no-diffusion" => no_diffusion = true,
            "--allow-large" => allow_large = true,
            "--sizes" => {
                index += 1;
                let Some(values) = arguments.get(index) else {
                    eprintln!("--sizes requires comma-separated dimensions");
                    return ExitCode::FAILURE;
                };
                sizes = values
                    .split(',')
                    .filter_map(|value| value.parse::<usize>().ok())
                    .collect();
            }
            "--max-live-gib" => {
                index += 1;
                let Some(value) = arguments
                    .get(index)
                    .and_then(|value| value.parse::<f64>().ok())
                else {
                    eprintln!("--max-live-gib requires a finite positive number");
                    return ExitCode::FAILURE;
                };
                if !value.is_finite() || value <= 0.0 || value > 16.0 {
                    eprintln!("--max-live-gib must be in (0,16]");
                    return ExitCode::FAILURE;
                }
                max_live_gib = Some(value);
            }
            unknown => {
                eprintln!("unknown option {unknown}");
                return ExitCode::FAILURE;
            }
        }
        index += 1;
    }
    if sizes.is_empty()
        || sizes
            .iter()
            .any(|size| *size == 0 || (!allow_large && *size > 2048))
    {
        eprintln!(
            "sizes must be nonzero; dimensions above 2048 require --allow-large and --max-live-gib N"
        );
        return ExitCode::FAILURE;
    }
    if allow_large && max_live_gib.is_none() {
        eprintln!("--allow-large requires an explicit --max-live-gib N resource budget");
        return ExitCode::FAILURE;
    }

    let Some(context) = GpuContext::new() else {
        eprintln!("no non-software Vulkan 1.1 compute adapter");
        return ExitCode::FAILURE;
    };
    eprintln!(
        "adapter: {} ({:?}), strict full effects, cumulative sizes: {sizes:?}",
        context.info().name,
        context.info().device_type
    );

    let mut params = full_parameters();
    if no_diffusion {
        params.camera.diffusion_filter.active = false;
        params.enlarger.diffusion_filter.active = false;
        eprintln!("variant: camera/enlarger FFT diffusion disabled");
    }
    let options = GpuOptions {
        backend: Backend::Gpu,
        fallback_to_cpu: false,
        effects: true,
        max_band_bytes: if allow_large {
            2 * 1024 * 1024 * 1024
        } else {
            64 * 1024 * 1024
        },
        max_live_bytes: max_live_gib.map_or(3 * 1024 * 1024 * 1024, |gib| {
            (gib * 1024.0 * 1024.0 * 1024.0) as u64
        }),
        ..GpuOptions::default()
    };

    println!("edge_megapixels,elapsed_ms,megapixels_per_second,peak_live_buffers,peak_live_mib,allocated_mib,process_peak_rss_mib");
    for long_edge in sizes {
        let width = long_edge;
        let height = (long_edge * 3 / 4).max(1);
        let image = RgbImage::from_fn(width, height, |x, y| {
            let fx = x as f64 / (width.max(2) - 1) as f64;
            let fy = y as f64 / (height.max(2) - 1) as f64;
            [
                0.015 + 0.8 * fx,
                0.025 + 0.65 * fy,
                0.035 + 0.5 * (fx + fy) * 0.5,
            ]
        });
        let before = GpuContext::allocation_stats().total_allocated_bytes;
        let started = Instant::now();
        let result = simulate_gpu(&image, &params, &options);
        let elapsed = started.elapsed();
        let stats = GpuContext::allocation_stats();
        let allocated_mib = (stats.total_allocated_bytes - before) as f64 / (1024.0 * 1024.0);
        let megapixels = (width * height) as f64 / 1_000_000.0;
        match result {
            Ok(output) => {
                assert_eq!(output.width, width);
                assert_eq!(output.height, height);
                println!(
                    success_columns!(),
                    elapsed.as_secs_f64() * 1000.0,
                    megapixels / elapsed.as_secs_f64(),
                    stats.peak_live_buffers,
                    stats.peak_live_bytes as f64 / (1024.0 * 1024.0),
                    allocated_mib,
                    format_rss_mib(peak_rss_bytes()),
                    long_edge = long_edge,
                    megapixels = megapixels,
                );
            }
            Err(error) => {
                eprintln!(
                    "{long_edge}: stopped instead of ignoring/falling back: {error}; peak=({} buffers, {} bytes), process_peak_rss={} bytes",
                    stats.peak_live_buffers,
                    stats.peak_live_bytes,
                    format_rss_bytes(peak_rss_bytes()),
                );
                return ExitCode::FAILURE;
            }
        }
        if stats.peak_live_bytes > PEAK_ABORT_BYTES {
            eprintln!(
                "{long_edge}: stopped: peak buffer allocation exceeded 3 GiB ({} bytes)",
                stats.peak_live_bytes
            );
            return ExitCode::FAILURE;
        }
    }
    ExitCode::SUCCESS
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn csv_does_not_truncate_process_rss_values() {
        let long_edge = 128usize;
        let megapixels = 1.0f64;
        let unknown = format!(
            success_columns!(),
            1.5,
            2.5,
            3,
            4.5,
            5.5,
            format_rss_mib(None),
            long_edge = long_edge,
            megapixels = megapixels
        );
        assert!(unknown.ends_with(",unknown"), "{unknown}");
        let measured = format!(
            success_columns!(),
            1.5,
            2.5,
            3,
            4.5,
            5.5,
            format_rss_mib(Some(1024 * 1024)),
            long_edge = long_edge,
            megapixels = megapixels
        );
        assert!(measured.ends_with(",1.00"), "{measured}");
    }

    #[test]
    fn unknown_process_rss_is_not_reported_as_zero() {
        assert_eq!(format_rss_mib(None), "unknown");
        assert_eq!(format_rss_bytes(None), "unknown");
        assert_eq!(format_rss_mib(Some(1024 * 1024)), "1.00");
        assert_eq!(format_rss_bytes(Some(4096)), "4096");
    }

    #[test]
    fn allocation_failure_returns_failure_exit_code() {
        assert!(
            spektrafilm_gpu::gpu_available(),
            "the allocation-guard regression requires a real Vulkan adapter"
        );
        let status = run(vec![
            "--sizes".to_string(),
            "256".to_string(),
            "--max-live-gib".to_string(),
            "0.000000001".to_string(),
        ]);
        assert_eq!(status, ExitCode::FAILURE);
    }
}
