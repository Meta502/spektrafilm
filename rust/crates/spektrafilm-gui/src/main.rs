#![allow(dead_code)]

mod app;
mod manifest;
mod pipeline;
mod state;

use std::path::PathBuf;

use pipeline::ProfileOverrides;

fn usage() -> &'static str {
    "spektrafilm-gui — GPUI desktop GUI for spektrafilm

Usage:
  spektrafilm-gui [options]

Options:
  --profiles-dir PATH   Resolve bundled slugs from this profile pack directory
  --film-file PATH      Add this external film profile to the film dropdown
  --print-file PATH     Add this external print paper to the paper dropdown
  -h, --help            Show this help
"
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut overrides = ProfileOverrides::default();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--profiles-dir" => {
                i += 1;
                if let Some(value) = args.get(i) {
                    overrides.profiles_dir = Some(PathBuf::from(value));
                }
            }
            "--film-file" => {
                i += 1;
                if let Some(value) = args.get(i) {
                    overrides.film_file = Some(PathBuf::from(value));
                }
            }
            "--print-file" => {
                i += 1;
                if let Some(value) = args.get(i) {
                    overrides.print_file = Some(PathBuf::from(value));
                }
            }
            "-h" | "--help" => {
                print!("{}", usage());
                return;
            }
            other => {
                eprintln!("unknown option {other}");
                eprintln!("{}", usage());
                return;
            }
        }
        i += 1;
    }
    pipeline::configure(overrides);
    app::run();
}
