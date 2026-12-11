//! Standalone launcher for isolated global/fused Stockham experiments.
//! This file is profiling scaffolding and is not part of the production graph.

#[path = "../src/reference/fft_bench.rs"]
mod fft_bench;

fn main() -> std::process::ExitCode {
    fft_bench::main()
}
