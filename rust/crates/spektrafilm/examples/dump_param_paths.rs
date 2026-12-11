//! Deliberate regeneration tool for the recipe parameter-path fixture.
//!
//! Serializes the default runtime parameter tree, walks every leaf and writes a
//! flat `path -> default` map to
//! `rust/tests/fixtures/param_paths/param_paths.json`. This is
//! a deliberate tool, like the Python baselines: never run it from a test, and
//! only run it when the runtime schema genuinely changed.
//!
//! ```bash
//! cargo run -p spektrafilm --example dump_param_paths
//! cargo run -p spektrafilm --example dump_param_paths -- /tmp/param_paths.json
//! ```

#[path = "../tests/support/param_paths.rs"]
mod support;

use std::path::PathBuf;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let output = match std::env::args().nth(1) {
        Some(path) => PathBuf::from(path),
        None => support::fixture_path(),
    };

    let paths = support::default_param_paths();
    let text = serde_json::to_string_pretty(&paths)? + "\n";
    std::fs::write(&output, text)?;
    println!(
        "wrote {} parameter paths to {}",
        paths.len(),
        output.display()
    );
    Ok(())
}
