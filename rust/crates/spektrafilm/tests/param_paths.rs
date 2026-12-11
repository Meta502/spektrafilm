//! Schema-drift guardrail for the recipe parameter paths.
//!
//! The Android recipe editor mirrors the engine's runtime parameter tree with
//! dotted path strings. A Rust rename would silently drop recipe values, so the
//! committed fixture records every leaf path and its default value. Regenerate
//! it deliberately, never as a test side effect:
//!
//! ```bash
//! cargo run -p spektrafilm --example dump_param_paths
//! ```

#[path = "support/param_paths.rs"]
mod support;

use std::collections::BTreeMap;

use serde_json::Value;

#[test]
fn committed_param_paths_match_the_engine() {
    let expected = support::default_param_paths();
    let text = std::fs::read_to_string(support::fixture_path())
        .expect("param_paths.json is committed; regenerate it deliberately");
    let committed: BTreeMap<String, Value> =
        serde_json::from_str(&text).expect("fixture should parse");
    assert_eq!(
        committed, expected,
        "runtime parameter paths drifted; regenerate the fixture with \
         `cargo run -p spektrafilm --example dump_param_paths`"
    );
}
