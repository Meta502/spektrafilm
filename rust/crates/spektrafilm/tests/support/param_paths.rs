//! Shared schema-drift support for the recipe parameter paths.
//!
//! Included by both `tests/param_paths.rs` (the guardrail) and
//! `examples/dump_param_paths.rs` (the deliberate regeneration tool) so the
//! fixture's shape and location have one definition.

use std::collections::BTreeMap;
use std::path::PathBuf;

use serde_json::Value;
use spektrafilm::params::RuntimePhotoParams;

/// Top-level groups that make up a recipe's parameter tree. `film` and `print`
/// are profile identity, not recipe parameters, and never travel in
/// `recipeParams`.
pub const PARAM_GROUPS: &[&str] = &[
    "camera",
    "enlarger",
    "scanner",
    "film_render",
    "print_render",
    "io",
    "debug",
    "settings",
    "taps",
    "input_adjust",
];

/// Walk a JSON value, collecting every leaf as a dotted path.
pub fn flatten(value: &Value, prefix: &str, out: &mut BTreeMap<String, Value>) {
    match value {
        Value::Object(object) => {
            for (key, child) in object {
                let path = if prefix.is_empty() {
                    key.clone()
                } else {
                    format!("{prefix}.{key}")
                };
                flatten(child, &path, out);
            }
        }
        leaf => {
            out.insert(prefix.to_string(), leaf.clone());
        }
    }
}

/// Every leaf path of the default runtime tree, with its default value.
pub fn default_param_paths() -> BTreeMap<String, Value> {
    let defaults = RuntimePhotoParams::new(
        spektrafilm::profile::Profile::default(),
        spektrafilm::profile::Profile::default(),
    );
    let value = serde_json::to_value(defaults).expect("default params should serialize");
    let mut paths = BTreeMap::new();
    for group in PARAM_GROUPS {
        if let Some(child) = value.get(*group) {
            flatten(child, group, &mut paths);
        }
    }
    paths
}

/// The committed fixture path, relative to this crate.
pub fn fixture_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/param_paths/param_paths.json")
}
