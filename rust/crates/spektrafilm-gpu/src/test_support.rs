//! Test-only process isolation for cases that inspect process-global GPU state.
//!
//! The default libtest runner executes tests in parallel. A few tests intentionally assert
//! process-wide allocation counters or the bounded one-entry prepared cache. Other GPU tests
//! allocate mapped buffers or replace that cache while running, so those assertions are only
//! meaningful in a process where the test owns the globals. Spawn the same test binary for one
//! exact test instead of changing production allocation or cache ownership.

use std::process::Command;

/// Returns true in the isolated child (the caller should run its body).
/// In the parent, spawns the child and returns false after the child passes.
pub(crate) fn isolate(test_name: &str, child_env: &str) -> bool {
    if std::env::var_os(child_env).is_some() {
        return true;
    }
    let status = Command::new(std::env::current_exe().expect("test executable path"))
        .arg(test_name)
        .args(["--exact", "--test-threads=1", "--nocapture"])
        .env(child_env, "1")
        .status()
        .expect("spawn isolated GPU test process");
    assert!(
        status.success(),
        "isolated test {test_name} failed: {status}"
    );
    false
}
