// GPUI links against libxkbcommon-x11 on Linux.  Many distributions ship the
// runtime library (`libxkbcommon-x11.so.0`) but only create the unversioned
// linker symlink when the `-devel` package is installed.  If the symlink is
// missing, expose the versioned library to the linker from OUT_DIR so the
// GUI remains buildable on a runtime-only system.
#[cfg(target_os = "linux")]
fn main() {
    use std::path::Path;

    println!("cargo:rerun-if-changed=build.rs");

    let standard_dirs = [
        "/usr/lib",
        "/usr/lib64",
        "/usr/lib/x86_64-linux-gnu",
        "/usr/lib/aarch64-linux-gnu",
        "/usr/local/lib",
        "/usr/local/lib64",
        "/lib",
        "/lib64",
        "/lib/x86_64-linux-gnu",
        "/lib/aarch64-linux-gnu",
    ];
    if standard_dirs
        .iter()
        .any(|dir| Path::new(dir).join("libxkbcommon-x11.so").exists())
    {
        return;
    }

    let mut source = None;
    for dir in standard_dirs {
        for name in ["libxkbcommon-x11.so.0", "libxkbcommon-x11.so"] {
            let candidate = Path::new(dir).join(name);
            if candidate.exists() {
                source = Some(candidate);
                break;
            }
        }
        if source.is_some() {
            break;
        }
    }

    let Some(source) = source else {
        return;
    };
    let Ok(out_dir) = std::env::var("OUT_DIR") else {
        return;
    };
    let link = Path::new(&out_dir).join("libxkbcommon-x11.so");
    if !link.exists() {
        let _ = std::os::unix::fs::symlink(&source, &link);
    }
    println!("cargo:rustc-link-search=native={out_dir}");
}

#[cfg(not(target_os = "linux"))]
fn main() {}
