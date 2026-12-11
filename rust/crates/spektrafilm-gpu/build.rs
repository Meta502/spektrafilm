use sha2::{Digest, Sha256};
use std::error::Error;
use std::fs;
use std::path::{Path, PathBuf};

fn shader_sources(directory: &Path, files: &mut Vec<PathBuf>) -> Result<(), Box<dyn Error>> {
    println!("cargo:rerun-if-changed={}", directory.display());
    let mut entries = fs::read_dir(directory)?.collect::<Result<Vec<_>, _>>()?;
    entries.sort_by_key(|entry| entry.file_name());
    for entry in entries {
        let path = entry.path();
        if path.is_dir() {
            shader_sources(&path, files)?;
        } else if path
            .extension()
            .is_some_and(|extension| extension == "wgsl")
        {
            files.push(path);
        }
    }
    Ok(())
}

fn main() -> Result<(), Box<dyn Error>> {
    let mut files = Vec::new();
    shader_sources(Path::new("src"), &mut files)?;
    files.sort();
    let mut hash = Sha256::new();
    for path in files {
        let relative = path
            .to_str()
            .ok_or("WGSL path is not UTF-8")?
            .replace('\\', "/");
        hash.update(relative.as_bytes());
        hash.update([0]);
        hash.update(fs::read(&path)?);
        hash.update([0xff]);
        println!("cargo:rerun-if-changed={}", path.display());
    }
    let generated = format!(
        "pub const SHADER_BUNDLE_SHA256: &str = \"{:x}\";\n",
        hash.finalize()
    );
    let output = PathBuf::from(std::env::var_os("OUT_DIR").ok_or("OUT_DIR is missing")?);
    fs::write(output.join("shader_bundle.rs"), generated)?;
    Ok(())
}
