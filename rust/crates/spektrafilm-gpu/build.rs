use naga::back::spv;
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

fn compile_spirv(
    source: &str,
    label: &str,
    no_contraction: bool,
) -> Result<Vec<u32>, Box<dyn Error>> {
    let module = naga::front::wgsl::parse_str(source)
        .map_err(|error| format!("{label} WGSL parse failed: {error:?}"))?;
    let info = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    )
    .validate(&module)
    .map_err(|error| format!("{label} WGSL validation failed: {error:?}"))?;
    let options = spv::Options {
        lang_version: (1, 3),
        capabilities: Some([spv::Capability::Shader].into_iter().collect()),
        ..Default::default()
    };
    let pipeline = spv::PipelineOptions {
        shader_stage: naga::ShaderStage::Compute,
        entry_point: "main".to_owned(),
    };
    let mut words = spv::write_vec(&module, &info, &options, Some(&pipeline))
        .map_err(|error| format!("{label} SPIR-V compilation failed: {error:?}"))?;
    if no_contraction {
        const OP_EXT_INST: u32 = 12;
        const OP_TYPE_VOID: u32 = 19;
        const OP_DECORATE: u32 = 71;
        const NO_CONTRACTION: u32 = 31;
        const GLSL_FMA: u32 = 50;
        let mut insertion = words.len();
        let mut decorations = Vec::new();
        let mut offset = 5usize;
        while offset < words.len() {
            let word_count = (words[offset] >> 16) as usize;
            if word_count == 0 || offset + word_count > words.len() {
                return Err(format!("{label} emitted malformed SPIR-V").into());
            }
            let opcode = words[offset] & 0xffff;
            if opcode == OP_TYPE_VOID && insertion == words.len() {
                insertion = offset;
            }
            if matches!(opcode, 127 | 129 | 131 | 133 | 136)
                || (opcode == OP_EXT_INST && words[offset + 4] == GLSL_FMA)
            {
                let result_id = words[offset + 2];
                decorations.extend([(3 << 16) | OP_DECORATE, result_id, NO_CONTRACTION]);
            }
            offset += word_count;
        }
        if insertion == words.len() {
            return Err(format!("{label} SPIR-V has no type declaration section").into());
        }
        words.splice(insertion..insertion, decorations);
    }
    Ok(words)
}

fn concat_files(paths: &[&str]) -> Result<String, Box<dyn Error>> {
    let mut combined = String::new();
    for (index, path) in paths.iter().enumerate() {
        if index > 0 {
            combined.push('\n');
        }
        combined.push_str(&fs::read_to_string(path)?);
    }
    Ok(combined)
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

    let spirv_dir = output.join("balanced_spirv");
    fs::create_dir_all(&spirv_dir)?;

    let balanced_shaders: &[(&str, &[&str], bool)] = &[
        (
            "BASE",
            &[
                "src/execution/balanced/tile.wgsl",
                "src/reference/transfer.wgsl",
                "src/execution/balanced/base.wgsl",
            ],
            false,
        ),
        ("MIDGRAY", &["src/execution/balanced/midgray.wgsl"], false),
        (
            "PRINT",
            &[
                "src/execution/balanced/tile.wgsl",
                "src/execution/balanced/print.wgsl",
            ],
            false,
        ),
        (
            "SCAN",
            &[
                "src/execution/balanced/tile.wgsl",
                "src/execution/balanced/scan.wgsl",
            ],
            true,
        ),
        (
            "TRANSFORM",
            &[
                "src/execution/balanced/tile.wgsl",
                "src/reference/transfer.wgsl",
                "src/execution/balanced/transform.wgsl",
            ],
            false,
        ),
        (
            "PACK",
            &[
                "src/execution/balanced/tile.wgsl",
                "src/reference/transfer.wgsl",
                "src/execution/balanced/pack.wgsl",
            ],
            false,
        ),
        (
            "SCAN_PACK",
            &[
                "src/execution/balanced/tile.wgsl",
                "src/reference/transfer.wgsl",
                "src/execution/balanced/scan_pack.wgsl",
            ],
            true,
        ),
        (
            "TRANSFORM_PACK",
            &[
                "src/execution/balanced/tile.wgsl",
                "src/reference/transfer.wgsl",
                "src/execution/balanced/transform_pack.wgsl",
            ],
            false,
        ),
        (
            "GRAIN",
            &[
                "src/execution/balanced/tile.wgsl",
                "src/execution/balanced/grain.wgsl",
            ],
            false,
        ),
        (
            "GRAIN_LAYERS",
            &[
                "src/execution/balanced/tile.wgsl",
                "src/execution/balanced/grain_layers.wgsl",
            ],
            false,
        ),
        (
            "HALATION",
            &[
                "src/execution/balanced/tile.wgsl",
                "src/execution/balanced/halation.wgsl",
            ],
            false,
        ),
        (
            "HALATION_RESAMPLE",
            &["src/execution/balanced/halation_resample.wgsl"],
            false,
        ),
        (
            "DIFFUSION",
            &[
                "src/execution/balanced/tile.wgsl",
                "src/execution/balanced/diffusion.wgsl",
            ],
            false,
        ),
        (
            "DIR",
            &[
                "src/execution/balanced/tile.wgsl",
                "src/execution/balanced/dir.wgsl",
            ],
            false,
        ),
        (
            "SPATIAL_FILTER",
            &[
                "src/execution/balanced/tile.wgsl",
                "src/execution/balanced/spatial_filter.wgsl",
            ],
            false,
        ),
        (
            "PRINT_GLARE",
            &[
                "src/execution/balanced/tile.wgsl",
                "src/execution/balanced/print_glare.wgsl",
            ],
            false,
        ),
        (
            "BOOST",
            &[
                "src/execution/balanced/tile.wgsl",
                "src/execution/balanced/boost.wgsl",
            ],
            false,
        ),
        (
            "SENSOR_DENOISE_ESTIMATE",
            &[
                "src/execution/balanced/tile.wgsl",
                "src/reference/transfer.wgsl",
                "src/execution/balanced/sensor_denoise_common.wgsl",
                "src/execution/balanced/sensor_denoise_estimate.wgsl",
            ],
            false,
        ),
        (
            "CHROMA_DENOISE",
            &[
                "src/execution/balanced/tile.wgsl",
                "src/reference/transfer.wgsl",
                "src/execution/balanced/sensor_denoise_common.wgsl",
                "src/execution/balanced/chroma_denoise.wgsl",
            ],
            false,
        ),
        (
            "LUMA_DENOISE",
            &[
                "src/execution/balanced/tile.wgsl",
                "src/reference/transfer.wgsl",
                "src/execution/balanced/sensor_denoise_common.wgsl",
                "src/execution/balanced/luma_denoise.wgsl",
            ],
            false,
        ),
    ];

    let mut spirv_rs = String::new();
    for &(name, parts, no_contraction) in balanced_shaders {
        let source = concat_files(parts)?;
        let words = compile_spirv(&source, name, no_contraction)?;
        let mut bytes = Vec::with_capacity(words.len() * 4);
        for word in words {
            bytes.extend_from_slice(&word.to_le_bytes());
        }
        let filename = format!("{}.spv", name.to_ascii_lowercase());
        fs::write(spirv_dir.join(&filename), &bytes)?;
        spirv_rs.push_str(&format!(
            "pub const {name}_SPV: &[u8] = include_bytes!(concat!(env!(\"OUT_DIR\"), \"/balanced_spirv/{filename}\"));\n"
        ));
    }
    fs::write(output.join("balanced_spirv.rs"), spirv_rs)?;
    Ok(())
}
