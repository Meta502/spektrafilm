use super::PreviewResult;
use naga::back::spv;

pub fn compile_vulkan_11(entry_point: &str) -> PreviewResult<Vec<u32>> {
    let module = naga::front::wgsl::parse_str(include_str!("preview.wgsl"))
        .map_err(|error| format!("preview WGSL parse failed: {error:?}"))?;
    let info = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    )
    .validate(&module)
    .map_err(|error| format!("preview WGSL validation failed: {error:?}"))?;
    let stage = match entry_point {
        "vs_main" => naga::ShaderStage::Vertex,
        "fs_main" => naga::ShaderStage::Fragment,
        _ => return Err(format!("unknown preview shader stage: {entry_point}")),
    };
    let mut options = spv::Options {
        lang_version: (1, 3),
        capabilities: Some(
            [
                spv::Capability::Shader,
                spv::Capability::Matrix,
                spv::Capability::Sampled1D,
                spv::Capability::Image1D,
                spv::Capability::ImageQuery,
                spv::Capability::DerivativeControl,
            ]
            .into_iter()
            .collect(),
        ),
        ..Default::default()
    };
    // WGSL uses a separate sampler binding; Vulkan stores it in the same
    // combined-image-sampler descriptor as the camera image at binding 0.
    options.binding_map.insert(
        naga::ResourceBinding {
            group: 0,
            binding: 1,
        },
        spv::BindingInfo {
            descriptor_set: 0,
            binding: 0,
            binding_array_size: None,
        },
    );
    options.binding_map.insert(
        naga::ResourceBinding {
            group: 0,
            binding: 2,
        },
        spv::BindingInfo {
            descriptor_set: 0,
            binding: 1,
            binding_array_size: None,
        },
    );
    options.binding_map.insert(
        naga::ResourceBinding {
            group: 0,
            binding: 3,
        },
        spv::BindingInfo {
            descriptor_set: 0,
            binding: 2,
            binding_array_size: None,
        },
    );
    let pipeline = spv::PipelineOptions {
        shader_stage: stage,
        entry_point: entry_point.to_owned(),
    };
    spv::write_vec(&module, &info, &options, Some(&pipeline))
        .map_err(|error| format!("preview SPIR-V compilation failed: {error:?}"))
}
