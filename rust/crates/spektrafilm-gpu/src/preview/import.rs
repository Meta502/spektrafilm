use std::ffi::c_void;
use std::ptr::NonNull;

use ash::vk;

use super::PreviewResult;

pub struct GpuBuffer {
    device: ash::Device,
    pub raw: vk::Buffer,
    memory: vk::DeviceMemory,
    mapped: *mut c_void,
    size: vk::DeviceSize,
}

impl GpuBuffer {
    pub fn new(
        device: &ash::Device,
        physical_device: vk::PhysicalDevice,
        instance: &ash::Instance,
        size: vk::DeviceSize,
        usage: vk::BufferUsageFlags,
    ) -> PreviewResult<Self> {
        if size == 0 {
            return Err("cannot create an empty GPU buffer".into());
        }
        let info = vk::BufferCreateInfo::default()
            .size(size)
            .usage(usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        let raw = unsafe { device.create_buffer(&info, None) }
            .map_err(|error| format!("could not create GPU buffer: {error:?}"))?;
        let requirements = unsafe { device.get_buffer_memory_requirements(raw) };
        let memory_properties =
            unsafe { instance.get_physical_device_memory_properties(physical_device) };
        let required =
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        let memory_type =
            select_memory_type(&memory_properties, requirements.memory_type_bits, required)
                .ok_or_else(|| "no host-coherent memory for preview parameters".to_string())?;
        let allocate = vk::MemoryAllocateInfo::default()
            .allocation_size(requirements.size)
            .memory_type_index(memory_type);
        let memory = match unsafe { device.allocate_memory(&allocate, None) } {
            Ok(memory) => memory,
            Err(error) => {
                unsafe { device.destroy_buffer(raw, None) };
                return Err(format!("could not allocate preview buffer: {error:?}"));
            }
        };
        if let Err(error) = unsafe { device.bind_buffer_memory(raw, memory, 0) } {
            unsafe {
                device.free_memory(memory, None);
                device.destroy_buffer(raw, None);
            }
            return Err(format!("could not bind preview buffer: {error:?}"));
        }
        let mapped =
            match unsafe { device.map_memory(memory, 0, size, vk::MemoryMapFlags::empty()) } {
                Ok(mapped) => mapped,
                Err(error) => {
                    unsafe {
                        device.destroy_buffer(raw, None);
                        device.free_memory(memory, None);
                    }
                    return Err(format!("could not map preview buffer: {error:?}"));
                }
            };
        Ok(Self {
            device: device.clone(),
            raw,
            memory,
            mapped,
            size,
        })
    }

    pub fn write<T: Copy>(&self, value: &T) {
        // SAFETY: the persistently mapped allocation is at least sizeof(T).
        self.write_raw(std::slice::from_ref(value))
    }

    pub fn write_raw<T: Copy>(&self, values: &[T]) {
        let bytes = std::mem::size_of_val(values);
        assert!(bytes as u64 <= self.size);
        // SAFETY: the allocation is persistently mapped for all `self.size`.
        unsafe {
            std::ptr::copy_nonoverlapping(values.as_ptr().cast::<u8>(), self.mapped.cast(), bytes)
        };
    }
}

impl Drop for GpuBuffer {
    fn drop(&mut self) {
        unsafe {
            self.device.unmap_memory(self.memory);
            self.device.destroy_buffer(self.raw, None);
            self.device.free_memory(self.memory, None);
        }
    }
}

pub struct ImportedCamera {
    device: ash::Device,
    pub address: usize,
    pub raw_image: vk::Image,
    descriptor_pool: vk::DescriptorPool,
    pub descriptor_set: vk::DescriptorSet,
    pub first_acquire: bool,
    memory: vk::DeviceMemory,
    conversion: vk::SamplerYcbcrConversion,
    view: vk::ImageView,
    sampler: vk::Sampler,
    shared: bool,
}

impl ImportedCamera {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        device: &ash::Device,
        physical_device: vk::PhysicalDevice,
        instance: &ash::Instance,
        descriptor_pool: vk::DescriptorPool,
        descriptor_layout: vk::DescriptorSetLayout,
        buffer: *mut ndk_sys::AHardwareBuffer,
        params: &GpuBuffer,
        lut: &GpuBuffer,
        shared_conversion: Option<(vk::SamplerYcbcrConversion, vk::Sampler)>,
    ) -> PreviewResult<Self> {
        let buffer = NonNull::new(buffer).ok_or_else(|| "null camera buffer".to_string())?;
        let mut desc: ndk_sys::AHardwareBuffer_Desc = unsafe { std::mem::zeroed() };
        unsafe { ndk_sys::AHardwareBuffer_describe(buffer.as_ptr(), &mut desc) };
        if desc.width == 0
            || desc.height == 0
            || !desc.width.is_multiple_of(2)
            || !desc.height.is_multiple_of(2)
        {
            return Err(format!(
                "camera buffer needs positive even dimensions, got {}x{}",
                desc.width, desc.height
            ));
        }
        let ahb =
            ash::android::external_memory_android_hardware_buffer::Device::new(instance, device);
        let (allocation_size, memory_type_bits, format_properties) = {
            let mut format_properties = vk::AndroidHardwareBufferFormatPropertiesANDROID::default();
            let mut properties = vk::AndroidHardwareBufferPropertiesANDROID::default()
                .push_next(&mut format_properties);
            unsafe {
                ahb.get_android_hardware_buffer_properties(
                    buffer.as_ptr().cast::<vk::AHardwareBuffer>(),
                    &mut properties,
                )
            }
            .map_err(|error| format!("could not query camera AHardwareBuffer: {error:?}"))?;
            (
                properties.allocation_size,
                properties.memory_type_bits,
                format_properties,
            )
        };
        if format_properties.format != vk::Format::G8_B8R8_2PLANE_420_UNORM
            && format_properties.format != vk::Format::UNDEFINED
        {
            return Err(format!(
                "unsupported camera Vulkan format {:?}",
                format_properties.format
            ));
        }
        if format_properties.format == vk::Format::UNDEFINED
            && format_properties.external_format == 0
        {
            return Err("camera external format has no sampler conversion identifier".into());
        }
        // AHardwareBuffer's public format enum cannot describe every vendor YUV
        // layout. Allow Vulkan's external-format contract to describe them;
        // the sampler conversion that follows is still mandatory.
        if !super::camera_buffer_has_yuv_import_contract(
            desc.format,
            format_properties.external_format,
        ) {
            return Err(format!(
                "unsupported camera hardware format {} with no Vulkan external format",
                desc.format
            ));
        }
        if !format_properties
            .format_features
            .contains(vk::FormatFeatureFlags::SAMPLED_IMAGE)
        {
            return Err("camera hardware buffer is not GPU sampleable".into());
        }

        let mut external_memory = vk::ExternalMemoryImageCreateInfo::default()
            .handle_types(vk::ExternalMemoryHandleTypeFlags::ANDROID_HARDWARE_BUFFER_ANDROID);
        let mut external_format =
            vk::ExternalFormatANDROID::default().external_format(format_properties.external_format);
        let mut image_info = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(format_properties.format)
            .extent(vk::Extent3D {
                width: desc.width,
                height: desc.height,
                depth: 1,
            })
            .mip_levels(1)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(vk::ImageUsageFlags::SAMPLED)
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .initial_layout(vk::ImageLayout::UNDEFINED)
            .push_next(&mut external_memory);
        if format_properties.format == vk::Format::UNDEFINED {
            image_info = image_info.push_next(&mut external_format);
        }
        let raw_image = unsafe { device.create_image(&image_info, None) }
            .map_err(|error| format!("could not import camera Vulkan image: {error:?}"))?;
        let requirements = unsafe { device.get_image_memory_requirements(raw_image) };
        let memory_properties =
            unsafe { instance.get_physical_device_memory_properties(physical_device) };
        let memory_type = select_memory_type(
            &memory_properties,
            requirements.memory_type_bits & memory_type_bits,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
        )
        .or_else(|| {
            select_memory_type(
                &memory_properties,
                requirements.memory_type_bits & memory_type_bits,
                vk::MemoryPropertyFlags::empty(),
            )
        })
        .ok_or_else(|| {
            unsafe { device.destroy_image(raw_image, None) };
            "no compatible memory for imported camera image".to_string()
        })?;
        let mut import =
            vk::ImportAndroidHardwareBufferInfoANDROID::default().buffer(buffer.as_ptr().cast());
        let mut dedicated = vk::MemoryDedicatedAllocateInfo::default().image(raw_image);
        let allocate = vk::MemoryAllocateInfo::default()
            .allocation_size(allocation_size)
            .memory_type_index(memory_type)
            .push_next(&mut import)
            .push_next(&mut dedicated);
        let memory = match unsafe { device.allocate_memory(&allocate, None) } {
            Ok(memory) => memory,
            Err(error) => {
                unsafe { device.destroy_image(raw_image, None) };
                return Err(format!(
                    "could not import AHardwareBuffer memory: {error:?}"
                ));
            }
        };
        if let Err(error) = unsafe { device.bind_image_memory(raw_image, memory, 0) } {
            unsafe {
                device.free_memory(memory, None);
                device.destroy_image(raw_image, None);
            }
            return Err(format!("could not bind camera image memory: {error:?}"));
        }

        let shared = shared_conversion.is_some();
        let (conversion, sampler) = match shared_conversion {
            Some(resources) => resources,
            None => {
                let mut conversion_external = vk::ExternalFormatANDROID::default()
                    .external_format(format_properties.external_format);
                let mut conversion_info = vk::SamplerYcbcrConversionCreateInfo::default()
                    .format(format_properties.format)
                    .ycbcr_model(format_properties.suggested_ycbcr_model)
                    .ycbcr_range(format_properties.suggested_ycbcr_range)
                    .components(format_properties.sampler_ycbcr_conversion_components)
                    .x_chroma_offset(format_properties.suggested_x_chroma_offset)
                    .y_chroma_offset(format_properties.suggested_y_chroma_offset)
                    .chroma_filter(vk::Filter::LINEAR);
                if format_properties.format == vk::Format::UNDEFINED {
                    conversion_info = conversion_info.push_next(&mut conversion_external);
                }
                let conversion =
                    unsafe { device.create_sampler_ycbcr_conversion(&conversion_info, None) }
                        .map_err(|error| {
                            format!("could not create camera YCbCr conversion: {error:?}")
                        })?;
                let mut view_conversion =
                    vk::SamplerYcbcrConversionInfo::default().conversion(conversion);
                let sampler_info = vk::SamplerCreateInfo::default()
                    .mag_filter(vk::Filter::LINEAR)
                    .min_filter(vk::Filter::LINEAR)
                    .mipmap_mode(vk::SamplerMipmapMode::NEAREST)
                    .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                    .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                    .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                    .push_next(&mut view_conversion);
                let sampler = unsafe { device.create_sampler(&sampler_info, None) }
                    .map_err(|error| format!("could not create camera sampler: {error:?}"))?;
                (conversion, sampler)
            }
        };
        let mut view_conversion = vk::SamplerYcbcrConversionInfo::default().conversion(conversion);
        let view_info = vk::ImageViewCreateInfo::default()
            .image(raw_image)
            .view_type(vk::ImageViewType::TYPE_2D)
            .format(format_properties.format)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                base_mip_level: 0,
                level_count: 1,
                base_array_layer: 0,
                layer_count: 1,
            })
            .push_next(&mut view_conversion);
        let view = match unsafe { device.create_image_view(&view_info, None) } {
            Ok(view) => view,
            Err(error) => {
                unsafe {
                    if !shared {
                        device.destroy_sampler_ycbcr_conversion(conversion, None);
                    }
                    device.destroy_image(raw_image, None);
                    device.free_memory(memory, None);
                }
                return Err(format!("could not create camera image view: {error:?}"));
            }
        };
        let layouts = [descriptor_layout];
        let allocations = [vk::DescriptorSetAllocateInfo::default()
            .descriptor_pool(descriptor_pool)
            .set_layouts(&layouts)];
        let descriptor_set = unsafe { device.allocate_descriptor_sets(&allocations[0]) }
            .map_err(|error| format!("could not allocate camera descriptors: {error:?}"))?[0];
        let sampler = Self {
            device: device.clone(),
            address: buffer.as_ptr() as usize,
            raw_image,
            descriptor_pool,
            descriptor_set,
            first_acquire: true,
            memory,
            conversion,
            view,
            sampler,
            shared,
        };
        sampler.update_descriptors(device, params, lut);
        Ok(sampler)
    }

    pub fn update_descriptors(&self, device: &ash::Device, params: &GpuBuffer, lut: &GpuBuffer) {
        let image = [vk::DescriptorImageInfo::default()
            .sampler(self.sampler)
            .image_view(self.view)
            .image_layout(vk::ImageLayout::GENERAL)];
        let params = [vk::DescriptorBufferInfo::default()
            .buffer(params.raw)
            .range(params.size)];
        let lut = [vk::DescriptorBufferInfo::default()
            .buffer(lut.raw)
            .range(lut.size)];
        let writes = [
            vk::WriteDescriptorSet::default()
                .dst_set(self.descriptor_set)
                .dst_binding(0)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .image_info(&image),
            vk::WriteDescriptorSet::default()
                .dst_set(self.descriptor_set)
                .dst_binding(1)
                .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
                .buffer_info(&params),
            vk::WriteDescriptorSet::default()
                .dst_set(self.descriptor_set)
                .dst_binding(2)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(&lut),
        ];
        unsafe { device.update_descriptor_sets(&writes, &[]) };
    }
}

impl Drop for ImportedCamera {
    fn drop(&mut self) {
        unsafe {
            // Individual BufferRemoved evictions must reclaim their descriptor
            // set too; whole-cache pool resets are not the only lifetime path.
            let _ = self
                .device
                .free_descriptor_sets(self.descriptor_pool, &[self.descriptor_set]);
            if !self.shared {
                self.device.destroy_sampler(self.sampler, None);
                self.device
                    .destroy_sampler_ycbcr_conversion(self.conversion, None);
            }
            self.device.destroy_image_view(self.view, None);
            self.device.destroy_image(self.raw_image, None);
            self.device.free_memory(self.memory, None);
        }
    }
}

/// Creates the immutable conversion/sampler pair used by the descriptor layout
/// before graphics-pipeline creation. The external format dictates the pair;
/// each imported image view reuses the same conversion.
pub fn create_shared_conversion(
    device: &ash::Device,
    instance: &ash::Instance,
    buffer: *mut ndk_sys::AHardwareBuffer,
) -> PreviewResult<(vk::SamplerYcbcrConversion, vk::Sampler)> {
    let ahb = ash::android::external_memory_android_hardware_buffer::Device::new(instance, device);
    let mut format_properties = vk::AndroidHardwareBufferFormatPropertiesANDROID::default();
    let mut properties =
        vk::AndroidHardwareBufferPropertiesANDROID::default().push_next(&mut format_properties);
    unsafe { ahb.get_android_hardware_buffer_properties(buffer.cast(), &mut properties) }
        .map_err(|error| format!("could not query camera AHardwareBuffer: {error:?}"))?;
    let mut external_format =
        vk::ExternalFormatANDROID::default().external_format(format_properties.external_format);
    let mut info = vk::SamplerYcbcrConversionCreateInfo::default()
        .format(format_properties.format)
        .ycbcr_model(format_properties.suggested_ycbcr_model)
        .ycbcr_range(format_properties.suggested_ycbcr_range)
        .components(format_properties.sampler_ycbcr_conversion_components)
        .x_chroma_offset(format_properties.suggested_x_chroma_offset)
        .y_chroma_offset(format_properties.suggested_y_chroma_offset)
        .chroma_filter(vk::Filter::LINEAR);
    if format_properties.format == vk::Format::UNDEFINED {
        info = info.push_next(&mut external_format);
    }
    let conversion = unsafe { device.create_sampler_ycbcr_conversion(&info, None) }
        .map_err(|error| format!("could not create immutable camera conversion: {error:?}"))?;
    let mut conversion_info = vk::SamplerYcbcrConversionInfo::default().conversion(conversion);
    let sampler_info = vk::SamplerCreateInfo::default()
        .mag_filter(vk::Filter::LINEAR)
        .min_filter(vk::Filter::LINEAR)
        .mipmap_mode(vk::SamplerMipmapMode::NEAREST)
        .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
        .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
        .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE)
        .push_next(&mut conversion_info);
    let sampler = match unsafe { device.create_sampler(&sampler_info, None) } {
        Ok(sampler) => sampler,
        Err(error) => {
            unsafe { device.destroy_sampler_ycbcr_conversion(conversion, None) };
            return Err(format!(
                "could not create immutable camera sampler: {error:?}"
            ));
        }
    };
    Ok((conversion, sampler))
}

pub fn select_memory_type(
    properties: &vk::PhysicalDeviceMemoryProperties,
    type_bits: u32,
    required: vk::MemoryPropertyFlags,
) -> Option<u32> {
    (0..properties.memory_type_count).find(|index| {
        type_bits & (1 << index) != 0
            && properties.memory_types[*index as usize]
                .property_flags
                .contains(required)
    })
}
