use std::collections::HashMap;
use std::ptr::NonNull;

use ash::vk;

use super::camera::AndroidCameraReader;
use super::import::{GpuBuffer, ImportedCamera};
use super::PreviewResult;

const MAX_CACHED_BUFFERS: usize = 8;
const LOOK_FLAG: u32 = 1;
const OUTPUT_SRGB_FLAG: u32 = 2;
const ACQUIRE_TIMEOUT_NS: u64 = 100_000_000;

#[repr(C)]
#[derive(Clone, Copy)]
struct PreviewParams {
    transform: [[f32; 4]; 4],
    lut_size: u32,
    flags: u32,
    shaper_max: f32,
    shaper_pivot: f32,
    halation: f32,
    exposure_ev: f32,
    _padding: [f32; 2],
}

const _: () = assert!(std::mem::size_of::<PreviewParams>() == 96);

impl Default for PreviewParams {
    fn default() -> Self {
        Self {
            transform: [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            lut_size: 2,
            flags: 0,
            shaper_max: 8.0,
            shaper_pivot: 0.01,
            halation: 0.0,
            exposure_ev: 0.0,
            _padding: [0.0; 2],
        }
    }
}

struct OwnedNativeWindow(NonNull<ndk_sys::ANativeWindow>);

impl Drop for OwnedNativeWindow {
    fn drop(&mut self) {
        unsafe { ndk_sys::ANativeWindow_release(self.0.as_ptr()) };
    }
}

struct SwapImage {
    view: vk::ImageView,
    framebuffer: vk::Framebuffer,
}

/// Direct Vulkan 1.1 Camera2 preview renderer. No wgpu types or devices exist
/// anywhere in this module.
pub struct AndroidPreviewRenderer {
    #[allow(dead_code)]
    window: OwnedNativeWindow,
    camera: Option<AndroidCameraReader>,
    imported: HashMap<u64, ImportedCamera>,
    _entry: ash::Entry,
    instance: ash::Instance,
    surface: vk::SurfaceKHR,
    physical_device: vk::PhysicalDevice,
    device: ash::Device,
    queue: vk::Queue,
    queue_family: u32,
    surface_loader: ash::khr::surface::Instance,
    swapchain_loader: ash::khr::swapchain::Device,
    swapchain: vk::SwapchainKHR,
    swap_images: Vec<SwapImage>,
    output_index: u32,
    swap_format: vk::Format,
    extent: vk::Extent2D,
    render_pass: vk::RenderPass,
    descriptor_layout: vk::DescriptorSetLayout,
    descriptor_pool: vk::DescriptorPool,
    pipeline_layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
    conversion: vk::SamplerYcbcrConversion,
    immutable_sampler: vk::Sampler,
    command_pool: vk::CommandPool,
    command_buffer: vk::CommandBuffer,
    image_available: vk::Semaphore,
    render_finished: vk::Semaphore,
    render_fence: vk::Fence,
    crop_transform: [[f32; 4]; 4],
    rotation_degrees: u32,
    params: PreviewParams,
    params_buffer: Option<GpuBuffer>,
    lut_buffer: Option<GpuBuffer>,
}

impl AndroidPreviewRenderer {
    /// # Safety
    /// `window` is an owned reference returned by ANativeWindow_fromSurface.
    pub unsafe fn new(
        window: NonNull<ndk_sys::ANativeWindow>,
        width: u32,
        height: u32,
    ) -> PreviewResult<Self> {
        if width == 0 || height == 0 {
            return Err("preview surface has zero size".into());
        }
        let window = OwnedNativeWindow(window);
        let entry = unsafe { ash::Entry::load() }
            .map_err(|error| format!("could not load Vulkan: {error}"))?;
        let instance = create_instance(&entry)?;
        let android_surface = ash::khr::android_surface::Instance::new(&entry, &instance);
        let surface_info = vk::AndroidSurfaceCreateInfoKHR::default()
            .flags(vk::AndroidSurfaceCreateFlagsKHR::empty())
            .window(window.0.as_ptr().cast());
        let surface = unsafe { android_surface.create_android_surface(&surface_info, None) }
            .map_err(|error| format!("could not create Android Vulkan surface: {error:?}"))?;
        let surface_loader = ash::khr::surface::Instance::new(&entry, &instance);
        let (physical_device, queue_family) =
            choose_physical_device(&instance, &surface_loader, surface)?;
        let device = create_device(&instance, physical_device, queue_family)?;
        let queue = unsafe { device.get_device_queue(queue_family, 0) };
        let swapchain_loader = ash::khr::swapchain::Device::new(&instance, &device);

        let formats =
            unsafe { surface_loader.get_physical_device_surface_formats(physical_device, surface) }
                .map_err(|error| format!("could not query surface formats: {error:?}"))?;
        let swap_format = choose_surface_format(&formats)?;
        let mut params = PreviewParams::default();
        if is_srgb_format(swap_format) {
            params.flags |= OUTPUT_SRGB_FLAG;
        }
        let render_pass = create_render_pass(&device, swap_format)?;
        let descriptor_pool = create_descriptor_pool(&device)?;
        let command_pool = unsafe {
            device.create_command_pool(
                &vk::CommandPoolCreateInfo::default()
                    .queue_family_index(queue_family)
                    .flags(vk::CommandPoolCreateFlags::TRANSIENT),
                None,
            )
        }
        .map_err(|error| format!("could not create preview command pool: {error:?}"))?;
        let command_buffer = unsafe {
            device.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(command_pool)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(1),
            )
        }
        .map_err(|error| format!("could not allocate preview command buffer: {error:?}"))?[0];
        let semaphore_info = vk::SemaphoreCreateInfo::default();
        let image_available = unsafe { device.create_semaphore(&semaphore_info, None) }
            .map_err(|error| format!("could not create preview acquire semaphore: {error:?}"))?;
        let render_finished = unsafe { device.create_semaphore(&semaphore_info, None) }
            .map_err(|error| format!("could not create preview render semaphore: {error:?}"))?;
        let render_fence = unsafe {
            device.create_fence(
                &vk::FenceCreateInfo::default().flags(vk::FenceCreateFlags::SIGNALED),
                None,
            )
        }
        .map_err(|error| format!("could not create preview fence: {error:?}"))?;
        let params_buffer = Some(GpuBuffer::new(
            &device,
            physical_device,
            &instance,
            96,
            vk::BufferUsageFlags::UNIFORM_BUFFER,
        )?);
        params_buffer.as_ref().unwrap().write(&params);
        let lut_buffer = Some(GpuBuffer::new(
            &device,
            physical_device,
            &instance,
            12 * size_of::<f32>() as u64,
            vk::BufferUsageFlags::STORAGE_BUFFER,
        )?);
        lut_buffer.as_ref().unwrap().write_raw(&[0.0f32; 12]);

        let mut renderer = Self {
            window,
            camera: None,
            imported: HashMap::new(),
            _entry: entry,
            instance,
            surface,
            physical_device,
            device,
            queue,
            queue_family,
            surface_loader,
            swapchain_loader,
            swapchain: vk::SwapchainKHR::null(),
            swap_images: Vec::new(),
            output_index: 0,
            swap_format,
            extent: vk::Extent2D { width, height },
            render_pass,
            descriptor_layout: vk::DescriptorSetLayout::null(),
            descriptor_pool,
            pipeline_layout: vk::PipelineLayout::null(),
            pipeline: vk::Pipeline::null(),
            conversion: vk::SamplerYcbcrConversion::null(),
            immutable_sampler: vk::Sampler::null(),
            command_pool,
            command_buffer,
            image_available,
            render_finished,
            render_fence,
            crop_transform: [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            rotation_degrees: 0,
            params,
            params_buffer,
            lut_buffer,
        };
        renderer.recreate_swapchain()?;
        Ok(renderer)
    }

    pub fn resize(&mut self, width: u32, height: u32) -> PreviewResult<()> {
        if width == 0 || height == 0 {
            return Err("preview surface has zero size".into());
        }
        if self.extent.width != width || self.extent.height != height {
            self.extent = vk::Extent2D { width, height };
            self.recreate_swapchain()?;
        }
        Ok(())
    }

    pub fn create_camera_reader(
        &mut self,
        width: u32,
        height: u32,
    ) -> PreviewResult<NonNull<ndk_sys::ANativeWindow>> {
        self.close_camera_reader();
        let camera = AndroidCameraReader::new(width, height)?;
        let window = camera.window();
        self.camera = Some(camera);
        Ok(window)
    }

    pub fn close_camera_reader(&mut self) {
        self.imported.clear();
        self.camera = None;
        unsafe {
            let _ = self.device.device_wait_idle();
            let _ = self
                .device
                .reset_descriptor_pool(self.descriptor_pool, vk::DescriptorPoolResetFlags::empty());
        }
    }

    pub fn render_next(&mut self) -> PreviewResult<bool> {
        if let Some(camera) = self.camera.as_ref() {
            for removed in camera.take_removed_buffers() {
                self.imported.remove(&removed);
            }
        }
        let frame = self
            .camera
            .as_ref()
            .ok_or_else(|| "camera reader is not initialized".to_string())?
            .acquire_latest()?;
        let Some(frame) = frame else {
            return Ok(false);
        };
        self.set_texture_transform(frame.transform);
        let result = unsafe { self.render(frame.buffer.as_ptr()) };
        // One owner, one AImage release, only after all Vulkan reads complete.
        drop(frame);
        result?;
        Ok(true)
    }

    pub fn set_preview_rotation(&mut self, degrees: i32) {
        let rotation = degrees.rem_euclid(360) as u32;
        if rotation != self.rotation_degrees {
            self.rotation_degrees = rotation;
            self.update_texture_transform();
        }
    }

    pub fn set_texture_transform(&mut self, transform: [f32; 16]) {
        let transform = bytemuck::cast::<[f32; 16], [[f32; 4]; 4]>(transform);
        if self.crop_transform != transform {
            self.crop_transform = transform;
            self.update_texture_transform();
        }
    }

    fn update_texture_transform(&mut self) {
        self.params.transform =
            super::display_to_sensor_transform(self.rotation_degrees, self.crop_transform);
        self.write_params();
    }

    pub fn set_look(
        &mut self,
        data: &[f32],
        size: u32,
        shaper_max: f32,
        shaper_pivot: f32,
    ) -> PreviewResult<()> {
        let expected = size as usize * size as usize * size as usize * 3;
        if size < 2 || data.len() != expected {
            return Err(format!(
                "look has {} floats, expected {expected} for a {size}³ LUT",
                data.len()
            ));
        }
        if !shaper_max.is_finite()
            || !shaper_pivot.is_finite()
            || shaper_max <= 0.0
            || shaper_pivot <= 0.0
        {
            return Err("look shaper parameters must be finite and positive".into());
        }
        unsafe { self.device.device_wait_idle() }
            .map_err(|error| format!("could not drain preview before LUT upload: {error:?}"))?;
        self.lut_buffer = Some(GpuBuffer::new(
            &self.device,
            self.physical_device,
            &self.instance,
            std::mem::size_of_val(data) as u64,
            vk::BufferUsageFlags::STORAGE_BUFFER,
        )?);
        self.lut_buffer.as_ref().unwrap().write_raw(data);
        self.params.lut_size = size;
        self.params.shaper_max = shaper_max;
        self.params.shaper_pivot = shaper_pivot;
        self.write_params();
        self.refresh_descriptors();
        Ok(())
    }

    /// Apply a capture-derived exposure trim to LOOK only. This never changes
    /// the camera stream, EXIF, saved negative, or saved development path.
    pub fn set_exposure_compensation(&mut self, exposure_ev: f32) {
        self.params.exposure_ev = if exposure_ev.is_finite() {
            exposure_ev.clamp(-6.0, 6.0)
        } else {
            0.0
        };
        self.write_params();
    }

    pub fn set_look_enabled(&mut self, enabled: bool, halation: f32) {
        self.params.flags = (self.params.flags & !LOOK_FLAG) | if enabled { LOOK_FLAG } else { 0 };
        self.params.halation = if enabled {
            halation.clamp(0.0, 0.4)
        } else {
            0.0
        };
        self.write_params();
    }

    unsafe fn render(&mut self, buffer: *mut ndk_sys::AHardwareBuffer) -> PreviewResult<()> {
        let address = buffer as usize;
        if address == 0 {
            return Err("camera returned a null hardware buffer".into());
        }
        if self
            .imported
            .get(&(address as u64))
            .is_some_and(|cached| cached.address != address)
        {
            self.imported.clear();
            self.reset_descriptor_pool()?;
        }
        self.ensure_conversion_pipeline(buffer)?;
        if !self.imported.contains_key(&(address as u64)) {
            if self.imported.len() >= MAX_CACHED_BUFFERS {
                self.imported.clear();
                self.reset_descriptor_pool()?;
            }
            let imported = ImportedCamera::new(
                &self.device,
                self.physical_device,
                &self.instance,
                self.descriptor_pool,
                self.descriptor_layout,
                buffer,
                self.params_buffer.as_ref().unwrap(),
                self.lut_buffer.as_ref().unwrap(),
                Some((self.conversion, self.immutable_sampler)),
            )?;
            self.imported.insert(address as u64, imported);
        }
        let (raw_image, descriptor_set, first_acquire) = {
            let imported = &self.imported[&(address as u64)];
            (
                imported.raw_image,
                imported.descriptor_set,
                imported.first_acquire,
            )
        };
        self.imported
            .get_mut(&(address as u64))
            .unwrap()
            .first_acquire = false;

        let output_index = self.acquire_output_index()?;
        unsafe {
            self.device
                .wait_for_fences(&[self.render_fence], true, u64::MAX)
        }
        .map_err(|error| format!("preview fence wait failed: {error:?}"))?;
        if let Err(error) = unsafe {
            self.device
                .reset_command_pool(self.command_pool, vk::CommandPoolResetFlags::empty())
        } {
            return Err(format!("could not reset preview commands: {error:?}"));
        }
        unsafe {
            self.device.begin_command_buffer(
                self.command_buffer,
                &vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )
        }
        .map_err(|error| format!("could not begin preview command buffer: {error:?}"))?;
        record_camera_barrier(
            &self.device,
            self.command_buffer,
            self.queue_family,
            raw_image,
            true,
            first_acquire,
        );
        let clear = [vk::ClearValue {
            color: vk::ClearColorValue {
                float32: [0.0, 0.0, 0.0, 1.0],
            },
        }];
        unsafe {
            self.device.cmd_begin_render_pass(
                self.command_buffer,
                &vk::RenderPassBeginInfo::default()
                    .render_pass(self.render_pass)
                    .framebuffer(self.swap_images[output_index as usize].framebuffer)
                    .render_area(vk::Rect2D {
                        offset: vk::Offset2D { x: 0, y: 0 },
                        extent: self.extent,
                    })
                    .clear_values(&clear),
                vk::SubpassContents::INLINE,
            );
            self.device.cmd_bind_pipeline(
                self.command_buffer,
                vk::PipelineBindPoint::GRAPHICS,
                self.pipeline,
            );
            self.device.cmd_bind_descriptor_sets(
                self.command_buffer,
                vk::PipelineBindPoint::GRAPHICS,
                self.pipeline_layout,
                0,
                &[descriptor_set],
                &[],
            );
            let viewport = vk::Viewport {
                x: 0.0,
                y: 0.0,
                width: self.extent.width as f32,
                height: self.extent.height as f32,
                min_depth: 0.0,
                max_depth: 1.0,
            };
            let scissor = vk::Rect2D {
                offset: vk::Offset2D { x: 0, y: 0 },
                extent: self.extent,
            };
            self.device
                .cmd_set_viewport(self.command_buffer, 0, &[viewport]);
            self.device
                .cmd_set_scissor(self.command_buffer, 0, &[scissor]);
            self.device.cmd_draw(self.command_buffer, 6, 1, 0, 0);
            self.device.cmd_end_render_pass(self.command_buffer);
        }
        record_camera_barrier(
            &self.device,
            self.command_buffer,
            self.queue_family,
            raw_image,
            false,
            false,
        );
        unsafe { self.device.end_command_buffer(self.command_buffer) }
            .map_err(|error| format!("could not end preview commands: {error:?}"))?;
        unsafe { self.device.reset_fences(&[self.render_fence]) }
            .map_err(|error| format!("could not reset preview fence: {error:?}"))?;
        let wait_semaphores = [self.image_available];
        let wait_stages = [vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT];
        let signal_semaphores = [self.render_finished];
        let command_buffers = [self.command_buffer];
        let submits = [vk::SubmitInfo::default()
            .wait_semaphores(&wait_semaphores)
            .wait_dst_stage_mask(&wait_stages)
            .command_buffers(&command_buffers)
            .signal_semaphores(&signal_semaphores)];
        unsafe {
            self.device
                .queue_submit(self.queue, &submits, self.render_fence)
        }
        .map_err(|error| format!("could not submit preview frame: {error:?}"))?;
        let present_result = unsafe {
            self.swapchain_loader.queue_present(
                self.queue,
                &vk::PresentInfoKHR::default()
                    .wait_semaphores(&signal_semaphores)
                    .swapchains(&[self.swapchain])
                    .image_indices(&[output_index]),
            )
        };
        unsafe {
            self.device
                .wait_for_fences(&[self.render_fence], true, u64::MAX)
        }
        .map_err(|error| format!("preview completion failed: {error:?}"))?;
        if matches!(present_result, Err(vk::Result::ERROR_OUT_OF_DATE_KHR)) {
            self.recreate_swapchain()?;
        }
        Ok(())
    }

    fn ensure_conversion_pipeline(
        &mut self,
        buffer: *mut ndk_sys::AHardwareBuffer,
    ) -> PreviewResult<()> {
        if self.conversion != vk::SamplerYcbcrConversion::null() {
            return Ok(());
        }
        let (conversion, sampler) =
            super::import::create_shared_conversion(&self.device, &self.instance, buffer)?;
        self.conversion = conversion;
        self.immutable_sampler = sampler;
        self.descriptor_layout = create_descriptor_layout(&self.device, sampler)?;
        self.pipeline_layout = unsafe {
            self.device.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default().set_layouts(&[self.descriptor_layout]),
                None,
            )
        }
        .map_err(|error| format!("could not create preview pipeline layout: {error:?}"))?;
        self.pipeline =
            create_graphics_pipeline(&self.device, self.pipeline_layout, self.render_pass)?;
        Ok(())
    }

    fn recreate_swapchain(&mut self) -> PreviewResult<()> {
        unsafe { self.device.device_wait_idle() }
            .map_err(|error| format!("could not drain preview swapchain: {error:?}"))?;
        self.destroy_swapchain();
        let capabilities = unsafe {
            self.surface_loader
                .get_physical_device_surface_capabilities(self.physical_device, self.surface)
        }
        .map_err(|error| format!("could not query surface capabilities: {error:?}"))?;
        let image_count = capabilities.min_image_count.saturating_add(1).min(
            if capabilities.max_image_count == 0 {
                u32::MAX
            } else {
                capabilities.max_image_count
            },
        );
        let info = vk::SwapchainCreateInfoKHR::default()
            .surface(self.surface)
            .min_image_count(image_count)
            .image_format(self.swap_format)
            .image_color_space(vk::ColorSpaceKHR::SRGB_NONLINEAR)
            .image_extent(self.extent)
            .image_array_layers(1)
            .image_usage(vk::ImageUsageFlags::COLOR_ATTACHMENT)
            .image_sharing_mode(vk::SharingMode::EXCLUSIVE)
            .pre_transform(vk::SurfaceTransformFlagsKHR::IDENTITY)
            .composite_alpha(vk::CompositeAlphaFlagsKHR::OPAQUE)
            .present_mode(vk::PresentModeKHR::FIFO)
            .clipped(true);
        self.swapchain = unsafe { self.swapchain_loader.create_swapchain(&info, None) }
            .map_err(|error| format!("could not create Vulkan swapchain: {error:?}"))?;
        let images = unsafe { self.swapchain_loader.get_swapchain_images(self.swapchain) }
            .map_err(|error| format!("could not acquire swapchain images: {error:?}"))?;
        self.output_index = 0;
        self.swap_images = images
            .into_iter()
            .map(|image| {
                let view = unsafe {
                    self.device.create_image_view(
                        &vk::ImageViewCreateInfo::default()
                            .image(image)
                            .view_type(vk::ImageViewType::TYPE_2D)
                            .format(self.swap_format)
                            .subresource_range(vk::ImageSubresourceRange {
                                aspect_mask: vk::ImageAspectFlags::COLOR,
                                base_mip_level: 0,
                                level_count: 1,
                                base_array_layer: 0,
                                layer_count: 1,
                            }),
                        None,
                    )
                }
                .map_err(|error| format!("could not create swapchain image view: {error:?}"))?;
                let framebuffer = unsafe {
                    self.device.create_framebuffer(
                        &vk::FramebufferCreateInfo::default()
                            .render_pass(self.render_pass)
                            .attachments(&[view])
                            .width(self.extent.width)
                            .height(self.extent.height)
                            .layers(1),
                        None,
                    )
                }
                .map_err(|error| format!("could not create preview framebuffer: {error:?}"))?;
                Ok(SwapImage { view, framebuffer })
            })
            .collect::<PreviewResult<Vec<_>>>()?;
        Ok(())
    }

    fn destroy_swapchain(&mut self) {
        unsafe {
            for image in self.swap_images.drain(..) {
                self.device.destroy_framebuffer(image.framebuffer, None);
                self.device.destroy_image_view(image.view, None);
            }
            if self.swapchain != vk::SwapchainKHR::null() {
                self.swapchain_loader
                    .destroy_swapchain(self.swapchain, None);
                self.swapchain = vk::SwapchainKHR::null();
            }
        }
    }

    fn write_params(&self) {
        self.params_buffer.as_ref().unwrap().write(&self.params);
    }

    fn refresh_descriptors(&self) {
        for imported in self.imported.values() {
            imported.update_descriptors(
                &self.device,
                self.params_buffer.as_ref().unwrap(),
                self.lut_buffer.as_ref().unwrap(),
            );
        }
    }

    fn reset_descriptor_pool(&self) -> PreviewResult<()> {
        unsafe { self.device.device_wait_idle() }
            .map_err(|error| format!("could not drain preview descriptors: {error:?}"))?;
        unsafe {
            self.device
                .reset_descriptor_pool(self.descriptor_pool, vk::DescriptorPoolResetFlags::empty())
        }
        .map_err(|error| format!("could not reset preview descriptors: {error:?}"))
    }
}

impl AndroidPreviewRenderer {
    // Acquire is initialized lazily to keep swapchain recreation independent of
    // the camera import cache.
    fn acquire_output_index(&mut self) -> PreviewResult<u32> {
        let (index, _suboptimal) = unsafe {
            self.swapchain_loader.acquire_next_image(
                self.swapchain,
                ACQUIRE_TIMEOUT_NS,
                self.image_available,
                vk::Fence::null(),
            )
        }
        .map_err(|error| format!("could not acquire preview surface image: {error:?}"))?;
        self.output_index = index;
        Ok(index)
    }
}

impl Drop for AndroidPreviewRenderer {
    fn drop(&mut self) {
        unsafe {
            let _ = self.device.device_wait_idle();
        }
        self.camera = None;
        self.imported.clear();
        unsafe {
            self.device.destroy_semaphore(self.image_available, None);
            self.device.destroy_semaphore(self.render_finished, None);
            self.device.destroy_fence(self.render_fence, None);
            self.device.destroy_command_pool(self.command_pool, None);
            if self.pipeline != vk::Pipeline::null() {
                self.device.destroy_pipeline(self.pipeline, None);
            }
            if self.pipeline_layout != vk::PipelineLayout::null() {
                self.device
                    .destroy_pipeline_layout(self.pipeline_layout, None);
            }
            self.device
                .destroy_descriptor_pool(self.descriptor_pool, None);
            if self.descriptor_layout != vk::DescriptorSetLayout::null() {
                self.device
                    .destroy_descriptor_set_layout(self.descriptor_layout, None);
            }
            if self.immutable_sampler != vk::Sampler::null() {
                self.device.destroy_sampler(self.immutable_sampler, None);
            }
            if self.conversion != vk::SamplerYcbcrConversion::null() {
                self.device
                    .destroy_sampler_ycbcr_conversion(self.conversion, None);
            }
            self.device.destroy_render_pass(self.render_pass, None);
        }
        self.destroy_swapchain();
        drop(self.params_buffer.take());
        drop(self.lut_buffer.take());
        unsafe {
            self.device.destroy_device(None);
            self.surface_loader.destroy_surface(self.surface, None);
            self.instance.destroy_instance(None);
        }
    }
}

fn create_instance(entry: &ash::Entry) -> PreviewResult<ash::Instance> {
    let app_info = vk::ApplicationInfo::default()
        .application_name(c"spektrafilm")
        .application_version(1)
        .engine_name(c"spektrafilm-raw")
        .engine_version(1)
        .api_version(vk::API_VERSION_1_1);
    let extensions = [ash::khr::surface::NAME, ash::khr::android_surface::NAME];
    let pointers = extensions.map(|extension| extension.as_ptr());
    let info = vk::InstanceCreateInfo::default()
        .application_info(&app_info)
        .enabled_extension_names(&pointers);
    unsafe { entry.create_instance(&info, None) }
        .map_err(|error| format!("could not create Vulkan 1.1 instance: {error:?}"))
}

fn choose_physical_device(
    instance: &ash::Instance,
    surface_loader: &ash::khr::surface::Instance,
    surface: vk::SurfaceKHR,
) -> PreviewResult<(vk::PhysicalDevice, u32)> {
    let physical_devices = unsafe { instance.enumerate_physical_devices() }
        .map_err(|error| format!("could not enumerate Vulkan devices: {error:?}"))?;
    let required = [
        ash::khr::swapchain::NAME,
        ash::android::external_memory_android_hardware_buffer::NAME,
        ash::ext::queue_family_foreign::NAME,
    ];
    for physical_device in physical_devices {
        let properties = unsafe { instance.get_physical_device_properties(physical_device) };
        if properties.device_type == vk::PhysicalDeviceType::CPU {
            continue;
        }
        let extensions = unsafe { instance.enumerate_device_extension_properties(physical_device) }
            .map_err(|error| format!("could not query device extensions: {error:?}"))?;
        if required.iter().any(|required_name| {
            !extensions
                .iter()
                .any(|extension| extension.extension_name_as_c_str() == Ok(*required_name))
        }) {
            continue;
        }
        let families =
            unsafe { instance.get_physical_device_queue_family_properties(physical_device) };
        for (index, family) in families.iter().enumerate() {
            let supported = unsafe {
                surface_loader.get_physical_device_surface_support(
                    physical_device,
                    index as u32,
                    surface,
                )
            }
            .map_err(|error| format!("could not query Vulkan queue support: {error:?}"))?;
            if family.queue_flags.contains(vk::QueueFlags::GRAPHICS) && supported {
                return Ok((physical_device, index as u32));
            }
        }
    }
    Err("no device supports Vulkan 1.1 presentation and Android hardware buffers".into())
}

fn create_device(
    instance: &ash::Instance,
    physical_device: vk::PhysicalDevice,
    queue_family: u32,
) -> PreviewResult<ash::Device> {
    let priorities = [1.0f32];
    let queue = vk::DeviceQueueCreateInfo::default()
        .queue_family_index(queue_family)
        .queue_priorities(&priorities);
    let extensions = [
        ash::khr::swapchain::NAME,
        ash::android::external_memory_android_hardware_buffer::NAME,
        ash::ext::queue_family_foreign::NAME,
    ];
    let pointers = extensions.map(|extension| extension.as_ptr());
    let mut ycbcr_features =
        vk::PhysicalDeviceSamplerYcbcrConversionFeatures::default().sampler_ycbcr_conversion(true);
    let queues = [queue];
    let info = vk::DeviceCreateInfo::default()
        .queue_create_infos(&queues)
        .enabled_extension_names(&pointers)
        .push_next(&mut ycbcr_features);
    unsafe { instance.create_device(physical_device, &info, None) }
        .map_err(|error| format!("could not create Vulkan 1.1 device: {error:?}"))
}

fn choose_surface_format(formats: &[vk::SurfaceFormatKHR]) -> PreviewResult<vk::Format> {
    formats
        .iter()
        .map(|format| format.format)
        .find(|format| {
            *format == vk::Format::R8G8B8A8_UNORM || *format == vk::Format::B8G8R8A8_UNORM
        })
        .or_else(|| formats.first().map(|format| format.format))
        .ok_or_else(|| "preview surface exposes no image formats".to_string())
}

fn is_srgb_format(format: vk::Format) -> bool {
    matches!(
        format,
        vk::Format::R8G8B8A8_SRGB | vk::Format::B8G8R8A8_SRGB
    )
}

fn create_render_pass(device: &ash::Device, format: vk::Format) -> PreviewResult<vk::RenderPass> {
    let attachment = vk::AttachmentDescription::default()
        .format(format)
        .samples(vk::SampleCountFlags::TYPE_1)
        .load_op(vk::AttachmentLoadOp::CLEAR)
        .store_op(vk::AttachmentStoreOp::STORE)
        .initial_layout(vk::ImageLayout::UNDEFINED)
        .final_layout(vk::ImageLayout::PRESENT_SRC_KHR);
    let references = [vk::AttachmentReference::default()
        .attachment(0)
        .layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)];
    let subpasses = [vk::SubpassDescription::default()
        .pipeline_bind_point(vk::PipelineBindPoint::GRAPHICS)
        .color_attachments(&references)];
    let dependencies = [vk::SubpassDependency::default()
        .src_subpass(vk::SUBPASS_EXTERNAL)
        .dst_subpass(0)
        .src_stage_mask(vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT)
        .dst_stage_mask(vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT)
        .dst_access_mask(vk::AccessFlags::COLOR_ATTACHMENT_WRITE)];
    let attachments = [attachment];
    let info = vk::RenderPassCreateInfo::default()
        .attachments(&attachments)
        .subpasses(&subpasses)
        .dependencies(&dependencies);
    unsafe { device.create_render_pass(&info, None) }
        .map_err(|error| format!("could not create preview render pass: {error:?}"))
}

fn create_descriptor_layout(
    device: &ash::Device,
    conversion_sampler: vk::Sampler,
) -> PreviewResult<vk::DescriptorSetLayout> {
    let immutable_samplers = [conversion_sampler];
    let entries = [
        vk::DescriptorSetLayoutBinding::default()
            .binding(0)
            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .descriptor_count(1)
            .stage_flags(vk::ShaderStageFlags::FRAGMENT)
            .immutable_samplers(&immutable_samplers),
        vk::DescriptorSetLayoutBinding::default()
            .binding(1)
            .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
            .descriptor_count(1)
            .stage_flags(vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT),
        vk::DescriptorSetLayoutBinding::default()
            .binding(2)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .descriptor_count(1)
            .stage_flags(vk::ShaderStageFlags::FRAGMENT),
    ];
    let info = vk::DescriptorSetLayoutCreateInfo::default().bindings(&entries);
    unsafe { device.create_descriptor_set_layout(&info, None) }
        .map_err(|error| format!("could not create preview descriptor layout: {error:?}"))
}

fn create_graphics_pipeline(
    device: &ash::Device,
    pipeline_layout: vk::PipelineLayout,
    render_pass: vk::RenderPass,
) -> PreviewResult<vk::Pipeline> {
    let vertex = compile_shader(device, "vs_main", vk::ShaderStageFlags::VERTEX)?;
    let fragment = compile_shader(device, "fs_main", vk::ShaderStageFlags::FRAGMENT)?;
    let stages = [
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::VERTEX)
            .module(vertex)
            .name(c"vs_main"),
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::FRAGMENT)
            .module(fragment)
            .name(c"fs_main"),
    ];
    let vertex_input = vk::PipelineVertexInputStateCreateInfo::default();
    let input_assembly = vk::PipelineInputAssemblyStateCreateInfo::default()
        .topology(vk::PrimitiveTopology::TRIANGLE_LIST);
    let viewport = vk::PipelineViewportStateCreateInfo::default()
        .viewport_count(1)
        .scissor_count(1);
    let raster = vk::PipelineRasterizationStateCreateInfo::default()
        .polygon_mode(vk::PolygonMode::FILL)
        .cull_mode(vk::CullModeFlags::NONE)
        .front_face(vk::FrontFace::COUNTER_CLOCKWISE)
        .line_width(1.0);
    let multisample = vk::PipelineMultisampleStateCreateInfo::default()
        .rasterization_samples(vk::SampleCountFlags::TYPE_1);
    let blend_attachments = [vk::PipelineColorBlendAttachmentState::default()
        .color_write_mask(vk::ColorComponentFlags::RGBA)];
    let blend = vk::PipelineColorBlendStateCreateInfo::default().attachments(&blend_attachments);
    let dynamic_states = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
    let dynamic = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dynamic_states);
    let pipeline = unsafe {
        device.create_graphics_pipelines(
            vk::PipelineCache::null(),
            &[vk::GraphicsPipelineCreateInfo::default()
                .stages(&stages)
                .vertex_input_state(&vertex_input)
                .input_assembly_state(&input_assembly)
                .viewport_state(&viewport)
                .rasterization_state(&raster)
                .multisample_state(&multisample)
                .color_blend_state(&blend)
                .dynamic_state(&dynamic)
                .layout(pipeline_layout)
                .render_pass(render_pass)
                .subpass(0)],
            None,
        )
    }
    .map_err(|(_, error)| format!("could not create preview pipeline: {error:?}"))?[0];
    unsafe {
        device.destroy_shader_module(vertex, None);
        device.destroy_shader_module(fragment, None);
    }
    Ok(pipeline)
}

fn compile_shader(
    device: &ash::Device,
    entry: &str,
    _stage: vk::ShaderStageFlags,
) -> PreviewResult<vk::ShaderModule> {
    let words = super::shader::compile_vulkan_11(entry)?;
    let info = vk::ShaderModuleCreateInfo::default().code(&words);
    unsafe { device.create_shader_module(&info, None) }
        .map_err(|error| format!("could not create preview shader {entry}: {error:?}"))
}

fn create_descriptor_pool(device: &ash::Device) -> PreviewResult<vk::DescriptorPool> {
    let sizes = [
        vk::DescriptorPoolSize::default()
            .ty(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .descriptor_count(16),
        vk::DescriptorPoolSize::default()
            .ty(vk::DescriptorType::UNIFORM_BUFFER)
            .descriptor_count(32),
        vk::DescriptorPoolSize::default()
            .ty(vk::DescriptorType::STORAGE_BUFFER)
            .descriptor_count(16),
    ];
    let info = vk::DescriptorPoolCreateInfo::default()
        .flags(vk::DescriptorPoolCreateFlags::FREE_DESCRIPTOR_SET)
        .max_sets(16)
        .pool_sizes(&sizes);
    unsafe { device.create_descriptor_pool(&info, None) }
        .map_err(|error| format!("could not create preview descriptor pool: {error:?}"))
}

fn record_camera_barrier(
    device: &ash::Device,
    command_buffer: vk::CommandBuffer,
    queue_family: u32,
    image: vk::Image,
    acquire: bool,
    first_acquire: bool,
) {
    let (source_stage, destination_stage, source_access, destination_access) = if acquire {
        (
            vk::PipelineStageFlags::TOP_OF_PIPE,
            vk::PipelineStageFlags::FRAGMENT_SHADER,
            vk::AccessFlags::empty(),
            vk::AccessFlags::SHADER_READ,
        )
    } else {
        (
            vk::PipelineStageFlags::FRAGMENT_SHADER,
            vk::PipelineStageFlags::BOTTOM_OF_PIPE,
            vk::AccessFlags::SHADER_READ,
            vk::AccessFlags::empty(),
        )
    };
    let barrier = vk::ImageMemoryBarrier::default()
        .src_access_mask(source_access)
        .dst_access_mask(destination_access)
        .old_layout(if acquire && !first_acquire {
            vk::ImageLayout::GENERAL
        } else if acquire {
            vk::ImageLayout::UNDEFINED
        } else {
            vk::ImageLayout::GENERAL
        })
        .new_layout(vk::ImageLayout::GENERAL)
        .src_queue_family_index(if acquire {
            vk::QUEUE_FAMILY_FOREIGN_EXT
        } else {
            queue_family
        })
        .dst_queue_family_index(if acquire {
            queue_family
        } else {
            vk::QUEUE_FAMILY_FOREIGN_EXT
        })
        .image(image)
        .subresource_range(vk::ImageSubresourceRange {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            base_mip_level: 0,
            level_count: 1,
            base_array_layer: 0,
            layer_count: 1,
        });
    unsafe {
        device.cmd_pipeline_barrier(
            command_buffer,
            source_stage,
            destination_stage,
            vk::DependencyFlags::empty(),
            &[],
            &[],
            &[barrier],
        );
    }
}
