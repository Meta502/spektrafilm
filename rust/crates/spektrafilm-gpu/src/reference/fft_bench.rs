//! Isolated, bounded Vulkan 1.1 scaffold for global/fused Stockham experiments.
//!
//! This is intentionally not declared by `reference/mod.rs`. The example launcher
//! includes this file directly, so neither this host harness nor its WGSL shader
//! is reachable from production. Only a CPU radix-2 oracle and error checker run
//! on the host; every measured transform and every table entry is device-built.

use std::ffi::c_void;
use std::process::ExitCode;
use std::time::{Duration, Instant};

use ash::vk;
use naga::back::spv;

const SHADER: &str = include_str!("fft_bench.wgsl");
const FUSED_SHADER: &str = include_str!("fft_row_bench.wgsl");
const TOLERANCE: f64 = 2e-4;
const ROUNDTRIP_TOLERANCE: f64 = 1e-6;
const FUSED_THREADS: u32 = 256;
const MAX_FUSED_LINE: usize = 2048;
const FUSED_SHARED_BYTES: u32 = 2 * MAX_FUSED_LINE as u32 * 2 * 4;
const WARMUPS_DEFAULT: usize = 4;
const REPETITIONS_DEFAULT: usize = 24;
const MAX_REPETITIONS: usize = 64;
const MAX_WARMUPS: usize = 16;
const MAX_AXIS: usize = 2048;
const MAX_PIXELS: usize = 1024 * 1024;
const OP_BUILD: u32 = 0;
const OP_FFT: u32 = 1;
const OP_NORMALIZE: u32 = 2;
const MIB: f64 = 1024.0 * 1024.0;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
struct Params {
    fft: [u32; 4],
    control: [u32; 4],
    index: [u32; 4],
}

const _: () = assert!(std::mem::size_of::<Params>() == 48);

#[derive(Clone, Copy)]
struct Step {
    params: Params,
    width: usize,
    height: usize,
    fused: bool,
    set: vk::DescriptorSet,
}

struct Gpu {
    // Fields with children are dropped explicitly only after all children have
    // gone out of scope in run_variant.
    _entry: ash::Entry,
    instance: ash::Instance,
    device: ash::Device,
    queue: vk::Queue,
    command_pool: vk::CommandPool,
    memory_properties: vk::PhysicalDeviceMemoryProperties,
    uniform_alignment: u64,
    shared_memory_bytes: u32,
    max_workgroup_invocations: u32,
    max_workgroup_size: [u32; 3],
    max_workgroup_count: [u32; 3],
    name: String,
    driver_version: u32,
}

impl Gpu {
    fn new() -> Result<Self, String> {
        let entry = unsafe { ash::Entry::load() }
            .map_err(|error| format!("Vulkan loader failed: {error}"))?;
        let app = vk::ApplicationInfo::default()
            .application_name(c"spektrafilm-isolated-fft-bench")
            .application_version(1)
            .engine_name(c"none")
            .engine_version(1)
            .api_version(vk::API_VERSION_1_1);
        let instance = unsafe {
            entry.create_instance(
                &vk::InstanceCreateInfo::default().application_info(&app),
                None,
            )
        }
        .map_err(|error| format!("Vulkan 1.1 instance creation failed: {error:?}"))?;
        let physical_devices = unsafe { instance.enumerate_physical_devices() }
            .map_err(|error| format!("Vulkan adapter enumeration failed: {error:?}"))?;
        let mut candidates = Vec::new();
        for physical in physical_devices {
            let properties = unsafe { instance.get_physical_device_properties(physical) };
            if properties.api_version < vk::API_VERSION_1_1
                || properties.device_type == vk::PhysicalDeviceType::CPU
                || properties.limits.max_compute_work_group_invocations < 64
                || properties.limits.max_compute_work_group_size[0] < 8
                || properties.limits.max_compute_work_group_size[1] < 8
            {
                continue;
            }
            let families =
                unsafe { instance.get_physical_device_queue_family_properties(physical) };
            let Some(queue_family) = families
                .iter()
                .position(|family| family.queue_flags.contains(vk::QueueFlags::COMPUTE))
            else {
                continue;
            };
            let rank = match properties.device_type {
                vk::PhysicalDeviceType::DISCRETE_GPU => 3,
                vk::PhysicalDeviceType::INTEGRATED_GPU => 2,
                _ => 1,
            };
            candidates.push((rank, physical, queue_family as u32, properties));
        }
        let Some((_, physical, queue_family, properties)) =
            candidates.into_iter().max_by_key(|candidate| candidate.0)
        else {
            return Err("no non-software Vulkan 1.1 compute adapter".to_string());
        };
        let priorities = [1.0f32];
        let queues = [vk::DeviceQueueCreateInfo::default()
            .queue_family_index(queue_family)
            .queue_priorities(&priorities)];
        let device = unsafe {
            instance.create_device(
                physical,
                &vk::DeviceCreateInfo::default().queue_create_infos(&queues),
                None,
            )
        }
        .map_err(|error| format!("Vulkan device creation failed: {error:?}"))?;
        let queue = unsafe { device.get_device_queue(queue_family, 0) };
        let command_pool = unsafe {
            device.create_command_pool(
                &vk::CommandPoolCreateInfo::default()
                    .queue_family_index(queue_family)
                    .flags(vk::CommandPoolCreateFlags::TRANSIENT),
                None,
            )
        }
        .map_err(|error| format!("Vulkan command-pool creation failed: {error:?}"))?;
        let memory_properties = unsafe { instance.get_physical_device_memory_properties(physical) };
        let name = properties
            .device_name_as_c_str()
            .map(|name| name.to_string_lossy().into_owned())
            .unwrap_or_else(|_| "unknown Vulkan device".to_string());
        Ok(Self {
            _entry: entry,
            instance,
            device,
            queue,
            command_pool,
            memory_properties,
            uniform_alignment: properties.limits.min_uniform_buffer_offset_alignment.max(1),
            shared_memory_bytes: properties.limits.max_compute_shared_memory_size,
            max_workgroup_invocations: properties.limits.max_compute_work_group_invocations,
            max_workgroup_size: properties.limits.max_compute_work_group_size,
            max_workgroup_count: properties.limits.max_compute_work_group_count,
            name,
            driver_version: properties.driver_version,
        })
    }

    fn buffer(&self, bytes: u64, usage: vk::BufferUsageFlags) -> Result<Buffer, String> {
        Buffer::new(self, bytes, usage)
    }

    fn preflight_fused(&self, width: usize, height: usize) -> Result<(), String> {
        if self.shared_memory_bytes < FUSED_SHARED_BYTES {
            return Err(format!(
                "fused row unsupported: two shared arrays need {FUSED_SHARED_BYTES} bytes, maxComputeSharedMemorySize={}",
                self.shared_memory_bytes
            ));
        }
        if FUSED_THREADS > self.max_workgroup_invocations
            || FUSED_THREADS > self.max_workgroup_size[0]
        {
            return Err(format!(
                "fused row unsupported: workgroup needs {FUSED_THREADS} invocations, limits are {} and x={}",
                self.max_workgroup_invocations, self.max_workgroup_size[0]
            ));
        }
        for (n, lines) in [(width, height), (height, width)] {
            if n > MAX_FUSED_LINE {
                let required_bytes = 2 * n * 2 * std::mem::size_of::<f32>();
                return Err(format!(
                    "fused row unsupported: line length {n} exceeds fixed capacity {MAX_FUSED_LINE} and requires {required_bytes} shared bytes; actual maxComputeSharedMemorySize={} also supplies a hard limit",
                    self.shared_memory_bytes
                ));
            }
            if lines as u32 > self.max_workgroup_count[0] {
                return Err(format!(
                    "fused row unsupported: {lines} line workgroups exceed maxComputeWorkGroupCount.x={}",
                    self.max_workgroup_count[0]
                ));
            }
        }
        Ok(())
    }
}

impl Drop for Gpu {
    fn drop(&mut self) {
        unsafe {
            let _ = self.device.device_wait_idle();
            self.device.destroy_command_pool(self.command_pool, None);
            self.device.destroy_device(None);
            self.instance.destroy_instance(None);
        }
    }
}

struct Buffer {
    device: ash::Device,
    raw: vk::Buffer,
    memory: vk::DeviceMemory,
    mapped: *mut c_void,
    requested_bytes: u64,
    allocated_bytes: u64,
}

impl Buffer {
    fn new(gpu: &Gpu, bytes: u64, usage: vk::BufferUsageFlags) -> Result<Self, String> {
        if bytes == 0 {
            return Err("zero-sized profiling buffer rejected".to_string());
        }
        let raw = unsafe {
            gpu.device.create_buffer(
                &vk::BufferCreateInfo::default()
                    .size(bytes)
                    .usage(usage)
                    .sharing_mode(vk::SharingMode::EXCLUSIVE),
                None,
            )
        }
        .map_err(|error| format!("Vulkan buffer creation failed: {error:?}"))?;
        let requirements = unsafe { gpu.device.get_buffer_memory_requirements(raw) };
        let required =
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        let Some(memory_type) = (0..gpu.memory_properties.memory_type_count).find(|index| {
            requirements.memory_type_bits & (1 << index) != 0
                && gpu.memory_properties.memory_types[*index as usize]
                    .property_flags
                    .contains(required)
        }) else {
            unsafe { gpu.device.destroy_buffer(raw, None) };
            return Err("no host-visible/coherent profiling memory".to_string());
        };
        // This deliberately matches GpuContext's mapped-buffer allocation policy
        // instead of silently introducing a device-local memory advantage.
        let memory = unsafe {
            gpu.device.allocate_memory(
                &vk::MemoryAllocateInfo::default()
                    .allocation_size(requirements.size)
                    .memory_type_index(memory_type),
                None,
            )
        }
        .map_err(|error| format!("Vulkan buffer memory allocation failed: {error:?}"))?;
        unsafe { gpu.device.bind_buffer_memory(raw, memory, 0) }
            .map_err(|error| format!("Vulkan buffer binding failed: {error:?}"))?;
        let mapped = unsafe {
            gpu.device
                .map_memory(memory, 0, requirements.size, vk::MemoryMapFlags::empty())
        }
        .map_err(|error| format!("Vulkan buffer mapping failed: {error:?}"))?;
        Ok(Self {
            device: gpu.device.clone(),
            raw,
            memory,
            mapped,
            requested_bytes: bytes,
            allocated_bytes: requirements.size,
        })
    }

    fn write<T: Copy>(&self, offset: u64, values: &[T]) -> Result<(), String> {
        let bytes = std::mem::size_of_val(values) as u64;
        if offset > self.requested_bytes || bytes > self.requested_bytes - offset {
            return Err("profiling buffer write is out of bounds".to_string());
        }
        let destination = (self.mapped as usize)
            .checked_add(offset as usize)
            .ok_or_else(|| "profiling mapping overflow".to_string())?;
        unsafe {
            std::ptr::copy_nonoverlapping(
                values.as_ptr().cast::<u8>(),
                destination as *mut u8,
                bytes as usize,
            );
        }
        Ok(())
    }

    fn read_f32(&self, count: usize) -> Result<Vec<f32>, String> {
        let bytes = (count as u64) * std::mem::size_of::<f32>() as u64;
        if bytes > self.requested_bytes {
            return Err("profiling buffer read is out of bounds".to_string());
        }
        let mut output = vec![0.0f32; count];
        unsafe {
            std::ptr::copy_nonoverlapping(self.mapped.cast::<f32>(), output.as_mut_ptr(), count);
        }
        Ok(output)
    }
}

impl Drop for Buffer {
    fn drop(&mut self) {
        unsafe {
            self.device.unmap_memory(self.memory);
            self.device.destroy_buffer(self.raw, None);
            self.device.free_memory(self.memory, None);
        }
    }
}

struct Kernel {
    device: ash::Device,
    descriptor_layout: vk::DescriptorSetLayout,
    pipeline_layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
}

impl Kernel {
    fn new(gpu: &Gpu) -> Result<(Self, Duration), String> {
        Self::with_shader(gpu, SHADER)
    }

    fn new_fused(gpu: &Gpu) -> Result<(Self, Duration), String> {
        Self::with_shader(gpu, FUSED_SHADER)
    }

    fn with_shader(gpu: &Gpu, source: &str) -> Result<(Self, Duration), String> {
        let started = Instant::now();
        let bindings: Vec<_> = (0..5)
            .map(|binding| {
                vk::DescriptorSetLayoutBinding::default()
                    .binding(binding)
                    .descriptor_type(if binding == 0 {
                        vk::DescriptorType::UNIFORM_BUFFER
                    } else {
                        vk::DescriptorType::STORAGE_BUFFER
                    })
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::COMPUTE)
            })
            .collect();
        let descriptor_layout = unsafe {
            gpu.device.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings),
                None,
            )
        }
        .map_err(|error| format!("descriptor layout creation failed: {error:?}"))?;
        let pipeline_layout = unsafe {
            gpu.device.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default().set_layouts(&[descriptor_layout]),
                None,
            )
        }
        .map_err(|error| format!("pipeline layout creation failed: {error:?}"))?;
        let words = compile_vulkan_11_conforming(source)?;
        assert_eq!(words[0], 0x0723_0203);
        assert_eq!(words[1] & 0xffff_0000, 0x0001_0000);
        assert_eq!((words[1] >> 8) & 0xff, 3, "SPIR-V must remain version 1.3");
        let shader = unsafe {
            gpu.device
                .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None)
        }
        .map_err(|error| format!("shader module creation failed: {error:?}"))?;
        let stages = [vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(shader)
            .name(c"main")];
        let pipelines = unsafe {
            gpu.device.create_compute_pipelines(
                vk::PipelineCache::null(),
                &[vk::ComputePipelineCreateInfo::default()
                    .stage(stages[0])
                    .layout(pipeline_layout)],
                None,
            )
        }
        .map_err(|(_, error)| format!("compute pipeline creation failed: {error:?}"))?;
        unsafe { gpu.device.destroy_shader_module(shader, None) };
        Ok((
            Self {
                device: gpu.device.clone(),
                descriptor_layout,
                pipeline_layout,
                pipeline: pipelines[0],
            },
            started.elapsed(),
        ))
    }
}

impl Drop for Kernel {
    fn drop(&mut self) {
        unsafe {
            self.device.destroy_pipeline(self.pipeline, None);
            self.device
                .destroy_pipeline_layout(self.pipeline_layout, None);
            self.device
                .destroy_descriptor_set_layout(self.descriptor_layout, None);
        }
    }
}

struct Workspace {
    device: ash::Device,
    descriptor_pool: vk::DescriptorPool,
    fence: vk::Fence,
    setup_command: vk::CommandBuffer,
    transform_command: vk::CommandBuffer,
    forward_command: vk::CommandBuffer,
    input: Buffer,
    signal_a: Buffer,
    signal_b: Buffer,
    twiddles: Option<Buffer>,
    uniform: Buffer,
}

impl Workspace {
    fn record_and_run(
        &self,
        gpu: &Gpu,
        kernel: &Kernel,
        fused_kernel: Option<&Kernel>,
        command: vk::CommandBuffer,
        steps: &[Step],
        reset_input: bool,
    ) -> Result<Duration, String> {
        let started = Instant::now();
        unsafe {
            gpu.device
                .reset_command_buffer(command, vk::CommandBufferResetFlags::empty())
                .map_err(|error| format!("command reset failed: {error:?}"))?;
            gpu.device
                .begin_command_buffer(
                    command,
                    &vk::CommandBufferBeginInfo::default()
                        .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                )
                .map_err(|error| format!("command begin failed: {error:?}"))?;
            if reset_input {
                gpu.device.cmd_copy_buffer(
                    command,
                    self.input.raw,
                    self.signal_a.raw,
                    &[vk::BufferCopy::default().size(self.input.requested_bytes)],
                );
                record_barrier(
                    &gpu.device,
                    command,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::AccessFlags::TRANSFER_WRITE,
                );
            }
            for step in steps {
                let active_kernel = if step.fused {
                    fused_kernel.expect("fused step requires its capability-checked pipeline")
                } else {
                    kernel
                };
                gpu.device.cmd_bind_pipeline(
                    command,
                    vk::PipelineBindPoint::COMPUTE,
                    active_kernel.pipeline,
                );
                gpu.device.cmd_bind_descriptor_sets(
                    command,
                    vk::PipelineBindPoint::COMPUTE,
                    active_kernel.pipeline_layout,
                    0,
                    &[step.set],
                    &[],
                );
                if step.fused {
                    // One workgroup owns one complete row/column, with no
                    // inaccurate 8x8 global-stage dispatch geometry conversion.
                    gpu.device.cmd_dispatch(command, step.width as u32, 1, 1);
                } else {
                    gpu.device.cmd_dispatch(
                        command,
                        (step.width.div_ceil(8)) as u32,
                        (step.height.div_ceil(8)) as u32,
                        1,
                    );
                }
                // Match ComputeGraph's global Stockham ordering exactly: no
                // overlap or elided barrier between per-stage dispatches.
                record_barrier(
                    &gpu.device,
                    command,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::AccessFlags::SHADER_WRITE,
                );
            }
            gpu.device
                .end_command_buffer(command)
                .map_err(|error| format!("command end failed: {error:?}"))?;
            gpu.device
                .reset_fences(&[self.fence])
                .map_err(|error| format!("fence reset failed: {error:?}"))?;
            let commands = [command];
            let submits = [vk::SubmitInfo::default().command_buffers(&commands)];
            gpu.device
                .queue_submit(gpu.queue, &submits, self.fence)
                .map_err(|error| format!("queue submission failed: {error:?}"))?;
            // The shell invocation has a separate hard timeout. This wait is one
            // bounded command buffer containing at most 43 tiny dispatches.
            gpu.device
                .wait_for_fences(&[self.fence], true, u64::MAX)
                .map_err(|error| format!("fence wait failed: {error:?}"))?;
        }
        Ok(started.elapsed())
    }

    fn memory(&self) -> (u64, u64, u64) {
        let mut buffers = vec![&self.input, &self.signal_a, &self.signal_b, &self.uniform];
        if let Some(twiddles) = &self.twiddles {
            buffers.push(twiddles);
        }
        let requested = buffers.iter().map(|buffer| buffer.requested_bytes).sum();
        let allocated = buffers.iter().map(|buffer| buffer.allocated_bytes).sum();
        let twiddle = self
            .twiddles
            .as_ref()
            .map_or(0, |buffer| buffer.requested_bytes);
        (requested, allocated, twiddle)
    }
}

impl Drop for Workspace {
    fn drop(&mut self) {
        unsafe {
            self.device.destroy_fence(self.fence, None);
            self.device
                .destroy_descriptor_pool(self.descriptor_pool, None);
        }
    }
}

fn record_barrier(
    device: &ash::Device,
    command: vk::CommandBuffer,
    source_stage: vk::PipelineStageFlags,
    source_access: vk::AccessFlags,
) {
    let barrier = vk::MemoryBarrier::default()
        .src_access_mask(source_access)
        .dst_access_mask(
            vk::AccessFlags::SHADER_READ
                | vk::AccessFlags::SHADER_WRITE
                | vk::AccessFlags::TRANSFER_READ
                | vk::AccessFlags::TRANSFER_WRITE,
        );
    unsafe {
        device.cmd_pipeline_barrier(
            command,
            source_stage,
            vk::PipelineStageFlags::ALL_COMMANDS,
            vk::DependencyFlags::empty(),
            &[barrier],
            &[],
            &[],
        );
    }
}

#[derive(Clone, Copy, Debug)]
struct Complex {
    re: f64,
    im: f64,
}

impl Complex {
    fn add(self, other: Self) -> Self {
        Self {
            re: self.re + other.re,
            im: self.im + other.im,
        }
    }

    fn sub(self, other: Self) -> Self {
        Self {
            re: self.re - other.re,
            im: self.im - other.im,
        }
    }

    fn multiply(self, other: Self) -> Self {
        Self {
            re: self.re * other.re - self.im * other.im,
            im: self.re * other.im + self.im * other.re,
        }
    }
}

fn oracle_fft_line(values: &mut [Complex]) {
    // Independent iterative decimation-in-time/bit-reversal oracle. This is not
    // used to generate measured output, initialize a twiddle table, or warm a
    // measured dispatch. It only checks a completed device result.
    let n = values.len();
    let mut reversed = 0usize;
    for index in 1..n {
        let mut bit = n >> 1;
        while reversed & bit != 0 {
            reversed ^= bit;
            bit >>= 1;
        }
        reversed ^= bit;
        if index < reversed {
            values.swap(index, reversed);
        }
    }
    let mut length = 2;
    while length <= n {
        let half = length / 2;
        for start in (0..n).step_by(length) {
            for j in 0..half {
                let angle = -2.0 * std::f64::consts::PI * j as f64 / length as f64;
                let (sine, cosine) = angle.sin_cos();
                let twiddle = Complex {
                    re: cosine,
                    im: sine,
                };
                let a = values[start + j];
                let b = values[start + j + half].multiply(twiddle);
                values[start + j] = a.add(b);
                values[start + j + half] = a.sub(b);
            }
        }
        length *= 2;
    }
}

fn oracle_fft_2d(input: &[f32], width: usize, height: usize) -> Vec<Complex> {
    let mut values: Vec<_> = input
        .as_chunks::<2>()
        .0
        .iter()
        .map(|value| Complex {
            re: value[0] as f64,
            im: value[1] as f64,
        })
        .collect();
    let mut line = vec![Complex { re: 0.0, im: 0.0 }; width.max(height)];
    for y in 0..height {
        line[..width].copy_from_slice(&values[y * width..(y + 1) * width]);
        oracle_fft_line(&mut line[..width]);
        values[y * width..(y + 1) * width].copy_from_slice(&line[..width]);
    }
    for x in 0..width {
        for y in 0..height {
            line[y] = values[y * width + x];
        }
        oracle_fft_line(&mut line[..height]);
        for y in 0..height {
            values[y * width + x] = line[y];
        }
    }
    values
}

fn make_input(width: usize, height: usize) -> Vec<f32> {
    let mut input = Vec::with_capacity(width * height * 2);
    for index in 0..width * height {
        let real = ((index * 37 + 11) % 257) as f32 / 256.0 - 0.5;
        let imaginary = ((index * 61 + 7) % 251) as f32 / 250.0 - 0.5;
        input.extend([real * 0.002, imaginary * 0.001]);
    }
    input
}

fn make_rgb_rows(width: usize, height: usize) -> Vec<f32> {
    // Three consecutive real-valued rows are the R/G/B rows of one logical
    // image row. Heterogeneous channel formulas prevent symmetry from hiding a
    // bad scatter/gather convention.
    let mut input = vec![0.0; width * height * 2];
    for y in 0..height {
        let channel = y % 3;
        let logical_row = y / 3;
        for x in 0..width {
            let modular = (x * (13 + channel * 6) + logical_row * 17 + channel * 29) % 257;
            input[2 * (y * width + x)] =
                (modular as f32 / 256.0 - 0.5) * (0.0012 + channel as f32 * 0.0002);
        }
    }
    input
}

fn make_impulse(width: usize, height: usize) -> Vec<f32> {
    let mut input = vec![0.0; width * height * 2];
    let index = 2 * (17 * width + 19);
    input[index] = 0.001;
    input[index + 1] = -0.0005;
    input
}

fn make_reversal(width: usize, height: usize) -> Vec<f32> {
    let mut input = Vec::with_capacity(width * height * 2);
    for y in 0..height {
        for x in 0..width {
            let xx = if y % 2 == 0 { x } else { width - 1 - x };
            let real = (xx as f32 / (width - 1) as f32 - 0.5) * 0.0015;
            let imaginary_x = if y % 3 == 0 { width - 1 - xx } else { xx };
            let imaginary = ((imaginary_x * 31 + y * 7) % 233) as f32 / 232.0 - 0.5;
            input.extend([real, imaginary * 0.0007]);
        }
    }
    input
}

fn run_special_cases() -> Result<(), String> {
    let (width, height) = (512, 256);
    for (name, input) in [
        ("heterogeneous_RGB_rows", make_rgb_rows(width, height)),
        ("off_center_complex_impulse", make_impulse(width, height)),
        ("alternating_reversed_rows", make_reversal(width, height)),
    ] {
        let expected = oracle_fft_2d(&input, width, height);
        let report = run_variant(width, height, false, true, &input, &expected, 0, 1, true)?;
        println!(
            "SPECIAL {} {}x{} forward_max_abs={:.6e} roundtrip_max_abs={:.6e} forward_tolerance={:.1e} roundtrip_tolerance={:.1e}",
            name,
            width,
            height,
            report.forward_error,
            report.roundtrip_error,
            TOLERANCE,
            ROUNDTRIP_TOLERANCE,
        );
    }
    Ok(())
}

fn report_large_line_rejection() -> Result<(), String> {
    // Scalar-only check: no buffer, shader, 4096 FFT, or GPU dispatch is made.
    let gpu = Gpu::new()?;
    let error = gpu
        .preflight_fused(4096, 1)
        .expect_err("4096 must be rejected by fixed shared capacity");
    if !error.contains("unsupported") || !error.contains("65536") {
        return Err(format!("unexpected large-line preflight error: {error}"));
    }
    println!("PREFLIGHT_REJECT 4096x1 {error}");
    Ok(())
}

fn table_base(width: usize, height: usize, rows: bool, inverse: bool) -> u32 {
    let width_entries = width - 1;
    match (rows, inverse) {
        (true, false) => 0,
        (true, true) => width_entries as u32,
        (false, false) => (2 * width_entries) as u32,
        (false, true) => (2 * width_entries + height - 1) as u32,
    }
}

fn table_offset(n: usize, base: u32, stage: usize) -> u32 {
    let half_span = (n / 2) >> stage;
    base + (n - 2 * half_span) as u32
}

fn axis_steps(
    width: usize,
    height: usize,
    table: bool,
    fused: bool,
    inverse: bool,
    mut source_side: u32,
) -> (Vec<Step>, u32) {
    let mut steps = Vec::new();
    for rows in [true, false] {
        let n = if rows { width } else { height };
        let lines = if rows { height } else { width };
        let stages = n.trailing_zeros() as usize;
        if fused {
            steps.push(Step {
                params: Params {
                    fft: [width as u32, height as u32, 0, source_side],
                    control: [OP_FFT, u32::from(inverse), u32::from(rows), 0],
                    index: [0, stages as u32, 0, 0],
                },
                width: lines,
                height: 1,
                fused: true,
                set: vk::DescriptorSet::null(),
            });
            source_side ^= (stages & 1) as u32;
            continue;
        }
        for stage in 0..stages {
            let half_span = (n / 2) >> stage;
            let offset = if table {
                table_offset(n, table_base(width, height, rows, inverse), stage)
            } else {
                0
            };
            steps.push(Step {
                params: Params {
                    fft: [width as u32, height as u32, half_span as u32, source_side],
                    control: [
                        OP_FFT,
                        u32::from(inverse),
                        u32::from(rows),
                        u32::from(table),
                    ],
                    index: [offset, 0, 0, 0],
                },
                width: n / 2,
                height: lines,
                fused: false,
                set: vk::DescriptorSet::null(),
            });
            source_side ^= 1;
        }
    }
    (steps, source_side)
}

fn transform_steps(
    width: usize,
    height: usize,
    table: bool,
    fused: bool,
    inverse: bool,
) -> Vec<Step> {
    let mut steps = Vec::new();
    let (forward, side) = axis_steps(width, height, table, fused, false, 0);
    steps.extend(forward);
    let mut final_side = side;
    if inverse {
        let (backward, side) = axis_steps(width, height, table, fused, true, final_side);
        steps.extend(backward);
        final_side = side;
        assert_eq!(final_side, 0, "paired transforms must end in signal A");
        steps.push(Step {
            params: Params {
                fft: [width as u32, height as u32, 0, final_side],
                control: [OP_NORMALIZE, 0, 0, u32::from(table)],
                index: [0; 4],
            },
            width,
            height,
            fused: false,
            set: vk::DescriptorSet::null(),
        });
    }
    steps
}

fn build_steps(width: usize, height: usize) -> Vec<Step> {
    let mut steps = Vec::new();
    for rows in [true, false] {
        let n = if rows { width } else { height };
        for inverse in [false, true] {
            steps.push(Step {
                params: Params {
                    fft: [
                        n as u32,
                        n.trailing_zeros(),
                        table_base(width, height, rows, inverse),
                        0,
                    ],
                    control: [OP_BUILD, u32::from(inverse), 0, 1],
                    index: [0; 4],
                },
                width: n / 2,
                height: n.trailing_zeros() as usize,
                fused: false,
                set: vk::DescriptorSet::null(),
            });
        }
    }
    steps
}

#[allow(clippy::too_many_arguments)] // Explicit bindings keep descriptor updates auditable.
fn install_descriptors(
    gpu: &Gpu,
    kernel: &Kernel,
    pool: vk::DescriptorPool,
    uniform: &Buffer,
    input: &Buffer,
    signal_a: &Buffer,
    signal_b: &Buffer,
    twiddles: &Buffer,
    steps: &mut [Step],
    arena_cursor: &mut u64,
) -> Result<(), String> {
    for step in steps {
        let offset = (*arena_cursor).next_multiple_of(gpu.uniform_alignment);
        uniform.write(offset, &[step.params])?;
        *arena_cursor = offset + std::mem::size_of::<Params>() as u64;
        step.set = unsafe {
            gpu.device.allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(pool)
                    .set_layouts(&[kernel.descriptor_layout]),
            )
        }
        .map_err(|error| format!("descriptor allocation failed: {error:?}"))?[0];
        let infos = [
            vk::DescriptorBufferInfo::default()
                .buffer(uniform.raw)
                .offset(offset)
                .range(std::mem::size_of::<Params>() as u64),
            vk::DescriptorBufferInfo::default()
                .buffer(input.raw)
                .range(input.requested_bytes),
            vk::DescriptorBufferInfo::default()
                .buffer(signal_a.raw)
                .range(signal_a.requested_bytes),
            vk::DescriptorBufferInfo::default()
                .buffer(signal_b.raw)
                .range(signal_b.requested_bytes),
            vk::DescriptorBufferInfo::default()
                .buffer(twiddles.raw)
                .range(twiddles.requested_bytes),
        ];
        let writes: Vec<_> = infos
            .iter()
            .enumerate()
            .map(|(binding, info)| {
                vk::WriteDescriptorSet::default()
                    .dst_set(step.set)
                    .dst_binding(binding as u32)
                    .descriptor_type(if binding == 0 {
                        vk::DescriptorType::UNIFORM_BUFFER
                    } else {
                        vk::DescriptorType::STORAGE_BUFFER
                    })
                    .buffer_info(std::slice::from_ref(info))
            })
            .collect();
        unsafe { gpu.device.update_descriptor_sets(&writes, &[]) };
    }
    Ok(())
}

#[derive(Clone, Copy, Debug)]
struct TimingStats {
    minimum: f64,
    median: f64,
    mean: f64,
    p95: f64,
    maximum: f64,
}

fn timing_stats(samples: &mut [Duration]) -> TimingStats {
    let mut milliseconds: Vec<_> = samples
        .iter()
        .map(|duration| duration.as_secs_f64() * 1000.0)
        .collect();
    milliseconds.sort_by(f64::total_cmp);
    let count = milliseconds.len();
    TimingStats {
        minimum: milliseconds[0],
        median: if count % 2 == 0 {
            (milliseconds[count / 2 - 1] + milliseconds[count / 2]) * 0.5
        } else {
            milliseconds[count / 2]
        },
        mean: milliseconds.iter().sum::<f64>() / count as f64,
        p95: milliseconds[(count * 19 - 1) / 20],
        maximum: milliseconds[count - 1],
    }
}

struct VariantReport {
    name: &'static str,
    one_time_setup_ms: f64,
    context_ms: f64,
    kernel_ms: f64,
    table_setup_ms: f64,
    cold_pair_ms: f64,
    repeated: TimingStats,
    requested_bytes: u64,
    allocated_bytes: u64,
    twiddle_bytes: u64,
    fft_dispatches: usize,
    shared_bytes: u32,
    roundtrip_error: f64,
    forward_error: f64,
    table_error: f64,
    forward: Vec<f32>,
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)] // Keep linear profiling setup auditable.
fn run_variant(
    width: usize,
    height: usize,
    table: bool,
    fused: bool,
    input: &[f32],
    expected: &[Complex],
    warmups: usize,
    repetitions: usize,
    adapter_already_printed: bool,
) -> Result<VariantReport, String> {
    let context_started = Instant::now();
    let gpu = Gpu::new()?;
    let context_ms = context_started.elapsed().as_secs_f64() * 1000.0;
    assert!(
        !(table && fused),
        "profiling variants are mutually exclusive"
    );
    let name = if table {
        "table"
    } else if fused {
        "fused"
    } else {
        "direct"
    };
    if fused {
        gpu.preflight_fused(width, height)?;
    }
    let (kernel, kernel_time) = Kernel::new(&gpu)?;
    let (fused_kernel, fused_kernel_time) = if fused {
        let (kernel, time) = Kernel::new_fused(&gpu)?;
        (Some(kernel), time)
    } else {
        (None, Duration::ZERO)
    };
    if !adapter_already_printed {
        println!(
            "adapter={} driver_version={} api=Vulkan_1.1 shader=SPIR-V_1.3 memory=HOST_VISIBLE|HOST_COHERENT maxComputeSharedMemorySize={} maxComputeWorkGroupInvocations={} maxComputeWorkGroupSize={:?}",
            gpu.name, gpu.driver_version, gpu.shared_memory_bytes, gpu.max_workgroup_invocations, gpu.max_workgroup_size
        );
    }
    if fused {
        println!(
            "fused_preflight {}x{} legal maxLine={} threads={} shared_bytes_per_workgroup={} maxComputeWorkGroupCount={:?}",
            width, height, MAX_FUSED_LINE, FUSED_THREADS, FUSED_SHARED_BYTES, gpu.max_workgroup_count
        );
    }
    let plane_bytes = (width * height * 2 * std::mem::size_of::<f32>()) as u64;
    let twiddle_values = if table {
        2 * (width - 1 + height - 1)
    } else {
        0
    };
    let twiddle_bytes = (twiddle_values * 2 * std::mem::size_of::<f32>()) as u64;
    let input_buffer = gpu.buffer(
        plane_bytes,
        vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_SRC,
    )?;
    input_buffer.write(0, input)?;
    let signal_a = gpu.buffer(
        plane_bytes,
        vk::BufferUsageFlags::STORAGE_BUFFER
            | vk::BufferUsageFlags::TRANSFER_DST
            | vk::BufferUsageFlags::TRANSFER_SRC,
    )?;
    let signal_b = gpu.buffer(
        plane_bytes,
        vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_SRC,
    )?;
    let twiddles = if table {
        Some(gpu.buffer(twiddle_bytes, vk::BufferUsageFlags::STORAGE_BUFFER)?)
    } else {
        None
    };
    // Direct mode binds the immutable input as an unused fifth descriptor rather
    // than allocating a dummy table and charging it to the direct workspace.
    let table_binding = twiddles.as_ref().unwrap_or(&input_buffer);
    let mut setup = if table {
        build_steps(width, height)
    } else {
        Vec::new()
    };
    let mut transform = transform_steps(width, height, table, fused, true);
    let mut forward = transform_steps(width, height, table, fused, false);
    let descriptor_count = setup.len() + transform.len() + forward.len();
    let pool_sizes = [
        vk::DescriptorPoolSize::default()
            .ty(vk::DescriptorType::UNIFORM_BUFFER)
            .descriptor_count(descriptor_count as u32),
        vk::DescriptorPoolSize::default()
            .ty(vk::DescriptorType::STORAGE_BUFFER)
            .descriptor_count((4 * descriptor_count) as u32),
    ];
    let descriptor_pool = unsafe {
        gpu.device.create_descriptor_pool(
            &vk::DescriptorPoolCreateInfo::default()
                .max_sets(descriptor_count as u32)
                .pool_sizes(&pool_sizes),
            None,
        )
    }
    .map_err(|error| format!("descriptor pool creation failed: {error:?}"))?;
    let arena_bytes = gpu.uniform_alignment * descriptor_count as u64;
    let uniform = gpu.buffer(arena_bytes, vk::BufferUsageFlags::UNIFORM_BUFFER)?;
    let mut cursor = 0;
    for steps in [&mut setup, &mut transform, &mut forward] {
        install_descriptors(
            &gpu,
            &kernel,
            descriptor_pool,
            &uniform,
            &input_buffer,
            &signal_a,
            &signal_b,
            table_binding,
            steps,
            &mut cursor,
        )?;
    }
    let commands = unsafe {
        gpu.device.allocate_command_buffers(
            &vk::CommandBufferAllocateInfo::default()
                .command_pool(gpu.command_pool)
                .level(vk::CommandBufferLevel::PRIMARY)
                .command_buffer_count(3),
        )
    }
    .map_err(|error| format!("command allocation failed: {error:?}"))?;
    let fence = unsafe {
        gpu.device
            .create_fence(&vk::FenceCreateInfo::default(), None)
    }
    .map_err(|error| format!("fence creation failed: {error:?}"))?;
    let workspace = Workspace {
        device: gpu.device.clone(),
        descriptor_pool,
        fence,
        setup_command: commands[0],
        transform_command: commands[1],
        forward_command: commands[2],
        input: input_buffer,
        signal_a,
        signal_b,
        twiddles,
        uniform,
    };
    // Complete host-visible setup, including context/device, Naga/SPIR-V and
    // pipeline creation, allocation/upload, descriptors and command allocation.
    // The first fused shader compilation is therefore visible in cold_full.
    let one_time_setup = context_started.elapsed();

    let table_setup = if table {
        workspace.record_and_run(
            &gpu,
            &kernel,
            fused_kernel.as_ref(),
            workspace.setup_command,
            &setup,
            false,
        )?
    } else {
        Duration::ZERO
    };
    let cold_pair = workspace.record_and_run(
        &gpu,
        &kernel,
        fused_kernel.as_ref(),
        workspace.transform_command,
        &transform,
        true,
    )?;
    let roundtrip = workspace.signal_a.read_f32(input.len())?;
    let roundtrip_error = maximum_component_error(&roundtrip, input);
    if roundtrip_error > ROUNDTRIP_TOLERANCE {
        return Err(format!(
            "{} {}x{} roundtrip max_abs={roundtrip_error:.6e} exceeds {ROUNDTRIP_TOLERANCE}",
            name, width, height
        ));
    }
    for _ in 0..warmups {
        workspace.record_and_run(
            &gpu,
            &kernel,
            fused_kernel.as_ref(),
            workspace.transform_command,
            &transform,
            true,
        )?;
    }
    let mut samples = Vec::with_capacity(repetitions);
    for _ in 0..repetitions {
        samples.push(workspace.record_and_run(
            &gpu,
            &kernel,
            fused_kernel.as_ref(),
            workspace.transform_command,
            &transform,
            true,
        )?);
    }
    let repeated = timing_stats(&mut samples);

    workspace.record_and_run(
        &gpu,
        &kernel,
        fused_kernel.as_ref(),
        workspace.forward_command,
        &forward,
        true,
    )?;
    let stages = width.trailing_zeros() + height.trailing_zeros();
    let forward = if stages.is_multiple_of(2) {
        workspace.signal_a.read_f32(input.len())?
    } else {
        workspace.signal_b.read_f32(input.len())?
    };
    assert_eq!(forward.len(), expected.len() * 2);
    let forward_error = forward
        .as_chunks::<2>()
        .0
        .iter()
        .zip(expected)
        .map(|(actual, expected)| {
            ((actual[0] as f64 - expected.re).abs()).max((actual[1] as f64 - expected.im).abs())
        })
        .fold(0.0f64, f64::max);
    if forward_error > TOLERANCE {
        return Err(format!(
            "{} {}x{} forward max_abs={forward_error:.6e} exceeds {TOLERANCE}",
            name, width, height
        ));
    }
    let table_error = if let Some(table_buffer) = &workspace.twiddles {
        let actual = table_buffer.read_f32(twiddle_values * 2)?;
        twiddle_error(&actual, width, height)
    } else {
        0.0
    };
    if table_error > TOLERANCE {
        return Err(format!("GPU twiddle table max_abs={table_error:.6e}"));
    }
    let (requested_bytes, allocated_bytes, twiddle_bytes) = workspace.memory();
    Ok(VariantReport {
        name,
        one_time_setup_ms: one_time_setup.as_secs_f64() * 1000.0,
        context_ms,
        kernel_ms: (kernel_time + fused_kernel_time).as_secs_f64() * 1000.0,
        table_setup_ms: table_setup.as_secs_f64() * 1000.0,
        cold_pair_ms: cold_pair.as_secs_f64() * 1000.0,
        repeated,
        requested_bytes,
        allocated_bytes,
        twiddle_bytes,
        fft_dispatches: transform
            .iter()
            .filter(|step| step.params.control[0] == OP_FFT)
            .count(),
        shared_bytes: if fused { FUSED_SHARED_BYTES } else { 0 },
        roundtrip_error,
        forward_error,
        table_error,
        forward,
    })
}

fn maximum_component_error(actual: &[f32], expected: &[f32]) -> f64 {
    actual
        .iter()
        .zip(expected)
        .map(|(actual, expected)| (*actual as f64 - *expected as f64).abs())
        .fold(0.0f64, f64::max)
}

fn twiddle_error(actual: &[f32], width: usize, height: usize) -> f64 {
    let mut cursor = 0usize;
    let mut maximum = 0.0f64;
    for n in [width, height] {
        for inverse in [false, true] {
            for stage in 0..n.trailing_zeros() as usize {
                let half_span = (n / 2) >> stage;
                for j in 0..half_span {
                    let sign = if inverse { 1.0 } else { -1.0 };
                    let angle = sign * std::f64::consts::PI * j as f64 / half_span as f64;
                    let (sine, cosine) = angle.sin_cos();
                    maximum = maximum
                        .max((actual[cursor] as f64 - cosine).abs())
                        .max((actual[cursor + 1] as f64 - sine).abs());
                    cursor += 2;
                }
            }
        }
    }
    assert_eq!(cursor, actual.len());
    maximum
}

fn print_report(width: usize, height: usize, report: &VariantReport) {
    println!(
        "{} {}x{} one_time_setup_ms={:.3} context_ms={:.3} naga_spirv_pipeline_ms={:.3} table_setup_ms={:.6} cold_pair_ms={:.6} cold_including_table_ms={:.6} cold_full_including_setup_ms={:.6}",
        report.name,
        width,
        height,
        report.one_time_setup_ms,
        report.context_ms,
        report.kernel_ms,
        report.table_setup_ms,
        report.cold_pair_ms,
        report.table_setup_ms + report.cold_pair_ms,
        report.one_time_setup_ms + report.table_setup_ms + report.cold_pair_ms,
    );
    println!(
        "{} {}x{} repeat_ms min={:.6} median={:.6} mean={:.6} p95={:.6} max={:.6}",
        report.name,
        width,
        height,
        report.repeated.minimum,
        report.repeated.median,
        report.repeated.mean,
        report.repeated.p95,
        report.repeated.maximum,
    );
    println!(
        "{} {}x{} buffers requested_bytes={} allocated_bytes={} requested_mib={:.4} allocated_mib={:.4} twiddle_bytes={} fft_dispatches={} shared_bytes_per_workgroup={}",
        report.name,
        width,
        height,
        report.requested_bytes,
        report.allocated_bytes,
        report.requested_bytes as f64 / MIB,
        report.allocated_bytes as f64 / MIB,
        report.twiddle_bytes,
        report.fft_dispatches,
        report.shared_bytes,
    );
    println!(
        "{} {}x{} correctness forward_max_abs={:.6e} roundtrip_max_abs={:.6e} gpu_table_max_abs={:.6e} forward_tolerance={:.1e} roundtrip_tolerance={:.1e}",
        report.name,
        width,
        height,
        report.forward_error,
        report.roundtrip_error,
        report.table_error,
        TOLERANCE,
        ROUNDTRIP_TOLERANCE,
    );
}

fn validate_case(width: usize, height: usize) -> Result<(), String> {
    if width > MAX_AXIS
        || height > MAX_AXIS
        || width * height > MAX_PIXELS
        || !width.is_power_of_two()
        || !height.is_power_of_two()
    {
        return Err(format!("unsafe or non-power-of-two case {width}x{height}"));
    }
    Ok(())
}

fn run() -> Result<(), String> {
    let mut warmups = WARMUPS_DEFAULT;
    let mut repetitions = REPETITIONS_DEFAULT;
    let arguments: Vec<_> = std::env::args().skip(1).collect();
    let mut index = 0;
    while index < arguments.len() {
        let target = match arguments[index].as_str() {
            "--warmups" => &mut warmups,
            "--repetitions" => &mut repetitions,
            unknown => return Err(format!("unknown option {unknown}")),
        };
        index += 1;
        *target = arguments
            .get(index)
            .ok_or_else(|| "missing option value".to_string())?
            .parse::<usize>()
            .map_err(|_| "option value must be an integer".to_string())?;
        index += 1;
    }
    if warmups > MAX_WARMUPS || repetitions == 0 || repetitions > MAX_REPETITIONS {
        return Err(format!(
            "bounded options: 0..={MAX_WARMUPS} warmups, 1..={MAX_REPETITIONS} repetitions"
        ));
    }
    println!(
        "method=record+copy+2D_forward+2D_inverse+normalize+submit+fence_wait; cold=first_pair_per_fresh_workspace; table_setup_measured_separately; warmups={warmups} repetitions={repetitions}; allocation/upload/oracle/readback/pipeline_creation_excluded_from_pair_timers"
    );
    println!(
        "cases are all non-square; direct=2*(log2(width)+log2(height)) global FFT dispatches/pair; fused=4 workgroup-line FFT dispatches/pair; no CPU measured transform"
    );
    // Every axis is at most 2048 and each plane at most 1M complex values.
    let cases = [
        (512, 256),
        (256, 512),
        (1024, 256),
        (256, 1024),
        (2048, 512),
        (512, 2048),
    ];
    for (width, height) in cases {
        validate_case(width, height)?;
        let input = make_input(width, height);
        let oracle_started = Instant::now();
        let expected = oracle_fft_2d(&input, width, height);
        let oracle_ms = oracle_started.elapsed().as_secs_f64() * 1000.0;
        let stages = width.trailing_zeros() + height.trailing_zeros();
        println!(
            "CASE {}x{} complex={} forward_butterflies={} pair_global_dispatches={} cpu_oracle_ms={:.3} (excluded)",
            width,
            height,
            width * height,
            width * height * stages as usize / 2,
            2 * stages,
            oracle_ms,
        );
        let direct = run_variant(
            width,
            height,
            false,
            false,
            &input,
            &expected,
            warmups,
            repetitions,
            false,
        )?;
        print_report(width, height, &direct);
        let fused = run_variant(
            width,
            height,
            false,
            true,
            &input,
            &expected,
            warmups,
            repetitions,
            true,
        )?;
        print_report(width, height, &fused);
        let direct_fused_error = maximum_component_error(&direct.forward, &fused.forward);
        if direct_fused_error != 0.0 {
            return Err(format!(
                "direct/fused forward results are not bit-identical {width}x{height}: {direct_fused_error:.6e}"
            ));
        }
        let direct_cold_full = direct.one_time_setup_ms + direct.cold_pair_ms;
        let fused_cold_full = fused.one_time_setup_ms + fused.cold_pair_ms;
        println!(
            "COMPARE {}x{} median_direct_over_fused={:.4} cold_pair_direct_over_fused={:.4} cold_full_direct_over_fused={:.4} direct_vs_fused_forward_max_abs={:.6e} fused_dispatch_reduction={} shared_bytes_per_workgroup={}",
            width,
            height,
            direct.repeated.median / fused.repeated.median,
            direct.cold_pair_ms / (fused.table_setup_ms + fused.cold_pair_ms),
            direct_cold_full / fused_cold_full,
            direct_fused_error,
            direct.fft_dispatches - fused.fft_dispatches,
            fused.shared_bytes,
        );
    }
    run_special_cases()?;
    report_large_line_rejection()?;
    println!("all bounded cases passed; no large-image or 27MP dispatch was attempted");
    Ok(())
}

pub fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("fft_bench: {error}");
            ExitCode::FAILURE
        }
    }
}

// Match the strict Vulkan 1.1/SPIR-V 1.3 arithmetic policy used by the reference
// tiled kernel. This is duplicated profiling scaffolding rather than a change to
// production context.rs.
fn compile_vulkan_11_conforming(source: &str) -> Result<Vec<u32>, String> {
    let module = naga::front::wgsl::parse_str(source)
        .map_err(|error| format!("profiling WGSL parse failed: {error:?}"))?;
    let info = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    )
    .validate(&module)
    .map_err(|error| format!("profiling WGSL validation failed: {error:?}"))?;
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
        .map_err(|error| format!("profiling SPIR-V compilation failed: {error:?}"))?;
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
            return Err("profiling shader emitted malformed SPIR-V".to_string());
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
        return Err("profiling SPIR-V has no type declaration section".to_string());
    }
    words.splice(insertion..insertion, decorations);

    const OP_ACCESS_CHAIN: u32 = 65;
    const OP_IN_BOUNDS_ACCESS_CHAIN: u32 = 66;
    const OP_LOAD: u32 = 61;
    const OP_STORE: u32 = 62;
    const OP_VARIABLE: u32 = 59;
    const FUNCTION_STORAGE: u32 = 7;
    const VOLATILE: u32 = 1;
    let mut pointer_storage = std::collections::HashMap::new();
    let mut offset = 5usize;
    while offset < words.len() {
        let word_count = (words[offset] >> 16) as usize;
        let opcode = words[offset] & 0xffff;
        if opcode == OP_VARIABLE {
            pointer_storage.insert(words[offset + 2], words[offset + 3]);
        } else if matches!(opcode, OP_ACCESS_CHAIN | OP_IN_BOUNDS_ACCESS_CHAIN) {
            let result = words[offset + 2];
            let base = words[offset + 3];
            if let Some(storage) = pointer_storage.get(&base).copied() {
                pointer_storage.insert(result, storage);
            }
        }
        offset += word_count;
    }
    let mut offset = 5usize;
    while offset < words.len() {
        let word_count = (words[offset] >> 16) as usize;
        let opcode = words[offset] & 0xffff;
        if matches!(opcode, OP_LOAD | OP_STORE) {
            let pointer_index = if opcode == OP_LOAD { 3 } else { 1 };
            let pointer = words[offset + pointer_index];
            if pointer_storage.get(&pointer) == Some(&FUNCTION_STORAGE) {
                let memory_index = if opcode == OP_LOAD { 4 } else { 3 };
                if word_count > memory_index {
                    words[offset + memory_index] |= VOLATILE;
                } else {
                    words.insert(offset + memory_index, VOLATILE);
                    words[offset] = ((word_count as u32 + 1) << 16) | opcode;
                    offset += 1;
                }
            }
        }
        offset += word_count;
    }
    Ok(words)
}
