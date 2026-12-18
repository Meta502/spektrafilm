//! Headless direct Vulkan 1.1 compute context and the LUT compute kernel.
//!
//! WGSL remains the shader authoring language. Naga compiles each entry point to
//! SPIR-V 1.3 for Vulkan 1.1, and `ash` owns every runtime object. No `wgpu`
//! instance, adapter, device, or queue is involved.

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::{
    atomic::{AtomicU64, AtomicUsize, Ordering},
    Arc, Mutex, OnceLock,
};

use ash::vk;
use naga::back::spv;
use spektrafilm::error::{Error, Result};

use crate::bake::BakedLut;
use crate::pipeline_cache::{CacheIdentity, PersistentPipelineCache};

/// Whether a driver pipeline-cache blob was loaded from persistent storage.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PipelineCacheStatus {
    #[default]
    Disabled,
    New,
    Loaded,
    Rejected,
}

impl PipelineCacheStatus {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Disabled => "disabled",
            Self::New => "new",
            Self::Loaded => "loaded",
            Self::Rejected => "rejected",
        }
    }
}

/// Preferred class of Vulkan physical device.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PowerPreference {
    LowPower,
    HighPerformance,
}

/// Runtime backend reported by [`GpuContext`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Backend {
    Vulkan,
}

/// Vulkan physical-device class.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeviceType {
    Other,
    IntegratedGpu,
    DiscreteGpu,
    VirtualGpu,
    Cpu,
}

/// Information about the selected Vulkan 1.1 physical device.
#[derive(Clone, Debug)]
pub struct AdapterInfo {
    pub name: String,
    pub vendor: u32,
    pub device: u32,
    pub device_type: DeviceType,
    pub driver: String,
    pub driver_info: String,
    pub backend: Backend,
    /// `VkPhysicalDeviceProperties::apiVersion` in Vulkan's packed format.
    pub api_version: u32,
    pub driver_version: u32,
}

impl AdapterInfo {
    pub fn vulkan_version(&self) -> (u32, u32, u32) {
        (
            vk::api_version_major(self.api_version),
            vk::api_version_minor(self.api_version),
            vk::api_version_patch(self.api_version),
        )
    }
}

/// Options for creating a [`GpuContext`].
#[derive(Clone, Debug)]
pub struct GpuContextOptions {
    pub power_preference: PowerPreference,
    /// Allow a CPU/software Vulkan implementation (e.g. lavapipe). The native
    /// CPU pipeline is usually faster, so this defaults to `false`. Such a run
    /// still uses Vulkan compute and is useful for validation.
    pub allow_software_adapter: bool,
    /// Upper bound for a single input/output band, in bytes.
    pub max_band_bytes: u64,
    /// Allocation guard across every live mapped Vulkan buffer. This prevents a
    /// complete unified frame graph from exhausting host/device memory. Raise it
    /// deliberately for larger images rather than risking a system-wide stall.
    pub max_live_bytes: u64,
    /// Optional directory for advisory device/driver-keyed `VkPipelineCache`
    /// persistence. Missing or invalid entries compile normally on strict GPU.
    pub pipeline_cache_dir: Option<PathBuf>,
}

impl Default for GpuContextOptions {
    fn default() -> Self {
        Self {
            power_preference: PowerPreference::HighPerformance,
            allow_software_adapter: false,
            max_band_bytes: 64 * 1024 * 1024,
            max_live_bytes: 3 * 1024 * 1024 * 1024,
            pipeline_cache_dir: None,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct GpuParams {
    width: u32,
    height: u32,
    lut_size: u32,
    mode: u32,
    input_min: [f32; 4],
    input_max: [f32; 4],
    log_max: f32,
    log_pivot: f32,
    _pad0: f32,
    _pad1: f32,
}

const _: () = assert!(std::mem::size_of::<GpuParams>() == 64);

pub(crate) fn gpu_params(lut: &BakedLut, width: usize, height: usize) -> GpuParams {
    match lut.domain {
        crate::bake::LutDomain::Log(shaper) => GpuParams {
            width: width as u32,
            height: height as u32,
            lut_size: lut.size as u32,
            mode: 0,
            input_min: [0.0; 4],
            input_max: [0.0; 4],
            log_max: shaper.max,
            log_pivot: shaper.pivot,
            _pad0: 0.0,
            _pad1: 0.0,
        },
        crate::bake::LutDomain::Linear { min, max } => GpuParams {
            width: width as u32,
            height: height as u32,
            lut_size: lut.size as u32,
            mode: 1,
            input_min: [min[0], min[1], min[2], 0.0],
            input_max: [max[0], max[1], max[2], 0.0],
            log_max: 0.0,
            log_pivot: 0.0,
            _pad0: 0.0,
            _pad1: 0.0,
        },
    }
}

fn internal(message: impl Into<String>) -> Error {
    Error::Internal(message.into())
}

#[cfg(any(target_os = "linux", target_os = "android"))]
fn available_host_bytes() -> u64 {
    let Ok(text) = std::fs::read_to_string("/proc/meminfo") else {
        return 0;
    };
    text.lines()
        .find_map(|line| {
            let mut parts = line.split_whitespace();
            if parts.next()? != "MemAvailable:" {
                return None;
            }
            parts.next()?.parse::<u64>().ok().map(|kib| kib * 1024)
        })
        .unwrap_or(0)
}

#[cfg(not(any(target_os = "linux", target_os = "android")))]
fn available_host_bytes() -> u64 {
    0
}

/// Peak budget from the reported host/GPU availability. Unknown values fall
/// back to the fixed budget; the 60% fraction leaves headroom for the decoder,
/// driver and staging transients.
fn adaptive_working_set_bytes_from(host: u64, heap: u64, ceiling: u64, fallback: u64) -> u64 {
    let available = match (host, heap) {
        (0, 0) => return ceiling.min(fallback),
        (0, heap) => heap,
        (host, 0) => host,
        (host, heap) => host.min(heap),
    };
    (available.saturating_mul(3) / 5).min(ceiling)
}

fn vk_error(operation: &str, error: vk::Result) -> Error {
    internal(format!("Vulkan {operation} failed: {error:?}"))
}

/// Compile a WGSL compute entry point to SPIR-V 1.3 for Vulkan 1.1.
pub(crate) fn compile_vulkan_11(source: &str, label: &str) -> Result<Vec<u32>> {
    let module = naga::front::wgsl::parse_str(source)
        .map_err(|error| internal(format!("{label} WGSL parse failed: {error:?}")))?;
    let info = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    )
    .validate(&module)
    .map_err(|error| internal(format!("{label} WGSL validation failed: {error:?}")))?;
    let options = spv::Options {
        lang_version: (1, 3),
        capabilities: Some([spv::Capability::Shader].into_iter().collect()),
        ..Default::default()
    };
    let pipeline = spv::PipelineOptions {
        shader_stage: naga::ShaderStage::Compute,
        entry_point: "main".to_owned(),
    };
    spv::write_vec(&module, &info, &options, Some(&pipeline))
        .map_err(|error| internal(format!("{label} SPIR-V compilation failed: {error:?}")))
}

/// Compile with `NoContraction` on FP arithmetic without making every
/// function-local variable volatile. This preserves Kahan/error-free
/// compensation sums without forcing mobile drivers to spill loop variables to
/// private scratch DRAM.
pub(crate) fn compile_vulkan_11_no_contraction(source: &str, label: &str) -> Result<Vec<u32>> {
    let mut words = compile_vulkan_11(source, label)?;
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
            return Err(internal(format!("{label} emitted malformed SPIR-V")));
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
        return Err(internal(format!(
            "{label} SPIR-V has no type declaration section"
        )));
    }
    words.splice(insertion..insertion, decorations);
    Ok(words)
}

/// Compile with strict numerical semantics for error-free transformations.
/// Naga does not expose this per-kernel policy, so annotate generated FP
/// arithmetic after lowering. Compatibility shaders do not pay this cost.
#[allow(dead_code)] // Used by the strict reference slices before their public interface is promoted.
pub(crate) fn compile_vulkan_11_conforming(source: &str, label: &str) -> Result<Vec<u32>> {
    let mut words = compile_vulkan_11_no_contraction(source, label)?;

    // Volatile function-local accesses prohibit optimization across individual
    // rounding steps used by TwoSum/TwoProduct. Descriptor/global accesses stay
    // ordinary; only temporary arithmetic state is constrained.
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

/// Live and high-water Vulkan buffer allocation, excluding shader/pipeline and
/// general process memory. These counters cover every backend context.
#[derive(Clone, Copy, Debug, Default)]
pub struct GpuAllocationStats {
    pub live_buffers: usize,
    pub peak_live_buffers: usize,
    pub live_bytes: u64,
    pub peak_live_bytes: u64,
    pub total_allocated_bytes: u64,
    /// Allocations with a permanent host mapping. They may already contribute
    /// to native process RSS and must not automatically be added a second time.
    pub live_host_mapped_bytes: u64,
    pub peak_host_mapped_bytes: u64,
    /// GPU-access allocations without a permanent host mapping. On mobile these
    /// are combined with native process RSS for conservative working-set telemetry.
    pub live_unmapped_bytes: u64,
    pub peak_unmapped_bytes: u64,
}

#[derive(Default)]
struct AllocationTracker {
    allocation_lock: Mutex<()>,
    live_buffers: AtomicUsize,
    peak_live_buffers: AtomicUsize,
    live_bytes: AtomicU64,
    peak_live_bytes: AtomicU64,
    total_allocated_bytes: AtomicU64,
    live_host_mapped_bytes: AtomicU64,
    peak_host_mapped_bytes: AtomicU64,
    live_unmapped_bytes: AtomicU64,
    peak_unmapped_bytes: AtomicU64,
}

#[cfg(test)]
thread_local! {
    pub(crate) static AFTER_TEST_QUEUE_SUBMIT: std::cell::RefCell<Option<Box<dyn FnOnce()>>> =
        std::cell::RefCell::new(None);
}

static COMPLETED_SUBMISSIONS: AtomicU64 = AtomicU64::new(0);
static NEXT_CONTEXT_ID: AtomicU64 = AtomicU64::new(1);

static ALLOCATIONS: AllocationTracker = AllocationTracker {
    allocation_lock: Mutex::new(()),
    live_buffers: AtomicUsize::new(0),
    peak_live_buffers: AtomicUsize::new(0),
    live_bytes: AtomicU64::new(0),
    peak_live_bytes: AtomicU64::new(0),
    total_allocated_bytes: AtomicU64::new(0),
    live_host_mapped_bytes: AtomicU64::new(0),
    peak_host_mapped_bytes: AtomicU64::new(0),
    live_unmapped_bytes: AtomicU64::new(0),
    peak_unmapped_bytes: AtomicU64::new(0),
};

impl AllocationTracker {
    fn allocate(&self, bytes: u64, host_mapped: bool) {
        let live_buffers = self.live_buffers.fetch_add(1, Ordering::Relaxed) + 1;
        let live_bytes = self.live_bytes.fetch_add(bytes, Ordering::Relaxed) + bytes;
        self.total_allocated_bytes
            .fetch_add(bytes, Ordering::Relaxed);
        self.peak_live_buffers
            .fetch_max(live_buffers, Ordering::Relaxed);
        self.peak_live_bytes
            .fetch_max(live_bytes, Ordering::Relaxed);
        let (live, peak) = if host_mapped {
            (&self.live_host_mapped_bytes, &self.peak_host_mapped_bytes)
        } else {
            (&self.live_unmapped_bytes, &self.peak_unmapped_bytes)
        };
        let live = live.fetch_add(bytes, Ordering::Relaxed) + bytes;
        peak.fetch_max(live, Ordering::Relaxed);
    }

    fn release(&self, bytes: u64, host_mapped: bool) {
        self.live_buffers.fetch_sub(1, Ordering::Relaxed);
        self.live_bytes.fetch_sub(bytes, Ordering::Relaxed);
        let live = if host_mapped {
            &self.live_host_mapped_bytes
        } else {
            &self.live_unmapped_bytes
        };
        live.fetch_sub(bytes, Ordering::Relaxed);
    }

    fn snapshot(&self) -> GpuAllocationStats {
        GpuAllocationStats {
            live_buffers: self.live_buffers.load(Ordering::Relaxed),
            peak_live_buffers: self.peak_live_buffers.load(Ordering::Relaxed),
            live_bytes: self.live_bytes.load(Ordering::Relaxed),
            peak_live_bytes: self.peak_live_bytes.load(Ordering::Relaxed),
            total_allocated_bytes: self.total_allocated_bytes.load(Ordering::Relaxed),
            live_host_mapped_bytes: self.live_host_mapped_bytes.load(Ordering::Relaxed),
            peak_host_mapped_bytes: self.peak_host_mapped_bytes.load(Ordering::Relaxed),
            live_unmapped_bytes: self.live_unmapped_bytes.load(Ordering::Relaxed),
            peak_unmapped_bytes: self.peak_unmapped_bytes.load(Ordering::Relaxed),
        }
    }
}

/// The single owner of one physical Vulkan buffer and its device memory.
/// Logical [`GpuBuffer`] views share this allocation. Only host-access buffers
/// are mapped; deferred frame intermediates can remain device-local.
pub(crate) struct BufferBacking {
    device: ash::Device,
    raw: vk::Buffer,
    memory: vk::DeviceMemory,
    mapped: Option<usize>,
    coherent: bool,
    size: vk::DeviceSize,
}

impl Drop for BufferBacking {
    fn drop(&mut self) {
        ALLOCATIONS.release(self.size, self.mapped.is_some());
        unsafe {
            if self.mapped.is_some() {
                self.device.unmap_memory(self.memory);
            }
            self.device.destroy_buffer(self.raw, None);
            self.device.free_memory(self.memory, None);
        }
    }
}

/// A logical byte range bound to shared physical backing.
pub(crate) struct BufferView {
    backing: Arc<BufferBacking>,
    offset: vk::DeviceSize,
}

enum BufferBinding {
    Eager(BufferView),
    #[allow(dead_code)] // Constructed by deferred graph clients.
    Deferred(OnceLock<BufferView>),
}

/// A host-access Vulkan buffer, or a deferred GPU-only logical buffer which is
/// bound to a shared allocation when its [`crate::graph::ComputeGraph`] finishes.
/// Host mappings are used only for upload, parameter updates and final readback;
/// image maths runs on the GPU.
pub(crate) struct GpuBuffer {
    binding: BufferBinding,
    usage: vk::BufferUsageFlags,
    gpu_only: bool,
    /// A completed phase result whose backing can no longer be recycled.
    persistent: OnceLock<()>,
    pub(crate) size: vk::DeviceSize,
}

impl GpuBuffer {
    pub(crate) fn allocated_bytes(&self) -> Result<u64> {
        Ok(self.view()?.backing.size)
    }
}

// Host format conversion needs bounded scratch even for full-resolution frames.
const HOST_CONVERSION_CHUNK_VALUES: usize = 4096;

impl GpuBuffer {
    /// Create an unbound storage/copy intermediate. The graph assigns physical
    /// backing before creating descriptors; host access remains invalid until then.
    #[allow(dead_code)] // Called by deferred graph clients.
    pub(crate) fn deferred(size: u64) -> Self {
        Self::deferred_impl(size, false)
    }

    /// A deferred frame intermediate with no host access before or after the
    /// graph, allowing the plan to select unmapped device-local memory.
    pub(crate) fn deferred_gpu_only(size: u64) -> Self {
        Self::deferred_impl(size, true)
    }

    fn deferred_impl(size: u64, gpu_only: bool) -> Self {
        Self {
            binding: BufferBinding::Deferred(OnceLock::new()),
            usage: vk::BufferUsageFlags::STORAGE_BUFFER
                | vk::BufferUsageFlags::TRANSFER_SRC
                | vk::BufferUsageFlags::TRANSFER_DST,
            gpu_only,
            persistent: OnceLock::new(),
            size,
        }
    }

    fn eager(size: u64, usage: vk::BufferUsageFlags, backing: Arc<BufferBacking>) -> Self {
        Self {
            binding: BufferBinding::Eager(BufferView { backing, offset: 0 }),
            usage,
            gpu_only: false,
            persistent: OnceLock::new(),
            size,
        }
    }

    fn view(&self) -> Result<&BufferView> {
        match &self.binding {
            BufferBinding::Eager(view) => Ok(view),
            BufferBinding::Deferred(binding) => binding.get().ok_or_else(|| {
                internal("deferred Vulkan buffer accessed before ComputeGraph::finish")
            }),
        }
    }

    pub(crate) fn is_deferred(&self) -> bool {
        matches!(self.binding, BufferBinding::Deferred(_)) && self.persistent.get().is_none()
    }

    pub(crate) fn is_gpu_only(&self) -> bool {
        self.is_deferred() && self.gpu_only
    }

    pub(crate) fn is_bound(&self) -> bool {
        match &self.binding {
            BufferBinding::Eager(_) => true,
            BufferBinding::Deferred(binding) => binding.get().is_some(),
        }
    }

    /// Preserve a result produced by a completed graph so a later phase can use
    /// its existing backing without rebinding or recycling it. The caller must
    /// have observed the producing graph's completion fence.
    pub(crate) fn mark_persistent(&self) -> Result<()> {
        if !matches!(self.binding, BufferBinding::Deferred(_)) {
            return Err(internal(
                "only a deferred phase result can become persistent",
            ));
        }
        if !self.is_bound() {
            return Err(internal(
                "a deferred phase result cannot become persistent before its graph is bound",
            ));
        }
        let _ = self.persistent.set(());
        Ok(())
    }

    pub(crate) fn usage(&self) -> vk::BufferUsageFlags {
        self.usage
    }

    pub(crate) fn bind(&self, backing: Arc<BufferBacking>, offset: vk::DeviceSize) -> Result<()> {
        if offset > backing.size || self.size > backing.size - offset {
            return Err(internal(format!(
                "deferred Vulkan buffer range {offset}..{} exceeds its {}-byte backing",
                offset.saturating_add(self.size),
                backing.size
            )));
        }
        let BufferBinding::Deferred(binding) = &self.binding else {
            return Err(internal("cannot rebind an eager Vulkan buffer"));
        };
        binding
            .set(BufferView { backing, offset })
            .map_err(|_| internal("deferred Vulkan buffer was bound more than once"))
    }

    pub(crate) fn raw(&self) -> Result<vk::Buffer> {
        Ok(self.view()?.backing.raw)
    }

    pub(crate) fn offset(&self) -> Result<vk::DeviceSize> {
        Ok(self.view()?.offset)
    }

    pub(crate) fn write<T: Copy>(&self, value: &T) -> Result<()> {
        self.write_raw(std::slice::from_ref(value))
    }

    pub(crate) fn write_raw<T: Copy>(&self, values: &[T]) -> Result<()> {
        let bytes = std::mem::size_of_val(values);
        if bytes as u64 > self.size {
            return Err(Error::InvalidParameter(format!(
                "Vulkan buffer write needs {bytes} bytes, allocation has {}",
                self.size
            )));
        }
        let view = self.view()?;
        let offset = usize::try_from(view.offset)
            .map_err(|_| internal("Vulkan buffer offset exceeds host address space"))?;
        let mapped = view
            .backing
            .mapped
            .ok_or_else(|| internal("GPU-only Vulkan buffer has no host mapping"))?
            .checked_add(offset)
            .ok_or_else(|| internal("Vulkan buffer mapping address overflow"))?;
        unsafe {
            std::ptr::copy_nonoverlapping(values.as_ptr().cast::<u8>(), mapped as *mut u8, bytes);
        }
        self.flush_host_cache()?;
        Ok(())
    }

    /// Flush CPU writes into device-visible memory when backed by non-coherent
    /// host-cached memory. No-op for host-coherent buffers.
    pub(crate) fn flush_host_cache(&self) -> Result<()> {
        let backing = &self.view()?.backing;
        if backing.coherent || backing.mapped.is_none() {
            return Ok(());
        }
        let range = vk::MappedMemoryRange::default()
            .memory(backing.memory)
            .offset(0)
            .size(vk::WHOLE_SIZE);
        unsafe { backing.device.flush_mapped_memory_ranges(&[range]) }
            .map_err(|error| vk_error("mapped-memory flush", error))
    }

    /// Invalidate CPU caches before reading GPU writes from non-coherent
    /// host-cached readback memory. No-op for host-coherent buffers.
    pub(crate) fn invalidate_host_cache(&self) -> Result<()> {
        let backing = &self.view()?.backing;
        if backing.coherent || backing.mapped.is_none() {
            return Ok(());
        }
        let range = vk::MappedMemoryRange::default()
            .memory(backing.memory)
            .offset(0)
            .size(vk::WHOLE_SIZE);
        unsafe { backing.device.invalidate_mapped_memory_ranges(&[range]) }
            .map_err(|error| vk_error("mapped-memory invalidate", error))
    }

    pub(crate) fn read_raw<T: Copy>(&self, output: &mut [T]) -> Result<()> {
        let bytes = std::mem::size_of_val(output);
        if bytes as u64 > self.size {
            return Err(Error::InvalidParameter(format!(
                "Vulkan buffer read needs {bytes} bytes, allocation has {}",
                self.size
            )));
        }
        let view = self.view()?;
        let offset = usize::try_from(view.offset)
            .map_err(|_| internal("Vulkan buffer offset exceeds host address space"))?;
        let mapped = view
            .backing
            .mapped
            .ok_or_else(|| internal("GPU-only Vulkan buffer has no host mapping"))?
            .checked_add(offset)
            .ok_or_else(|| internal("Vulkan buffer mapping address overflow"))?;
        unsafe {
            std::ptr::copy_nonoverlapping(
                mapped as *const u8,
                output.as_mut_ptr().cast::<u8>(),
                bytes,
            );
        }
        Ok(())
    }

    pub(crate) fn read_f32(&self, output: &mut [f32]) -> Result<()> {
        let bytes = std::mem::size_of_val(output);
        if bytes as u64 > self.size {
            return Err(Error::InvalidParameter(format!(
                "Vulkan buffer read needs {bytes} bytes, allocation has {}",
                self.size
            )));
        }
        let view = self.view()?;
        let offset = usize::try_from(view.offset)
            .map_err(|_| internal("Vulkan buffer offset exceeds host address space"))?;
        let mapped = view
            .backing
            .mapped
            .ok_or_else(|| internal("GPU-only Vulkan buffer has no host mapping"))?
            .checked_add(offset)
            .ok_or_else(|| internal("Vulkan buffer mapping address overflow"))?;
        unsafe {
            std::ptr::copy_nonoverlapping(mapped as *const f32, output.as_mut_ptr(), output.len());
        }
        Ok(())
    }

    /// Convert and upload f64 samples with one fixed-size f32 scratch chunk.
    /// The destination may include padding, just like [`Self::write_raw`].
    pub(crate) fn write_f32_from_f64(&self, input: &[f64]) -> Result<()> {
        let bytes = input
            .len()
            .checked_mul(std::mem::size_of::<f32>())
            .ok_or_else(|| internal("Vulkan buffer conversion size overflow"))?;
        if bytes as u64 > self.size {
            return Err(Error::InvalidParameter(format!(
                "Vulkan buffer write needs {bytes} bytes, allocation has {}",
                self.size
            )));
        }
        let view = self.view()?;
        let offset = usize::try_from(view.offset)
            .map_err(|_| internal("Vulkan buffer offset exceeds host address space"))?;
        let mapped = view
            .backing
            .mapped
            .ok_or_else(|| internal("GPU-only Vulkan buffer has no host mapping"))?
            .checked_add(offset)
            .ok_or_else(|| internal("Vulkan buffer mapping address overflow"))?;
        let mut converted = [0.0f32; HOST_CONVERSION_CHUNK_VALUES];
        for (chunk_index, source) in input.chunks(HOST_CONVERSION_CHUNK_VALUES).enumerate() {
            let destination = &mut converted[..source.len()];
            for (destination, source) in destination.iter_mut().zip(source) {
                *destination = *source as f32;
            }
            let byte_offset =
                chunk_index * HOST_CONVERSION_CHUNK_VALUES * std::mem::size_of::<f32>();
            unsafe {
                std::ptr::copy_nonoverlapping(
                    destination.as_ptr().cast::<u8>(),
                    (mapped + byte_offset) as *mut u8,
                    std::mem::size_of_val(destination),
                );
            }
        }
        Ok(())
    }

    /// Read f32 samples directly into an f64 destination through fixed-size
    /// scratch, avoiding a full-frame temporary f32 vector.
    pub(crate) fn read_f32_as_f64(&self, output: &mut [f64]) -> Result<()> {
        let bytes = output
            .len()
            .checked_mul(std::mem::size_of::<f32>())
            .ok_or_else(|| internal("Vulkan buffer conversion size overflow"))?;
        if bytes as u64 > self.size {
            return Err(Error::InvalidParameter(format!(
                "Vulkan buffer read needs {bytes} bytes, allocation has {}",
                self.size
            )));
        }
        let view = self.view()?;
        let offset = usize::try_from(view.offset)
            .map_err(|_| internal("Vulkan buffer offset exceeds host address space"))?;
        let mapped = view
            .backing
            .mapped
            .ok_or_else(|| internal("GPU-only Vulkan buffer has no host mapping"))?
            .checked_add(offset)
            .ok_or_else(|| internal("Vulkan buffer mapping address overflow"))?;
        let mut converted = [0.0f32; HOST_CONVERSION_CHUNK_VALUES];
        for (chunk_index, destination) in
            output.chunks_mut(HOST_CONVERSION_CHUNK_VALUES).enumerate()
        {
            let source = &mut converted[..destination.len()];
            let byte_offset =
                chunk_index * HOST_CONVERSION_CHUNK_VALUES * std::mem::size_of::<f32>();
            unsafe {
                std::ptr::copy_nonoverlapping(
                    (mapped + byte_offset) as *const f32,
                    source.as_mut_ptr(),
                    source.len(),
                );
            }
            for (destination, source) in destination.iter_mut().zip(source) {
                *destination = f64::from(*source);
            }
        }
        Ok(())
    }

    pub(crate) fn write_at<T: Copy>(&self, offset: u64, value: &T) -> Result<()> {
        let bytes = std::mem::size_of::<T>() as u64;
        if offset > self.size || bytes > self.size - offset {
            return Err(Error::InvalidParameter(
                "uniform arena write exceeds its logical buffer".to_string(),
            ));
        }
        let view = self.view()?;
        let offset = usize::try_from(offset)
            .map_err(|_| internal("uniform arena offset exceeds host address space"))?;
        let mapped = view
            .backing
            .mapped
            .ok_or_else(|| internal("GPU-only Vulkan buffer has no host mapping"))?
            .checked_add(offset)
            .ok_or_else(|| internal("uniform arena mapping address overflow"))?;
        unsafe {
            std::ptr::copy_nonoverlapping(
                std::slice::from_ref(value).as_ptr().cast::<u8>(),
                mapped as *mut u8,
                bytes as usize,
            );
        }
        Ok(())
    }

    /// Share one physical allocation between uniform records or immutable
    /// channel planes while retaining independent Vulkan descriptor ranges.
    pub(crate) fn subview(&self, offset: u64, size: u64) -> Result<Arc<GpuBuffer>> {
        if offset > self.size || size > self.size - offset {
            return Err(Error::InvalidParameter(
                "uniform arena subview exceeds its logical buffer".to_string(),
            ));
        }
        let parent = self.view()?;
        Ok(Arc::new(GpuBuffer {
            binding: BufferBinding::Eager(BufferView {
                backing: parent.backing.clone(),
                offset: parent.offset + offset,
            }),
            usage: self.usage,
            gpu_only: self.gpu_only,
            persistent: OnceLock::new(),
            size,
        }))
    }
}

/// Shared immutable per-dispatch parameter storage. Offset views avoid creating
/// one Vulkan allocation and mapping for every FFT stage of every output tile.
pub(crate) struct UniformArena {
    buffer: Arc<GpuBuffer>,
    alignment: u64,
    cursor: u64,
    writes: usize,
}

impl UniformArena {
    pub(crate) fn new(context: &GpuContext, bytes: u64) -> Result<Self> {
        Ok(Self {
            buffer: Arc::new(context.buffer(bytes.max(4), vk::BufferUsageFlags::UNIFORM_BUFFER)?),
            alignment: context.uniform_buffer_offset_alignment(),
            cursor: 0,
            writes: 0,
        })
    }

    pub(crate) fn allocated_bytes(&self) -> Result<u64> {
        self.buffer.allocated_bytes()
    }

    pub(crate) fn push<T: Copy>(&mut self, value: &T) -> Result<Arc<GpuBuffer>> {
        let mask = self.alignment - 1;
        let offset = self
            .cursor
            .checked_add(mask)
            .map(|cursor| cursor & !mask)
            .ok_or_else(|| internal("uniform arena offset overflow"))?;
        let size = std::mem::size_of::<T>() as u64;
        if offset > self.buffer.size || size > self.buffer.size - offset {
            return Err(Error::Unsupported(format!(
                "uniform arena record {} at offset {offset} with {size} bytes exceeds its {}-byte capacity",
                self.writes + 1,
                self.buffer.size,
            )));
        }
        self.buffer.write_at(offset, value)?;
        self.writes += 1;
        self.cursor = offset + size;
        self.buffer.subview(offset, size)
    }
}

/// One Vulkan compute pipeline and its WGSL-compatible descriptor layout.
pub(crate) struct Kernel {
    device: ash::Device,
    pub(crate) label: String,
    pub(crate) descriptor_layout: vk::DescriptorSetLayout,
    pub(crate) pipeline_layout: vk::PipelineLayout,
    pub(crate) pipeline: vk::Pipeline,
    pub(crate) binding_count: usize,
    /// Logical extent divisor used by graph/run dispatch callers. Custom
    /// global-indexed kernels set this to their actual WGSL workgroup shape.
    pub(crate) dispatch_size: [usize; 2],
}

impl Kernel {
    pub(crate) fn new(
        context: &GpuContext,
        label: &str,
        source: &str,
        binding_count: usize,
    ) -> Result<Self> {
        Self::new_internal(context, label, source, binding_count, false)
    }

    #[allow(dead_code)] // Used by the strict reference slices before their public interface is promoted.
    pub(crate) fn new_conforming(
        context: &GpuContext,
        label: &str,
        source: &str,
        binding_count: usize,
    ) -> Result<Self> {
        Self::new_internal(context, label, source, binding_count, true)
    }

    /// Build a strictly global-indexed pointwise kernel with a specialized WGSL
    /// workgroup shape. Local-indexed kernels are rejected because their scratch
    /// allocation and lane mapping may depend on the original group size.
    pub(crate) fn new_conforming_indexed(
        context: &GpuContext,
        label: &str,
        source: &str,
        binding_count: usize,
        workgroup_size: [u32; 2],
    ) -> Result<Self> {
        let invocations = workgroup_size[0].checked_mul(workgroup_size[1]);
        if workgroup_size[0] == 0
            || workgroup_size[1] == 0
            || invocations.is_none_or(|count| count > context.max_compute_workgroup_invocations())
            || workgroup_size[0] > context.max_compute_workgroup_size_x()
            || workgroup_size[1] > context.max_compute_workgroup_size_y()
        {
            return Err(Error::Unsupported(format!(
                "{label} workgroup {}x{} exceeds device limits",
                workgroup_size[0], workgroup_size[1]
            )));
        }
        if source.contains("@builtin(local_invocation_index)") {
            return Err(Error::InvalidParameter(format!(
                "{label} uses local invocation indices and cannot change workgroup shape"
            )));
        }
        const MARKER: &str = "@compute @workgroup_size(8, 8, 1)";
        if !source.contains(MARKER) {
            return Err(internal(format!(
                "{label} has no global-indexed 8x8 workgroup marker"
            )));
        }
        let replacement = format!(
            "@compute @workgroup_size({}, {}, 1)",
            workgroup_size[0], workgroup_size[1]
        );
        let source = source.replacen(MARKER, &replacement, 1);
        let mut kernel = Self::new_internal(context, label, &source, binding_count, true)?;
        kernel.dispatch_size = [workgroup_size[0] as usize, workgroup_size[1] as usize];
        Ok(kernel)
    }

    pub(crate) fn from_spirv(
        context: &GpuContext,
        label: &str,
        spirv_bytes: &[u8],
        binding_count: usize,
        dispatch_size: [usize; 2],
    ) -> Result<Self> {
        if !spirv_bytes.len().is_multiple_of(4) {
            return Err(internal(format!(
                "{label} precompiled SPIR-V byte length is not 4-byte aligned"
            )));
        }
        let words: Vec<u32> = spirv_bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&chunk| u32::from_le_bytes(chunk))
            .collect();
        Self::from_spirv_words(context, label, &words, binding_count, dispatch_size)
    }

    fn from_spirv_words(
        context: &GpuContext,
        label: &str,
        words: &[u32],
        binding_count: usize,
        dispatch_size: [usize; 2],
    ) -> Result<Self> {
        if binding_count == 0 {
            return Err(internal(format!("{label} has no WGSL bindings")));
        }
        let device = context.device();
        let bindings: Vec<_> = (0..binding_count)
            .map(|binding| {
                vk::DescriptorSetLayoutBinding::default()
                    .binding(binding as u32)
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
            device.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings),
                None,
            )
        }
        .map_err(|error| vk_error("descriptor-set-layout creation", error))?;
        let pipeline_layout = match unsafe {
            device.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default().set_layouts(&[descriptor_layout]),
                None,
            )
        } {
            Ok(layout) => layout,
            Err(error) => {
                unsafe { device.destroy_descriptor_set_layout(descriptor_layout, None) };
                return Err(vk_error("pipeline-layout creation", error));
            }
        };
        let shader = match unsafe {
            device.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(words), None)
        } {
            Ok(shader) => shader,
            Err(error) => {
                unsafe {
                    device.destroy_pipeline_layout(pipeline_layout, None);
                    device.destroy_descriptor_set_layout(descriptor_layout, None);
                }
                return Err(vk_error("shader-module creation", error));
            }
        };
        let stages = [vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(shader)
            .name(c"main")];
        let pipeline = match context.create_compute_pipeline_for_kernel(
            &vk::ComputePipelineCreateInfo::default()
                .stage(stages[0])
                .layout(pipeline_layout),
        ) {
            Ok(pipeline) => pipeline,
            Err(error) => {
                unsafe {
                    device.destroy_shader_module(shader, None);
                    device.destroy_pipeline_layout(pipeline_layout, None);
                    device.destroy_descriptor_set_layout(descriptor_layout, None);
                }
                return Err(error);
            }
        };
        unsafe { device.destroy_shader_module(shader, None) };
        Ok(Self {
            device: device.clone(),
            label: label.to_owned(),
            descriptor_layout,
            pipeline_layout,
            pipeline,
            binding_count,
            dispatch_size,
        })
    }

    fn new_internal(
        context: &GpuContext,
        label: &str,
        source: &str,
        binding_count: usize,
        conforming: bool,
    ) -> Result<Self> {
        let words = if conforming {
            compile_vulkan_11_conforming(source, label)?
        } else {
            compile_vulkan_11(source, label)?
        };
        Self::from_spirv_words(context, label, &words, binding_count, [8, 8])
    }

    /// Dispatch one kernel using its logical extent divisor and wait for its
    /// fence. Waiting gives temporary resources simple, safe lifetimes.
    pub(crate) fn run(
        &self,
        context: &GpuContext,
        resources: &[&GpuBuffer],
        width: usize,
        height: usize,
    ) -> Result<()> {
        if resources.len() != self.binding_count {
            return Err(internal(format!(
                "compute kernel received {} resources, expected {}",
                resources.len(),
                self.binding_count
            )));
        }
        let device = context.device();
        let buffer_info: Vec<_> = resources
            .iter()
            .map(|buffer| {
                Ok(vk::DescriptorBufferInfo::default()
                    .buffer(buffer.raw()?)
                    .offset(buffer.offset()?)
                    .range(buffer.size))
            })
            .collect::<Result<_>>()?;
        let mut sizes = vec![
            vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(resources.len().saturating_sub(1) as u32),
            vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::UNIFORM_BUFFER)
                .descriptor_count(1),
        ];
        sizes.retain(|size| size.descriptor_count != 0);
        let pool = unsafe {
            device.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .max_sets(1)
                    .pool_sizes(&sizes),
                None,
            )
        }
        .map_err(|error| vk_error("descriptor-pool creation", error))?;
        let execution = (|| {
            let set = unsafe {
                device.allocate_descriptor_sets(
                    &vk::DescriptorSetAllocateInfo::default()
                        .descriptor_pool(pool)
                        .set_layouts(&[self.descriptor_layout]),
                )
            }
            .map_err(|error| vk_error("descriptor-set allocation", error))?[0];
            let writes: Vec<_> = buffer_info
                .iter()
                .enumerate()
                .map(|(binding, info)| {
                    vk::WriteDescriptorSet::default()
                        .dst_set(set)
                        .dst_binding(binding as u32)
                        .descriptor_type(if binding == 0 {
                            vk::DescriptorType::UNIFORM_BUFFER
                        } else {
                            vk::DescriptorType::STORAGE_BUFFER
                        })
                        .buffer_info(std::slice::from_ref(info))
                })
                .collect();
            unsafe { device.update_descriptor_sets(&writes, &[]) };
            context.submit(|device, command| unsafe {
                device.cmd_bind_pipeline(command, vk::PipelineBindPoint::COMPUTE, self.pipeline);
                device.cmd_bind_descriptor_sets(
                    command,
                    vk::PipelineBindPoint::COMPUTE,
                    self.pipeline_layout,
                    0,
                    &[set],
                    &[],
                );
                device.cmd_dispatch(
                    command,
                    u32::try_from(width.div_ceil(self.dispatch_size[0])).unwrap_or(u32::MAX),
                    u32::try_from(height.div_ceil(self.dispatch_size[1])).unwrap_or(u32::MAX),
                    1,
                );
                // A queue's execution order alone is not a memory dependency.
                // Expose every shader write to later compute and transfer work.
                let barrier = vk::MemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                    .dst_access_mask(
                        vk::AccessFlags::SHADER_READ
                            | vk::AccessFlags::SHADER_WRITE
                            | vk::AccessFlags::TRANSFER_READ
                            | vk::AccessFlags::TRANSFER_WRITE,
                    );
                device.cmd_pipeline_barrier(
                    command,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::PipelineStageFlags::ALL_COMMANDS,
                    vk::DependencyFlags::empty(),
                    &[barrier],
                    &[],
                    &[],
                );
            })
        })();
        unsafe { device.destroy_descriptor_pool(pool, None) };
        execution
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

/// Process-wide Vulkan loader handle. Keeping `libvulkan` loaded for the
/// lifetime of the process avoids repeated `dlopen`/`dlclose` cycles across
/// context lifecycles, which can exhaust glibc TLS slots or leave dangling
/// ICD function pointers in vendor loaders.
static VULKAN_ENTRY: OnceLock<Option<ash::Entry>> = OnceLock::new();

fn vulkan_entry() -> Option<&'static ash::Entry> {
    VULKAN_ENTRY
        .get_or_init(|| unsafe { ash::Entry::load() }.ok())
        .as_ref()
}

/// A headless direct Vulkan 1.1 compute device.
pub struct GpuContext {
    instance: ash::Instance,
    physical_device: vk::PhysicalDevice,
    context_id: u64,
    device_lost: std::sync::atomic::AtomicBool,
    device: ash::Device,
    queue: vk::Queue,
    command_pool: vk::CommandPool,
    submission_lock: Mutex<()>,
    info: AdapterInfo,
    default_max_band_bytes: u64,
    max_live_bytes: u64,
    uniform_buffer_offset_alignment: u64,
    max_compute_shared_memory_bytes: u32,
    max_compute_workgroup_invocations: u32,
    max_compute_workgroup_count: [u32; 3],
    max_compute_workgroup_size_x: u32,
    max_compute_workgroup_size_y: u32,
    max_compute_workgroup_size_z: u32,
    max_binding_bytes: u64,
    max_buffer_size: u64,
    pipeline_cache: vk::PipelineCache,
    pipeline_cache_lock: Mutex<()>,
    persistent_pipeline_cache: Option<PersistentPipelineCache>,
    pipeline_cache_status: PipelineCacheStatus,
    timestamp_valid_bits: u32,
    timestamp_period_ns: f32,
    kernel: OnceLock<std::result::Result<Kernel, String>>,
    effects: OnceLock<std::result::Result<crate::pipeline::EffectsKernels, String>>,
    balanced_kernels: Mutex<BTreeMap<&'static str, Arc<Kernel>>>,
}

impl GpuContext {
    /// Create a context with the default preferences. Returns `None` when no
    /// Vulkan 1.1 physical device with a compute queue is available.
    pub fn new() -> Option<Self> {
        Self::with_options(&GpuContextOptions::default())
    }

    pub fn with_options(options: &GpuContextOptions) -> Option<Self> {
        let entry = vulkan_entry()?;
        let app_info = vk::ApplicationInfo::default()
            .application_name(c"spektrafilm")
            .application_version(1)
            .engine_name(c"spektrafilm-vulkan-compute")
            .engine_version(1)
            .api_version(vk::API_VERSION_1_1);
        let instance = unsafe {
            entry.create_instance(
                &vk::InstanceCreateInfo::default().application_info(&app_info),
                None,
            )
        }
        .ok()?;
        let context = Self::create(&instance, options);
        if context.is_none() {
            unsafe { instance.destroy_instance(None) };
        }
        context
    }

    fn create(instance: &ash::Instance, options: &GpuContextOptions) -> Option<Self> {
        let physical_devices = unsafe { instance.enumerate_physical_devices() }.ok()?;
        let mut candidates = Vec::new();
        for physical_device in physical_devices {
            let properties = unsafe { instance.get_physical_device_properties(physical_device) };
            if properties.api_version < vk::API_VERSION_1_1 {
                continue;
            }
            let device_type = device_type(properties.device_type);
            if device_type == DeviceType::Cpu && !options.allow_software_adapter {
                continue;
            }
            let limits = &properties.limits;
            if limits.max_compute_work_group_invocations < 64
                || limits.max_compute_work_group_size[0] < 8
                || limits.max_compute_work_group_size[1] < 8
            {
                continue;
            }
            let families =
                unsafe { instance.get_physical_device_queue_family_properties(physical_device) };
            let Some(queue_family) = families
                .iter()
                .position(|family| family.queue_flags.contains(vk::QueueFlags::COMPUTE))
            else {
                continue;
            };
            let rank = match device_type {
                DeviceType::DiscreteGpu => 5,
                DeviceType::IntegratedGpu => 4,
                DeviceType::VirtualGpu => 3,
                DeviceType::Other => 2,
                DeviceType::Cpu => 1,
            };
            let rank = if options.power_preference == PowerPreference::LowPower {
                6 - rank
            } else {
                rank
            };
            candidates.push((
                rank,
                physical_device,
                queue_family as u32,
                properties,
                families[queue_family].timestamp_valid_bits,
            ));
        }
        let (_, physical_device, queue_family, properties, timestamp_valid_bits) =
            candidates.into_iter().max_by_key(|candidate| candidate.0)?;
        let priorities = [1.0f32];
        let queue = vk::DeviceQueueCreateInfo::default()
            .queue_family_index(queue_family)
            .queue_priorities(&priorities);
        let queues = [queue];
        let device = unsafe {
            instance.create_device(
                physical_device,
                &vk::DeviceCreateInfo::default().queue_create_infos(&queues),
                None,
            )
        }
        .ok()?;
        let queue = unsafe { device.get_device_queue(queue_family, 0) };
        let command_pool = match unsafe {
            device.create_command_pool(
                &vk::CommandPoolCreateInfo::default()
                    .queue_family_index(queue_family)
                    .flags(vk::CommandPoolCreateFlags::TRANSIENT),
                None,
            )
        } {
            Ok(pool) => pool,
            Err(_) => {
                unsafe { device.destroy_device(None) };
                return None;
            }
        };
        let name = properties
            .device_name_as_c_str()
            .map(|name| name.to_string_lossy().into_owned())
            .unwrap_or_else(|_| "Unknown Vulkan device".to_string());
        let version = (
            vk::api_version_major(properties.api_version),
            vk::api_version_minor(properties.api_version),
            vk::api_version_patch(properties.api_version),
        );
        let info = AdapterInfo {
            name,
            vendor: properties.vendor_id,
            device: properties.device_id,
            device_type: device_type(properties.device_type),
            driver: format!("Vulkan driver {}", properties.driver_version),
            driver_info: format!("Vulkan {}.{}.{}", version.0, version.1, version.2),
            backend: Backend::Vulkan,
            api_version: properties.api_version,
            driver_version: properties.driver_version,
        };
        let limits = &properties.limits;
        let max_binding_bytes = limits.max_storage_buffer_range as u64;
        let max_buffer_size = max_binding_bytes;
        let storage = options.pipeline_cache_dir.as_ref().map(|directory| {
            PersistentPipelineCache::new(
                directory,
                CacheIdentity {
                    vendor: properties.vendor_id,
                    device: properties.device_id,
                    driver_version: properties.driver_version,
                    uuid: properties.pipeline_cache_uuid,
                },
            )
        });
        let mut pipeline_cache_status = if storage.is_some() {
            PipelineCacheStatus::New
        } else {
            PipelineCacheStatus::Disabled
        };
        let mut initial_cache_data = Vec::new();
        if let Some(store) = &storage {
            let existing_file = store.path().is_file();
            match store.load() {
                Ok(Some(bytes)) if !bytes.is_empty() => {
                    pipeline_cache_status = PipelineCacheStatus::Loaded;
                    initial_cache_data = bytes;
                    if std::env::var_os("SPEKTRAFILM_GPU_TRACE").is_some() {
                        eprintln!(
                            "[gpu-cache] loaded {} persistent pipeline bytes from {}",
                            initial_cache_data.len(),
                            store.path().display()
                        );
                    }
                }
                Ok(_) => {
                    if existing_file {
                        pipeline_cache_status = PipelineCacheStatus::Rejected;
                        eprintln!(
                            "[gpu-cache] rejected incompatible persistent pipeline blob at {}",
                            store.path().display()
                        );
                    }
                }
                Err(error) => {
                    pipeline_cache_status = PipelineCacheStatus::Rejected;
                    eprintln!("[gpu-cache] persistent pipeline load ignored: {error}");
                }
            }
        }
        let create_info = vk::PipelineCacheCreateInfo::default().initial_data(&initial_cache_data);
        let mut pipeline_cache = unsafe { device.create_pipeline_cache(&create_info, None) }
            .unwrap_or(vk::PipelineCache::null());
        if pipeline_cache == vk::PipelineCache::null() && !initial_cache_data.is_empty() {
            pipeline_cache_status = PipelineCacheStatus::Rejected;
            eprintln!("[gpu-cache] driver rejected persistent pipeline blob; compiling fresh");
            pipeline_cache = unsafe {
                device.create_pipeline_cache(&vk::PipelineCacheCreateInfo::default(), None)
            }
            .unwrap_or(vk::PipelineCache::null());
        }
        let default_max_band_bytes = options
            .max_band_bytes
            .max(1024)
            .min(max_binding_bytes)
            .min(max_buffer_size);
        Some(Self {
            instance: instance.clone(),
            physical_device,
            context_id: NEXT_CONTEXT_ID.fetch_add(1, Ordering::Relaxed),
            device_lost: std::sync::atomic::AtomicBool::new(false),
            device,
            queue,
            command_pool,
            submission_lock: Mutex::new(()),
            info,
            default_max_band_bytes,
            max_live_bytes: options.max_live_bytes,
            uniform_buffer_offset_alignment: limits.min_uniform_buffer_offset_alignment.max(1),
            max_compute_shared_memory_bytes: limits.max_compute_shared_memory_size,
            max_compute_workgroup_invocations: limits.max_compute_work_group_invocations,
            max_compute_workgroup_count: limits.max_compute_work_group_count,
            max_compute_workgroup_size_x: limits.max_compute_work_group_size[0],
            max_compute_workgroup_size_y: limits.max_compute_work_group_size[1],
            max_compute_workgroup_size_z: limits.max_compute_work_group_size[2],
            max_binding_bytes,
            max_buffer_size,
            pipeline_cache,
            pipeline_cache_lock: Mutex::new(()),
            persistent_pipeline_cache: storage,
            pipeline_cache_status,
            timestamp_valid_bits,
            timestamp_period_ns: limits.timestamp_period,
            kernel: OnceLock::new(),
            effects: OnceLock::new(),
            balanced_kernels: Mutex::new(BTreeMap::new()),
        })
    }

    fn create_compute_pipeline_for_kernel(
        &self,
        create_info: &vk::ComputePipelineCreateInfo<'_>,
    ) -> Result<vk::Pipeline> {
        let _guard = self
            .pipeline_cache_lock
            .lock()
            .map_err(|_| internal("pipeline-cache lock is poisoned"))?;
        match unsafe {
            self.device
                .create_compute_pipelines(self.pipeline_cache, &[*create_info], None)
        } {
            Ok(pipelines) => {
                if let Some(store) = &self.persistent_pipeline_cache {
                    store.mark_dirty();
                }
                Ok(pipelines[0])
            }
            Err((pipelines, error)) => {
                for pipeline in pipelines {
                    unsafe { self.device.destroy_pipeline(pipeline, None) };
                }
                Err(vk_error("compute-pipeline creation", error))
            }
        }
    }

    pub fn pipeline_cache_status(&self) -> PipelineCacheStatus {
        self.pipeline_cache_status
    }

    pub fn pipeline_cache_blob_bytes(&self) -> usize {
        self.persistent_pipeline_cache
            .as_ref()
            .map_or(0, |store| store.blob_bytes())
    }

    /// Persist a dirty driver blob atomically. Cache I/O is advisory and never
    /// changes whether a supported GPU request can execute.
    pub fn flush_pipeline_cache(&self) {
        let Some(store) = &self.persistent_pipeline_cache else {
            return;
        };
        if !store.is_dirty() || self.pipeline_cache == vk::PipelineCache::null() {
            return;
        }
        let Ok(_guard) = self.pipeline_cache_lock.lock() else {
            return;
        };
        if !store.is_dirty() {
            return;
        }
        match unsafe { self.device.get_pipeline_cache_data(self.pipeline_cache) } {
            Ok(bytes) => {
                if let Err(error) = store.persist(&bytes) {
                    eprintln!("[gpu-cache] persistent pipeline write ignored: {error}");
                } else if std::env::var_os("SPEKTRAFILM_GPU_TRACE").is_some() {
                    eprintln!(
                        "[gpu-cache] persisted {} pipeline bytes at {}",
                        bytes.len(),
                        store.path().display()
                    );
                }
            }
            Err(error) => {
                eprintln!(
                    "[gpu-cache] persistent pipeline readback ignored: {:?}",
                    error
                );
            }
        }
    }

    pub fn info(&self) -> &AdapterInfo {
        &self.info
    }

    pub(crate) fn generation(&self) -> crate::execution::DeviceGeneration {
        crate::execution::DeviceGeneration {
            context: self.context_id,
            validity_epoch: u64::from(self.device_lost.load(Ordering::Acquire)),
        }
    }

    pub(crate) fn invalidate_device(&self) {
        self.device_lost.store(true, Ordering::Release);
    }

    pub fn is_software(&self) -> bool {
        self.info.device_type == DeviceType::Cpu
    }

    /// Snapshot live and high-water Vulkan buffer allocations. Use this to
    /// diagnose memory pressure; it is not a total process or VRAM measurement.
    pub fn allocation_stats() -> GpuAllocationStats {
        ALLOCATIONS.snapshot()
    }

    /// Number of queue submissions whose completion fence returned successfully
    /// across compute contexts in this process. Callers comparing two snapshots
    /// receive the submissions executed between them.
    pub fn completed_submissions() -> u64 {
        COMPLETED_SUBMISSIONS.load(Ordering::Relaxed)
    }

    pub fn max_band_bytes(&self) -> u64 {
        self.default_max_band_bytes
    }

    pub(crate) fn max_binding_bytes(&self) -> u64 {
        self.max_binding_bytes
    }

    /// Total device-local Vulkan heap size. On unified-memory phones this is
    /// the shared system memory; paired with the host available value it gives
    /// the planner a conservative upper bound.
    pub(crate) fn device_local_heap_bytes(&self) -> u64 {
        let properties = unsafe {
            self.instance
                .get_physical_device_memory_properties(self.physical_device)
        };
        properties.memory_heaps[..properties.memory_heap_count as usize]
            .iter()
            .filter(|heap| heap.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL))
            .map(|heap| heap.size)
            .sum()
    }

    /// Best-effort host-available memory. Android/Linux expose `MemAvailable`;
    /// other platforms return 0 and the planner falls back to the fixed budget.
    pub(crate) fn available_host_bytes(&self) -> u64 {
        available_host_bytes()
    }

    /// Device-derived working-set budget: 60% of the smaller of host-available
    /// and device-local memory, capped by the caller. Unknown memory falls back
    /// to the fixed budget, never to an unbounded value.
    pub(crate) fn adaptive_working_set_bytes(&self, ceiling: u64, fallback: u64) -> u64 {
        adaptive_working_set_bytes_from(
            self.available_host_bytes(),
            self.device_local_heap_bytes(),
            ceiling,
            fallback,
        )
    }

    pub fn supports_lut(&self, lut: &BakedLut) -> bool {
        lut.bytes() as u64 <= self.max_binding_bytes
    }

    pub(crate) fn device(&self) -> &ash::Device {
        &self.device
    }

    /// Nanoseconds per timestamp tick for the selected compute queue. A zero
    /// valid-bit count means that queue cannot provide timestamp queries.
    pub(crate) fn timestamp_query_properties(&self) -> Option<(u32, f32)> {
        supported_timestamp_properties(self.timestamp_valid_bits, self.timestamp_period_ns)
    }

    pub(crate) fn max_buffer_size(&self) -> u64 {
        self.max_buffer_size
    }

    pub(crate) fn max_live_bytes(&self) -> u64 {
        self.max_live_bytes
    }

    pub(crate) fn uniform_buffer_offset_alignment(&self) -> u64 {
        self.uniform_buffer_offset_alignment
    }

    pub(crate) fn max_compute_shared_memory_bytes(&self) -> u32 {
        self.max_compute_shared_memory_bytes
    }

    pub(crate) fn max_compute_workgroup_invocations(&self) -> u32 {
        self.max_compute_workgroup_invocations
    }

    pub(crate) fn max_compute_workgroup_count(&self) -> [u32; 3] {
        self.max_compute_workgroup_count
    }

    pub(crate) fn max_compute_workgroup_size_x(&self) -> u32 {
        self.max_compute_workgroup_size_x
    }

    pub(crate) fn max_compute_workgroup_size_y(&self) -> u32 {
        self.max_compute_workgroup_size_y
    }

    pub(crate) fn max_compute_workgroup_size_z(&self) -> u32 {
        self.max_compute_workgroup_size_z
    }

    pub(crate) fn check_live_budget(&self, size: u64) -> Result<()> {
        let live_bytes = ALLOCATIONS.live_bytes.load(Ordering::Relaxed);
        if size > self.max_live_bytes.saturating_sub(live_bytes) {
            return Err(Error::Unsupported(format!(
                "Vulkan mapped-buffer guard: requested {size} bytes with {live_bytes} live exceeds the {}-byte limit",
                self.max_live_bytes
            )));
        }
        Ok(())
    }

    pub(crate) fn balanced_kernel(
        &self,
        key: &'static str,
        spirv_bytes: &[u8],
        binding_count: usize,
        dispatch_size: [usize; 2],
    ) -> Result<Arc<Kernel>> {
        if let Ok(cache) = self.balanced_kernels.lock() {
            if let Some(kernel) = cache.get(key) {
                return Ok(Arc::clone(kernel));
            }
        }
        let compiled = Arc::new(Kernel::from_spirv(
            self,
            key,
            spirv_bytes,
            binding_count,
            dispatch_size,
        )?);
        let mut cache = self
            .balanced_kernels
            .lock()
            .map_err(|_| internal("balanced kernel cache lock is poisoned"))?;
        Ok(Arc::clone(cache.entry(key).or_insert(compiled)))
    }

    pub(crate) fn allocate_backing(
        &self,
        size: u64,
        usage: vk::BufferUsageFlags,
    ) -> Result<Arc<BufferBacking>> {
        self.allocate_backing_impl(size, usage, MemoryPreference::HostCoherent, None)
    }

    /// Allocate frame intermediates in device-local memory when the adapter
    /// exposes it. These logical buffers have no CPU reads or writes by design.
    pub(crate) fn allocate_deferred_backing(
        &self,
        size: u64,
        usage: vk::BufferUsageFlags,
    ) -> Result<Arc<BufferBacking>> {
        self.allocate_backing_impl(size, usage, MemoryPreference::DeviceOnly, None)
    }

    fn allocate_backing_impl(
        &self,
        size: u64,
        usage: vk::BufferUsageFlags,
        preference: MemoryPreference,
        certified_bytes: Option<u64>,
    ) -> Result<Arc<BufferBacking>> {
        if size == 0 {
            return Err(Error::InvalidParameter(
                "cannot create an empty Vulkan buffer".to_string(),
            ));
        }
        let raw = unsafe {
            self.device.create_buffer(
                &vk::BufferCreateInfo::default()
                    .size(size)
                    .usage(usage)
                    .sharing_mode(vk::SharingMode::EXCLUSIVE),
                None,
            )
        }
        .map_err(|error| vk_error("buffer creation", error))?;
        let requirements = unsafe { self.device.get_buffer_memory_requirements(raw) };
        if let Some(certified) = certified_bytes {
            if requirements.size > certified {
                unsafe { self.device.destroy_buffer(raw, None) };
                return Err(Error::Unsupported(format!(
                    "Vulkan buffer needs {} allocation bytes, certified for {certified}",
                    requirements.size
                )));
            }
        }
        // Serialize the budget check with the actual reservation/accounting.
        // Otherwise concurrent contexts can all observe the same remaining bytes.
        let _allocation_guard = match ALLOCATIONS.allocation_lock.lock() {
            Ok(guard) => guard,
            Err(_) => {
                unsafe { self.device.destroy_buffer(raw, None) };
                return Err(internal("Vulkan allocation lock is poisoned"));
            }
        };
        // Guard actual driver allocation, not just the logical descriptor range.
        if let Err(error) = self.check_live_budget(requirements.size) {
            unsafe { self.device.destroy_buffer(raw, None) };
            return Err(error);
        }
        let memory_properties = unsafe {
            self.instance
                .get_physical_device_memory_properties(self.physical_device)
        };
        let host_coherent =
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        let host_cached =
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_CACHED;
        let host_cached_coherent = host_coherent | vk::MemoryPropertyFlags::HOST_CACHED;
        let device_host_coherent = vk::MemoryPropertyFlags::DEVICE_LOCAL | host_coherent;
        let find_memory_type = |required| {
            (0..memory_properties.memory_type_count).find(|index| {
                requirements.memory_type_bits & (1 << index) != 0
                    && memory_properties.memory_types[*index as usize]
                        .property_flags
                        .contains(required)
            })
        };
        let host_access = preference != MemoryPreference::DeviceOnly;
        let memory_type = match preference {
            MemoryPreference::HostCoherent => find_memory_type(host_coherent),
            MemoryPreference::HostUpload => {
                find_memory_type(device_host_coherent).or_else(|| find_memory_type(host_coherent))
            }
            MemoryPreference::HostReadback => find_memory_type(host_cached_coherent)
                .or_else(|| find_memory_type(host_cached))
                .or_else(|| find_memory_type(host_coherent)),
            MemoryPreference::DeviceOnly => {
                // Some unified-memory adapters expose only host-visible device
                // memory. That remains a GPU allocation, not a CPU-model fallback.
                find_memory_type(vk::MemoryPropertyFlags::DEVICE_LOCAL)
                    .or_else(|| find_memory_type(host_coherent))
            }
        };
        let Some(memory_type) = memory_type else {
            unsafe { self.device.destroy_buffer(raw, None) };
            return Err(internal(if host_access {
                "no host-visible Vulkan memory for a compute buffer"
            } else {
                "no compatible Vulkan memory for a GPU-only compute buffer"
            }));
        };
        let coherent = memory_properties.memory_types[memory_type as usize]
            .property_flags
            .contains(vk::MemoryPropertyFlags::HOST_COHERENT);
        let memory = match unsafe {
            self.device.allocate_memory(
                &vk::MemoryAllocateInfo::default()
                    .allocation_size(requirements.size)
                    .memory_type_index(memory_type),
                None,
            )
        } {
            Ok(memory) => memory,
            Err(error) => {
                unsafe { self.device.destroy_buffer(raw, None) };
                return Err(vk_error("buffer-memory allocation", error));
            }
        };
        if let Err(error) = unsafe { self.device.bind_buffer_memory(raw, memory, 0) } {
            unsafe {
                self.device.destroy_buffer(raw, None);
                self.device.free_memory(memory, None);
            }
            return Err(vk_error("buffer-memory binding", error));
        }
        let mapped = if host_access {
            match unsafe {
                self.device
                    .map_memory(memory, 0, size, vk::MemoryMapFlags::empty())
            } {
                Ok(mapped) => Some(mapped as usize),
                Err(error) => {
                    unsafe {
                        self.device.destroy_buffer(raw, None);
                        self.device.free_memory(memory, None);
                    }
                    return Err(vk_error("buffer mapping", error));
                }
            }
        } else {
            None
        };
        ALLOCATIONS.allocate(requirements.size, mapped.is_some());
        Ok(Arc::new(BufferBacking {
            device: self.device.clone(),
            raw,
            memory,
            mapped,
            coherent,
            size: requirements.size,
        }))
    }

    pub(crate) fn buffer(&self, size: u64, usage: vk::BufferUsageFlags) -> Result<GpuBuffer> {
        Ok(GpuBuffer::eager(
            size,
            usage,
            self.allocate_backing(size, usage)?,
        ))
    }

    /// Host-visible upload buffer preferring device-local UMA memory when
    /// exposed so compute stages reading/updating it get device-local bandwidth.
    pub(crate) fn upload_buffer(
        &self,
        size: u64,
        usage: vk::BufferUsageFlags,
    ) -> Result<GpuBuffer> {
        Ok(GpuBuffer::eager(
            size,
            usage,
            self.allocate_backing_impl(size, usage, MemoryPreference::HostUpload, None)?,
        ))
    }

    /// Host-visible readback buffer preferring `HOST_CACHED` memory so ARM CPU
    /// reads avoid slow uncached/write-combined stalls. Callers must invoke
    /// `invalidate_host_cache` after GPU completion and before host reads.
    pub(crate) fn readback_buffer(
        &self,
        size: u64,
        usage: vk::BufferUsageFlags,
    ) -> Result<GpuBuffer> {
        Ok(GpuBuffer::eager(
            size,
            usage,
            self.allocate_backing_impl(size, usage, MemoryPreference::HostReadback, None)?,
        ))
    }

    /// Allocate persistent GPU-only storage with no permanent host mapping.
    pub(crate) fn device_buffer(
        &self,
        size: u64,
        usage: vk::BufferUsageFlags,
    ) -> Result<GpuBuffer> {
        Ok(GpuBuffer::eager(
            size,
            usage,
            self.allocate_deferred_backing(size, usage)?,
        ))
    }

    /// Reserve a certified buffer without committing device memory if the
    /// driver requires more than the planner allowed for alignment.
    pub(crate) fn bounded_device_buffer(
        &self,
        size: u64,
        usage: vk::BufferUsageFlags,
        certified_bytes: u64,
    ) -> Result<GpuBuffer> {
        let backing = self.allocate_backing_impl(
            size,
            usage,
            MemoryPreference::DeviceOnly,
            Some(certified_bytes),
        )?;
        Ok(GpuBuffer::eager(size, usage, backing))
    }

    /// Record, submit and synchronously finish a short Vulkan command buffer.
    pub(crate) fn submit(
        &self,
        record: impl FnOnce(&ash::Device, vk::CommandBuffer),
    ) -> Result<()> {
        let _guard = self
            .submission_lock
            .lock()
            .map_err(|_| internal("Vulkan submission lock is poisoned"))?;
        let command = unsafe {
            self.device.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(self.command_pool)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(1),
            )
        }
        .map_err(|error| vk_error("command-buffer allocation", error))?[0];
        let execution = (|| {
            unsafe {
                self.device.begin_command_buffer(
                    command,
                    &vk::CommandBufferBeginInfo::default()
                        .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                )
            }
            .map_err(|error| vk_error("command-buffer begin", error))?;
            record(&self.device, command);
            unsafe { self.device.end_command_buffer(command) }
                .map_err(|error| vk_error("command-buffer end", error))?;
            let fence = unsafe {
                self.device
                    .create_fence(&vk::FenceCreateInfo::default(), None)
            }
            .map_err(|error| vk_error("fence creation", error))?;
            let commands = [command];
            let submits = [vk::SubmitInfo::default().command_buffers(&commands)];
            let submitted = unsafe { self.device.queue_submit(self.queue, &submits, fence) }
                .map_err(|error| {
                    if error == vk::Result::ERROR_DEVICE_LOST {
                        self.invalidate_device();
                    }
                    vk_error("queue submission", error)
                });
            let result = submitted.and_then(|_| {
                #[cfg(test)]
                AFTER_TEST_QUEUE_SUBMIT.with(|slot| {
                    if let Some(hook) = slot.take() {
                        hook();
                    }
                });
                unsafe { self.device.wait_for_fences(&[fence], true, u64::MAX) }.map_err(|error| {
                    if error == vk::Result::ERROR_DEVICE_LOST {
                        self.invalidate_device();
                    }
                    vk_error("fence wait", error)
                })
            });
            if result.is_ok() {
                COMPLETED_SUBMISSIONS.fetch_add(1, Ordering::Relaxed);
            }
            unsafe { self.device.destroy_fence(fence, None) };
            result
        })();
        unsafe {
            self.device
                .free_command_buffers(self.command_pool, &[command]);
        }
        execution
    }

    pub(crate) fn effects(&self) -> Result<&crate::pipeline::EffectsKernels> {
        self.effects
            .get_or_init(|| {
                crate::pipeline::EffectsKernels::new(self).map_err(|error| error.to_string())
            })
            .as_ref()
            .map_err(|error| internal(error.clone()))
    }

    pub(crate) fn kernel(&self) -> Result<&Kernel> {
        self.kernel
            .get_or_init(|| {
                Kernel::new(self, "spektrafilm-lut3d", include_str!("lut3d.wgsl"), 4)
                    .map_err(|error| error.to_string())
            })
            .as_ref()
            .map_err(|error| internal(error.clone()))
    }

    /// Apply a baked LUT to interleaved RGB `f32` pixels. Each band is processed
    /// by the Vulkan compute kernel; only the final samples are read back.
    pub fn apply_lut(
        &self,
        input: &[f32],
        width: usize,
        height: usize,
        lut: &BakedLut,
    ) -> Result<Vec<f32>> {
        self.apply_lut_with_band_bytes(input, width, height, lut, self.default_max_band_bytes)
    }

    /// Apply a baked LUT with an explicit band-size budget, clamped to the
    /// device's storage-binding limit.
    pub fn apply_lut_with_band_bytes(
        &self,
        input: &[f32],
        width: usize,
        height: usize,
        lut: &BakedLut,
        max_band_bytes: u64,
    ) -> Result<Vec<f32>> {
        let band_limit = max_band_bytes
            .max(1024)
            .min(self.max_binding_bytes)
            .min(self.max_buffer_size);
        if width == 0 || height == 0 {
            return Err(Error::InvalidParameter(
                "GPU LUT input has zero width or height".to_string(),
            ));
        }
        let expected = width * height * 3;
        if input.len() != expected {
            return Err(Error::InvalidParameter(format!(
                "GPU LUT input has {} values, expected {expected}",
                input.len()
            )));
        }
        if lut.size < 2 {
            return Err(Error::InvalidParameter(
                "GPU LUT size must be at least 2".to_string(),
            ));
        }
        if !self.supports_lut(lut) {
            return Err(Error::Unsupported(format!(
                "LUT is {} bytes but this device only allows {} bytes in a storage binding",
                lut.bytes(),
                self.max_binding_bytes
            )));
        }
        let bytes_per_row = width as u64 * 3 * 4;
        if bytes_per_row > band_limit {
            return Err(Error::Unsupported(format!(
                "one row of {width} pixels needs {bytes_per_row} bytes, but this device only allows {band_limit} bytes per band"
            )));
        }
        let rows_per_band = (band_limit / bytes_per_row).max(1) as usize;
        let kernel = self.kernel()?;
        let lut_buffer = self.buffer(
            lut.bytes() as u64,
            vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST,
        )?;
        lut_buffer.write_raw(&lut.data)?;
        let rows_per_band = rows_per_band.min(height);
        let band_pixels = width * rows_per_band;
        let band_bytes = (band_pixels * 3 * 4) as u64;
        let input_buffer = self.buffer(
            band_bytes,
            vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST,
        )?;
        let output_buffer = self.buffer(
            band_bytes,
            vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_SRC,
        )?;
        let uniform_buffer = self.buffer(
            std::mem::size_of::<GpuParams>() as u64,
            vk::BufferUsageFlags::UNIFORM_BUFFER | vk::BufferUsageFlags::TRANSFER_DST,
        )?;
        let mut result = vec![0.0f32; expected];
        let mut y = 0usize;
        while y < height {
            let rows = rows_per_band.min(height - y);
            let pixels = width * rows;
            let values = pixels * 3;
            let src = &input[y * width * 3..(y + rows) * width * 3];
            input_buffer.write_raw(src)?;
            uniform_buffer.write(&gpu_params(lut, width, rows))?;
            kernel.run(
                self,
                &[&uniform_buffer, &input_buffer, &lut_buffer, &output_buffer],
                width,
                rows,
            )?;
            let dst = y * width * 3;
            output_buffer.read_f32(&mut result[dst..dst + values])?;
            y += rows;
        }
        Ok(result)
    }
}

impl Drop for GpuContext {
    fn drop(&mut self) {
        unsafe {
            let _ = self.device.device_wait_idle();
        }
        drop(self.kernel.take());
        drop(self.effects.take());
        if let Ok(mut cache) = self.balanced_kernels.lock() {
            cache.clear();
        }
        self.flush_pipeline_cache();
        unsafe {
            if self.pipeline_cache != vk::PipelineCache::null() {
                self.device
                    .destroy_pipeline_cache(self.pipeline_cache, None);
            }
            self.device.destroy_command_pool(self.command_pool, None);
            self.device.destroy_device(None);
            self.instance.destroy_instance(None);
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum MemoryPreference {
    HostCoherent,
    HostUpload,
    HostReadback,
    DeviceOnly,
}

fn supported_timestamp_properties(valid_bits: u32, period_ns: f32) -> Option<(u32, f32)> {
    (valid_bits != 0 && period_ns.is_finite() && period_ns > 0.0)
        .then_some((valid_bits.min(64), period_ns))
}

fn device_type(raw: vk::PhysicalDeviceType) -> DeviceType {
    match raw {
        vk::PhysicalDeviceType::INTEGRATED_GPU => DeviceType::IntegratedGpu,
        vk::PhysicalDeviceType::DISCRETE_GPU => DeviceType::DiscreteGpu,
        vk::PhysicalDeviceType::VIRTUAL_GPU => DeviceType::VirtualGpu,
        vk::PhysicalDeviceType::CPU => DeviceType::Cpu,
        _ => DeviceType::Other,
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn adaptive_budget_uses_the_smaller_availability_and_ceiling() {
        assert_eq!(
            super::adaptive_working_set_bytes_from(0, 0, 1_000, 200),
            200
        );
        assert_eq!(
            super::adaptive_working_set_bytes_from(1_000, 2_000, 900, 500),
            600
        );
        assert_eq!(
            super::adaptive_working_set_bytes_from(2_000, 1_000, 900, 500),
            600
        );
        assert_eq!(
            super::adaptive_working_set_bytes_from(1_000, 1_000, 300, 500),
            300
        );
    }

    #[test]
    fn nested_buffer_subviews_preserve_parent_offset_and_bounds() {
        let Some(context) = super::GpuContext::new() else {
            return;
        };
        const STRIDE: u64 = 256;
        let buffer = context
            .buffer(4 * STRIDE, ash::vk::BufferUsageFlags::STORAGE_BUFFER)
            .unwrap();
        let parent = buffer.subview(STRIDE, 2 * STRIDE).unwrap();
        assert!(parent.subview(2 * STRIDE, 4).is_err());
        assert!(parent.subview(STRIDE, STRIDE + 4).is_err());

        let child = parent.subview(STRIDE, STRIDE).unwrap();
        assert_eq!(child.offset().unwrap(), 2 * STRIDE);
        child.write_raw(&[123u32]).unwrap();
        let mut value = [0u32];
        buffer
            .subview(2 * STRIDE, STRIDE)
            .unwrap()
            .read_raw(&mut value)
            .unwrap();
        assert_eq!(value, [123]);
    }

    #[test]
    fn device_facts_reflect_the_selected_vulkan_context() {
        let Some(context) = super::GpuContext::new() else {
            return;
        };
        let facts = crate::execution::DeviceFacts::from_context(&context);
        assert_eq!(
            facts.max_shared_memory_bytes,
            context.max_compute_shared_memory_bytes()
        );
        assert_eq!(
            facts.max_workgroup_invocations,
            context.max_compute_workgroup_invocations()
        );
        assert_eq!(
            facts.max_workgroup_count,
            context.max_compute_workgroup_count()
        );
        assert_eq!(
            facts.max_workgroup_size,
            [
                context.max_compute_workgroup_size_x(),
                context.max_compute_workgroup_size_y(),
                context.max_compute_workgroup_size_z(),
            ]
        );
        assert_eq!(facts.max_storage_buffer_range, context.max_binding_bytes());
    }

    #[test]
    fn shader_bundle_identity_is_a_sha256_digest() {
        assert_eq!(crate::SHADER_BUNDLE_SHA256.len(), 64);
        assert!(crate::SHADER_BUNDLE_SHA256
            .bytes()
            .all(|byte| byte.is_ascii_hexdigit()));
    }

    #[test]
    fn timestamp_support_rejects_invalid_queue_metadata() {
        assert_eq!(super::supported_timestamp_properties(0, 1.0), None);
        assert_eq!(super::supported_timestamp_properties(64, 0.0), None);
        assert_eq!(super::supported_timestamp_properties(64, f32::NAN), None);
        assert_eq!(
            super::supported_timestamp_properties(48, 2.5),
            Some((48, 2.5))
        );
        assert_eq!(
            super::supported_timestamp_properties(65, 1.0),
            Some((64, 1.0))
        );
    }

    #[test]
    fn every_compute_shader_compiles_for_vulkan_11() {
        for (name, source) in [
            ("lut3d", include_str!("lut3d.wgsl")),
            ("blur", include_str!("blur.wgsl")),
            ("combine", include_str!("combine.wgsl")),
            ("grain", include_str!("grain.wgsl")),
            ("glare", include_str!("glare.wgsl")),
            ("micro", include_str!("micro.wgsl")),
            ("micro_apply", include_str!("micro_apply.wgsl")),
        ] {
            let words = super::compile_vulkan_11(source, name).unwrap();
            assert_eq!(words[0], 0x0723_0203, "{name} is not SPIR-V");
            assert_eq!(words[1] & 0xffff_0000, 0x0001_0000, "{name}");
            assert_eq!((words[1] >> 8) & 0xff, 3, "{name}");
        }
    }

    #[test]
    fn completed_submission_counter_tracks_real_vulkan_work() {
        let Some(context) = super::GpuContext::new() else {
            return;
        };
        let before = super::GpuContext::completed_submissions();
        context.submit(|_, _| {}).unwrap();
        assert_eq!(super::GpuContext::completed_submissions(), before + 1);
    }

    #[test]
    fn gpu_only_backing_is_unmapped_while_host_backing_stays_mapped() {
        let Some(context) = super::GpuContext::new() else {
            return;
        };
        let intermediate = context
            .allocate_deferred_backing(256, ash::vk::BufferUsageFlags::STORAGE_BUFFER)
            .unwrap();
        assert!(intermediate.mapped.is_none());
        let host = context
            .allocate_backing(256, ash::vk::BufferUsageFlags::STORAGE_BUFFER)
            .unwrap();
        assert!(host.mapped.is_some());
    }

    #[test]
    fn allocation_stats_separate_mapped_and_unmapped_high_water() {
        const CHILD: &str = "SPEKTRAFILM_ALLOCATION_CLASSES_CHILD";
        if std::env::var_os(CHILD).is_none() {
            let status = std::process::Command::new(std::env::current_exe().unwrap())
                .arg("context::tests::allocation_stats_separate_mapped_and_unmapped_high_water")
                .args(["--exact", "--test-threads=1", "--nocapture"])
                .env(CHILD, "1")
                .status()
                .unwrap();
            assert!(status.success(), "allocation-class child failed: {status}");
            return;
        }
        let Some(context) = super::GpuContext::new() else {
            return;
        };
        let before = super::GpuContext::allocation_stats();
        let gpu_only = context
            .allocate_deferred_backing(256, ash::vk::BufferUsageFlags::STORAGE_BUFFER)
            .unwrap();
        let with_gpu_only = super::GpuContext::allocation_stats();
        let unmapped_allocation = with_gpu_only.live_bytes - before.live_bytes;
        assert_eq!(
            with_gpu_only.live_unmapped_bytes - before.live_unmapped_bytes,
            unmapped_allocation
        );
        assert_eq!(
            with_gpu_only.live_host_mapped_bytes,
            before.live_host_mapped_bytes
        );
        assert_eq!(
            with_gpu_only.peak_unmapped_bytes,
            with_gpu_only.live_unmapped_bytes
        );
        drop(gpu_only);

        let host = context
            .allocate_backing(256, ash::vk::BufferUsageFlags::STORAGE_BUFFER)
            .unwrap();
        let with_host = super::GpuContext::allocation_stats();
        let mapped_allocation = with_host.live_bytes - before.live_bytes;
        assert_eq!(
            with_host.live_host_mapped_bytes - before.live_host_mapped_bytes,
            mapped_allocation
        );
        assert_eq!(with_host.live_unmapped_bytes, before.live_unmapped_bytes);
        assert_eq!(
            with_host.peak_host_mapped_bytes,
            with_host.live_host_mapped_bytes
        );
        assert_eq!(
            with_host.live_bytes,
            with_host.live_host_mapped_bytes + with_host.live_unmapped_bytes
        );
        drop(host);
        let after = super::GpuContext::allocation_stats();
        assert_eq!(after.live_host_mapped_bytes, before.live_host_mapped_bytes);
        assert_eq!(after.live_unmapped_bytes, before.live_unmapped_bytes);
        assert!(after.peak_host_mapped_bytes >= before.peak_host_mapped_bytes);
        assert!(after.peak_unmapped_bytes >= before.peak_unmapped_bytes);
    }

    #[test]
    fn concurrent_allocations_reserve_the_same_bytes_only_once() {
        const CHILD: &str = "SPEKTRAFILM_ALLOCATION_RACE_CHILD";
        if std::env::var_os(CHILD).is_none() {
            // This exact high-water/budget setup must not share process-global
            // allocations with other tests or make alignment assumptions.
            let status = std::process::Command::new(std::env::current_exe().unwrap())
                .arg("context::tests::concurrent_allocations_reserve_the_same_bytes_only_once")
                .args(["--exact", "--test-threads=1", "--nocapture"])
                .env(CHILD, "1")
                .status()
                .unwrap();
            assert!(status.success(), "allocation-race child failed: {status}");
            return;
        }
        let context = match super::GpuContext::new() {
            Some(context) => context,
            None => return,
        };
        let before = super::ALLOCATIONS.snapshot();
        let probe = context
            .buffer(16, ash::vk::BufferUsageFlags::STORAGE_BUFFER)
            .unwrap();
        let after = super::ALLOCATIONS.snapshot();
        let allocation_bytes = after.live_bytes - before.live_bytes;
        drop(probe);
        drop(context);

        let context = std::sync::Arc::new(
            match super::GpuContext::with_options(&super::GpuContextOptions {
                max_live_bytes: allocation_bytes,
                ..super::GpuContextOptions::default()
            }) {
                Some(context) => context,
                None => return,
            },
        );
        const WORKERS: usize = 16;
        let barrier = std::sync::Arc::new(std::sync::Barrier::new(WORKERS));
        let threads = (0..WORKERS)
            .map(|_| {
                let context = context.clone();
                let barrier = barrier.clone();
                std::thread::spawn(move || {
                    barrier.wait();
                    context.buffer(16, ash::vk::BufferUsageFlags::STORAGE_BUFFER)
                })
            })
            .collect::<Vec<_>>();
        let buffers = threads
            .into_iter()
            .map(|thread| thread.join().unwrap())
            .collect::<Vec<_>>();
        let successes = buffers.iter().filter(|result| result.is_ok()).count();
        assert_eq!(
            successes, 1,
            "one driver-sized allocation owns the exact budget"
        );
        assert_eq!(
            buffers.iter().filter(|result| result.is_err()).count(),
            WORKERS - 1
        );
    }

    #[test]
    fn mapped_buffer_guard_rejects_before_allocation() {
        const CHILD: &str = "SPEKTRAFILM_GPU_ISOLATE_MAPPED_BUFFER_GUARD";
        if !crate::test_support::isolate(
            "context::tests::mapped_buffer_guard_rejects_before_allocation",
            CHILD,
        ) {
            return;
        }
        run_mapped_buffer_guard_check();
    }

    fn run_mapped_buffer_guard_check() {
        let before = super::ALLOCATIONS.snapshot();
        let Some(context) = super::GpuContext::with_options(&super::GpuContextOptions {
            max_live_bytes: 1024,
            ..super::GpuContextOptions::default()
        }) else {
            return;
        };
        let error = match context.buffer(1025, ash::vk::BufferUsageFlags::STORAGE_BUFFER) {
            Ok(_) => panic!("over-budget buffer was allocated"),
            Err(error) => error,
        };
        assert!(error.to_string().contains("mapped-buffer guard"));
        let after = super::ALLOCATIONS.snapshot();
        assert_eq!(before.total_allocated_bytes, after.total_allocated_bytes);
        assert_eq!(before.live_bytes, after.live_bytes);
    }
}
