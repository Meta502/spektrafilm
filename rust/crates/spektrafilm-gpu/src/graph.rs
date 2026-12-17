//! Record dependent Vulkan operations and submit them as one device-resident graph.
//!
//! Buffers are Arc-owned by the graph until its completion fence has been
//! observed. Deferred buffers receive shared backing only after a whole-graph
//! lifetime pass; descriptors are created afterward. This makes the
//! one-upload/one-submit/final-readback contract a resource-lifetime property
//! rather than a convention.

use std::collections::HashMap;
use std::sync::Arc;

use ash::vk;
use spektrafilm::error::{Error, Result};

use crate::context::{BufferBacking, GpuBuffer, GpuContext, Kernel};

enum Operation {
    Dispatch {
        pipeline: vk::Pipeline,
        layout: vk::PipelineLayout,
        descriptor_layout: vk::DescriptorSetLayout,
        label: String,
        resources: Vec<Arc<GpuBuffer>>,
        groups_x: u32,
        groups_y: u32,
        barrier_after: bool,
    },
    Copy {
        source: Arc<GpuBuffer>,
        destination: Arc<GpuBuffer>,
        bytes: vk::DeviceSize,
    },
    FillNan {
        destination: Arc<GpuBuffer>,
    },
}

#[derive(Clone)]
enum RecordedOperation {
    Dispatch {
        pipeline: vk::Pipeline,
        layout: vk::PipelineLayout,
        descriptor_set: vk::DescriptorSet,
        label: String,
        groups_x: u32,
        groups_y: u32,
        barrier_after: bool,
    },
    Copy {
        source: vk::Buffer,
        destination: vk::Buffer,
        source_offset: vk::DeviceSize,
        destination_offset: vk::DeviceSize,
        bytes: vk::DeviceSize,
    },
    FillNan {
        destination: vk::Buffer,
        destination_offset: vk::DeviceSize,
        bytes: vk::DeviceSize,
    },
}

/// One relative GPU interval between two timestamp marks. `end_operation` is
/// the operation boundary of the ending mark: zero is before the first
/// operation, and `report.operations` is after the final operation.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct StageTiming {
    pub(crate) start_label: &'static str,
    pub(crate) end_label: &'static str,
    pub(crate) end_operation: usize,
    pub(crate) duration_ms: f64,
}

/// Accounting for one completed graph execution. Readback policy is tracked by
/// the eventual prepared simulation, not inferred from these operations.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct ExecutionReport {
    pub(crate) frame_submissions: usize,
    pub(crate) operations: usize,
    pub(crate) dispatches: usize,
    pub(crate) copies: usize,
    pub(crate) fills: usize,
    /// Debug-only timestamp intervals. Empty in production and when the
    /// selected compute queue does not support timestamp queries.
    pub(crate) stage_timings: Vec<StageTiming>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct TimestampMark {
    boundary: usize,
    label: &'static str,
}

struct DescriptorPool {
    device: ash::Device,
    raw: vk::DescriptorPool,
}

impl DescriptorPool {
    fn new(context: &GpuContext, operations: &[Operation]) -> Result<Option<Self>> {
        let mut descriptor_sets = 0u32;
        let mut storage_buffers = 0u32;
        for operation in operations {
            if let Operation::Dispatch { resources, .. } = operation {
                descriptor_sets = descriptor_sets
                    .checked_add(1)
                    .ok_or_else(|| Error::Unsupported("compute graph is too large".to_string()))?;
                let storage = u32::try_from(resources.len().saturating_sub(1))
                    .map_err(|_| Error::Unsupported("compute graph is too large".to_string()))?;
                storage_buffers = storage_buffers
                    .checked_add(storage)
                    .ok_or_else(|| Error::Unsupported("compute graph is too large".to_string()))?;
            }
        }
        if descriptor_sets == 0 {
            return Ok(None);
        }
        let mut sizes = vec![
            vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(storage_buffers),
            vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::UNIFORM_BUFFER)
                .descriptor_count(descriptor_sets),
        ];
        sizes.retain(|size| size.descriptor_count != 0);
        let raw = unsafe {
            context.device().create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .max_sets(descriptor_sets)
                    .pool_sizes(&sizes),
                None,
            )
        }
        .map_err(|error| {
            Error::Internal(format!(
                "Vulkan compute-graph descriptor-pool creation failed: {error:?}"
            ))
        })?;
        Ok(Some(Self {
            device: context.device().clone(),
            raw,
        }))
    }

    fn allocate(&self, layout: vk::DescriptorSetLayout) -> Result<vk::DescriptorSet> {
        unsafe {
            self.device.allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(self.raw)
                    .set_layouts(&[layout]),
            )
        }
        .map(|sets| sets[0])
        .map_err(|error| {
            Error::Internal(format!(
                "Vulkan compute-graph descriptor allocation failed: {error:?}"
            ))
        })
    }
}

impl Drop for DescriptorPool {
    fn drop(&mut self) {
        unsafe { self.device.destroy_descriptor_pool(self.raw, None) };
    }
}

/// A short-lived debug query pool. It is created only when timestamp collection
/// was explicitly requested and the selected compute queue supports it.
struct TimestampQueryPool {
    device: ash::Device,
    raw: vk::QueryPool,
    query_count: u32,
    valid_bits: u32,
    period_ns: f32,
}

impl TimestampQueryPool {
    fn new(context: &GpuContext, query_count: usize) -> Option<Self> {
        let Some((valid_bits, period_ns)) = context.timestamp_query_properties() else {
            trace_timestamps("selected compute queue does not support timestamps");
            return None;
        };
        let Ok(query_count) = u32::try_from(query_count) else {
            trace_timestamps("too many timestamp marks");
            return None;
        };
        let raw = match unsafe {
            context.device().create_query_pool(
                &vk::QueryPoolCreateInfo::default()
                    .query_type(vk::QueryType::TIMESTAMP)
                    .query_count(query_count),
                None,
            )
        } {
            Ok(raw) => raw,
            Err(error) => {
                trace_timestamps(format!("query-pool creation failed: {error:?}"));
                return None;
            }
        };
        Some(Self {
            device: context.device().clone(),
            raw,
            query_count,
            valid_bits,
            period_ns,
        })
    }

    /// The graph's submission fence has already been observed. WAIT also covers
    /// drivers whose timestamp results become visible shortly after that fence.
    fn read(&self, marks: &[TimestampMark]) -> Vec<StageTiming> {
        debug_assert_eq!(marks.len(), self.query_count as usize);
        let mut timestamps = vec![0u64; marks.len()];
        let result = unsafe {
            self.device.get_query_pool_results(
                self.raw,
                0,
                &mut timestamps,
                vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT,
            )
        };
        if let Err(error) = result {
            trace_timestamps(format!("timestamp readback failed: {error:?}"));
            return Vec::new();
        }
        marks
            .windows(2)
            .zip(timestamps.windows(2))
            .map(|(marks, timestamps)| StageTiming {
                start_label: marks[0].label,
                end_label: marks[1].label,
                end_operation: marks[1].boundary,
                duration_ms: timestamp_duration_ms(
                    timestamps[0],
                    timestamps[1],
                    self.valid_bits,
                    self.period_ns,
                ),
            })
            .collect()
    }
}

impl Drop for TimestampQueryPool {
    fn drop(&mut self) {
        unsafe { self.device.destroy_query_pool(self.raw, None) };
    }
}

struct DeferredUse {
    buffer: Arc<GpuBuffer>,
    first: usize,
    last: usize,
    slot: usize,
}

struct SlotPlan {
    size: vk::DeviceSize,
    usage: vk::BufferUsageFlags,
    gpu_only: bool,
    last: usize,
}

struct DeferredPlan {
    uses: Vec<DeferredUse>,
    slots: Vec<SlotPlan>,
}

impl DeferredPlan {
    fn new(operations: &[Operation]) -> Result<Self> {
        fn note_use(
            buffer: &Arc<GpuBuffer>,
            operation: usize,
            uses: &mut Vec<DeferredUse>,
            locations: &mut HashMap<*const GpuBuffer, usize>,
        ) -> Result<()> {
            if !buffer.is_deferred() {
                return Ok(());
            }
            if buffer.is_bound() {
                return Err(Error::Internal(
                    "a deferred Vulkan buffer cannot be reused by a second graph".to_string(),
                ));
            }
            let location = *locations.entry(Arc::as_ptr(buffer)).or_insert_with(|| {
                uses.push(DeferredUse {
                    buffer: Arc::clone(buffer),
                    first: operation,
                    last: operation,
                    slot: usize::MAX,
                });
                uses.len() - 1
            });
            uses[location].last = operation;
            Ok(())
        }

        let mut uses = Vec::new();
        let mut locations = HashMap::new();
        for (operation_index, operation) in operations.iter().enumerate() {
            match operation {
                Operation::Dispatch { resources, .. } => {
                    for buffer in resources {
                        note_use(buffer, operation_index, &mut uses, &mut locations)?;
                    }
                }
                Operation::Copy {
                    source,
                    destination,
                    ..
                } => {
                    note_use(source, operation_index, &mut uses, &mut locations)?;
                    note_use(destination, operation_index, &mut uses, &mut locations)?;
                }
                Operation::FillNan { destination } => {
                    note_use(destination, operation_index, &mut uses, &mut locations)?;
                }
            }
        }
        uses.sort_by_key(|buffer| buffer.first);

        let mut slots: Vec<SlotPlan> = Vec::new();
        for buffer in &mut uses {
            // A slot used by operation N cannot be recycled by another logical
            // buffer in that same operation, even for a read-to-write transition.
            // Equality is deliberately excluded from the reuse condition.
            let slot = slots
                .iter()
                .enumerate()
                .filter(|(_, slot)| {
                    slot.last < buffer.first
                        && slot.size >= buffer.buffer.size
                        && slot.usage.contains(buffer.buffer.usage())
                        && slot.gpu_only == buffer.buffer.is_gpu_only()
                })
                .min_by_key(|(_, slot)| slot.size)
                .map(|(index, _)| index);
            buffer.slot = match slot {
                Some(slot) => {
                    slots[slot].last = buffer.last;
                    slot
                }
                None => {
                    let slot = slots.len();
                    slots.push(SlotPlan {
                        size: buffer.buffer.size,
                        usage: buffer.buffer.usage(),
                        gpu_only: buffer.buffer.is_gpu_only(),
                        last: buffer.last,
                    });
                    slot
                }
            };
        }
        Ok(Self { uses, slots })
    }

    fn bind(self, context: &GpuContext) -> Result<Vec<Arc<BufferBacking>>> {
        let bytes = self.slots.iter().try_fold(0u64, |total, slot| {
            total
                .checked_add(slot.size)
                .ok_or_else(|| Error::Unsupported("compute graph arena is too large".to_string()))
        })?;
        // Reject an over-budget whole plan before any backing or view is bound.
        // The individual allocation checks still account for other live users.
        context.check_live_budget(bytes)?;
        let mut backings = Vec::with_capacity(self.slots.len());
        for slot in &self.slots {
            let backing = if slot.gpu_only {
                context.allocate_deferred_backing(slot.size, slot.usage)?
            } else {
                context.allocate_backing(slot.size, slot.usage)?
            };
            backings.push(backing);
        }
        // Binding happens only after every allocation succeeded. Deferred handles
        // therefore remain unbound on budget/driver failure, and partially created
        // backings are released by their Arc owners.
        for buffer in self.uses {
            buffer.buffer.bind(Arc::clone(&backings[buffer.slot]), 0)?;
        }
        Ok(backings)
    }
}

fn validate_dispatch_group_counts(
    groups_x: u32,
    groups_y: u32,
    groups_z: u32,
    limits: [u32; 3],
) -> Result<()> {
    for (axis, (groups, limit)) in [groups_x, groups_y, groups_z]
        .into_iter()
        .zip(limits)
        .enumerate()
    {
        if groups == 0 || groups > limit {
            return Err(Error::Unsupported(format!(
                "Vulkan workgroup count {groups} on axis {axis} exceeds device limit {limit}"
            )));
        }
    }
    Ok(())
}

enum ContextRef<'context> {
    Borrowed(&'context GpuContext),
    Owned(Arc<GpuContext>),
}

impl std::ops::Deref for ContextRef<'_> {
    type Target = GpuContext;

    fn deref(&self) -> &Self::Target {
        match self {
            Self::Borrowed(context) => context,
            Self::Owned(context) => context,
        }
    }
}

/// A bounded sequence of Vulkan operations recorded before one queue submit.
pub(crate) struct ComputeGraph<'context> {
    capacity: usize,
    operations: Vec<Operation>,
    timestamp_marks: Vec<TimestampMark>,
    submit_individually: bool,
    // Kept last so recorded Arc<GpuBuffer> resources drop before an owned GpuContext.
    context: ContextRef<'context>,
}

impl<'context> ComputeGraph<'context> {
    pub(crate) fn new(context: &'context GpuContext, capacity: usize) -> Result<Self> {
        if capacity == 0 {
            return Err(Error::InvalidParameter(
                "a Vulkan compute graph needs at least one operation slot".to_string(),
            ));
        }
        Ok(Self {
            context: ContextRef::Borrowed(context),
            capacity,
            operations: Vec::with_capacity(capacity),
            timestamp_marks: Vec::new(),
            submit_individually: false,
        })
    }

    pub(crate) fn new_owned(
        context: Arc<GpuContext>,
        capacity: usize,
    ) -> Result<ComputeGraph<'static>> {
        if capacity == 0 {
            return Err(Error::InvalidParameter(
                "a Vulkan compute graph needs at least one operation slot".to_string(),
            ));
        }
        Ok(ComputeGraph {
            context: ContextRef::Owned(context),
            capacity,
            operations: Vec::with_capacity(capacity),
            timestamp_marks: Vec::new(),
            submit_individually: false,
        })
    }

    pub(crate) fn ensure_capacity(&mut self, additional: usize) -> Result<()> {
        let needed = self
            .operations
            .len()
            .checked_add(additional)
            .ok_or_else(|| {
                Error::Unsupported("Vulkan compute graph operation count overflow".to_string())
            })?;
        if needed > self.capacity {
            self.capacity = needed;
            self.operations.reserve(additional);
        }
        Ok(())
    }

    /// Execute every operation in its own fenced submission without changing
    /// their recorded order, dependencies, backing lifetimes, or readbacks.
    pub(crate) fn submit_operations_individually(&mut self) {
        self.submit_individually = true;
    }

    pub(crate) fn operation_count(&self) -> usize {
        self.operations.len()
    }

    /// Mark the current operation boundary for debug GPU timing. The label lives
    /// in the graph, not in the operation stream, and therefore consumes no
    /// operation capacity. Durations are reported between adjacent marks.
    pub(crate) fn mark_timestamp(&mut self, label: &'static str) {
        self.timestamp_marks.push(TimestampMark {
            boundary: self.operations.len(),
            label,
        });
    }

    pub(crate) fn dispatch(
        &mut self,
        kernel: &Kernel,
        resources: &[&Arc<GpuBuffer>],
        width: usize,
        height: usize,
    ) -> Result<()> {
        self.dispatch_region(kernel, resources, width, height, true)
    }

    /// Dispatch one pointwise planner tile with its origin supplied by the
    /// stage's descriptor resources. Tiles in one stage have disjoint outputs
    /// and therefore need no inter-tile
    /// memory barrier. The final tile retains the producing epoch's consumer
    /// visibility barrier.
    pub(crate) fn dispatch_tile(
        &mut self,
        kernel: &Kernel,
        resources: &[&Arc<GpuBuffer>],
        width: usize,
        height: usize,
        barrier_after: bool,
    ) -> Result<()> {
        self.dispatch_region(kernel, resources, width, height, barrier_after)
    }

    fn dispatch_region(
        &mut self,
        kernel: &Kernel,
        resources: &[&Arc<GpuBuffer>],
        width: usize,
        height: usize,
        barrier_after: bool,
    ) -> Result<()> {
        self.reserve_operation()?;
        if resources.len() != kernel.binding_count {
            return Err(Error::Internal(format!(
                "compute kernel received {} resources, expected {}",
                resources.len(),
                kernel.binding_count
            )));
        }
        if resources.first().is_some_and(|buffer| buffer.is_deferred()) {
            return Err(Error::InvalidParameter(
                "a deferred storage buffer cannot be used as a uniform binding".to_string(),
            ));
        }
        let groups_x = u32::try_from(width.div_ceil(kernel.dispatch_size[0])).map_err(|_| {
            Error::Unsupported("Vulkan dispatch width exceeds u32 indexing".to_string())
        })?;
        let groups_y = u32::try_from(height.div_ceil(kernel.dispatch_size[1])).map_err(|_| {
            Error::Unsupported("Vulkan dispatch height exceeds u32 indexing".to_string())
        })?;
        if width == 0 || height == 0 || groups_x == 0 || groups_y == 0 {
            return Err(Error::InvalidParameter(
                "a Vulkan compute graph cannot dispatch an empty image".to_string(),
            ));
        }
        validate_dispatch_group_counts(
            groups_x,
            groups_y,
            1,
            self.context.max_compute_workgroup_count(),
        )?;
        self.operations.push(Operation::Dispatch {
            pipeline: kernel.pipeline,
            layout: kernel.pipeline_layout,
            descriptor_layout: kernel.descriptor_layout,
            label: kernel.label.clone(),
            resources: resources.iter().map(|buffer| Arc::clone(*buffer)).collect(),
            groups_x,
            groups_y,
            barrier_after,
        });
        Ok(())
    }

    pub(crate) fn copy(
        &mut self,
        source: &Arc<GpuBuffer>,
        destination: &Arc<GpuBuffer>,
        bytes: u64,
    ) -> Result<()> {
        self.reserve_operation()?;
        if bytes == 0 || bytes > source.size || bytes > destination.size {
            return Err(Error::InvalidParameter(format!(
                "Vulkan graph copy of {bytes} bytes exceeds a buffer allocation"
            )));
        }
        self.operations.push(Operation::Copy {
            source: Arc::clone(source),
            destination: Arc::clone(destination),
            bytes,
        });
        Ok(())
    }

    /// Clear a logical output to quiet NaNs before its producer dispatches.
    pub(crate) fn fill_nan(&mut self, destination: &Arc<GpuBuffer>) -> Result<()> {
        self.reserve_operation()?;
        if !destination
            .usage()
            .contains(vk::BufferUsageFlags::TRANSFER_DST)
        {
            return Err(Error::InvalidParameter(
                "Vulkan NaN initialization requires transfer destination usage".to_string(),
            ));
        }
        self.operations.push(Operation::FillNan {
            destination: Arc::clone(destination),
        });
        Ok(())
    }

    /// Resolve deferred buffer lifetimes, bind backing, create descriptors, and
    /// record/finish one queue submission. All logical views and physical backing
    /// remain alive until this call returns after the fence wait. Timestamp
    /// readback is separately enabled only by SPEKTRAFILM_GPU_TIMESTAMPS=1.
    pub(crate) fn finish(self) -> Result<ExecutionReport> {
        let timestamps =
            std::env::var_os("SPEKTRAFILM_GPU_TIMESTAMPS").is_some_and(|value| value == "1");
        self.finish_with_timestamps(timestamps)
    }

    fn finish_with_timestamps(self, timestamps_enabled: bool) -> Result<ExecutionReport> {
        let split_phases =
            std::env::var_os("SPEKTRAFILM_GPU_SPLIT_PHASES").is_some_and(|value| value == "1");
        let split_operations = self.submit_individually
            || std::env::var_os("SPEKTRAFILM_GPU_SPLIT_OPERATIONS")
                .is_some_and(|value| value == "1");
        self.finish_with_options(timestamps_enabled, split_phases, split_operations)
    }

    #[cfg(test)]
    fn finish_split_for_test(self) -> Result<ExecutionReport> {
        self.finish_with_options(false, true, false)
    }

    #[cfg(test)]
    fn finish_operations_for_test(self) -> Result<ExecutionReport> {
        self.finish_with_options(false, false, true)
    }

    fn finish_with_options(
        self,
        timestamps_enabled: bool,
        split_phases: bool,
        split_operations: bool,
    ) -> Result<ExecutionReport> {
        let mut report = ExecutionReport {
            frame_submissions: 1,
            operations: self.operations.len(),
            dispatches: self
                .operations
                .iter()
                .filter(|operation| matches!(operation, Operation::Dispatch { .. }))
                .count(),
            copies: self
                .operations
                .iter()
                .filter(|operation| matches!(operation, Operation::Copy { .. }))
                .count(),
            fills: self
                .operations
                .iter()
                .filter(|operation| matches!(operation, Operation::FillNan { .. }))
                .count(),
            stage_timings: Vec::new(),
        };

        let deferred = DeferredPlan::new(&self.operations)?;
        // Kept in scope through submission in addition to the Arc-owned views.
        let _deferred_backings = deferred.bind(&self.context)?;
        // No Vulkan descriptor pool/set exists before all deferred views are bound.
        let descriptor_pool = DescriptorPool::new(&self.context, &self.operations)?;
        let mut recorded = Vec::with_capacity(self.operations.len());
        for operation in &self.operations {
            match operation {
                Operation::Dispatch {
                    pipeline,
                    layout,
                    descriptor_layout,
                    label,
                    resources,
                    groups_x,
                    groups_y,
                    barrier_after,
                } => {
                    let descriptor_set = descriptor_pool
                        .as_ref()
                        .expect("dispatch requires a descriptor pool")
                        .allocate(*descriptor_layout)?;
                    let buffer_info: Vec<_> = resources
                        .iter()
                        .map(|buffer| {
                            Ok(vk::DescriptorBufferInfo::default()
                                .buffer(buffer.raw()?)
                                .offset(buffer.offset()?)
                                // The backing may be larger or shared by a later
                                // logical range; expose only this logical size.
                                .range(buffer.size))
                        })
                        .collect::<Result<_>>()?;
                    let writes: Vec<_> = buffer_info
                        .iter()
                        .enumerate()
                        .map(|(binding, info)| {
                            vk::WriteDescriptorSet::default()
                                .dst_set(descriptor_set)
                                .dst_binding(binding as u32)
                                .descriptor_type(if binding == 0 {
                                    vk::DescriptorType::UNIFORM_BUFFER
                                } else {
                                    vk::DescriptorType::STORAGE_BUFFER
                                })
                                .buffer_info(std::slice::from_ref(info))
                        })
                        .collect();
                    unsafe { self.context.device().update_descriptor_sets(&writes, &[]) };
                    recorded.push(RecordedOperation::Dispatch {
                        pipeline: *pipeline,
                        layout: *layout,
                        descriptor_set,
                        label: label.clone(),
                        groups_x: *groups_x,
                        groups_y: *groups_y,
                        barrier_after: *barrier_after,
                    });
                }
                Operation::Copy {
                    source,
                    destination,
                    bytes,
                } => recorded.push(RecordedOperation::Copy {
                    source: source.raw()?,
                    destination: destination.raw()?,
                    source_offset: source.offset()?,
                    destination_offset: destination.offset()?,
                    bytes: *bytes,
                }),
                Operation::FillNan { destination } => recorded.push(RecordedOperation::FillNan {
                    destination: destination.raw()?,
                    destination_offset: destination.offset()?,
                    bytes: destination.size,
                }),
            }
        }

        // Shared by an explicit constrained execution plan and operation-level
        // diagnostics: exact operations and barriers, never CPU/image readback.
        if split_operations {
            report.frame_submissions = 0;
            for (index, operation) in recorded.iter().enumerate() {
                let label = match operation {
                    RecordedOperation::Dispatch { label, .. } => label.as_str(),
                    RecordedOperation::Copy { .. } => "buffer copy",
                    RecordedOperation::FillNan { .. } => "buffer NaN initialization",
                };
                let started = std::time::Instant::now();
                trace_timestamps(format_args!("operation {index} begin: {label}"));
                self.context
                    .submit(|device, command| record_operation(device, command, operation))
                    .map_err(|error| {
                        Error::Internal(format!(
                            "Vulkan operation {index} ({label}) failed: {error}"
                        ))
                    })?;
                report.frame_submissions += 1;
                trace_timestamps(format_args!(
                    "operation {index} complete: {label} in {:.3}ms",
                    started.elapsed().as_secs_f64() * 1000.0
                ));
            }
            return Ok(report);
        }

        // Diagnostic-only execution: preserve the exact operations and barriers,
        // but identify the first phase whose isolated submission loses the device.
        // Production never takes this branch and remains one frame submission.
        if split_phases {
            report.frame_submissions = 0;
            for (label, range) in
                phase_submission_spans(&self.timestamp_marks, self.operations.len())
            {
                trace_timestamps(format_args!(
                    "phase submit begin: {label}, operations {}..{}",
                    range.start, range.end
                ));
                self.context
                    .submit(|device, command| {
                        for operation in &recorded[range.clone()] {
                            record_operation(device, command, operation);
                        }
                    })
                    .map_err(|error| {
                        Error::Internal(format!(
                            "Vulkan debug phase {label} (operations {}..{}) failed: {error}",
                            range.start, range.end
                        ))
                    })?;
                report.frame_submissions += 1;
                trace_timestamps(format_args!(
                    "phase submit complete: {label}, operations {}..{}",
                    range.start, range.end
                ));
            }
            return Ok(report);
        }

        // No query object exists on the normal production path. Automatic frame
        // begin/end queries make an unmarked graph useful as well.
        let timestamp_queries = if timestamps_enabled {
            TimestampQueryPool::new(&self.context, self.timestamp_marks.len() + 2)
        } else {
            None
        };
        let timestamp_marks = timestamp_queries
            .as_ref()
            .map(|_| build_timestamp_marks(&self.timestamp_marks, self.operations.len()));

        // `self.operations` keeps every logical view (including eager scalar
        // bindings) alive while this closure records and waits for the fence.
        self.context.submit(|device, command| {
            if let (Some(queries), Some(marks)) = (&timestamp_queries, &timestamp_marks) {
                debug_assert_eq!(marks.len(), queries.query_count as usize);
                unsafe {
                    device.cmd_reset_query_pool(command, queries.raw, 0, queries.query_count);
                }
            }
            let mut next_timestamp = 0usize;
            for (operation_index, operation) in recorded.into_iter().enumerate() {
                if let (Some(queries), Some(marks)) = (&timestamp_queries, &timestamp_marks) {
                    record_timestamps(
                        device,
                        command,
                        queries,
                        marks,
                        &mut next_timestamp,
                        operation_index,
                    );
                }
                record_operation(device, command, &operation);
            }
            if let (Some(queries), Some(marks)) = (&timestamp_queries, &timestamp_marks) {
                record_timestamps(
                    device,
                    command,
                    queries,
                    marks,
                    &mut next_timestamp,
                    self.operations.len(),
                );
                debug_assert_eq!(next_timestamp, marks.len());
            }
        })?;

        // This debug query read is deliberately outside the production image /
        // status readback accounting. The existing submit has already fenced.
        if let (Some(queries), Some(marks)) = (&timestamp_queries, &timestamp_marks) {
            report.stage_timings = queries.read(marks);
            if std::env::var_os("SPEKTRAFILM_GPU_TRACE").is_some() {
                for timing in &report.stage_timings {
                    eprintln!(
                        "[gpu-timestamp] {} -> {} @ op {}: {:.3} ms",
                        timing.start_label,
                        timing.end_label,
                        timing.end_operation,
                        timing.duration_ms
                    );
                }
            }
        }
        Ok(report)
    }

    fn reserve_operation(&self) -> Result<()> {
        if self.operations.len() >= self.capacity {
            return Err(Error::Unsupported(format!(
                "Vulkan compute graph exceeds its {} operation capacity",
                self.capacity
            )));
        }
        Ok(())
    }
}

fn phase_submission_spans(
    marks: &[TimestampMark],
    operation_count: usize,
) -> Vec<(&'static str, std::ops::Range<usize>)> {
    let mut spans = Vec::new();
    let mut start = 0usize;
    for mark in marks {
        if mark.boundary > start {
            spans.push((mark.label, start..mark.boundary));
            start = mark.boundary;
        }
    }
    if start < operation_count {
        spans.push(("frame.end", start..operation_count));
    }
    if spans.is_empty() {
        spans.push(("frame.end", 0..0));
    }
    spans
}

fn record_operation(
    device: &ash::Device,
    command: vk::CommandBuffer,
    operation: &RecordedOperation,
) {
    match operation {
        RecordedOperation::Dispatch {
            pipeline,
            layout,
            descriptor_set,
            label: _,
            groups_x,
            groups_y,
            barrier_after,
        } => unsafe {
            device.cmd_bind_pipeline(command, vk::PipelineBindPoint::COMPUTE, *pipeline);
            device.cmd_bind_descriptor_sets(
                command,
                vk::PipelineBindPoint::COMPUTE,
                *layout,
                0,
                &[*descriptor_set],
                &[],
            );
            device.cmd_dispatch(command, *groups_x, *groups_y, 1);
            if *barrier_after {
                record_barrier(
                    device,
                    command,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::AccessFlags::SHADER_WRITE,
                );
            }
        },
        RecordedOperation::Copy {
            source,
            destination,
            source_offset,
            destination_offset,
            bytes,
        } => unsafe {
            device.cmd_copy_buffer(
                command,
                *source,
                *destination,
                &[vk::BufferCopy::default()
                    .src_offset(*source_offset)
                    .dst_offset(*destination_offset)
                    .size(*bytes)],
            );
            record_barrier(
                device,
                command,
                vk::PipelineStageFlags::TRANSFER,
                vk::AccessFlags::TRANSFER_WRITE,
            );
        },
        RecordedOperation::FillNan {
            destination,
            destination_offset,
            bytes,
        } => unsafe {
            device.cmd_fill_buffer(
                command,
                *destination,
                *destination_offset,
                *bytes,
                0x7fc0_0000,
            );
            record_barrier(
                device,
                command,
                vk::PipelineStageFlags::TRANSFER,
                vk::AccessFlags::TRANSFER_WRITE,
            );
        },
    }
}

fn build_timestamp_marks(marks: &[TimestampMark], operation_count: usize) -> Vec<TimestampMark> {
    let mut ordered = Vec::with_capacity(marks.len() + 2);
    ordered.push(TimestampMark {
        boundary: 0,
        label: "frame.begin",
    });
    ordered.extend_from_slice(marks);
    ordered.push(TimestampMark {
        boundary: operation_count,
        label: "frame.end",
    });
    debug_assert!(ordered
        .windows(2)
        .all(|pair| pair[0].boundary <= pair[1].boundary));
    ordered
}

fn record_timestamps(
    device: &ash::Device,
    command: vk::CommandBuffer,
    queries: &TimestampQueryPool,
    marks: &[TimestampMark],
    next: &mut usize,
    boundary: usize,
) {
    while marks
        .get(*next)
        .is_some_and(|mark| mark.boundary == boundary)
    {
        unsafe {
            device.cmd_write_timestamp(
                command,
                vk::PipelineStageFlags::ALL_COMMANDS,
                queries.raw,
                *next as u32,
            );
        }
        *next += 1;
    }
}

fn timestamp_duration_ms(start: u64, end: u64, valid_bits: u32, period_ns: f32) -> f64 {
    // Timestamp counters can expose fewer than 64 bits and wrap. Modular
    // subtraction preserves the smaller forward interval without underflow.
    let ticks = if valid_bits >= 64 {
        end.wrapping_sub(start)
    } else {
        let mask = (1u64 << valid_bits.max(1)) - 1;
        end.wrapping_sub(start) & mask
    };
    ticks as f64 * f64::from(period_ns) / 1_000_000.0
}

pub(crate) fn trace_timestamps(message: impl std::fmt::Display) {
    if std::env::var_os("SPEKTRAFILM_GPU_TRACE").is_some() {
        #[cfg(target_os = "android")]
        {
            log::info!("[gpu-timestamp] {message}");
            eprintln!("[gpu-timestamp] {message}");
        }
        #[cfg(not(target_os = "android"))]
        eprintln!("[gpu-timestamp] {message}");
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bake::{BakedLut, LutDomain};
    use crate::context::gpu_params;

    #[test]
    fn dispatch_group_counts_respect_every_device_axis_limit() {
        let limits = [65_535, 65_535, 65_535];
        validate_dispatch_group_counts(1, 1, 1, limits).unwrap();
        validate_dispatch_group_counts(65_535, 65_535, 65_535, limits).unwrap();
        for groups in [(65_536, 1, 1), (1, 65_536, 1), (1, 1, 65_536), (0, 1, 1)] {
            let error =
                validate_dispatch_group_counts(groups.0, groups.1, groups.2, limits).unwrap_err();
            assert!(error.to_string().contains("workgroup count"), "{error}");
        }
    }

    #[test]
    fn timestamp_math_handles_sparse_counters_and_large_values() {
        let mask = (1u64 << 36) - 1;
        assert_eq!(
            timestamp_duration_ms(mask - 1, 1, 36, 1.0),
            3.0 / 1_000_000.0
        );
        assert_eq!(
            timestamp_duration_ms(100, 225, 64, 2.5),
            125.0 * 2.5 / 1_000_000.0
        );
        assert_eq!(
            timestamp_duration_ms(u64::MAX - 1, 1, 64, 1.0),
            3.0 / 1_000_000.0
        );
        assert!(timestamp_duration_ms(0, u64::MAX, 64, f32::MAX).is_finite());
    }

    #[test]
    fn automatic_timestamp_marks_cover_an_unmarked_stream() {
        assert_eq!(
            build_timestamp_marks(&[], 7),
            [
                TimestampMark {
                    boundary: 0,
                    label: "frame.begin",
                },
                TimestampMark {
                    boundary: 7,
                    label: "frame.end",
                },
            ]
        );
    }

    #[test]
    fn debug_phase_spans_keep_ordered_operations_and_duplicate_boundaries() {
        let marks = [
            TimestampMark {
                boundary: 0,
                label: "input",
            },
            TimestampMark {
                boundary: 1,
                label: "before lut",
            },
            TimestampMark {
                boundary: 2,
                label: "after lut",
            },
            TimestampMark {
                boundary: 2,
                label: "after lut duplicate",
            },
            TimestampMark {
                boundary: 3,
                label: "output",
            },
        ];
        assert_eq!(
            phase_submission_spans(&marks, 3),
            vec![("before lut", 0..1), ("after lut", 1..2), ("output", 2..3)]
        );
        assert_eq!(phase_submission_spans(&[], 3), vec![("frame.end", 0..3)]);
        assert_eq!(phase_submission_spans(&[], 0), vec![("frame.end", 0..0)]);
    }

    #[test]
    fn production_finish_never_collects_timestamp_queries() {
        let Some(context) = GpuContext::new() else {
            return;
        };
        let expected = [1.0f32, 2.0, 3.0, 4.0];
        let source = Arc::new(
            context
                .buffer(16, vk::BufferUsageFlags::TRANSFER_SRC)
                .unwrap(),
        );
        let destination = Arc::new(
            context
                .buffer(16, vk::BufferUsageFlags::TRANSFER_DST)
                .unwrap(),
        );
        source.write_raw(&expected).unwrap();
        let mut graph = ComputeGraph::new(&context, 1).unwrap();
        graph.mark_timestamp("copy.begin");
        graph.mark_timestamp("copy.begin");
        graph.copy(&source, &destination, 16).unwrap();
        graph.mark_timestamp("copy.end");
        assert_eq!(graph.operation_count(), 1);
        assert!(graph.reserve_operation().is_err());

        let report = graph.finish_with_timestamps(false).unwrap();
        assert!(report.stage_timings.is_empty());
        assert_eq!(report.frame_submissions, 1);
        assert_eq!(report.operations, 1);
        assert_eq!(report.dispatches, 0);
        assert_eq!(report.copies, 1);
        let mut actual = [0.0f32; 4];
        destination.read_f32(&mut actual).unwrap();
        assert_eq!(actual, expected);
    }

    #[test]
    fn debug_finish_reports_ordered_timestamp_durations_without_env_changes() {
        let Some(context) = GpuContext::new() else {
            return;
        };
        if context.timestamp_query_properties().is_none() {
            eprintln!("compute queue has no timestamp support; skipping timestamp result test");
            return;
        }
        let expected = [1.0f32, 2.0, 3.0, 4.0];
        let source = Arc::new(
            context
                .buffer(16, vk::BufferUsageFlags::TRANSFER_SRC)
                .unwrap(),
        );
        let destination = Arc::new(
            context
                .buffer(16, vk::BufferUsageFlags::TRANSFER_DST)
                .unwrap(),
        );
        source.write_raw(&expected).unwrap();
        let mut graph = ComputeGraph::new(&context, 1).unwrap();
        graph.mark_timestamp("copy.begin");
        graph.copy(&source, &destination, 16).unwrap();
        graph.mark_timestamp("copy.end");
        graph.mark_timestamp("copy.end");

        let report = graph.finish_with_timestamps(true).unwrap();
        assert_eq!(report.frame_submissions, 1);
        assert_eq!(report.operations, 1);
        assert_eq!(report.dispatches, 0);
        assert_eq!(report.copies, 1);
        let intervals: Vec<_> = report
            .stage_timings
            .iter()
            .map(|timing| {
                assert!(timing.duration_ms.is_finite());
                assert!(timing.duration_ms >= 0.0);
                (timing.start_label, timing.end_label, timing.end_operation)
            })
            .collect();
        assert_eq!(
            intervals,
            [
                ("frame.begin", "copy.begin", 0),
                ("copy.begin", "copy.end", 1),
                ("copy.end", "copy.end", 1),
                ("copy.end", "frame.end", 1),
            ]
        );
        let mut actual = [0.0f32; 4];
        destination.read_f32(&mut actual).unwrap();
        assert_eq!(actual, expected);
    }

    #[test]
    fn copy_dispatch_copy_completes_in_one_graph_submission() {
        let Some(context) = GpuContext::new() else {
            eprintln!("no Vulkan 1.1 compute adapter; skipping graph test");
            return;
        };
        let size = 2usize;
        let mut data = Vec::new();
        for b in 0..size {
            for g in 0..size {
                for r in 0..size {
                    data.extend([r as f32, g as f32, b as f32]);
                }
            }
        }
        let lut = BakedLut {
            size,
            domain: LutDomain::linear([0.0; 3], [1.0; 3]),
            data,
        };
        let lut_buffer = Arc::new(
            context
                .buffer(lut.bytes() as u64, vk::BufferUsageFlags::STORAGE_BUFFER)
                .unwrap(),
        );
        lut_buffer.write_raw(&lut.data).unwrap();
        let uniform = Arc::new(
            context
                .buffer(
                    std::mem::size_of::<crate::context::GpuParams>() as u64,
                    vk::BufferUsageFlags::UNIFORM_BUFFER,
                )
                .unwrap(),
        );
        uniform.write(&gpu_params(&lut, 2, 1)).unwrap();
        let image_usage = vk::BufferUsageFlags::STORAGE_BUFFER
            | vk::BufferUsageFlags::TRANSFER_SRC
            | vk::BufferUsageFlags::TRANSFER_DST;
        let source = Arc::new(context.buffer(6 * 4, image_usage).unwrap());
        let input = Arc::new(context.buffer(6 * 4, image_usage).unwrap());
        let middle = Arc::new(context.buffer(6 * 4, image_usage).unwrap());
        let output = Arc::new(context.buffer(6 * 4, image_usage).unwrap());
        let expected = [0.0, 0.25, 0.5, 1.0, 0.75, 0.125];
        source.write_raw(&expected).unwrap();

        let mut graph = ComputeGraph::new(&context, 3).unwrap();
        graph.copy(&source, &input, 6 * 4).unwrap();
        graph
            .dispatch(
                context.kernel().unwrap(),
                &[&uniform, &input, &lut_buffer, &middle],
                2,
                1,
            )
            .unwrap();
        graph.copy(&middle, &output, 6 * 4).unwrap();
        assert_eq!(graph.operation_count(), 3);
        let report = graph.finish().unwrap();
        assert_eq!(report.frame_submissions, 1);
        assert_eq!(report.operations, 3);
        assert_eq!(report.dispatches, 1);
        assert_eq!(report.copies, 2);

        let mut actual = [0.0f32; 6];
        output.read_f32(&mut actual).unwrap();
        for (actual, expected) in actual.into_iter().zip(expected) {
            assert!((actual - expected).abs() <= 1e-6);
        }
    }

    #[test]
    fn diagnostic_phase_submissions_preserve_lut_output() {
        let Some(context) = GpuContext::new() else {
            eprintln!("no Vulkan 1.1 compute adapter; skipping split graph test");
            return;
        };
        let size = 2usize;
        let mut data = Vec::new();
        for b in 0..size {
            for g in 0..size {
                for r in 0..size {
                    data.extend([r as f32, g as f32, b as f32]);
                }
            }
        }
        let lut = BakedLut {
            size,
            domain: LutDomain::linear([0.0; 3], [1.0; 3]),
            data,
        };
        let lut_buffer = Arc::new(
            context
                .buffer(lut.bytes() as u64, vk::BufferUsageFlags::STORAGE_BUFFER)
                .unwrap(),
        );
        lut_buffer.write_raw(&lut.data).unwrap();
        let uniform = Arc::new(
            context
                .buffer(
                    std::mem::size_of::<crate::context::GpuParams>() as u64,
                    vk::BufferUsageFlags::UNIFORM_BUFFER,
                )
                .unwrap(),
        );
        uniform.write(&gpu_params(&lut, 2, 1)).unwrap();
        let image_usage = vk::BufferUsageFlags::STORAGE_BUFFER
            | vk::BufferUsageFlags::TRANSFER_SRC
            | vk::BufferUsageFlags::TRANSFER_DST;
        let source = Arc::new(context.buffer(6 * 4, image_usage).unwrap());
        let input = Arc::new(context.buffer(6 * 4, image_usage).unwrap());
        let middle = Arc::new(context.buffer(6 * 4, image_usage).unwrap());
        let output = Arc::new(context.buffer(6 * 4, image_usage).unwrap());
        let expected = [0.0, 0.25, 0.5, 1.0, 0.75, 0.125];
        source.write_raw(&expected).unwrap();

        let mut graph = ComputeGraph::new(&context, 3).unwrap();
        graph.copy(&source, &input, 6 * 4).unwrap();
        graph.mark_timestamp("input copied");
        graph
            .dispatch(
                context.kernel().unwrap(),
                &[&uniform, &input, &lut_buffer, &middle],
                2,
                1,
            )
            .unwrap();
        graph.mark_timestamp("lut done");
        graph.copy(&middle, &output, 6 * 4).unwrap();
        graph.mark_timestamp("output copied");
        let report = graph.finish_split_for_test().unwrap();
        assert_eq!(report.frame_submissions, 3);
        assert_eq!(report.operations, 3);
        assert_eq!(report.dispatches, 1);
        assert_eq!(report.copies, 2);
        assert!(report.stage_timings.is_empty());

        // Unlabelled setup streams use the same operations with one submission
        // per named dispatch/copy when operation-level diagnostics are selected.
        let mut operation_graph = ComputeGraph::new(&context, 3).unwrap();
        operation_graph.copy(&source, &input, 6 * 4).unwrap();
        operation_graph
            .dispatch(
                context.kernel().unwrap(),
                &[&uniform, &input, &lut_buffer, &middle],
                2,
                1,
            )
            .unwrap();
        operation_graph.copy(&middle, &output, 6 * 4).unwrap();
        let operation_report = operation_graph.finish_operations_for_test().unwrap();
        assert_eq!(operation_report.frame_submissions, 3);
        assert_eq!(operation_report.operations, 3);
        assert_eq!(operation_report.dispatches, 1);
        assert_eq!(operation_report.copies, 2);

        let mut actual = [0.0f32; 6];
        output.read_f32(&mut actual).unwrap();
        for (actual, expected) in actual.into_iter().zip(expected) {
            assert!((actual - expected).abs() <= 1e-6);
        }
    }

    #[test]
    fn deferred_copy_chain_reuses_only_strictly_nonoverlapping_slots() {
        let Some(context) = GpuContext::new() else {
            eprintln!("no Vulkan 1.1 compute adapter; skipping deferred graph test");
            return;
        };
        let expected = [
            0.0f32, 0.25, 0.5, 1.0, 0.75, 0.125, 0.375, 0.625, 0.875, 0.5, 0.125, 1.0,
        ];
        let source = Arc::new(
            context
                .buffer(
                    std::mem::size_of_val(&expected) as u64,
                    vk::BufferUsageFlags::TRANSFER_SRC,
                )
                .unwrap(),
        );
        source.write_raw(&expected).unwrap();

        let a = Arc::new(GpuBuffer::deferred(12 * 4));
        let b = Arc::new(GpuBuffer::deferred(9 * 4));
        let c = Arc::new(GpuBuffer::deferred(6 * 4));
        assert!(a.raw().is_err());
        assert!(c.offset().is_err());
        let mut unbound = [0.0f32; 6];
        assert!(c.read_f32(&mut unbound).is_err());

        let mut graph = ComputeGraph::new(&context, 3).unwrap();
        graph.copy(&source, &a, 12 * 4).unwrap();
        graph.copy(&a, &b, 9 * 4).unwrap();
        graph.copy(&b, &c, 6 * 4).unwrap();

        let plan = DeferredPlan::new(&graph.operations).unwrap();
        assert_eq!(plan.slots.len(), 2, "A and C share one physical slot");
        assert_eq!(plan.uses[0].first, 0);
        assert_eq!(plan.uses[0].last, 1);
        assert_eq!(plan.uses[1].first, 1);
        assert_eq!(plan.uses[1].last, 2);
        assert_eq!(plan.uses[2].first, 2);
        assert_eq!(plan.uses[2].last, 2);
        assert_eq!(plan.uses[0].slot, plan.uses[2].slot);
        assert_ne!(plan.uses[0].slot, plan.uses[1].slot);
        assert_ne!(plan.uses[1].slot, plan.uses[2].slot);

        let report = graph.finish().unwrap();
        assert_eq!(report.frame_submissions, 1);
        assert_eq!(report.operations, 3);
        assert_eq!(report.dispatches, 0);
        assert_eq!(report.copies, 3);
        assert_eq!(a.raw().unwrap(), c.raw().unwrap());
        assert_ne!(a.raw().unwrap(), b.raw().unwrap());
        // In particular, a last-read source and a new destination in operation 2
        // must not alias: last == first is not a reusable range.
        assert_ne!(b.raw().unwrap(), c.raw().unwrap());
        assert_eq!(a.offset().unwrap(), 0);
        assert_eq!(b.offset().unwrap(), 0);
        assert_eq!(c.offset().unwrap(), 0);
        assert_eq!(c.size, 6 * 4, "logical range must not use slot capacity");

        let mut actual = [0.0f32; 6];
        c.read_f32(&mut actual).unwrap();
        assert_eq!(actual, expected[..6]);

        // A/C share one Arc-backed owner, B owns another. Dropping every view
        // must still unmap/destroy/free each physical allocation exactly once.
        drop(a);
        drop(b);
        drop(c);
    }

    #[test]
    fn deferred_dispatch_uses_assigned_backing_and_preserves_rgb() {
        let Some(context) = GpuContext::new() else {
            return;
        };
        let size = 2usize;
        let mut data = Vec::new();
        for b in 0..size {
            for g in 0..size {
                for r in 0..size {
                    data.extend([r as f32, g as f32, b as f32]);
                }
            }
        }
        let lut = BakedLut {
            size,
            domain: LutDomain::linear([0.0; 3], [1.0; 3]),
            data,
        };
        let lut_buffer = Arc::new(
            context
                .buffer(lut.bytes() as u64, vk::BufferUsageFlags::STORAGE_BUFFER)
                .unwrap(),
        );
        lut_buffer.write_raw(&lut.data).unwrap();
        let uniform = Arc::new(
            context
                .buffer(
                    std::mem::size_of::<crate::context::GpuParams>() as u64,
                    vk::BufferUsageFlags::UNIFORM_BUFFER,
                )
                .unwrap(),
        );
        uniform.write(&gpu_params(&lut, 2, 1)).unwrap();
        let expected = [0.0, 0.25, 0.5, 1.0, 0.75, 0.125];
        let source = Arc::new(
            context
                .buffer(6 * 4, vk::BufferUsageFlags::TRANSFER_SRC)
                .unwrap(),
        );
        source.write_raw(&expected).unwrap();
        let input = Arc::new(GpuBuffer::deferred(6 * 4));
        let middle = Arc::new(GpuBuffer::deferred(6 * 4));
        let output = Arc::new(GpuBuffer::deferred(6 * 4));

        let mut graph = ComputeGraph::new(&context, 3).unwrap();
        graph.copy(&source, &input, 6 * 4).unwrap();
        graph
            .dispatch(
                context.kernel().unwrap(),
                &[&uniform, &input, &lut_buffer, &middle],
                2,
                1,
            )
            .unwrap();
        graph.copy(&middle, &output, 6 * 4).unwrap();
        let report = graph.finish().unwrap();
        assert_eq!(report.frame_submissions, 1);
        assert_eq!(report.dispatches, 1);
        assert_eq!(report.copies, 2);
        assert_eq!(input.raw().unwrap(), output.raw().unwrap());
        assert_ne!(middle.raw().unwrap(), output.raw().unwrap());

        let mut actual = [0.0f32; 6];
        output.read_f32(&mut actual).unwrap();
        assert_eq!(actual, expected);
    }

    #[test]
    fn completed_deferred_result_can_cross_a_phase_without_joining_the_next_lifetime_plan() {
        let Some(context) = GpuContext::new() else {
            eprintln!("no Vulkan 1.1 compute adapter; skipping deferred phase test");
            return;
        };
        let expected = [1.0f32, 2.0, 3.0, 4.0];
        let source = Arc::new(
            context
                .buffer(4 * 4, vk::BufferUsageFlags::TRANSFER_SRC)
                .unwrap(),
        );
        source.write_raw(&expected).unwrap();
        let persistent = Arc::new(GpuBuffer::deferred(4 * 4));
        let mut first_phase = ComputeGraph::new(&context, 1).unwrap();
        first_phase.copy(&source, &persistent, 4 * 4).unwrap();
        first_phase.finish().unwrap();
        persistent.mark_persistent().unwrap();

        let output = Arc::new(GpuBuffer::deferred(4 * 4));
        let mut second_phase = ComputeGraph::new(&context, 1).unwrap();
        second_phase.copy(&persistent, &output, 4 * 4).unwrap();
        let plan = DeferredPlan::new(&second_phase.operations).unwrap();
        assert_eq!(
            plan.uses.len(),
            1,
            "the completed phase input must not be rebound or aliased"
        );
        assert!(Arc::ptr_eq(&plan.uses[0].buffer, &output));
        second_phase.finish().unwrap();

        let mut actual = [0.0f32; 4];
        output.read_f32(&mut actual).unwrap();
        assert_eq!(actual, expected);
    }

    #[test]
    fn nan_initialization_makes_unwritten_output_detectable() {
        let Some(context) = GpuContext::new() else {
            return;
        };
        let output = Arc::new(GpuBuffer::deferred(4 * 4));
        let mut graph = ComputeGraph::new(&context, 1).unwrap();
        graph.fill_nan(&output).unwrap();
        let report = graph.finish().unwrap();
        assert_eq!(report.operations, 1);
        assert_eq!(report.fills, 1);
        assert_eq!(report.dispatches, 0);
        assert_eq!(report.copies, 0);
        let mut samples = [0.0f32; 4];
        output.read_f32(&mut samples).unwrap();
        assert!(samples
            .into_iter()
            .all(|sample| { sample.is_nan() && sample.to_bits() == 0x7fc0_0000 }));
    }

    #[test]
    fn deferred_plan_rejects_whole_arena_before_exceeding_live_budget() {
        const CHILD: &str = "SPEKTRAFILM_GPU_ISOLATE_DEFERRED_PLAN_BUDGET";
        if !crate::test_support::isolate(
            "graph::tests::deferred_plan_rejects_whole_arena_before_exceeding_live_budget",
            CHILD,
        ) {
            return;
        }
        run_deferred_plan_budget_check();
    }

    fn run_deferred_plan_budget_check() {
        let baseline = GpuContext::allocation_stats().live_bytes;
        let source_bytes = 12 * 4;
        let first_slot = 12 * 4;
        let Some(context) = GpuContext::with_options(&crate::context::GpuContextOptions {
            // The eager source plus A's slot fit, but concurrent A and B do not.
            max_live_bytes: baseline + source_bytes + first_slot,
            ..crate::context::GpuContextOptions::default()
        }) else {
            return;
        };
        let source = Arc::new(
            context
                .buffer(source_bytes, vk::BufferUsageFlags::TRANSFER_SRC)
                .unwrap(),
        );
        let a = Arc::new(GpuBuffer::deferred(12 * 4));
        let b = Arc::new(GpuBuffer::deferred(9 * 4));
        let c = Arc::new(GpuBuffer::deferred(6 * 4));
        let mut graph = ComputeGraph::new(&context, 3).unwrap();
        graph.copy(&source, &a, 12 * 4).unwrap();
        graph.copy(&a, &b, 9 * 4).unwrap();
        graph.copy(&b, &c, 6 * 4).unwrap();
        let plan = DeferredPlan::new(&graph.operations).unwrap();
        assert_eq!(plan.slots.len(), 2);
        assert_eq!(plan.slots[0].size + plan.slots[1].size, 12 * 4 + 9 * 4);

        let error = graph.finish().unwrap_err();
        assert!(error.to_string().contains("mapped-buffer guard"), "{error}");
        assert!(!a.is_bound());
        assert!(!b.is_bound());
        assert!(!c.is_bound());
        assert!(a.raw().is_err());
    }

    #[test]
    fn cancelled_deferred_graph_has_no_physical_allocation() {
        const CHILD: &str = "SPEKTRAFILM_GPU_ISOLATE_CANCELLED_DEFERRED_GRAPH";
        if !crate::test_support::isolate(
            "graph::tests::cancelled_deferred_graph_has_no_physical_allocation",
            CHILD,
        ) {
            return;
        }
        run_cancelled_deferred_graph_check();
    }

    fn run_cancelled_deferred_graph_check() {
        let Some(context) = GpuContext::new() else {
            return;
        };
        let before = GpuContext::allocation_stats();
        let source = Arc::new(GpuBuffer::deferred(6 * 4));
        let destination = Arc::new(GpuBuffer::deferred(6 * 4));
        let mut graph = ComputeGraph::new(&context, 1).unwrap();
        graph.copy(&source, &destination, 6 * 4).unwrap();
        drop(graph);
        let after = GpuContext::allocation_stats();
        assert_eq!(before.total_allocated_bytes, after.total_allocated_bytes);
        assert!(!source.is_bound());
        assert!(!destination.is_bound());
    }

    #[test]
    fn capacity_is_checked_before_descriptor_allocation() {
        let Some(context) = GpuContext::new() else {
            return;
        };
        let mut graph = ComputeGraph::new(&context, 1).unwrap();
        assert!(graph.reserve_operation().is_ok());
        let source = Arc::new(GpuBuffer::deferred(4));
        let destination = Arc::new(GpuBuffer::deferred(4));
        graph.copy(&source, &destination, 4).unwrap();
        assert!(graph.reserve_operation().is_err());
    }
}
