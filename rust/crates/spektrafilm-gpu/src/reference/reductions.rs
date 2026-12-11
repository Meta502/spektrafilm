// Independent device-only reduction primitives for future global statistics.

use super::*;

const REDUCE_SHADER: &str = concat!(
    include_str!("numeric.wgsl"),
    "\n",
    include_str!("reduce.wgsl")
);

#[repr(C)]
#[derive(Clone, Copy, Default, bytemuck::Pod, bytemuck::Zeroable)]
struct ReduceParams {
    count: u32,
    operation: u32,
    _pad0: u32,
    _pad1: u32,
}

fn reduce_once(context: &GpuContext, kernel: &Kernel, operation: u32, values: &[f32]) -> Vec<f32> {
    let count = values.len();
    let input = storage(context, values);
    let params = params(
        context,
        &ReduceParams {
            count: count as u32,
            operation,
            ..ReduceParams::default()
        },
    );
    let groups = count.max(1).div_ceil(64);
    let output = std::sync::Arc::new(
        context
            .buffer(
                (groups * 2 * 4) as u64,
                vk::BufferUsageFlags::STORAGE_BUFFER,
            )
            .unwrap(),
    );
    let mut graph = ComputeGraph::new(context, 1).unwrap();
    graph
        .dispatch(kernel, &[&params, &input, &output], groups, 1)
        .unwrap();
    graph.finish().unwrap();
    let mut result = vec![0.0f32; groups * 2];
    output.read_f32(&mut result).unwrap();
    result
}

#[test]
fn reduction_shader_compiles_for_vulkan_11() {
    let words = crate::context::compile_vulkan_11(REDUCE_SHADER, "reduction").unwrap();
    assert_eq!(words[0], 0x0723_0203);
    assert_eq!(words[1] & 0xffff_0000, 0x0001_0000);
    assert_eq!((words[1] >> 8) & 0xff, 3);
}

#[test]
fn compensated_sum_covers_multiple_workgroups_and_non_power_of_two_sizes() {
    let Some(context) = GpuContext::new() else {
        eprintln!("no Vulkan 1.1 compute adapter; skipping reduction test");
        return;
    };
    let kernel = Kernel::new_conforming(&context, "reference-reduction", REDUCE_SHADER, 3).unwrap();
    for count in [1usize, 63, 64, 127, 1029] {
        let values: Vec<f32> = (0..count)
            .map(|index| (index % 19) as f32 * 0.125 - 0.75 + index as f32 * 0.001)
            .collect();
        let expected: f64 = values.iter().map(|value| *value as f64).sum();
        let partial = reduce_once(&context, &kernel, 0, &values);
        let actual: f64 = partial
            .as_chunks::<2>()
            .0
            .iter()
            .map(|pair| pair[0] as f64 + pair[1] as f64)
            .sum();
        assert!(
            (actual - expected).abs() <= 2e-6 * expected.abs().max(1.0),
            "count {count}: expected {expected}, got {actual}"
        );
    }
}

#[test]
fn reduction_max_consumes_partial_result_without_host_scalar_sync() {
    let Some(context) = GpuContext::new() else {
        eprintln!("no Vulkan 1.1 compute adapter; skipping max test");
        return;
    };
    let kernel = Kernel::new_conforming(&context, "reference-reduction", REDUCE_SHADER, 3).unwrap();
    let mut values = vec![-50.0f32; 1029];
    values[1024] = 1234.5;
    let partial = reduce_once(&context, &kernel, 1, &values);
    let actual = reduce_once(&context, &kernel, 1, &partial);
    assert_eq!(actual, [1234.5, 0.0]);
}
