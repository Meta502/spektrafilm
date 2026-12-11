// Workgroup-local sum/max reduction. Partial results stay on the device and can
// be consumed by another dispatch instead of being downloaded to the host.

struct ReduceParams {
    count: u32,
    operation: u32, // 0 compensated sum, 1 maximum
    _pad0: u32,
    _pad1: u32,
};

@group(0) @binding(0) var<uniform> params: ReduceParams;
@group(0) @binding(1) var<storage, read> input_values: array<f32>;
@group(0) @binding(2) var<storage, read_write> partial_values: array<f32>;

fn initial_value(index: u32) -> Ds {
    if (index >= params.count) {
        if (params.operation == 1u) {
            return Ds(-3.402823466e38, 0.0);
        }
        return Ds(0.0, 0.0);
    }
    return Ds(input_values[index], 0.0);
}

fn accumulate(a: Ds, b: Ds) -> Ds {
    if (params.operation == 1u) {
        return Ds(max(a.hi, b.hi), 0.0);
    }
    return ds_add(a, b);
}

@compute @workgroup_size(64, 1, 1)
fn main(
    @builtin(workgroup_id) workgroup: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>,
    @builtin(local_invocation_index) thread_index: u32,
) {
    ds_thread_index = thread_index;
    if (workgroup.x != 0u || local_id.x != 0u) {
        return;
    }
    var value = initial_value(0u);
    for (var index = 1u; index < params.count; index += 1u) {
        value = accumulate(value, initial_value(index));
    }
    partial_values[0] = value.hi;
    partial_values[1] = value.lo;
}
