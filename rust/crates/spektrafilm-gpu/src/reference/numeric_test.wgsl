// Differential-test entry point for numeric.wgsl, not a simulation stage.

struct Params {
    width: u32,
    height: u32,
    operation: u32, // 0 add, 1 multiply, 2 divide
    _pad: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> input_values: array<f32>;
@group(0) @binding(2) var<storage, read_write> output_values: array<f32>;

@compute @workgroup_size(8, 8, 1)
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_index) thread_index: u32,
) {
    ds_thread_index = thread_index;
    if (gid.x >= params.width || gid.y >= params.height) {
        return;
    }
    let i = gid.x * 2u;
    let a = ds_value(input_values[i]);
    let b = ds_value(input_values[i + 1u]);
    var result: Ds;
    if (params.operation == 0u) {
        result = ds_add(a, b);
    } else if (params.operation == 1u) {
        result = ds_mul(a, b);
    } else {
        result = ds_div(a, b);
    }
    output_values[i] = result.hi;
    output_values[i + 1u] = result.lo;
}
