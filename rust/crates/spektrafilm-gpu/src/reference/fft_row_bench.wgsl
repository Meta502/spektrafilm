// Isolated profiling scaffold: fused workgroup-shared Stockham line transform.
// Not declared by the production module graph and not used as a fallback.
//
// One 256-invocation workgroup owns one complete row or column. Each axis owns
// two 2048-complex workgroup arrays (32768 bytes total); host preflight rejects
// any device/line for which those fixed resources or dispatch counts are illegal.

struct FftParams {
    // FFT width/height, unused half-span slot, global source side.
    fft: vec4<u32>,
    // Must be OP_FFT, inverse sign, rows/columns, reserved/direct control.
    control: vec4<u32>,
    // Reserved table offset, number of Stockham stages, reserved slots.
    index: vec4<u32>,
};

@group(0) @binding(0) var<uniform> params: FftParams;
@group(0) @binding(1) var<storage, read> input: array<vec2<f32>>;
@group(0) @binding(2) var<storage, read_write> signal_a: array<vec2<f32>>;
@group(0) @binding(3) var<storage, read_write> signal_b: array<vec2<f32>>;
@group(0) @binding(4) var<storage, read_write> unused_twiddles: array<vec2<f32>>;

var<workgroup> row_a: array<vec2<f32>, 2048>;
var<workgroup> row_b: array<vec2<f32>, 2048>;

const OP_FFT: u32 = 1u;
const PI: f32 = 3.14159265358979323846;
const ROW_THREADS: u32 = 256u;

fn load_global(which: u32, index: u32) -> vec2<f32> {
    if (which == 0u) {
        return signal_a[index];
    }
    return signal_b[index];
}

fn store_global(which: u32, index: u32, value: vec2<f32>) {
    if (which == 0u) {
        signal_a[index] = value;
    } else {
        signal_b[index] = value;
    }
}

fn load_shared(which: u32, index: u32) -> vec2<f32> {
    if (which == 0u) {
        return row_a[index];
    }
    return row_b[index];
}

fn store_shared(which: u32, index: u32, value: vec2<f32>) {
    if (which == 0u) {
        row_a[index] = value;
    } else {
        row_b[index] = value;
    }
}

fn complex_multiply(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    return vec2<f32>(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}

fn global_index(rows: bool, line: u32, local: u32) -> u32 {
    if (rows) {
        return line * params.fft.x + local;
    }
    return line + local * params.fft.x;
}

@compute @workgroup_size(256, 1, 1)
fn main(
    @builtin(local_invocation_index) lane: u32,
    @builtin(workgroup_id) workgroup: vec3<u32>,
) {
    // These conditions are uniform across the workgroup, so every surviving
    // invocation reaches every workgroupBarrier below.
    if (params.control.x != OP_FFT) {
        return;
    }
    let rows = params.control.z != 0u;
    let n = select(params.fft.y, params.fft.x, rows);
    let line_count = select(params.fft.x, params.fft.y, rows);
    let line = workgroup.x;
    if (n < 2u || n > 2048u || line >= line_count) {
        return;
    }
    let thread = lane;
    let source_side = params.fft.w;

    // Preserve the global kernel's natural plane order at both axis boundaries.
    for (var local = thread; local < n; local += ROW_THREADS) {
        row_a[local] = load_global(source_side, global_index(rows, line, local));
    }
    workgroupBarrier();

    var which = 0u;
    let stages = params.index.y;
    for (var stage = 0u; stage < stages; stage += 1u) {
        // Identical Stockham half-span/block/j/k arithmetic and bit-scattered
        // a/b/sum/difference indices to the validated global implementation.
        let half_span = (n / 2u) >> stage;
        let block = n / (2u * half_span);
        for (var butterfly = thread; butterfly < n / 2u; butterfly += ROW_THREADS) {
            let j = butterfly / block;
            let k = butterfly % block;
            let a_local = k + block * j;
            let b_local = k + block * (j + half_span);
            let sum_local = k + 2u * block * j;
            let difference_local = k + block * (2u * j + 1u);
            let a = load_shared(which, a_local);
            let b = load_shared(which, b_local);
            let sign = select(-1.0, 1.0, params.control.y != 0u);
            let angle = sign * PI * f32(j) / f32(half_span);
            let twiddle = vec2<f32>(cos(angle), sin(angle));
            let sum = a + b;
            let difference = complex_multiply(a - b, twiddle);
            let destination = which ^ 1u;
            store_shared(destination, sum_local, sum);
            store_shared(destination, difference_local, difference);
        }
        // No grid-wide synchronization exists or is needed: only this workgroup
        // accesses its two private line arrays. Real barriers separate stages.
        workgroupBarrier();
        which ^= 1u;
    }

    let destination_side = source_side ^ (stages & 1u);
    for (var local = thread; local < n; local += ROW_THREADS) {
        store_global(
            destination_side,
            global_index(rows, line, local),
            load_shared(which, local),
        );
    }
}
