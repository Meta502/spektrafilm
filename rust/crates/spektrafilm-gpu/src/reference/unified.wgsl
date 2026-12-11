// Small pointwise links in the unified reference stage graph. These operations
// are deliberately separate where the reference crosses a linear/log boundary:
// spatial exposure kernels belong between, not after, the logarithm.

struct UnifiedPointParams {
    width: u32,
    height: u32,
    operation: u32,
    flags: u32,
    value: vec4<f32>,
    grade: vec4<f32>,
    luminance_weights: vec4<f32>,
};

@group(0) @binding(0) var<uniform> unified_params: UnifiedPointParams;
@group(0) @binding(1) var<storage, read> unified_input_a: array<f32>;
@group(0) @binding(2) var<storage, read> unified_input_b: array<f32>;
@group(0) @binding(3) var<storage, read_write> unified_output: array<f32>;

const UNIFIED_COPY: u32 = 0u;
const UNIFIED_SCALE: u32 = 1u;
const UNIFIED_LOG10: u32 = 2u;
const UNIFIED_EXP10: u32 = 3u;
const UNIFIED_UNSHARP: u32 = 4u;
const UNIFIED_GRADE: u32 = 5u;
const UNIFIED_PACK_OUTPUT: u32 = 6u;
const UNIFIED_LN10: f32 = 2.302585092994046;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= unified_params.width || gid.y >= unified_params.height) {
        return;
    }
    let base = (gid.y * unified_params.width + gid.x) * 3u;
    var rgb = vec3<f32>(
        unified_input_a[base],
        unified_input_a[base + 1u],
        unified_input_a[base + 2u],
    );
    if (unified_params.operation == UNIFIED_COPY) {
        // Exact transport copy.
    } else if (unified_params.operation == UNIFIED_SCALE) {
        rgb *= unified_params.value.x;
    } else if (unified_params.operation == UNIFIED_LOG10) {
        rgb = log(max(rgb, vec3<f32>(0.0)) + vec3<f32>(1e-10)) / UNIFIED_LN10;
    } else if (unified_params.operation == UNIFIED_EXP10) {
        rgb = exp(rgb * UNIFIED_LN10);
    } else if (unified_params.operation == UNIFIED_UNSHARP) {
        let blurred = vec3<f32>(
            unified_input_b[base],
            unified_input_b[base + 1u],
            unified_input_b[base + 2u],
        );
        rgb += unified_params.value.x * (rgb - blurred);
    } else if (unified_params.operation == UNIFIED_GRADE) {
        if ((unified_params.flags & 1u) != 0u) {
            let id = bitcast<u32>(unified_params.grade.w);
            rgb = vec3<f32>(
                decode_component(rgb.x, id),
                decode_component(rgb.y, id),
                decode_component(rgb.z, id),
            );
        }
        let saturation = unified_params.grade.x;
        if (saturation != 1.0) {
            let luminance = dot(rgb, unified_params.luminance_weights.xyz);
            rgb = max(luminance + saturation * (rgb - vec3<f32>(luminance)), vec3<f32>(0.0));
        }
        let contrast = unified_params.grade.y;
        if (contrast != 1.0) {
            rgb = 0.184 * pow(max(rgb, vec3<f32>(0.0)) / 0.184, vec3<f32>(contrast));
        }
        rgb *= unified_params.grade.z;
    }
    unified_output[base] = rgb.x;
    unified_output[base + 1u] = rgb.y;
    unified_output[base + 2u] = rgb.z;
    if (unified_params.operation == UNIFIED_PACK_OUTPUT
        && gid.x == 0u && gid.y == 0u) {
        // Four device-status words share the final tap's one host readback.
        for (var index = 0u; index < 4u; index += 1u) {
            unified_output[unified_params.width * unified_params.height * 3u + index]
                = unified_input_b[index];
        }
    }
}
