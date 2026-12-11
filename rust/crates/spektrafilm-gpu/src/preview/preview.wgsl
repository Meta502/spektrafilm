struct PreviewParams {
    transform: mat4x4<f32>,
    lut_size: u32,
    flags: u32,
    shaper_max: f32,
    shaper_pivot: f32,
    // Retained for ABI compatibility with the original preview setter. The
    // validated preview does not add an unrelated display-space halation.
    halation: f32,
    // Capture-derived live-look exposure calibration, in linear-light EV.
    exposure_ev: f32,
    _padding: vec2<f32>,
};

@group(0) @binding(0) var camera_texture: texture_2d<f32>;
@group(0) @binding(1) var camera_sampler: sampler;
@group(0) @binding(2) var<uniform> params: PreviewParams;
@group(0) @binding(3) var<storage, read> look_lut: array<f32>;

const LOOK_ENABLED: u32 = 1u;
const OUTPUT_SRGB: u32 = 2u;

struct VertexOutput {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vertex_index: u32) -> VertexOutput {
    var positions = array<vec2<f32>, 6>(
        vec2<f32>(-1.0, -1.0), vec2<f32>(1.0, -1.0), vec2<f32>(-1.0, 1.0),
        vec2<f32>(-1.0, 1.0), vec2<f32>(1.0, -1.0), vec2<f32>(1.0, 1.0),
    );
    var texcoords = array<vec2<f32>, 6>(
        vec2<f32>(0.0, 1.0), vec2<f32>(1.0, 1.0), vec2<f32>(0.0, 0.0),
        vec2<f32>(0.0, 0.0), vec2<f32>(1.0, 1.0), vec2<f32>(1.0, 0.0),
    );
    let transformed = params.transform * vec4<f32>(texcoords[vertex_index], 0.0, 1.0);
    var output: VertexOutput;
    let position = positions[vertex_index];
    // Naga's Vulkan backend already applies ADJUST_COORDINATE_SPACE to Y.
    // A second, explicit flip here would vertically invert the camera image.
    output.position = vec4<f32>(position, 0.0, 1.0);
    output.uv = transformed.xy / transformed.w;
    return output;
}

fn srgb_to_linear(value: f32) -> f32 {
    if value <= 0.04045 {
        return value / 12.92;
    }
    return pow((value + 0.055) / 1.055, 2.4);
}

fn srgb_to_linear3(value: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(
        srgb_to_linear(value.r),
        srgb_to_linear(value.g),
        srgb_to_linear(value.b),
    );
}

fn shape(value: f32) -> f32 {
    return clamp(
        log(1.0 + max(value, 0.0) / params.shaper_pivot)
            / log(1.0 + params.shaper_max / params.shaper_pivot),
        0.0,
        1.0,
    );
}

fn lut_texel(offset: vec3<u32>) -> vec3<f32> {
    let n = params.lut_size;
    let index = (offset.z * n * n + offset.y * n + offset.x) * 3u;
    return vec3<f32>(look_lut[index], look_lut[index + 1u], look_lut[index + 2u]);
}

fn sample_look(linear_rgb: vec3<f32>) -> vec3<f32> {
    let last = params.lut_size - 1u;
    let shaped = vec3<f32>(
        shape(linear_rgb.r),
        shape(linear_rgb.g),
        shape(linear_rgb.b),
    );
    let p = min(shaped * f32(last), vec3<f32>(f32(last)));
    let base = min(vec3<u32>(floor(p)), vec3<u32>(last - 1u));
    let f = p - vec3<f32>(base);
    let one = vec3<u32>(1u);
    let c000 = lut_texel(base);
    let c100 = lut_texel(base + vec3<u32>(1u, 0u, 0u));
    let c010 = lut_texel(base + vec3<u32>(0u, 1u, 0u));
    let c110 = lut_texel(base + vec3<u32>(1u, 1u, 0u));
    let c001 = lut_texel(base + vec3<u32>(0u, 0u, 1u));
    let c101 = lut_texel(base + vec3<u32>(1u, 0u, 1u));
    let c011 = lut_texel(base + vec3<u32>(0u, 1u, 1u));
    let c111 = lut_texel(base + one);
    if f.r > f.g {
        if f.g > f.b {
            return c000 * (1.0 - f.r) + c100 * (f.r - f.g)
                + c110 * (f.g - f.b) + c111 * f.b;
        }
        if f.r > f.b {
            return c000 * (1.0 - f.r) + c100 * (f.r - f.b)
                + c101 * (f.b - f.g) + c111 * f.g;
        }
        return c000 * (1.0 - f.b) + c001 * (f.b - f.r)
            + c101 * (f.r - f.g) + c111 * f.g;
    }
    if f.b > f.g {
        return c000 * (1.0 - f.b) + c001 * (f.b - f.g)
            + c011 * (f.g - f.r) + c111 * f.r;
    }
    if f.b > f.r {
        return c000 * (1.0 - f.g) + c010 * (f.g - f.b)
            + c011 * (f.b - f.r) + c111 * f.r;
    }
    return c000 * (1.0 - f.g) + c010 * (f.g - f.r)
        + c110 * (f.r - f.b) + c111 * f.b;
}

@fragment
fn fs_main(input: VertexOutput) -> @location(0) vec4<f32> {
    let uv = clamp(input.uv, vec2<f32>(0.0), vec2<f32>(1.0));
    var colour = textureSample(camera_texture, camera_sampler, uv).rgb;
    if (params.flags & LOOK_ENABLED) != 0u {
        let camera_linear = srgb_to_linear3(clamp(colour, vec3<f32>(0.0), vec3<f32>(1.0)));
        colour = sample_look(camera_linear * exp2(params.exposure_ev));
    }
    colour = clamp(colour, vec3<f32>(0.0), vec3<f32>(1.0));
    if (params.flags & OUTPUT_SRGB) != 0u {
        colour = srgb_to_linear3(colour);
    }
    return vec4<f32>(colour, 1.0);
}
