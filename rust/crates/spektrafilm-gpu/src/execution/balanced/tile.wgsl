fn absolute_pixel(
    workgroup: vec3<u32>,
    local: vec3<u32>,
    origin: vec2<u32>,
) -> vec2<u32> {
    return workgroup.xy * vec2<u32>(8u, 8u) + local.xy + origin;
}
