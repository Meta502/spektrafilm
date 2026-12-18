fn absolute_pixel(
    workgroup: vec3<u32>,
    local: vec3<u32>,
    origin: vec2<u32>,
) -> vec2<u32> {
    return workgroup.xy * vec2<u32>(8u, 8u) + local.xy + origin;
}

fn tile_limit(
    width: u32,
    height: u32,
    extent_x1: u32,
    extent_y1: u32,
) -> vec2<u32> {
    let limit_x = select(min(width, extent_x1), width, extent_x1 == 0u);
    let limit_y = select(min(height, extent_y1), height, extent_y1 == 0u);
    return vec2<u32>(limit_x, limit_y);
}

fn local_pixel(
    absolute: vec2<u32>,
    storage_origin: vec2<u32>,
) -> vec2<u32> {
    return absolute - storage_origin;
}
