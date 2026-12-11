//! Throwaway prototype: linear-RGB mip resize for hybrid camera diffusion.
//!
//! This is deliberately not a production live-viewfinder replacement. It measures
//! a coarse spatial operator at its existing unified-pipeline position. The image
//! is never cached or read back independently; minification and reconstruction
//! are ordinary dispatches in the frame's sole graph submission.

use std::sync::Arc;

use ash::vk;
use spektrafilm::error::{Error, Result};

use crate::context::{GpuBuffer, GpuContext, Kernel};
use crate::graph::ComputeGraph;

pub(super) const HYBRID_MIP_SHADER: &str = include_str!("hybrid_mip.wgsl");

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum MipDirection {
    Minify,
    Reconstruct,
}

#[repr(C)]
#[derive(Clone, Copy, Default, bytemuck::Pod, bytemuck::Zeroable)]
struct MipParams {
    source: [u32; 4],
    destination: [u32; 4],
    direction: [u32; 4],
}

#[allow(clippy::too_many_arguments)] // Mirrors graph, two images, sizes, and interpolation direction.
pub(super) fn record_mip_resize(
    context: &GpuContext,
    graph: &mut ComputeGraph<'_>,
    kernel: &Kernel,
    source: &Arc<GpuBuffer>,
    destination: &Arc<GpuBuffer>,
    source_size: (usize, usize),
    destination_size: (usize, usize),
    direction: MipDirection,
) -> Result<()> {
    let (source_w, source_h) = source_size;
    let (dest_w, dest_h) = destination_size;
    if source_w == 0 || source_h == 0 || dest_w == 0 || dest_h == 0 {
        return Err(Error::InvalidParameter(
            "hybrid mip dimensions must be nonzero".to_string(),
        ));
    }
    let source_values = source_w
        .checked_mul(source_h)
        .and_then(|value| value.checked_mul(3))
        .ok_or_else(|| Error::Unsupported("hybrid mip source size overflow".to_string()))?;
    let destination_values = dest_w
        .checked_mul(dest_h)
        .and_then(|value| value.checked_mul(3))
        .ok_or_else(|| Error::Unsupported("hybrid mip destination size overflow".to_string()))?;
    let source_bytes = source_values
        .checked_mul(std::mem::size_of::<f32>())
        .ok_or_else(|| Error::Unsupported("hybrid mip source bytes overflow".to_string()))?
        as u64;
    let destination_bytes = destination_values
        .checked_mul(std::mem::size_of::<f32>())
        .ok_or_else(|| Error::Unsupported("hybrid mip destination bytes overflow".to_string()))?
        as u64;
    if source.size < source_bytes || destination.size < destination_bytes {
        return Err(Error::InvalidParameter(format!(
            "hybrid mip buffer is too small: source {}/{} destination {}/{}",
            source.size, source_bytes, destination.size, destination_bytes
        )));
    }
    if source.size > (u32::MAX as u64) || destination.size > (u32::MAX as u64) {
        return Err(Error::Unsupported(
            "hybrid mip buffers exceed shader u32 indexing".to_string(),
        ));
    }
    let params = Arc::new(context.buffer(
        std::mem::size_of::<MipParams>() as u64,
        vk::BufferUsageFlags::UNIFORM_BUFFER,
    )?);
    params.write(&MipParams {
        source: [source_w as u32, source_h as u32, 0, 0],
        destination: [dest_w as u32, dest_h as u32, 0, 0],
        direction: [u32::from(direction == MipDirection::Minify), 0, 0, 0],
    })?;
    graph.dispatch(kernel, &[&params, source, destination], dest_w, dest_h)
}
