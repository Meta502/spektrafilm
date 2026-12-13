//! GPU-resident multi-pass direct Vulkan 1.1 pipeline.
//!
//! Pointwise stages are baked into LUTs by the reference pipeline. This module
//! holds intermediate images in Vulkan buffers and runs every remaining effect
//! as a WGSL/SPIR-V compute pass. All shader parameters and data inputs are
//! explicit WGSL uniform/storage bindings.

use std::sync::Arc;

use ash::vk;
use spektrafilm::error::{Error, Result};

use crate::bake::BakedLut;
use crate::context::{gpu_params, GpuBuffer, GpuContext, Kernel};
use crate::graph::ComputeGraph;

const MAX_BLUR_RADIUS: u32 = 160;

pub(crate) struct EffectsKernels {
    pub(crate) blur: Kernel,
    pub(crate) combine: Kernel,
    pub(crate) grain: Kernel,
    pub(crate) glare: Kernel,
    pub(crate) micro: Kernel,
    pub(crate) micro_apply: Kernel,
}

impl EffectsKernels {
    pub(crate) fn new(context: &GpuContext) -> Result<Self> {
        Ok(Self {
            blur: Kernel::new(context, "spektrafilm-blur", include_str!("blur.wgsl"), 4)?,
            combine: Kernel::new(
                context,
                "spektrafilm-combine",
                include_str!("combine.wgsl"),
                6,
            )?,
            grain: Kernel::new(context, "spektrafilm-grain", include_str!("grain.wgsl"), 3)?,
            glare: Kernel::new(context, "spektrafilm-glare", include_str!("glare.wgsl"), 2)?,
            micro: Kernel::new(context, "spektrafilm-micro", include_str!("micro.wgsl"), 2)?,
            micro_apply: Kernel::new(
                context,
                "spektrafilm-micro-apply",
                include_str!("micro_apply.wgsl"),
                4,
            )?,
        })
    }
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct BlurParams {
    width: u32,
    height: u32,
    radius: u32,
    direction: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct CombineParams {
    width: u32,
    height: u32,
    _pad0: u32,
    _pad1: u32,
    c0: [f32; 4],
    c1: [f32; 4],
    c2: [f32; 4],
    c3: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct GrainParams {
    width: u32,
    height: u32,
    seed: u32,
    n_sub_layers: u32,
    pixel_area: f32,
    particle_area: f32,
    _pad0: f32,
    _pad1: f32,
    density_min: [f32; 4],
    density_max: [f32; 4],
    particle_scale: [f32; 4],
    grain_uniformity: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct GlareParams {
    width: u32,
    height: u32,
    seed: u32,
    _pad0: u32,
    percent: f32,
    roughness: f32,
    _pad1: f32,
    _pad2: f32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct MicroParams {
    width: u32,
    height: u32,
    seed: u32,
    _pad0: u32,
    micro_variance: f32,
    micro_log_sigma: f32,
    micro_inv_std: f32,
    pixel_size_um: f32,
    band_amp0: f32,
    band_amp1: f32,
    band_cell0: f32,
    band_cell1: f32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct MicroApplyParams {
    width: u32,
    height: u32,
    _pad0: u32,
    _pad1: u32,
    density_min: [f32; 4],
}

/// Parameters for one GPU grain application.
#[derive(Clone, Copy, Debug)]
pub struct GrainGpuParams {
    pub seed: u64,
    pub pixel_area: f32,
    pub particle_area: f32,
    pub n_sub_layers: u32,
    pub density_min: [f32; 3],
    pub density_max: [f32; 3],
    pub particle_scale: [f32; 3],
    pub grain_uniformity: [f32; 3],
}

/// A set of full-frame RGB buffers and their Vulkan compute kernels.
pub struct GpuPipeline {
    context: Arc<GpuContext>,
    width: usize,
    height: usize,
    buffers: Vec<Arc<GpuBuffer>>,
}

impl GpuPipeline {
    /// Create a pipeline with eight RGB Vulkan buffers. Fails if a full-frame
    /// buffer would exceed the device's storage-buffer binding limit.
    pub fn new(context: Arc<GpuContext>, width: usize, height: usize) -> Result<Self> {
        if width == 0 || height == 0 {
            return Err(Error::InvalidParameter(
                "GPU pipeline image has zero width or height".to_string(),
            ));
        }
        if width > u32::MAX as usize || height > u32::MAX as usize {
            return Err(Error::Unsupported(
                "GPU pipeline dimensions exceed Vulkan shader indexing limits".to_string(),
            ));
        }
        let bytes = (width * height * 3 * 4) as u64;
        if bytes > context.max_buffer_size() {
            return Err(Error::Unsupported(format!(
                "a {width}x{height} RGB buffer needs {bytes} bytes, above the device limit of {}",
                context.max_buffer_size()
            )));
        }
        let mut buffers = Vec::with_capacity(8);
        for _ in 0..8 {
            buffers.push(Arc::new(context.buffer(
                bytes,
                vk::BufferUsageFlags::STORAGE_BUFFER
                    | vk::BufferUsageFlags::TRANSFER_SRC
                    | vk::BufferUsageFlags::TRANSFER_DST,
            )?));
        }
        Ok(Self {
            context,
            width,
            height,
            buffers,
        })
    }

    pub fn width(&self) -> usize {
        self.width
    }

    pub fn height(&self) -> usize {
        self.height
    }

    pub fn buffer_count(&self) -> usize {
        self.buffers.len()
    }

    pub fn upload(&mut self, index: usize, data: &[f32]) -> Result<()> {
        let expected = self.width * self.height * 3;
        if data.len() != expected {
            return Err(Error::InvalidParameter(format!(
                "GPU upload has {} values, expected {expected}",
                data.len()
            )));
        }
        self.buffer(index)?.write_raw(data)
    }

    pub fn download(&self, index: usize) -> Result<Vec<f32>> {
        let mut result = vec![0.0f32; self.width * self.height * 3];
        self.buffer(index)?.read_f32(&mut result)?;
        Ok(result)
    }

    pub fn copy(&self, src: usize, dst: usize) -> Result<()> {
        let mut graph = ComputeGraph::new(&self.context, 1)?;
        self.record_copy(&mut graph, src, dst)?;
        graph.finish().map(|_| ())
    }

    pub(crate) fn record_copy(
        &self,
        graph: &mut ComputeGraph<'_>,
        src: usize,
        dst: usize,
    ) -> Result<()> {
        if src == dst {
            return Ok(());
        }
        let source = self.buffer(src)?;
        let destination = self.buffer(dst)?;
        let bytes = (self.width * self.height * 3 * 4) as u64;
        graph.copy(source, destination, bytes)
    }

    fn buffer(&self, index: usize) -> Result<&Arc<GpuBuffer>> {
        self.buffers
            .get(index)
            .ok_or_else(|| Error::Internal(format!("GPU buffer index {index} out of range")))
    }

    fn params(&self, size: u64) -> Result<GpuBuffer> {
        self.context.buffer(
            size,
            vk::BufferUsageFlags::UNIFORM_BUFFER | vk::BufferUsageFlags::TRANSFER_DST,
        )
    }

    fn storage(&self, size: u64) -> Result<GpuBuffer> {
        self.context.buffer(
            size,
            vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST,
        )
    }

    /// Apply a baked LUT to a Vulkan buffer.
    pub fn apply_lut(&mut self, src: usize, dst: usize, lut: &BakedLut) -> Result<()> {
        let mut graph = ComputeGraph::new(&self.context, 1)?;
        self.record_apply_lut(&mut graph, src, dst, lut)?;
        graph.finish().map(|_| ())
    }

    pub(crate) fn record_apply_lut(
        &self,
        graph: &mut ComputeGraph<'_>,
        src: usize,
        dst: usize,
        lut: &BakedLut,
    ) -> Result<()> {
        if lut.size < 2 {
            return Err(Error::InvalidParameter(
                "GPU LUT size must be at least 2".to_string(),
            ));
        }
        let lut_buffer = Arc::new(self.storage(lut.bytes() as u64)?);
        lut_buffer.write_raw(&lut.data)?;
        let uniform =
            Arc::new(self.params(std::mem::size_of::<crate::context::GpuParams>() as u64)?);
        uniform.write(&gpu_params(lut, self.width, self.height))?;
        graph.dispatch(
            self.context.kernel()?,
            &[&uniform, self.buffer(src)?, &lut_buffer, self.buffer(dst)?],
            self.width,
            self.height,
        )
    }

    /// Separable Gaussian blur of `src` into `dst`, using `tmp` as scratch.
    pub fn blur(
        &mut self,
        src: usize,
        tmp: usize,
        dst: usize,
        sigma: [f32; 3],
        truncate: f32,
    ) -> Result<()> {
        let mut graph = ComputeGraph::new(&self.context, 2)?;
        self.record_blur(&mut graph, src, tmp, dst, sigma, truncate)?;
        graph.finish().map(|_| ())
    }

    pub(crate) fn record_blur(
        &self,
        graph: &mut ComputeGraph<'_>,
        src: usize,
        tmp: usize,
        dst: usize,
        sigma: [f32; 3],
        truncate: f32,
    ) -> Result<()> {
        let max_sigma = sigma.iter().copied().fold(0.0f32, f32::max).max(0.0);
        let radius = ((max_sigma * truncate.max(1.0)).ceil() as u32).min(MAX_BLUR_RADIUS);
        if radius == 0 {
            return self.record_copy(graph, src, dst);
        }
        let taps = radius as usize + 1;
        let mut weights = vec![0.0f32; 3 * taps];
        for c in 0..3 {
            let s = sigma[c].max(1e-6);
            let mut total = 0.0f64;
            for k in 0..taps {
                let x = k as f64 / s as f64;
                let w = if x <= truncate.max(1.0) as f64 {
                    (-0.5 * x * x).exp()
                } else {
                    0.0
                };
                weights[c * taps + k] = w as f32;
                total += if k == 0 { w } else { 2.0 * w };
            }
            if total > 0.0 {
                for k in 0..taps {
                    weights[c * taps + k] = (weights[c * taps + k] as f64 / total) as f32;
                }
            }
        }
        let weight_buffer = Arc::new(self.storage(std::mem::size_of_val(&weights[..]) as u64)?);
        weight_buffer.write_raw(&weights)?;
        // Params are captured by descriptors at execution time, not recording
        // time. Each direction therefore needs its own immutable buffer.
        let horizontal = Arc::new(self.params(std::mem::size_of::<BlurParams>() as u64)?);
        horizontal.write(&BlurParams {
            width: self.width as u32,
            height: self.height as u32,
            radius,
            direction: 0,
        })?;
        let vertical = Arc::new(self.params(std::mem::size_of::<BlurParams>() as u64)?);
        vertical.write(&BlurParams {
            width: self.width as u32,
            height: self.height as u32,
            radius,
            direction: 1,
        })?;
        let kernels = self.context.effects()?;
        graph.dispatch(
            &kernels.blur,
            &[
                &horizontal,
                self.buffer(src)?,
                &weight_buffer,
                self.buffer(tmp)?,
            ],
            self.width,
            self.height,
        )?;
        graph.dispatch(
            &kernels.blur,
            &[
                &vertical,
                self.buffer(tmp)?,
                &weight_buffer,
                self.buffer(dst)?,
            ],
            self.width,
            self.height,
        )
    }

    /// out = a*c0 + b*c1 + c*c2 + d*c3, per channel.
    pub fn combine(
        &mut self,
        out: usize,
        a: usize,
        b: usize,
        c: usize,
        d: usize,
        coeffs: [[f32; 3]; 4],
    ) -> Result<()> {
        let mut graph = ComputeGraph::new(&self.context, 1)?;
        self.record_combine(&mut graph, out, a, b, c, d, coeffs)?;
        graph.finish().map(|_| ())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn record_combine(
        &self,
        graph: &mut ComputeGraph<'_>,
        out: usize,
        a: usize,
        b: usize,
        c: usize,
        d: usize,
        coeffs: [[f32; 3]; 4],
    ) -> Result<()> {
        let to4 = |v: [f32; 3]| [v[0], v[1], v[2], 0.0];
        let uniform = Arc::new(self.params(std::mem::size_of::<CombineParams>() as u64)?);
        uniform.write(&CombineParams {
            width: self.width as u32,
            height: self.height as u32,
            _pad0: 0,
            _pad1: 0,
            c0: to4(coeffs[0]),
            c1: to4(coeffs[1]),
            c2: to4(coeffs[2]),
            c3: to4(coeffs[3]),
        })?;
        graph.dispatch(
            &self.context.effects()?.combine,
            &[
                &uniform,
                self.buffer(a)?,
                self.buffer(b)?,
                self.buffer(c)?,
                self.buffer(d)?,
                self.buffer(out)?,
            ],
            self.width,
            self.height,
        )
    }

    pub fn grain(&mut self, src: usize, dst: usize, params: &GrainGpuParams) -> Result<()> {
        let mut graph = ComputeGraph::new(&self.context, 1)?;
        self.record_grain(&mut graph, src, dst, params)?;
        graph.finish().map(|_| ())
    }

    pub(crate) fn record_grain(
        &self,
        graph: &mut ComputeGraph<'_>,
        src: usize,
        dst: usize,
        params: &GrainGpuParams,
    ) -> Result<()> {
        let uniform = Arc::new(self.params(std::mem::size_of::<GrainParams>() as u64)?);
        uniform.write(&GrainParams {
            width: self.width as u32,
            height: self.height as u32,
            seed: params.seed as u32,
            n_sub_layers: params.n_sub_layers.max(1),
            pixel_area: params.pixel_area,
            particle_area: params.particle_area,
            _pad0: 0.0,
            _pad1: 0.0,
            density_min: [
                params.density_min[0],
                params.density_min[1],
                params.density_min[2],
                0.0,
            ],
            density_max: [
                params.density_max[0],
                params.density_max[1],
                params.density_max[2],
                0.0,
            ],
            particle_scale: [
                params.particle_scale[0],
                params.particle_scale[1],
                params.particle_scale[2],
                0.0,
            ],
            grain_uniformity: [
                params.grain_uniformity[0],
                params.grain_uniformity[1],
                params.grain_uniformity[2],
                0.0,
            ],
        })?;
        graph.dispatch(
            &self.context.effects()?.grain,
            &[&uniform, self.buffer(src)?, self.buffer(dst)?],
            self.width,
            self.height,
        )
    }

    /// Generate a mean-one, standard-deviation-`sigma` field with the shared
    /// physical-band model at a 1 µm reference pitch (legacy convenience; no
    /// physical clumping blur).
    pub fn micro_field(&mut self, dst: usize, sigma: f32, seed: u64) -> Result<()> {
        let mut graph = ComputeGraph::new(&self.context, 1)?;
        let bands = spektrafilm::model::microstructure::bands([0.0, sigma as f64 * 1000.0], 1.0);
        self.record_micro_field(&mut graph, dst, &bands, seed)?;
        graph.finish().map(|_| ())
    }

    pub(crate) fn record_micro_field(
        &self,
        graph: &mut ComputeGraph<'_>,
        dst: usize,
        bands: &spektrafilm::model::microstructure::MicrostructureBands,
        seed: u64,
    ) -> Result<()> {
        let gpu = bands.gpu_values();
        let uniform = Arc::new(self.params(std::mem::size_of::<MicroParams>() as u64)?);
        uniform.write(&MicroParams {
            width: self.width as u32,
            height: self.height as u32,
            seed: seed as u32,
            _pad0: 0,
            micro_variance: gpu.variance,
            micro_log_sigma: gpu.log_sigma,
            micro_inv_std: gpu.inv_std,
            pixel_size_um: bands.pixel_size_um as f32,
            band_amp0: gpu.band_amplitude[0],
            band_amp1: gpu.band_amplitude[1],
            band_cell0: gpu.band_cell_um[0],
            band_cell1: gpu.band_cell_um[1],
        })?;
        graph.dispatch(
            &self.context.effects()?.micro,
            &[&uniform, self.buffer(dst)?],
            self.width,
            self.height,
        )
    }

    /// Apply a micro-structure field to density.
    pub fn micro_apply(
        &mut self,
        src: usize,
        field: usize,
        dst: usize,
        density_min: [f32; 3],
    ) -> Result<()> {
        let mut graph = ComputeGraph::new(&self.context, 1)?;
        self.record_micro_apply(&mut graph, src, field, dst, density_min)?;
        graph.finish().map(|_| ())
    }

    pub(crate) fn record_micro_apply(
        &self,
        graph: &mut ComputeGraph<'_>,
        src: usize,
        field: usize,
        dst: usize,
        density_min: [f32; 3],
    ) -> Result<()> {
        let uniform = Arc::new(self.params(std::mem::size_of::<MicroApplyParams>() as u64)?);
        uniform.write(&MicroApplyParams {
            width: self.width as u32,
            height: self.height as u32,
            _pad0: 0,
            _pad1: 0,
            density_min: [density_min[0], density_min[1], density_min[2], 0.0],
        })?;
        graph.dispatch(
            &self.context.effects()?.micro_apply,
            &[
                &uniform,
                self.buffer(src)?,
                self.buffer(field)?,
                self.buffer(dst)?,
            ],
            self.width,
            self.height,
        )
    }

    /// Generate the glare field in `field`, blur it into `blurred`, then add it
    /// to `src` and write `dst`.
    #[allow(clippy::too_many_arguments)]
    pub fn glare(
        &mut self,
        src: usize,
        field: usize,
        blurred: usize,
        tmp: usize,
        dst: usize,
        percent: f32,
        roughness: f32,
        blur_sigma: f32,
        seed: u64,
    ) -> Result<()> {
        let mut graph = ComputeGraph::new(&self.context, 4)?;
        self.record_glare(
            &mut graph, src, field, blurred, tmp, dst, percent, roughness, blur_sigma, seed,
        )?;
        graph.finish().map(|_| ())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn record_glare(
        &self,
        graph: &mut ComputeGraph<'_>,
        src: usize,
        field: usize,
        blurred: usize,
        tmp: usize,
        dst: usize,
        percent: f32,
        roughness: f32,
        blur_sigma: f32,
        seed: u64,
    ) -> Result<()> {
        let uniform = Arc::new(self.params(std::mem::size_of::<GlareParams>() as u64)?);
        uniform.write(&GlareParams {
            width: self.width as u32,
            height: self.height as u32,
            seed: seed as u32,
            _pad0: 0,
            percent,
            roughness,
            _pad1: 0.0,
            _pad2: 0.0,
        })?;
        graph.dispatch(
            &self.context.effects()?.glare,
            &[&uniform, self.buffer(field)?],
            self.width,
            self.height,
        )?;
        let sigma = blur_sigma.max(0.0);
        if sigma > 0.0 {
            self.record_blur(graph, field, tmp, blurred, [sigma; 3], 3.0)?;
        } else {
            self.record_copy(graph, field, blurred)?;
        }
        self.record_combine(
            graph,
            dst,
            src,
            blurred,
            src,
            src,
            [[1.0, 1.0, 1.0], [1.0, 1.0, 1.0], [0.0; 3], [0.0; 3]],
        )
    }
}

impl Drop for GpuPipeline {
    fn drop(&mut self) {
        // Buffers must be destroyed while context is still alive, including
        // when this pipeline owns the final Arc<GpuContext>.
        unsafe {
            let _ = self.context.device().device_wait_idle();
        }
        self.buffers.clear();
    }
}
