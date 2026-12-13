use crate::error::Result;
use crate::image::RgbImage;
use crate::params::RuntimePhotoParams;
use crate::runtime::params_builder::digest_params;
use crate::runtime::pipeline::SimulationPipeline;
use crate::util::crop_resize::resize_for_preview;

/// User-facing wrapper around the simulation pipeline, mirroring
/// `spektrafilm.runtime.process.Simulator`.
pub struct Simulator {
    pipeline: SimulationPipeline,
}

impl Simulator {
    pub fn new(params: RuntimePhotoParams) -> Result<Self> {
        Ok(Self {
            pipeline: SimulationPipeline::new(params)?,
        })
    }

    pub fn process(&mut self, image: &RgbImage) -> Result<RgbImage> {
        self.pipeline.process(image)
    }

    /// Pre-process an image once so independent tiles can be fed through
    /// [`Simulator::process_preprocessed`].
    pub fn preprocess(&mut self, image: &RgbImage) -> Result<RgbImage> {
        self.pipeline.preprocess_image(image)
    }

    pub fn preprocess_owned(&mut self, image: RgbImage) -> Result<RgbImage> {
        self.pipeline.preprocess_image_owned(image)
    }

    pub fn process_preprocessed(&mut self, image: &RgbImage) -> Result<RgbImage> {
        self.pipeline.process_preprocessed(image)
    }

    /// Process between two pipeline taps.  See
    /// [`crate::runtime::pipeline::SimulationPipeline::process_between`].
    pub fn process_between(
        &mut self,
        image: &RgbImage,
        inject: &str,
        collect: &str,
    ) -> Result<RgbImage> {
        self.pipeline.process_between(image, inject, collect)
    }

    pub fn process_preprocessed_tap(
        &mut self,
        image: &RgbImage,
        collect: &str,
    ) -> Result<RgbImage> {
        self.pipeline.process_preprocessed_tap(image, collect)
    }

    pub fn pixel_size_um(&self) -> Option<f64> {
        self.pipeline.pixel_size_um()
    }

    pub fn set_pixel_size_um(&mut self, value: Option<f64>) {
        self.pipeline.set_pixel_size_um(value);
    }

    /// Absolute position of the current frame's first pixel centre in the
    /// reference output grid. Tiled execution sets this per expanded tile.
    pub fn origin_px(&self) -> [f64; 2] {
        self.pipeline.origin_px()
    }

    pub fn set_origin_px(&mut self, value: [f64; 2]) {
        self.pipeline.set_origin_px(value);
    }

    pub(crate) fn set_diffusion_radius_override(
        &mut self,
        camera: Option<usize>,
        enlarger: Option<usize>,
    ) {
        self.pipeline
            .set_diffusion_radius_override(camera, enlarger);
    }

    pub fn set_rng_seed(&mut self, seed: u64) {
        self.pipeline.set_rng_seed(seed);
    }

    pub fn set_micro_seed(&mut self, seed: u64) {
        self.pipeline.set_micro_seed(seed);
    }

    pub fn set_highlight_max(&mut self, value: Option<f64>) {
        self.pipeline.set_highlight_max(value);
    }

    pub fn update_params(&mut self, params: RuntimePhotoParams) -> Result<()> {
        self.pipeline.update(params)
    }

    pub fn soft_update(
        &mut self,
        exposure_compensation_ev: Option<f64>,
        print_exposure: Option<f64>,
        c_filter_neutral: Option<f64>,
        m_filter_neutral: Option<f64>,
        y_filter_neutral: Option<f64>,
    ) -> Result<()> {
        self.pipeline.soft_update(
            exposure_compensation_ev,
            print_exposure,
            c_filter_neutral,
            m_filter_neutral,
            y_filter_neutral,
        )
    }

    pub fn get_timings(&self) -> &std::collections::HashMap<String, f64> {
        &self.pipeline.timings
    }

    pub fn get_total_elapsed_time(&self) -> Option<f64> {
        self.pipeline.last_elapsed
    }

    pub fn format_timings(&self) -> String {
        self.pipeline.format_timings()
    }

    pub fn print_timings(&self) {
        self.pipeline.print_timings();
    }
}

/// Convenience one-shot API.  Parameters are digested before the pipeline is
/// constructed, exactly like the Python `simulate` helper.
pub fn simulate(image: &RgbImage, params: &RuntimePhotoParams) -> Result<RgbImage> {
    let digested = digest_params(params);
    let mut simulator = Simulator::new(digested)?;
    simulator.process(image)
}

pub fn simulate_preview(image: &RgbImage, params: &RuntimePhotoParams) -> Result<RgbImage> {
    let resized = resize_for_preview(image, params.settings.preview_max_size);
    simulate(&resized, params)
}

/// Legacy ART compatibility wrapper.  It digests the parameters on
/// construction, like the Python `AgXPhoto` class.
pub struct AgXPhoto {
    simulator: Simulator,
}

impl AgXPhoto {
    pub fn new(params: RuntimePhotoParams) -> Result<Self> {
        Ok(Self {
            simulator: Simulator::new(digest_params(&params))?,
        })
    }

    pub fn process(&mut self, image: &RgbImage) -> Result<RgbImage> {
        self.simulator.process(image)
    }
}

pub fn photo_params(film_profile: &str, print_profile: &str) -> Result<RuntimePhotoParams> {
    crate::runtime::params_builder::photo_params(film_profile, print_profile)
}

pub use crate::runtime::params_builder::init_params;
