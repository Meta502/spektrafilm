use std::collections::HashMap;
use std::time::Instant;

use crate::error::Result;
use crate::image::RgbImage;
use crate::params::*;
use crate::runtime::services::{
    ColorReferenceService, DiffusionRadiusOverride, EnlargerService, ResizingService,
    SpectralLUTService,
};
use crate::runtime::stages::{FilmingStage, PrintingStage, ScanningStage};

pub struct SimulationPipeline {
    pub params: RuntimePhotoParams,
    resize: ResizingService,
    lut: SpectralLUTService,
    enlarger: EnlargerService,
    color_ref: ColorReferenceService,
    filming: FilmingStage,
    printing: PrintingStage,
    scanning: ScanningStage,
    pub timings: HashMap<String, f64>,
    pub last_elapsed: Option<f64>,
}

impl SimulationPipeline {
    pub fn new(params: RuntimePhotoParams) -> Result<Self> {
        let resize = ResizingService::new(params.io.clone(), params.camera.film_format_mm);
        let lut = SpectralLUTService::new(params.settings.lut_resolution);
        let enlarger = EnlargerService::new(params.enlarger.clone());
        let color_ref = ColorReferenceService::new(
            params.film.clone(),
            params.print.clone(),
            params.scanner.black_correction,
            params.scanner.white_correction,
            params.scanner.black_level,
            params.scanner.white_level,
            &params.io,
        );
        let filming = FilmingStage {
            film: params.film.clone(),
            film_render: params.film_render.clone(),
            camera: params.camera.clone(),
            io: params.io.clone(),
            settings: params.settings.clone(),
            input_adjust: params.input_adjust.clone(),
            rng_seed: 0,
            micro_seed: 0,
            highlight_max: None,
        };
        let printing = PrintingStage {
            film: params.film.clone(),
            film_render: params.film_render.clone(),
            print: params.print.clone(),
            print_render: params.print_render.clone(),
            enlarger: params.enlarger.clone(),
            settings: params.settings.clone(),
        };
        let scanning = ScanningStage {
            film: params.film.clone(),
            film_render: params.film_render.clone(),
            print: params.print.clone(),
            print_render: params.print_render.clone(),
            scanner: params.scanner.clone(),
            io: params.io.clone(),
            settings: params.settings.clone(),
            rng_seed: 0,
            film_format_mm: params.camera.film_format_mm,
        };
        let mut pipeline = Self {
            params,
            resize,
            lut,
            enlarger,
            color_ref,
            filming,
            printing,
            scanning,
            timings: HashMap::new(),
            last_elapsed: None,
        };
        pipeline.configure_lut()?;
        pipeline
            .filming
            .compute_density_spectral_midgray_to_balance_print(
                &mut pipeline.lut,
                &mut pipeline.enlarger,
            )?;
        Ok(pipeline)
    }

    fn configure_lut(&mut self) -> Result<()> {
        let mut adaptation = crate::util::spectral_upsampling::HanatosAdaptation::from_profile(
            &self.params.film.data,
            &self.params.film.info.reference_illuminant,
        );
        adaptation.apply_window = self.params.settings.apply_hanatos2025_adaptation_window;
        adaptation.apply_surface = self.params.settings.apply_hanatos2025_adaptation_surface;
        adaptation.spectral_gaussian_blur = self.params.settings.spectral_gaussian_blur;
        self.lut.set_hanatos2025_adaptation(adaptation);
        self.lut
            .set_input_gamut_compress(self.params.io.input_gamut_compress.clone());
        Ok(())
    }

    fn preprocess(&mut self, image: &RgbImage) -> Result<RgbImage> {
        let mut out = image.clone();
        self.filming
            .auto_exposure_in_place(&mut out, &self.resize)?;
        Ok(self.resize.crop_and_rescale_owned(out))
    }

    /// Run the pre-processing stage (auto-exposure, crop, rescale) and return
    /// the image that the remaining pointwise stages expect.
    pub fn preprocess_image(&mut self, image: &RgbImage) -> Result<RgbImage> {
        self.preprocess(image)
    }

    /// Owned variant that avoids cloning the input image.
    pub fn preprocess_image_owned(&mut self, image: RgbImage) -> Result<RgbImage> {
        let mut out = image;
        self.filming
            .auto_exposure_in_place(&mut out, &self.resize)?;
        Ok(self.resize.crop_and_rescale_owned(out))
    }

    /// Run the pipeline starting from an already pre-processed image.  This is
    /// used by the tiled engine, which performs pre-processing once and then
    /// processes independent pointwise tiles.
    pub fn process_preprocessed(&mut self, image: &RgbImage) -> Result<RgbImage> {
        self.timings.clear();
        let start = Instant::now();
        let result = self.process_at(image, TAP_RGB_PRE, TAP_RGB_OUT);
        self.last_elapsed = Some(start.elapsed().as_secs_f64());
        result
    }

    /// Run the pipeline between two named taps.  The GPU segmented pipeline
    /// uses this to bake one pointwise segment at a time.
    pub fn process_between(
        &mut self,
        image: &RgbImage,
        inject: &str,
        collect: &str,
    ) -> Result<RgbImage> {
        self.timings.clear();
        let start = Instant::now();
        let result = self.process_at(image, inject, collect);
        self.last_elapsed = Some(start.elapsed().as_secs_f64());
        result
    }

    /// Collect a tap from an already pre-processed image.
    pub fn process_preprocessed_tap(
        &mut self,
        image: &RgbImage,
        collect: &str,
    ) -> Result<RgbImage> {
        self.process_between(image, TAP_RGB_PRE, collect)
    }

    pub fn pixel_size_um(&self) -> Option<f64> {
        self.resize.pixel_size_um
    }

    pub fn set_pixel_size_um(&mut self, value: Option<f64>) {
        self.resize.pixel_size_um = value;
    }

    pub fn origin_px(&self) -> [f64; 2] {
        self.resize.origin_px
    }

    pub fn set_origin_px(&mut self, value: [f64; 2]) {
        self.resize.origin_px = value;
    }

    /// Pass the full-frame diffusion radii into a tiled worker. `None` keeps
    /// the historical image-derived radius.
    pub(crate) fn set_diffusion_radius_override(
        &mut self,
        camera: Option<usize>,
        enlarger: Option<usize>,
    ) {
        self.resize.diffusion_radius_override = DiffusionRadiusOverride { camera, enlarger };
    }

    /// Offset the deterministic stochastic streams.  The tiled engine sets a
    /// per-tile offset so grain and glare are independent between tiles.
    pub fn set_rng_seed(&mut self, seed: u64) {
        self.filming.rng_seed = seed;
        self.filming.micro_seed = seed;
        self.scanning.rng_seed = seed;
    }

    /// Keep the absolute-coordinate smooth-field identity frame-stable even
    /// when a tile offsets the particle stream.
    pub fn set_micro_seed(&mut self, seed: u64) {
        self.filming.micro_seed = seed;
    }

    pub fn set_highlight_max(&mut self, value: Option<f64>) {
        self.filming.highlight_max = value;
    }

    pub fn process(&mut self, image: &RgbImage) -> Result<RgbImage> {
        self.timings.clear();
        let start = Instant::now();
        let inject = self
            .params
            .taps
            .inject
            .clone()
            .unwrap_or_else(|| TAP_RGB_IN.to_string());
        let collect = self
            .params
            .taps
            .collect
            .clone()
            .unwrap_or_else(|| TAP_RGB_OUT.to_string());
        let result = self.process_at(image, &inject, &collect);
        self.last_elapsed = Some(start.elapsed().as_secs_f64());
        result
    }

    fn process_at(&mut self, image: &RgbImage, inject: &str, collect: &str) -> Result<RgbImage> {
        let rank = |tap: &str| match tap {
            TAP_RGB_IN => 0,
            TAP_RGB_PRE => 1,
            TAP_LOG_E_FILM => 2,
            TAP_CMY_FILM => 3,
            TAP_LOG_E_PRINT => 4,
            TAP_CMY_PRINT => 5,
            TAP_RGB_OUT => 6,
            _ => 99,
        };
        let inject_rank = rank(inject);
        let collect_rank = rank(collect);
        if inject_rank == 99 {
            return Err(crate::error::Error::InvalidParameter(format!(
                "unknown inject tap {inject:?}"
            )));
        }
        if collect_rank == 99 {
            return Err(crate::error::Error::InvalidParameter(format!(
                "unknown collect tap {collect:?}"
            )));
        }
        if collect_rank < inject_rank {
            return Err(crate::error::Error::InvalidParameter(
                "collect tap precedes inject tap".to_string(),
            ));
        }

        let mut current = if inject_rank <= 1 {
            let pre = if inject_rank == 0 {
                self.preprocess(image)?
            } else {
                image.clone()
            };
            if collect_rank == 1 {
                return Ok(pre);
            }
            pre
        } else {
            image.clone()
        };

        if inject_rank <= 2 {
            if inject_rank <= 1 {
                current = self.filming.expose(
                    &current,
                    &self.resize,
                    &mut self.lut,
                    &mut self.color_ref,
                )?;
            }
            if collect_rank == 2 {
                return Ok(current);
            }
        }

        if inject_rank <= 3 {
            let cmy = if inject_rank <= 2 {
                self.filming.develop(&current, &self.resize)
            } else {
                current.clone()
            };
            if collect_rank == 3 {
                return Ok(cmy);
            }
            if self.params.io.scan_film {
                return self.scanning.scan(
                    &cmy,
                    &mut self.lut,
                    &mut self.color_ref,
                    self.resize.pixel_size_um.unwrap_or(1.0),
                );
            }
            current = self.printing.expose(
                &cmy,
                &mut self.lut,
                &mut self.enlarger,
                &self.resize,
                &mut self.color_ref,
            )?;
            if collect_rank == 4 {
                return Ok(current);
            }
            let cmy_print = self.printing.develop(&current);
            if collect_rank == 5 {
                return Ok(cmy_print);
            }
            return self.scanning.scan(
                &cmy_print,
                &mut self.lut,
                &mut self.color_ref,
                self.resize.pixel_size_um.unwrap_or(1.0),
            );
        }

        if inject_rank == 4 {
            if collect_rank == 4 {
                return Ok(current);
            }
            let cmy_print = self.printing.develop(&current);
            if collect_rank == 5 {
                return Ok(cmy_print);
            }
            return self.scanning.scan(
                &cmy_print,
                &mut self.lut,
                &mut self.color_ref,
                self.resize.pixel_size_um.unwrap_or(1.0),
            );
        }
        if inject_rank == 5 {
            if collect_rank == 5 {
                return Ok(current);
            }
            return self.scanning.scan(
                &current,
                &mut self.lut,
                &mut self.color_ref,
                self.resize.pixel_size_um.unwrap_or(1.0),
            );
        }
        Ok(current)
    }

    pub fn update(&mut self, params: RuntimePhotoParams) -> Result<()> {
        *self = Self::new(params)?;
        Ok(())
    }

    pub fn soft_update(
        &mut self,
        exposure_compensation_ev: Option<f64>,
        print_exposure: Option<f64>,
        c_filter_neutral: Option<f64>,
        m_filter_neutral: Option<f64>,
        y_filter_neutral: Option<f64>,
    ) -> Result<()> {
        let mut invalidates = false;
        if let Some(v) = exposure_compensation_ev {
            self.params.camera.exposure_compensation_ev = v;
            self.filming.camera.exposure_compensation_ev = v;
            invalidates = true;
        }
        if let Some(v) = print_exposure {
            self.params.enlarger.print_exposure = v;
            self.printing.enlarger.print_exposure = v;
        }
        if let Some(v) = c_filter_neutral {
            self.params.enlarger.c_filter_neutral = v;
            self.printing.enlarger.c_filter_neutral = v;
            self.enlarger.params.c_filter_neutral = v;
        }
        if let Some(v) = m_filter_neutral {
            self.params.enlarger.m_filter_neutral = v;
            self.printing.enlarger.m_filter_neutral = v;
            self.enlarger.params.m_filter_neutral = v;
        }
        if let Some(v) = y_filter_neutral {
            self.params.enlarger.y_filter_neutral = v;
            self.printing.enlarger.y_filter_neutral = v;
            self.enlarger.params.y_filter_neutral = v;
        }
        if invalidates {
            self.filming
                .compute_density_spectral_midgray_to_balance_print(
                    &mut self.lut,
                    &mut self.enlarger,
                )?;
        }
        Ok(())
    }

    pub fn format_timings(&self) -> String {
        let total = self.last_elapsed.unwrap_or(0.0);
        format!(
            "Simulation timings\n  Total {:>10.3} ms  100.0%",
            total * 1000.0
        )
    }

    pub fn print_timings(&self) {
        println!("{}", self.format_timings());
    }
}
