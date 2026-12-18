mod calibration;
mod diffusion;
mod dir;
mod filters;
mod halation;
mod layout;
mod spatial;
mod vulkan;

pub(crate) use vulkan::simulate_decoded;
pub(crate) use vulkan::simulate_f32;
pub use vulkan::BalancedOutput;

use sha2::{Digest, Sha256};
use spektrafilm::error::{Error, Result};
use spektrafilm::params::RuntimePhotoParams;
use spektrafilm::runtime::params_builder::digest_params;

use super::{
    DeviceFacts, ExecutionPlan, ExecutionPlanner, FrameGeometry, FrameInputMemory,
    NumericalContract, PersistentPlane, PipelineProfile, PlanError, PlanRequest, ResourceBudget,
    StageContract,
};

const MODEL_REVISION: u32 = 1;
const WORKING_SET_BUDGET: u64 = 256 * 1024 * 1024;
pub(super) const CHROMA_DENOISE_RADIUS: u32 = 3;
pub(super) const LUMA_DENOISE_RADIUS: u32 = 2;
/// Device-derived planning may use up to 1 GiB when the host/GPU report that
/// much headroom. The 256 MiB value stays the fixed test/fallback budget.
pub(super) const ADAPTIVE_CEILING: u64 = 1024 * 1024 * 1024;

/// Device-derived Balanced budget. The 256 MiB fixed value remains the
/// test/fallback budget; the production path can use up to 1 GiB when the host
/// and GPU report that much headroom.
pub(crate) fn adaptive_budget(context: &crate::context::GpuContext) -> ResourceBudget {
    ResourceBudget::native_working_set(
        context.adaptive_working_set_bytes(ADAPTIVE_CEILING, WORKING_SET_BUDGET),
    )
}

#[derive(Clone, Debug)]
pub(crate) struct BalancedRecipe {
    parameters: RuntimePhotoParams,
    sha256: String,
}

impl BalancedRecipe {
    pub(crate) fn new(parameters: &RuntimePhotoParams) -> Result<Self> {
        let parameters = digest_params(parameters);
        validate_vertical_slice(&parameters)?;
        let serialized = serde_json::to_vec(&parameters).map_err(|error| {
            Error::Internal(format!("Balanced Recipe serialization failed: {error}"))
        })?;
        Ok(Self {
            parameters,
            sha256: format!("{:x}", Sha256::digest(serialized)),
        })
    }

    #[cfg(test)]
    fn plan(
        &self,
        geometry: FrameGeometry,
        device: DeviceFacts,
        seed: u64,
    ) -> Result<ExecutionPlan> {
        self.plan_with_budget(
            geometry,
            device,
            ResourceBudget::native_working_set(WORKING_SET_BUDGET),
            seed,
        )
    }

    pub(crate) fn plan_with_budget(
        &self,
        geometry: FrameGeometry,
        device: DeviceFacts,
        budget: ResourceBudget,
        seed: u64,
    ) -> Result<ExecutionPlan> {
        self.plan_for_input(
            geometry,
            device,
            budget,
            seed,
            FrameInputMemory::UnspecifiedSource,
        )
    }

    pub(crate) fn plan_for_input(
        &self,
        geometry: FrameGeometry,
        device: DeviceFacts,
        budget: ResourceBudget,
        seed: u64,
        input: FrameInputMemory,
    ) -> Result<ExecutionPlan> {
        let request = self.build_plan_request(geometry, device, budget, seed)?;
        ExecutionPlanner::plan_with_input(request, input)
            .map_err(|error| Error::Unsupported(plan_error_message(geometry, &error)))
    }

    #[cfg(test)]
    pub(crate) fn plan_for_input_with_override(
        &self,
        geometry: FrameGeometry,
        device: DeviceFacts,
        budget: ResourceBudget,
        seed: u64,
        input: FrameInputMemory,
        schedule_override: crate::execution::ScheduleOverride,
    ) -> Result<ExecutionPlan> {
        let request = self.build_plan_request(geometry, device, budget, seed)?;
        ExecutionPlanner::plan_with_override(request, input, schedule_override)
            .map_err(|error| Error::Unsupported(plan_error_message(geometry, &error)))
    }

    fn build_plan_request(
        &self,
        geometry: FrameGeometry,
        device: DeviceFacts,
        budget: ResourceBudget,
        seed: u64,
    ) -> Result<PlanRequest> {
        let fitted = spatial::get(
            &self.parameters,
            &self.sha256,
            geometry.width(),
            geometry.height(),
        )?;
        let camera_lens =
            filters::camera_lens(&self.parameters, geometry.width(), geometry.height())?;
        let grain_blur =
            filters::grain_blur(&self.parameters, geometry.width(), geometry.height())?;
        let scanner_lens =
            filters::scanner_lens(&self.parameters, geometry.width(), geometry.height())?;
        let scanner_unsharp =
            filters::scanner_unsharp(&self.parameters, geometry.width(), geometry.height())?;
        let dir = dir::plan(&self.parameters, geometry.width(), geometry.height())?;
        let mut stages = Vec::new();
        if self.parameters.camera.sensor_denoise
            || self.parameters.camera.sensor_chroma_denoise > 0.0
        {
            let mut stage =
                StageContract::finite_support("sensor_chroma_denoise", CHROMA_DENOISE_RADIUS);
            stage.input_domain = crate::execution::ImageDomain::SceneLinearRgb;
            stage.output_domain = crate::execution::ImageDomain::SceneLinearRgb;
            stage.finite_support_scratch_bytes = Some(0);
            stage.preparation_lifetime = super::PreparationLifetime::RecipeLocal;
            stages.push(stage);
        }
        if self.parameters.camera.sensor_denoise {
            let mut stage =
                StageContract::finite_support("sensor_luma_denoise", LUMA_DENOISE_RADIUS);
            stage.input_domain = crate::execution::ImageDomain::SceneLinearRgb;
            stage.output_domain = crate::execution::ImageDomain::SceneLinearRgb;
            stage.finite_support_scratch_bytes = Some(0);
            stage.preparation_lifetime = super::PreparationLifetime::RecipeLocal;
            stages.push(stage);
        }
        let camera_spatial =
            fitted.has_halation() || fitted.camera_diffusion.is_some() || camera_lens.is_some();
        let split_camera_develop =
            split_camera_develop(&self.parameters, camera_spatial, dir.is_some());
        if split_camera_develop {
            let mut expose = StageContract::spectral("expose");
            expose.output_domain = crate::execution::ImageDomain::FilmExposure;
            stages.push(expose);
            if self.parameters.film_render.halation.boost_ev != 0.0 {
                let mut boost = StageContract::pointwise("boost");
                boost.input_domain = crate::execution::ImageDomain::FilmExposure;
                boost.output_domain = crate::execution::ImageDomain::FilmExposure;
                boost.preparation_lifetime = super::PreparationLifetime::RecipeLocal;
                stages.push(boost);
            }
            if let Some(fit) = &fitted.camera_diffusion {
                let mut stage =
                    StageContract::finite_support("camera_diffusion", fit.streaming_halo());
                stage.input_domain = crate::execution::ImageDomain::FilmExposure;
                stage.output_domain = crate::execution::ImageDomain::FilmExposure;
                stage.finite_support_scratch_bytes = Some(fit.scratch_bytes());
                stage.shared_memory_bytes = 4496;
                stage.preparation_lifetime = super::PreparationLifetime::RecipeLocal;
                stages.push(stage);
            }
            if let Some(spec) = &camera_lens {
                let mut stage = StageContract::finite_support("camera_lens_blur", spec.halo());
                stage.input_domain = crate::execution::ImageDomain::FilmExposure;
                stage.output_domain = crate::execution::ImageDomain::FilmExposure;
                stage.finite_support_scratch_bytes = Some(0);
                stage.preparation_lifetime = super::PreparationLifetime::RecipeLocal;
                stages.push(stage);
            }
            if let Some(radius) = fitted.halation_halo(geometry.height()) {
                let mut stage = StageContract::finite_support("halation", radius);
                stage.input_domain = crate::execution::ImageDomain::FilmExposure;
                stage.output_domain = crate::execution::ImageDomain::FilmExposure;
                stage.finite_support_scratch_bytes = Some(fitted.halation_scratch_bytes());
                // One vec4 tap per radius entry, shared by the workgroup.
                stage.shared_memory_bytes =
                    ((halation::MAX_RADIUS + 1) * size_of::<[f32; 4]>()) as u32;
                stage.preparation_lifetime = super::PreparationLifetime::RecipeLocal;
                stages.push(stage);
            }
            let mut develop = StageContract::pointwise("develop");
            develop.input_domain = crate::execution::ImageDomain::FilmExposure;
            develop.output_domain = crate::execution::ImageDomain::FilmDensity;
            develop.preparation_lifetime = super::PreparationLifetime::RecipeLocal;
            stages.push(develop);
            if let Some(dir) = &dir {
                let mut correction = StageContract::pointwise("dir_correction");
                correction.input_domain = crate::execution::ImageDomain::FilmDensity;
                correction.output_domain = crate::execution::ImageDomain::FilmDensity;
                correction.preparation_lifetime = super::PreparationLifetime::RecipeLocal;
                stages.push(correction);
                if dir.has_diffusion() {
                    let spec = dir.gaussian_spec()?.ok_or_else(|| {
                        unsupported("DIR Gaussian diffusion has no fitted filter")
                    })?;
                    stages.push(dir::filter_stage(
                        "dir_gaussian",
                        spec.iir,
                        (!spec.iir).then_some(spec.radius),
                    ));
                    if dir.has_tail() {
                        let (recursive, fir_radius) = dir.tail_support()?;
                        stages.push(dir::filter_stage("dir_tail", recursive, Some(fir_radius)));
                    }
                }
                let mut final_stage = StageContract::pointwise("develop_final");
                final_stage.input_domain = crate::execution::ImageDomain::FilmDensity;
                final_stage.output_domain = crate::execution::ImageDomain::FilmDensity;
                final_stage.preparation_lifetime = super::PreparationLifetime::RecipeLocal;
                if dir.has_diffusion() {
                    final_stage.persistent_plane = PersistentPlane::Rgb;
                }
                stages.push(final_stage);
            }
        } else {
            stages.push(StageContract::spectral("base"));
        }
        if self.parameters.film_render.grain.active {
            let mut grain = StageContract::absolute_stochastic("grain");
            if self.parameters.film_render.grain.sublayers_active {
                // The output canvas doubles as scalar FIR scratch. Dye-cloud
                // filters are independent, so the widest filter sets the input
                // halo before per-channel accumulation and microstructure.
                grain.persistent_plane = PersistentPlane::Scalar;
                if self.parameters.film_render.grain.blur_dye_clouds_um > 0.0 {
                    if let Some(layered) = layout::layered_grain(
                        &self.parameters,
                        geometry.width(),
                        geometry.height(),
                        seed,
                    )? {
                        let mut halo = 0;
                        for sigma in layered.dye_sigmas.into_iter().flatten() {
                            if let Some(spec) = filters::FilterSpec::new(sigma)? {
                                halo = halo.max(spec.halo());
                            }
                        }
                        grain.finite_support_halo = Some(halo);
                        grain.finite_support_scratch_bytes = Some(0);
                    }
                }
            }
            stages.push(grain);
            if let Some(spec) = &grain_blur {
                let mut stage = StageContract::finite_support("grain_blur", spec.halo());
                stage.input_domain = crate::execution::ImageDomain::FilmDensity;
                stage.output_domain = crate::execution::ImageDomain::FilmDensity;
                stage.finite_support_scratch_bytes = Some(0);
                stage.preparation_lifetime = super::PreparationLifetime::RecipeLocal;
                stages.push(stage);
            }
        }
        if !self.parameters.io.scan_film {
            if let Some(fit) = &fitted.enlarger_diffusion {
                let mut expose = StageContract::pointwise("print_expose");
                expose.input_domain = crate::execution::ImageDomain::FilmDensity;
                expose.output_domain = crate::execution::ImageDomain::PrintExposure;
                expose.preparation_lifetime = super::PreparationLifetime::RecipeLocal;
                stages.push(expose);
                let mut stage =
                    StageContract::finite_support("enlarger_diffusion", fit.streaming_halo());
                stage.input_domain = crate::execution::ImageDomain::PrintExposure;
                stage.output_domain = crate::execution::ImageDomain::PrintExposure;
                stage.finite_support_scratch_bytes = Some(fit.scratch_bytes());
                stage.shared_memory_bytes = 4496;
                stage.preparation_lifetime = super::PreparationLifetime::RecipeLocal;
                stages.push(stage);
                let mut develop = StageContract::pointwise("print_develop");
                develop.input_domain = crate::execution::ImageDomain::PrintExposure;
                develop.output_domain = crate::execution::ImageDomain::PrintDensity;
                develop.preparation_lifetime = super::PreparationLifetime::RecipeLocal;
                stages.push(develop);
            } else {
                let mut print = StageContract::pointwise("print");
                print.input_domain = crate::execution::ImageDomain::FilmDensity;
                print.output_domain = crate::execution::ImageDomain::PrintDensity;
                print.preparation_lifetime = super::PreparationLifetime::RecipeLocal;
                stages.push(print);
            }
        }
        let scan_input = if self.parameters.io.scan_film {
            crate::execution::ImageDomain::FilmDensity
        } else {
            crate::execution::ImageDomain::PrintDensity
        };
        let mut scan = StageContract::pointwise("scan");
        scan.input_domain = scan_input;
        scan.output_domain = crate::execution::ImageDomain::LinearXyz;
        scan.preparation_lifetime = super::PreparationLifetime::RecipeLocal;
        stages.push(scan);
        // Print glare is a printing-only XYZ stage between the scan and the
        // output transform. Positive stocks never print, so it is omitted for
        // scan_film even when the stored Recipe leaves the flag active.
        let print_glare = !self.parameters.io.scan_film
            && self.parameters.print_render.glare.active
            && self.parameters.print_render.glare.percent > 0.0;
        if print_glare {
            let mut stage = StageContract::absolute_stochastic("print_glare");
            if filters::print_glare_iir(&self.parameters)?.is_some() {
                stage.dependency = super::DependencyKind::AxisRecurrence;
            }
            stage.input_domain = crate::execution::ImageDomain::LinearXyz;
            stage.output_domain = crate::execution::ImageDomain::LinearXyz;
            stage.preparation_lifetime = super::PreparationLifetime::RecipeLocal;
            stages.push(stage);
        }
        let mut transform = StageContract::pointwise("transform");
        transform.input_domain = crate::execution::ImageDomain::LinearXyz;
        transform.output_domain = crate::execution::ImageDomain::EncodedRgb;
        transform.preparation_lifetime = super::PreparationLifetime::RecipeLocal;
        stages.push(transform);
        if let Some(spec) = &scanner_lens {
            let mut stage = StageContract::finite_support("scanner_lens_blur", spec.halo());
            stage.input_domain = crate::execution::ImageDomain::EncodedRgb;
            stage.output_domain = crate::execution::ImageDomain::EncodedRgb;
            stage.finite_support_scratch_bytes = Some(0);
            stage.preparation_lifetime = super::PreparationLifetime::RecipeLocal;
            stages.push(stage);
        }
        if let Some((spec, _)) = &scanner_unsharp {
            let mut stage = StageContract::finite_support("scanner_unsharp", spec.halo());
            stage.input_domain = crate::execution::ImageDomain::EncodedRgb;
            stage.output_domain = crate::execution::ImageDomain::EncodedRgb;
            stage.finite_support_scratch_bytes = Some(0);
            stage.preparation_lifetime = super::PreparationLifetime::RecipeLocal;
            stages.push(stage);
        }
        let mut output = StageContract::pointwise("output");
        output.input_domain = crate::execution::ImageDomain::EncodedRgb;
        output.output_domain = crate::execution::ImageDomain::EncodedRgb;
        stages.push(output);
        for stage in &mut stages {
            if stage.dependency != super::DependencyKind::AxisRecurrence {
                stage.numerical_contract = NumericalContract::ReassociatedF32;
            }
        }
        if let Some(grain) = stages.iter_mut().find(|stage| stage.name == "grain") {
            let identity = grain
                .stochastic_identity
                .as_mut()
                .expect("registered grain");
            identity.seed = seed;
            identity.channel = 0;
            identity.sublayer = 0;
            identity.draw = 0;
        }
        if let Some(glare) = stages.iter_mut().find(|stage| stage.name == "print_glare") {
            let identity = glare
                .stochastic_identity
                .as_mut()
                .expect("registered print glare");
            identity.seed = seed;
        }
        let sensor_denoise_global_estimate = self.parameters.camera.sensor_denoise
            && self
                .parameters
                .camera
                .sensor_denoise_noise_profile
                .is_none()
            && !self.parameters.debug.deactivate_spatial_effects;
        let print_glare_finite_support_halo =
            if print_glare && self.parameters.print_render.glare.blur < 3.0 {
                Some(if self.parameters.print_render.glare.blur <= 0.0 {
                    0
                } else {
                    spektrafilm::util::fast_gaussian_filter::gaussian_kernel_area(
                        self.parameters.print_render.glare.blur,
                        spektrafilm::util::fast_gaussian_filter::GAUSSIAN_SUPPORT_TRUNCATE,
                    )
                    .1 as u32
                })
            } else {
                None
            };
        let halation_canonical = fitted
            .halation_canonical
            .as_ref()
            .map(|fit| FrameGeometry::new(fit.width, fit.height))
            .transpose()
            .map_err(|error| plan_error_message(geometry, &error))
            .map_err(Error::Unsupported)?;
        Ok(PlanRequest {
            geometry,
            profile: PipelineProfile::MobileBalanced,
            model_revision: MODEL_REVISION,
            recipe_sha256: self.sha256.clone(),
            device,
            budget,
            shared_input_canvas: self.can_share_input_canvas(&stages),
            sensor_denoise_global_estimate,
            print_glare_finite_support_halo,
            halation_canonical,
            stages,
        })
    }

    /// The uploaded frame is only free to become the single in-place canvas
    /// when every admitted stage is pointwise and no later stage needs distinct
    /// source/destination or scratch buffers. This is an allowlist: a new stage
    /// keeps the two-canvas plan until it is reviewed. Spatial filters,
    /// diffusion, DIR, halation, print glare and layered grain are excluded;
    /// single-layer grain only reads its input canvas.
    fn can_share_input_canvas(&self, stages: &[StageContract]) -> bool {
        if self.parameters.film_render.grain.active
            && self.parameters.film_render.grain.sublayers_active
        {
            return false;
        }
        stages.iter().all(|stage| {
            matches!(
                stage.name,
                "base"
                    | "expose"
                    | "boost"
                    | "develop"
                    | "grain"
                    | "print"
                    | "scan"
                    | "transform"
                    | "output"
            )
        })
    }

    /// Largest tested geometry, preserving the input aspect, that the recipe
    /// can plan under `budget`. The candidate ladder is coarse on purpose: it
    /// avoids constructing a full fitted diffusion kernel for every intermediate
    /// width. The caller must still reject or visibly cap the request; this
    /// never silently resizes.
    pub(crate) fn max_geometry(
        &self,
        device: DeviceFacts,
        budget: ResourceBudget,
        width: usize,
        height: usize,
    ) -> Option<FrameGeometry> {
        if width == 0 || height == 0 {
            return None;
        }
        const CANDIDATES: [usize; 15] = [
            16_384, 12_288, 8_192, 6_144, 5_120, 4_608, 4_096, 3_584, 3_072, 2_560, 2_048, 1_800,
            1_536, 1_280, 1_024,
        ];
        let (long, short) = if width >= height {
            (width, height)
        } else {
            (height, width)
        };
        let aspect = short as f64 / long as f64;
        for edge in CANDIDATES {
            let other = ((edge as f64 * aspect).round() as usize).max(1);
            let (w, h) = if width >= height {
                (edge, other)
            } else {
                (other, edge)
            };
            let Ok(geometry) = FrameGeometry::new(w, h) else {
                continue;
            };
            if self.plan_with_budget(geometry, device, budget, 0).is_ok() {
                return Some(geometry);
            }
        }
        None
    }
}

pub(super) fn split_camera_develop(
    parameters: &RuntimePhotoParams,
    camera_spatial: bool,
    dir: bool,
) -> bool {
    camera_spatial || dir || parameters.film_render.halation.boost_ev != 0.0
}

fn plan_error_message(geometry: FrameGeometry, error: &PlanError) -> String {
    if let Some((budget, requested)) = budget_violation(error) {
        return format!(
            "MobileBalanced geometry {}x{} needs {requested} bytes for this recipe across input preparation and execution but the accepted envelope is {budget} bytes ({} MiB)",
            geometry.width(),
            geometry.height(),
            budget / (1024 * 1024)
        );
    }
    format!("MobileBalanced planning failed: {error:?}")
}

fn budget_violation(error: &PlanError) -> Option<(u64, u64)> {
    match error {
        PlanError::BudgetExceeded { budget, requested } => Some((*budget, *requested)),
        PlanError::Multiple(errors) => errors.iter().find_map(budget_violation),
        _ => None,
    }
}

fn unsupported(reason: impl Into<String>) -> Error {
    Error::Unsupported(format!("MobileBalanced revision 1: {}", reason.into()))
}

fn require(condition: bool, reason: &'static str) -> Result<()> {
    if condition {
        Ok(())
    } else {
        Err(unsupported(reason))
    }
}

fn validate_vertical_slice(parameters: &RuntimePhotoParams) -> Result<()> {
    // Structural rules, not creative envelopes.
    //
    // 1. Positive stocks must scan the film and negatives must print. Ignoring
    //    this would double-invert a reversal through paper: a wrong image, not
    //    an approximation. The mobile seam sets it from the stock.
    // 2. The caller decodes and expects this transfer/geometry contract.
    // 3. The bounded shaders have real table/loop limits.
    //
    // Everything else is admitted on the owner's 2026-12-10 direction: until
    // full parity, a stock or effect outside the validated set develops on the
    // bounded pipeline and may diverge from Reference instead of failing.
    require(
        parameters.io.scan_film == parameters.film.is_positive(),
        "positive stocks must scan the film and negative stocks must print; scan_film must follow the stock",
    )?;
    let srgb_input = parameters.io.input_color_space == "sRGB";
    let dng_input =
        parameters.io.input_color_space == "ProPhoto RGB" && !parameters.io.input_cctf_decoding;
    require(
        (srgb_input || dng_input)
            && parameters.io.output_color_space == "sRGB"
            && parameters.io.output_cctf_encoding
            && !parameters.io.crop
            && parameters.io.upscale_factor == 1.0,
        "only uncropped native-size encoded or linear sRGB, or linear ProPhoto DNG input, with encoded sRGB output is admitted",
    )?;
    require(
        parameters.settings.rgb_to_raw_method == "mallett2019",
        "Balanced computes the mallett2019 recovery only",
    )?;
    require(
        parameters.camera.sensor_chroma_denoise.is_finite()
            && (0.0..=1.0).contains(&parameters.camera.sensor_chroma_denoise),
        "sensor chroma denoise must be finite in 0..=1",
    )?;
    require(
        parameters.camera.sensor_denoise_iso.is_finite()
            && (0.0..=1_000_000.0).contains(&parameters.camera.sensor_denoise_iso),
        "sensor denoise capture ISO must be finite and non-negative",
    )?;
    if let Some(profile) = parameters.camera.sensor_denoise_noise_profile {
        require(
            profile
                .iter()
                .all(|value| value.is_finite() && (0.0..=1_000_000.0).contains(value)),
            "sensor denoise noise profile coefficients must be finite and non-negative",
        )?;
    }
    let boost = &parameters.film_render.halation;
    require(
        boost.boost_ev.is_finite()
            && boost.boost_range.is_finite()
            && (0.0..=1.0).contains(&boost.boost_range)
            && boost.protect_ev.is_finite(),
        "highlight boost EV/range/protect must be finite with range in 0..=1",
    )?;
    require(
        (2..=256).contains(&parameters.film.data.log_exposure.len())
            && (2..=256).contains(&parameters.print.data.log_exposure.len()),
        "characteristic curves require two to 256 points for the bounded search contract",
    )?;
    require(
        parameters.film_render.grain.n_sub_layers <= 8,
        "grain sublayer averaging is bounded to eight repetitions",
    )?;
    if parameters.film_render.grain.active && parameters.film_render.grain.sublayers_active {
        let grain = &parameters.film_render.grain;
        let layers = &parameters.film.data.density_curves_layers;
        require(
            layers.len() == parameters.film.data.log_exposure.len()
                && layers
                    .iter()
                    .all(|row| row.len() == 3 && row.iter().all(|channel| channel.len() == 3)),
            "layered grain requires a complete RGB × three-sublayer density-curve table",
        )?;
        require(
            grain
                .particle_scale_layers
                .iter()
                .all(|value| value.is_finite() && *value > 0.0)
                && grain.blur_dye_clouds_um.is_finite()
                && grain.blur_dye_clouds_um >= 0.0
                && grain
                    .micro_structure
                    .iter()
                    .all(|value| value.is_finite() && *value >= 0.0),
            "layered grain requires finite positive layer scales and non-negative dye/microstructure values",
        )?;
    }
    if !parameters.io.scan_film && parameters.print_render.glare.active {
        let glare = &parameters.print_render.glare;
        require(
            glare.percent.is_finite()
                && glare.roughness.is_finite()
                && glare.blur.is_finite()
                && glare.blur >= 0.0,
            "print glare percent, roughness and blur must be finite and non-negative",
        )?;
    }
    let dir = &parameters.film_render.dir_couplers;
    if dir.active {
        require(
            dir.amount.is_finite()
                && dir.inhibition_samelayer.is_finite()
                && dir.inhibition_interlayer.is_finite()
                && dir
                    .gamma_samelayer_rgb
                    .iter()
                    .all(|value| value.is_finite())
                && dir
                    .gamma_interlayer_r_to_gb
                    .iter()
                    .all(|value| value.is_finite())
                && dir
                    .gamma_interlayer_g_to_rb
                    .iter()
                    .all(|value| value.is_finite())
                && dir
                    .gamma_interlayer_b_to_rg
                    .iter()
                    .all(|value| value.is_finite()),
            "DIR coupler amount, inhibitions and matrix gammas must be finite",
        )?;
        require(
            dir.diffusion_size_um.is_finite()
                && dir.diffusion_size_um >= 0.0
                && dir.diffusion_tail_um.is_finite()
                && dir.diffusion_tail_um >= 0.0
                && dir.diffusion_tail_weight.is_finite()
                && dir.diffusion_tail_weight >= 0.0
                && dir.diffusion_tail_weight <= 1.0,
            "DIR diffusion size, tail and tail weight must be finite, non-negative and the tail weight at most one",
        )?;
    }
    // Debug taps and LUT/preview modes change the request semantics and are not
    // photographic controls; they stay rejected so diagnostics cannot silently
    // stand in for a saved frame.
    require(
        parameters.taps.collect.is_none()
            && parameters.taps.inject.is_none()
            && !parameters.debug.lut_mode
            && !parameters.settings.preview_mode
            && parameters.debug.return_film_log_raw != Some(true),
        "debug taps, LUT mode and preview mode are not saved-frame requests",
    )?;
    Ok(())
}

#[cfg(test)]
fn bounded_test_parameters(film: &str, print: &str) -> RuntimePhotoParams {
    let mut parameters = spektrafilm::init_params(film, print).unwrap();
    parameters.io.input_color_space = "sRGB".to_string();
    parameters.io.input_cctf_decoding = true;
    parameters.io.output_color_space = "sRGB".to_string();
    parameters.io.output_cctf_encoding = true;
    parameters.io.input_gamut_compress.active = false;
    parameters.io.output_gamut_compress.algorithm = "off".to_string();
    parameters.settings.rgb_to_raw_method = "mallett2019".to_string();
    parameters.settings.use_enlarger_lut = false;
    parameters.settings.use_scanner_lut = false;
    parameters.settings.use_fast_stats = true;
    parameters.camera.auto_exposure = false;
    parameters.camera.filter_uv = [0.0; 3];
    parameters.camera.filter_ir = [0.0; 3];
    parameters.debug.deactivate_spatial_effects = true;
    parameters.film_render.dir_couplers.active = false;
    parameters.print_render.glare.active = false;
    parameters.film_render.grain.sublayers_active = false;
    parameters.film_render.grain.blur = 0.0;
    parameters.film_render.grain.blur_dye_clouds_um = 0.0;
    parameters
}

#[cfg(test)]
pub(crate) fn vertical_fixture() -> RuntimePhotoParams {
    bounded_test_parameters("kodak_portra_400", "kodak_portra_endura")
}

/// Grain-only isolation: `deactivate_spatial_effects` would also zero the
/// layered dye/microstructure parameters, so every other spatial stage is
/// switched off explicitly instead.
#[cfg(test)]
pub(crate) fn grain_only_fixture() -> RuntimePhotoParams {
    let mut parameters = vertical_fixture();
    parameters.debug.deactivate_spatial_effects = false;
    parameters.film_render.halation.active = false;
    parameters.camera.diffusion_filter.active = false;
    parameters.enlarger.diffusion_filter.active = false;
    parameters.print_render.glare.active = false;
    parameters.camera.lens_blur_um = 0.0;
    parameters.enlarger.lens_blur = 0.0;
    parameters.scanner.lens_blur = 0.0;
    parameters.scanner.unsharp_mask = [0.0, 0.0];
    parameters
}

#[cfg(test)]
pub(crate) fn layered_grain_fixture() -> RuntimePhotoParams {
    let mut parameters = grain_only_fixture();
    parameters.film_render.grain.active = true;
    parameters.film_render.grain.sublayers_active = true;
    parameters.film_render.grain.blur = 0.0;
    parameters.film_render.grain.blur_dye_clouds_um = 0.0;
    parameters.film_render.grain.micro_structure = [0.0, 0.0];
    parameters
}

#[cfg(test)]
pub(crate) fn positive_fixture() -> RuntimePhotoParams {
    let mut parameters = bounded_test_parameters("kodak_ektachrome_100", "kodak_supra_endura");
    parameters.io.scan_film = true;
    parameters
}

/// Monochrome film on the 2302 B&W paper with the DIR couplers active so the
/// differential also covers the B&W same-layer coupler path. Spatial filters are
/// off so the result isolates the density/print-curve path and the `norm_cdfs`
/// lattice; the reversal stock scans the film and skips the print stage. The
/// production app preset states DIR off for the 2048 draft; that path is
/// covered by the 2048 Garnet gate.
#[cfg(test)]
pub(crate) fn monochrome_fixture(film: &str) -> RuntimePhotoParams {
    let mut parameters = bounded_test_parameters(film, "kodak_2302");
    parameters.io.scan_film = parameters.film.is_positive();
    parameters.debug.deactivate_spatial_effects = false;
    parameters.film_render.halation.active = false;
    parameters.camera.diffusion_filter.active = false;
    parameters.enlarger.diffusion_filter.active = false;
    parameters.print_render.glare.active = false;
    parameters.camera.lens_blur_um = 0.0;
    parameters.enlarger.lens_blur = 0.0;
    parameters.scanner.lens_blur = 0.0;
    parameters.scanner.unsharp_mask = [0.0, 0.0];
    parameters.film_render.dir_couplers.active = true;
    parameters
}

/// The full spatial effect set used to probe the fitted kernel envelope at
/// larger requested geometry. Holds the same halation and diffusion controls
/// as the app's Balanced spatial preset.
#[cfg(test)]
pub(crate) fn spatial_envelope_fixture() -> RuntimePhotoParams {
    let mut parameters = bounded_test_parameters("kodak_portra_400", "kodak_portra_endura");
    parameters.debug.deactivate_spatial_effects = false;
    parameters.film_render.halation.active = true;
    parameters.camera.diffusion_filter.active = true;
    parameters.camera.diffusion_filter.filter_family = "pro_mist".to_string();
    parameters.camera.diffusion_filter.strength = 0.5;
    parameters.enlarger.diffusion_filter.active = true;
    parameters.enlarger.diffusion_filter.filter_family = "black_pro_mist".to_string();
    parameters.enlarger.diffusion_filter.strength = 0.5;
    parameters
}

#[cfg(test)]
fn enable_halation(parameters: &mut RuntimePhotoParams) {
    parameters.debug.deactivate_spatial_effects = false;
    parameters.scanner.unsharp_mask = [0.0, 0.0];
}

#[cfg(test)]
pub(crate) fn halation_fixture() -> RuntimePhotoParams {
    let mut parameters = vertical_fixture();
    enable_halation(&mut parameters);
    parameters
}

/// Complete negative Recipe for the #63 integration matrix: every revised
/// spatial/stochastic operator plus the deferred pre-canonical DIR and Print
/// glare stages. DIR and Print glare are kept enabled and ordered but are not
/// part of the resolution-independence claim.
#[cfg(test)]
pub(crate) fn complete_recipe_fixture() -> RuntimePhotoParams {
    let mut parameters = bounded_test_parameters("kodak_portra_400", "kodak_portra_endura");
    parameters.debug.deactivate_spatial_effects = false;
    parameters.film_render.halation.active = true;
    parameters.camera.lens_blur_um = 8.0;
    parameters.camera.diffusion_filter.active = true;
    parameters.camera.diffusion_filter.filter_family = "pro_mist".to_string();
    parameters.camera.diffusion_filter.strength = 0.5;
    parameters.film_render.dir_couplers.active = true;
    parameters.film_render.grain.active = true;
    parameters.film_render.grain.sublayers_active = true;
    parameters.film_render.grain.blur = 0.65;
    parameters.film_render.grain.blur_dye_clouds_um = 1.0;
    parameters.film_render.grain.micro_structure = [0.2, 30.0];
    parameters.enlarger.diffusion_filter.active = true;
    parameters.enlarger.diffusion_filter.filter_family = "black_pro_mist".to_string();
    parameters.enlarger.diffusion_filter.strength = 0.5;
    parameters.enlarger.lens_blur = 10.0;
    parameters.scanner.lens_blur = 6.0;
    parameters.scanner.unsharp_mask = [0.7, 0.7];
    parameters.print_render.glare.active = true;
    parameters.print_render.glare.percent = 0.03;
    parameters.print_render.glare.roughness = 0.7;
    parameters.print_render.glare.blur = 0.5;
    parameters
}

#[cfg(test)]
pub(crate) fn complete_positive_recipe_fixture() -> RuntimePhotoParams {
    let mut parameters = complete_recipe_fixture();
    let direct = positive_fixture();
    parameters.film = direct.film;
    parameters.print = direct.print;
    parameters.io.scan_film = true;
    parameters
}

#[cfg(test)]
pub(crate) fn positive_halation_fixture() -> RuntimePhotoParams {
    let mut parameters = positive_fixture();
    enable_halation(&mut parameters);
    parameters
}

#[cfg(test)]
pub(crate) fn glare_fixture() -> RuntimePhotoParams {
    let mut parameters = vertical_fixture();
    parameters.print_render.glare.active = true;
    parameters.print_render.glare.percent = 0.03;
    parameters.print_render.glare.roughness = 0.7;
    parameters.print_render.glare.blur = 0.5;
    parameters
}

/// DIR-only fixtures: no grain, glare or camera/print spatial effects, so the
/// differential isolates the coupler matrix and interlayer diffusion.
#[cfg(test)]
pub(crate) fn dir_fixture(positive: bool, diffusion: bool) -> RuntimePhotoParams {
    let mut parameters = if positive {
        positive_fixture()
    } else {
        vertical_fixture()
    };
    parameters.film_render.grain.active = false;
    parameters.print_render.glare.active = false;
    parameters.film_render.halation.active = false;
    parameters.camera.diffusion_filter.active = false;
    parameters.enlarger.diffusion_filter.active = false;
    parameters.camera.lens_blur_um = 0.0;
    parameters.enlarger.lens_blur = 0.0;
    parameters.scanner.lens_blur = 0.0;
    parameters.scanner.unsharp_mask = [0.0, 0.0];
    parameters.film_render.dir_couplers.active = true;
    // `deactivate_spatial_effects` also zeros the stored DIR diffusion, so a
    // zero-diffusion fixture uses it deliberately.
    parameters.debug.deactivate_spatial_effects = !diffusion;
    parameters
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vertical_slice_plan_preserves_grain_and_rejects_an_out_of_envelope_recipe() {
        let recipe = BalancedRecipe::new(&vertical_fixture()).unwrap();
        let plan = recipe
            .plan(
                FrameGeometry::new(19, 13).unwrap(),
                DeviceFacts {
                    max_shared_memory_bytes: 16 * 1024,
                    max_workgroup_invocations: 64,
                    max_workgroup_count: [64, 64, 1],
                    max_workgroup_size: [8, 8, 1],
                    max_storage_buffer_range: 1024 * 1024,
                },
                0,
            )
            .unwrap();
        assert_eq!(
            plan.stages()
                .iter()
                .map(|stage| stage.contract.name)
                .collect::<Vec<_>>(),
            vec!["base", "grain", "print", "scan", "transform", "output"]
        );
        assert!(plan
            .stages()
            .iter()
            .all(|stage| stage.contract.numerical_contract == NumericalContract::ReassociatedF32));

        let mut dng = vertical_fixture();
        dng.io.input_color_space = "ProPhoto RGB".to_string();
        dng.io.input_cctf_decoding = false;
        assert!(BalancedRecipe::new(&dng).is_ok());

        let mut jpeg_double = vertical_fixture();
        jpeg_double.io.input_cctf_decoding = false;
        assert!(BalancedRecipe::new(&jpeg_double).is_ok());

        // A stored cutoff/width with a zero amount is the model's own no-op.
        let mut noop_filter = vertical_fixture();
        noop_filter.camera.filter_uv = [0.0, 410.0, 8.0];
        noop_filter.camera.filter_ir = [0.0, 675.0, 15.0];
        assert!(BalancedRecipe::new(&noop_filter).is_ok());

        // The owner removed the creative envelopes: active UV/IR filtering and
        // layered grain are admitted until full parity, possibly diverging.
        let mut active_filter = vertical_fixture();
        active_filter.camera.filter_ir = [0.5, 675.0, 15.0];
        assert!(BalancedRecipe::new(&active_filter).is_ok());
        let mut layered = vertical_fixture();
        layered.film_render.grain.sublayers_active = true;
        assert!(BalancedRecipe::new(&layered).is_ok());
        let mut sharpened = vertical_fixture();
        sharpened.scanner.lens_blur = 1.0;
        sharpened.scanner.unsharp_mask = [0.8, 0.4];
        sharpened.scanner.white_correction = true;
        sharpened.camera.lens_blur_um = 12.0;
        sharpened.enlarger.lens_blur = 1.5;
        sharpened.film_render.dir_couplers.active = true;
        assert!(BalancedRecipe::new(&sharpened).is_ok());
    }

    #[test]
    fn positive_scan_consumes_film_density_without_a_print_stage() {
        let parameters = positive_fixture();
        let recipe = BalancedRecipe::new(&parameters).unwrap();
        let plan = recipe
            .plan(
                FrameGeometry::new(19, 13).unwrap(),
                DeviceFacts {
                    max_shared_memory_bytes: 16 * 1024,
                    max_workgroup_invocations: 64,
                    max_workgroup_count: [64, 64, 1],
                    max_workgroup_size: [8, 8, 1],
                    max_storage_buffer_range: 1024 * 1024,
                },
                0,
            )
            .unwrap();
        assert_eq!(
            plan.stages()
                .iter()
                .map(|stage| stage.contract.name)
                .collect::<Vec<_>>(),
            vec!["base", "grain", "scan", "transform", "output"]
        );
        let scan = plan
            .stages()
            .iter()
            .find(|stage| stage.contract.name == "scan")
            .unwrap();
        assert_eq!(
            scan.contract.input_domain,
            crate::execution::ImageDomain::FilmDensity
        );
        assert_eq!(
            scan.contract.output_domain,
            crate::execution::ImageDomain::LinearXyz
        );
        assert!(!plan
            .stages()
            .iter()
            .any(|stage| stage.contract.name == "print"));

        let mut inconsistent = parameters.clone();
        inconsistent.io.scan_film = false;
        assert!(BalancedRecipe::new(&inconsistent).is_err());
        let mut negative_scan = vertical_fixture();
        negative_scan.io.scan_film = true;
        assert!(BalancedRecipe::new(&negative_scan).is_err());
        let mut other_positive = positive_fixture();
        other_positive.film = spektrafilm::profile::load_profile("fujifilm_provia_100f").unwrap();
        assert!(BalancedRecipe::new(&other_positive).is_ok());
        let mut calibrated = positive_fixture();
        calibrated.scanner.white_correction = true;
        assert!(BalancedRecipe::new(&calibrated).is_ok());
        let mut blurred = positive_fixture();
        blurred.debug.deactivate_spatial_effects = false;
        blurred.film_render.halation.active = false;
        blurred.camera.diffusion_filter.active = false;
        blurred.enlarger.diffusion_filter.active = false;
        blurred.scanner.lens_blur = 1.0;
        assert!(BalancedRecipe::new(&blurred).is_ok());
    }

    #[test]
    fn active_halation_splits_linear_exposure_from_nonlinear_development() {
        for (parameters, expected) in [
            (
                halation_fixture(),
                vec![
                    "expose",
                    "halation",
                    "develop",
                    "grain",
                    "print",
                    "scan",
                    "transform",
                    "output",
                ],
            ),
            (
                positive_halation_fixture(),
                vec![
                    "expose",
                    "halation",
                    "develop",
                    "grain",
                    "scan",
                    "transform",
                    "output",
                ],
            ),
        ] {
            let recipe = BalancedRecipe::new(&parameters).unwrap();
            let plan = recipe
                .plan(
                    FrameGeometry::new(131, 65).unwrap(),
                    DeviceFacts {
                        max_shared_memory_bytes: 16 * 1024,
                        max_workgroup_invocations: 64,
                        max_workgroup_count: [64, 64, 1],
                        max_workgroup_size: [8, 8, 1],
                        max_storage_buffer_range: 1024 * 1024,
                    },
                    0,
                )
                .unwrap();
            assert_eq!(
                plan.stages()
                    .iter()
                    .map(|stage| stage.contract.name)
                    .collect::<Vec<_>>(),
                expected
            );
            let develop = plan
                .stages()
                .iter()
                .find(|stage| stage.contract.name == "develop")
                .unwrap();
            assert_eq!(
                develop.contract.input_domain,
                crate::execution::ImageDomain::FilmExposure
            );
            assert_eq!(
                develop.contract.output_domain,
                crate::execution::ImageDomain::FilmDensity
            );
            assert!(!plan
                .stages()
                .iter()
                .any(|stage| stage.contract.name == "base"));
        }
    }

    #[test]
    fn print_glare_is_a_printing_only_xyz_stage_with_a_bounded_envelope() {
        let plan = |parameters: &RuntimePhotoParams| {
            BalancedRecipe::new(parameters)
                .unwrap()
                .plan(
                    FrameGeometry::new(131, 65).unwrap(),
                    DeviceFacts {
                        max_shared_memory_bytes: 16 * 1024,
                        max_workgroup_invocations: 64,
                        max_workgroup_count: [64, 64, 1],
                        max_workgroup_size: [8, 8, 1],
                        max_storage_buffer_range: 1024 * 1024,
                    },
                    7,
                )
                .unwrap()
        };
        let glare = glare_fixture();
        let planned = plan(&glare);
        let names = planned
            .stages()
            .iter()
            .map(|stage| stage.contract.name)
            .collect::<Vec<_>>();
        assert_eq!(
            names,
            vec![
                "base",
                "grain",
                "print",
                "scan",
                "print_glare",
                "transform",
                "output"
            ]
        );
        let stage = planned
            .stages()
            .iter()
            .find(|stage| stage.contract.name == "print_glare")
            .unwrap();
        assert_eq!(
            stage.contract.input_domain,
            crate::execution::ImageDomain::LinearXyz
        );
        assert_eq!(
            stage.contract.output_domain,
            crate::execution::ImageDomain::LinearXyz
        );
        assert_eq!(
            stage.contract.stochastic_identity,
            Some(crate::execution::StochasticIdentity {
                effect: "print_glare",
                channel: 0,
                sublayer: 0,
                seed: 7,
                draw: 0,
            })
        );

        // Combined spatial recipes keep halation ordering and add glare only
        // after the print scan.
        let mut combined = halation_fixture();
        combined.film_render.grain.active = false;
        combined.print_render.glare.active = true;
        assert_eq!(
            plan(&combined)
                .stages()
                .iter()
                .map(|stage| stage.contract.name)
                .collect::<Vec<_>>(),
            vec![
                "expose",
                "halation",
                "develop",
                "print",
                "scan",
                "print_glare",
                "transform",
                "output"
            ]
        );

        // Positive stocks scan film density, so an enabled print-glare flag is
        // inert rather than a rejected or double-inverted stage.
        let mut positive = positive_fixture();
        positive.print_render.glare.active = true;
        assert!(!plan(&positive)
            .stages()
            .iter()
            .any(|stage| stage.contract.name == "print_glare"));

        // A zero percentage is an exact no-op in Reference and must not create
        // a stage or a submission.
        let mut zero = glare_fixture();
        zero.print_render.glare.percent = 0.0;
        assert!(!plan(&zero)
            .stages()
            .iter()
            .any(|stage| stage.contract.name == "print_glare"));

        // Percent and roughness are no longer creatively bounded; the blur has
        // no artificial upper bound now that the IIR branch handles sigma >= 3.
        let mut strong = glare_fixture();
        strong.debug.deactivate_spatial_effects = false;
        strong.print_render.glare.percent = 1.5;
        strong.print_render.glare.roughness = 1.5;
        assert!(BalancedRecipe::new(&strong).is_ok());
        for value in [3.0, 4.5] {
            let mut admitted = glare_fixture();
            admitted.debug.deactivate_spatial_effects = false;
            admitted.print_render.glare.blur = value;
            assert!(
                BalancedRecipe::new(&admitted).is_ok(),
                "large-sigma glare blur {value} must be admitted"
            );
        }
        let mut rejected = glare_fixture();
        rejected.debug.deactivate_spatial_effects = false;
        rejected.print_render.glare.blur = -0.1;
        assert!(
            BalancedRecipe::new(&rejected)
                .unwrap_err()
                .to_string()
                .contains("finite and non-negative"),
            "negative blur was admitted"
        );
    }

    #[test]
    fn stocks_outside_the_validated_set_are_admitted_until_parity() {
        let plan = |parameters: &RuntimePhotoParams| {
            BalancedRecipe::new(parameters)
                .unwrap()
                .plan(
                    FrameGeometry::new(131, 65).unwrap(),
                    DeviceFacts {
                        max_shared_memory_bytes: 16 * 1024,
                        max_workgroup_invocations: 64,
                        max_workgroup_count: [64, 64, 1],
                        max_workgroup_size: [8, 8, 1],
                        max_storage_buffer_range: 1024 * 1024,
                    },
                    0,
                )
                .unwrap()
        };
        for (film, print, scan) in [
            ("kodak_ektar_100", "kodak_supra_endura", false),
            ("kodak_portra_800", "kodak_portra_endura", false),
            ("kodak_vision3_500t", "kodak_2383", false),
            ("fujifilm_provia_100f", "kodak_supra_endura", true),
        ] {
            let mut parameters = super::bounded_test_parameters(film, print);
            parameters.io.scan_film = scan;
            let names = plan(&parameters)
                .stages()
                .iter()
                .map(|stage| stage.contract.name)
                .collect::<Vec<_>>();
            assert_eq!(names.first(), Some(&"base"));
            assert_eq!(
                names.contains(&"print"),
                !scan,
                "{film} / {print} print stage mismatch"
            );
        }
    }

    #[test]
    fn grain_blur_has_a_continuous_positive_blur_gate() {
        let plan = |blur: f64| {
            let mut parameters = vertical_fixture();
            parameters.debug.deactivate_spatial_effects = false;
            parameters.film_render.grain.active = true;
            parameters.film_render.grain.blur = blur;
            parameters.film_render.halation.active = false;
            parameters.camera.diffusion_filter.active = false;
            parameters.enlarger.diffusion_filter.active = false;
            parameters.print_render.glare.active = false;
            parameters.scanner.lens_blur = 0.0;
            parameters.scanner.unsharp_mask = [0.0, 0.0];
            BalancedRecipe::new(&parameters)
                .unwrap()
                .plan(
                    FrameGeometry::new(131, 65).unwrap(),
                    DeviceFacts {
                        max_shared_memory_bytes: 16 * 1024,
                        max_workgroup_invocations: 64,
                        max_workgroup_count: [64, 64, 1],
                        max_workgroup_size: [8, 8, 1],
                        max_storage_buffer_range: 1024 * 1024,
                    },
                    0,
                )
                .unwrap()
        };
        // Canonical-2048 pixel conversion plus the continuous area-integrated
        // response: any positive stored blur is planned; only exact zero is a
        // no-op. The old 0.4 px activation gate is gone.
        assert!(!plan(0.0)
            .stages()
            .iter()
            .any(|stage| stage.contract.name == "grain_blur"));
        assert!(plan(0.1)
            .stages()
            .iter()
            .any(|stage| stage.contract.name == "grain_blur"));
        assert!(plan(0.4)
            .stages()
            .iter()
            .any(|stage| stage.contract.name == "grain_blur"));
        assert!(plan(0.41)
            .stages()
            .iter()
            .any(|stage| stage.contract.name == "grain_blur"));
    }

    #[test]
    fn positive_paper_calibration_mirrors_the_scalar_default_references() {
        let mut parameters = vertical_fixture();
        parameters.print.info.kind = "positive".to_string();
        parameters.scanner.white_correction = true;
        let calibration = super::calibration::compute(&parameters)
            .unwrap()
            .expect("calibration flags are active");
        assert!(calibration.m.is_finite() && calibration.q.is_finite());
        assert_eq!(calibration.film_exposure, 1.0);
        assert_eq!(calibration.print_exposure, 1.0);
        assert!(calibration.xyz_active());
    }

    #[test]
    fn debug_taps_lut_and_preview_modes_are_not_saved_frames() {
        for mutate in [
            (|p: &mut RuntimePhotoParams| p.debug.return_film_log_raw = Some(true))
                as fn(&mut RuntimePhotoParams),
            |p: &mut RuntimePhotoParams| p.debug.lut_mode = true,
            |p: &mut RuntimePhotoParams| p.settings.preview_mode = true,
            |p: &mut RuntimePhotoParams| {
                p.taps.inject = Some("{\"target\":\"film_log\"}".to_string());
            },
        ] {
            let mut parameters = vertical_fixture();
            mutate(&mut parameters);
            assert!(BalancedRecipe::new(&parameters)
                .unwrap_err()
                .to_string()
                .contains("not saved-frame requests"));
        }
    }

    fn planned_names(parameters: &RuntimePhotoParams) -> Vec<&'static str> {
        BalancedRecipe::new(parameters)
            .unwrap()
            .plan(
                FrameGeometry::new(131, 65).unwrap(),
                DeviceFacts {
                    max_shared_memory_bytes: 16 * 1024,
                    max_workgroup_invocations: 64,
                    max_workgroup_count: [64, 64, 1],
                    max_workgroup_size: [8, 8, 1],
                    max_storage_buffer_range: 1024 * 1024,
                },
                0,
            )
            .unwrap()
            .stages()
            .iter()
            .map(|stage| stage.contract.name)
            .collect()
    }

    #[test]
    fn dir_couplers_split_development_and_add_the_correction_stages() {
        // Pointwise-only DIR still forces the expose/develop split.
        assert_eq!(
            planned_names(&dir_fixture(false, false)),
            vec![
                "expose",
                "develop",
                "dir_correction",
                "develop_final",
                "print",
                "scan",
                "transform",
                "output"
            ]
        );
        // Interlayer diffusion adds the Gaussian and exponential-tail planes.
        assert_eq!(
            planned_names(&dir_fixture(false, true)),
            vec![
                "expose",
                "develop",
                "dir_correction",
                "dir_gaussian",
                "dir_tail",
                "develop_final",
                "print",
                "scan",
                "transform",
                "output"
            ]
        );
        // Positive stocks scan film density and never print.
        assert_eq!(
            planned_names(&dir_fixture(true, true)),
            vec![
                "expose",
                "develop",
                "dir_correction",
                "dir_gaussian",
                "dir_tail",
                "develop_final",
                "scan",
                "transform",
                "output"
            ]
        );
        // Inactive DIR keeps the fused base path and its arithmetic.
        assert_eq!(
            planned_names(&vertical_fixture()),
            vec!["base", "grain", "print", "scan", "transform", "output"]
        );

        let recipe = BalancedRecipe::new(&dir_fixture(false, true)).unwrap();
        let plan = recipe
            .plan(
                FrameGeometry::new(131, 65).unwrap(),
                DeviceFacts {
                    max_shared_memory_bytes: 16 * 1024,
                    max_workgroup_invocations: 64,
                    max_workgroup_count: [64, 64, 1],
                    max_workgroup_size: [8, 8, 1],
                    max_storage_buffer_range: 1024 * 1024,
                },
                0,
            )
            .unwrap();
        let planes = |name: &str| {
            plan.stages()
                .iter()
                .find(|stage| stage.contract.name == name)
                .unwrap()
                .contract
                .persistent_plane
        };
        assert_eq!(planes("dir_correction"), PersistentPlane::None);
        assert_eq!(planes("dir_gaussian"), PersistentPlane::Rgb);
        assert_eq!(planes("dir_tail"), PersistentPlane::Rgb);
        assert_eq!(planes("develop_final"), PersistentPlane::Rgb);
        let pointwise = BalancedRecipe::new(&dir_fixture(false, false)).unwrap();
        let pointwise = pointwise
            .plan(
                FrameGeometry::new(131, 65).unwrap(),
                DeviceFacts {
                    max_shared_memory_bytes: 16 * 1024,
                    max_workgroup_invocations: 64,
                    max_workgroup_count: [64, 64, 1],
                    max_workgroup_size: [8, 8, 1],
                    max_storage_buffer_range: 1024 * 1024,
                },
                0,
            )
            .unwrap();
        let final_planes = pointwise
            .stages()
            .iter()
            .find(|stage| stage.contract.name == "develop_final")
            .unwrap()
            .contract
            .persistent_plane;
        assert_eq!(final_planes, PersistentPlane::None);
    }

    #[test]
    fn dir_couplers_reject_nonphysical_diffusion_and_nonfinite_amount() {
        let mut negative_weight = dir_fixture(false, true);
        negative_weight
            .film_render
            .dir_couplers
            .diffusion_tail_weight = -0.1;
        assert!(BalancedRecipe::new(&negative_weight)
            .unwrap_err()
            .to_string()
            .contains("non-negative"));

        let mut negative_size = dir_fixture(false, true);
        negative_size.film_render.dir_couplers.diffusion_size_um = -1.0;
        assert!(BalancedRecipe::new(&negative_size)
            .unwrap_err()
            .to_string()
            .contains("non-negative"));

        let mut nonfinite = dir_fixture(false, true);
        nonfinite.film_render.dir_couplers.amount = f64::NAN;
        assert!(BalancedRecipe::new(&nonfinite)
            .unwrap_err()
            .to_string()
            .contains("finite"));

        // A zero amount is the model's own no-op and remains admitted.
        let mut zero = dir_fixture(false, true);
        zero.film_render.dir_couplers.amount = 0.0;
        assert!(BalancedRecipe::new(&zero).is_ok());
    }

    #[test]
    fn layered_grain_uses_one_plane_and_the_positive_blur_gate() {
        let plan = |parameters: &RuntimePhotoParams| {
            BalancedRecipe::new(parameters)
                .unwrap()
                .plan(
                    FrameGeometry::new(131, 65).unwrap(),
                    DeviceFacts {
                        max_shared_memory_bytes: 16 * 1024,
                        max_workgroup_invocations: 64,
                        max_workgroup_count: [64, 64, 1],
                        max_workgroup_size: [8, 8, 1],
                        max_storage_buffer_range: 1024 * 1024,
                    },
                    3,
                )
                .unwrap()
        };
        let grain_planes = |parameters: &RuntimePhotoParams| {
            plan(parameters)
                .stages()
                .iter()
                .find(|stage| stage.contract.name == "grain")
                .unwrap()
                .contract
                .persistent_plane
        };

        // The layered model always keeps one persistent plane and blurs for any
        // positive grain blur.
        let mut layered = layered_grain_fixture();
        layered.film_render.grain.blur = 0.1;
        assert_eq!(grain_planes(&layered), PersistentPlane::Scalar);
        assert!(plan(&layered)
            .stages()
            .iter()
            .any(|stage| stage.contract.name == "grain_blur"));

        // An exact zero blur is the model's own no-op.
        let layered_zero = layered_grain_fixture();
        assert_eq!(grain_planes(&layered_zero), PersistentPlane::Scalar);
        assert!(!plan(&layered_zero)
            .stages()
            .iter()
            .any(|stage| stage.contract.name == "grain_blur"));

        // The single-layer model keeps no persistent plane and uses the same
        // continuous positive-blur gate (no 0.4 px activation).
        let mut single = grain_only_fixture();
        single.film_render.grain.active = true;
        single.film_render.grain.sublayers_active = false;
        single.film_render.grain.blur = 0.0;
        assert_eq!(grain_planes(&single), PersistentPlane::None);
        assert!(!plan(&single)
            .stages()
            .iter()
            .any(|stage| stage.contract.name == "grain_blur"));
        single.film_render.grain.blur = 0.1;
        assert!(plan(&single)
            .stages()
            .iter()
            .any(|stage| stage.contract.name == "grain_blur"));
        single.film_render.grain.blur = 0.41;
        assert!(plan(&single)
            .stages()
            .iter()
            .any(|stage| stage.contract.name == "grain_blur"));
    }

    #[test]
    fn layered_grain_rejects_incomplete_tables_and_nonphysical_parameters() {
        let mut missing = layered_grain_fixture();
        missing.film.data.density_curves_layers.pop();
        assert!(BalancedRecipe::new(&missing)
            .unwrap_err()
            .to_string()
            .contains("three-sublayer"));

        let mut malformed = layered_grain_fixture();
        malformed.film.data.density_curves_layers[0][0] = vec![0.0, 0.0];
        assert!(BalancedRecipe::new(&malformed)
            .unwrap_err()
            .to_string()
            .contains("three-sublayer"));

        let mut scale = layered_grain_fixture();
        scale.film_render.grain.particle_scale_layers[1] = 0.0;
        assert!(BalancedRecipe::new(&scale)
            .unwrap_err()
            .to_string()
            .contains("layer scales"));

        for mutate in [
            (|p: &mut RuntimePhotoParams| p.film_render.grain.blur_dye_clouds_um = -1.0)
                as fn(&mut RuntimePhotoParams),
            |p: &mut RuntimePhotoParams| p.film_render.grain.micro_structure[1] = -1.0,
            |p: &mut RuntimePhotoParams| p.film_render.grain.micro_structure[0] = f64::NAN,
        ] {
            let mut parameters = layered_grain_fixture();
            mutate(&mut parameters);
            assert!(BalancedRecipe::new(&parameters)
                .unwrap_err()
                .to_string()
                .contains("dye/microstructure"));
        }
    }

    #[test]
    fn layered_grain_requires_only_one_scalar_plane_at_3072() {
        let plan = BalancedRecipe::new(&layered_grain_fixture())
            .unwrap()
            .plan_with_budget(
                FrameGeometry::new(3072, 2304).unwrap(),
                DeviceFacts {
                    max_shared_memory_bytes: 64 * 1024,
                    max_workgroup_invocations: 1024,
                    max_workgroup_count: [65535, 65535, 1],
                    max_workgroup_size: [256, 256, 64],
                    max_storage_buffer_range: u32::MAX as u64,
                },
                ResourceBudget::native_working_set(512 * 1024 * 1024),
                3,
            )
            .unwrap();
        // Two 81 MiB RGB canvases and a single 27 MiB channel.
        assert_eq!(
            plan.certificate().owner_bytes["frame_local_device"],
            198_180_864
        );
    }

    #[test]
    fn persistent_plane_requirement_is_typed_and_certified_exactly() {
        let device = DeviceFacts {
            max_shared_memory_bytes: 64 * 1024,
            max_workgroup_invocations: 1024,
            max_workgroup_count: [65535, 65535, 1],
            max_workgroup_size: [256, 256, 64],
            max_storage_buffer_range: u32::MAX as u64,
        };
        let with_grain = |mut params: RuntimePhotoParams| {
            params.film_render.grain = layered_grain_fixture().film_render.grain;
            params
        };
        let inactive_dir = {
            let mut params = dir_fixture(false, false);
            params.film_render.dir_couplers.active = false;
            params
        };
        let cases = [
            ("grain", layered_grain_fixture(), PersistentPlane::Scalar),
            (
                "spatial DIR",
                dir_fixture(false, true),
                PersistentPlane::Rgb,
            ),
            (
                "spatial DIR and grain",
                with_grain(dir_fixture(false, true)),
                PersistentPlane::Rgb,
            ),
            (
                "non-spatial DIR",
                dir_fixture(false, false),
                PersistentPlane::None,
            ),
            (
                "non-spatial DIR and grain",
                with_grain(dir_fixture(false, false)),
                PersistentPlane::Scalar,
            ),
            ("inactive DIR", inactive_dir.clone(), PersistentPlane::None),
            (
                "inactive DIR and grain",
                with_grain(inactive_dir),
                PersistentPlane::Scalar,
            ),
        ];
        // 3072x2304: 27 MiB scalar versus 81 MiB RGB; 131x65 exercises the
        // 256-byte alignment of each plane independently.
        for (width, height, scalar, rgb) in [
            (3072usize, 2304usize, 28_311_552u64, 84_934_656u64),
            (131, 65, 34_304, 102_400),
        ] {
            let geometry = FrameGeometry::new(width, height).unwrap();
            for (label, params, expected) in &cases {
                let recipe = BalancedRecipe::new(params).unwrap();
                let plan_at = |budget| {
                    recipe.plan_for_input_with_override(
                        geometry,
                        device,
                        ResourceBudget::native_working_set(budget),
                        3,
                        FrameInputMemory::UnspecifiedSource,
                        crate::execution::ScheduleOverride::ForceFullFrame,
                    )
                };
                let roomy = plan_at(1024 * 1024 * 1024).unwrap();
                let certificate = roomy.certificate();
                assert_eq!(certificate.persistent_plane, *expected, "{label}");
                let plane = match expected {
                    PersistentPlane::None => 0,
                    PersistentPlane::Scalar => scalar,
                    PersistentPlane::Rgb => rgb,
                };
                let canvases = if roomy.shared_input_canvas() { 0 } else { 2 };
                assert_eq!(
                    certificate.owner_bytes["frame_local_device"],
                    canvases * rgb + plane,
                    "{label} {width}x{height}"
                );
                let required = certificate.total_predicted_bytes;
                assert!(plan_at(required).is_ok(), "{label}: certified total");
                let rejected = plan_at(required - 1).unwrap_err().to_string();
                assert!(
                    rejected.contains(&format!("needs {required} bytes")),
                    "{label}: {rejected}"
                );
            }
        }
        assert_eq!(84_934_656 - 28_311_552, 54 * 1024 * 1024);
    }

    #[test]
    fn dir_couplers_and_layered_grain_share_one_persistent_plane() {
        let mut parameters = dir_fixture(false, true);
        parameters.film_render.grain.active = true;
        parameters.film_render.grain.sublayers_active = true;
        parameters.film_render.grain.blur = 0.0;
        parameters.film_render.grain.blur_dye_clouds_um = 0.0;
        parameters.film_render.grain.micro_structure = [0.0, 0.0];
        let recipe = BalancedRecipe::new(&parameters).unwrap();
        let plan = recipe
            .plan(
                FrameGeometry::new(131, 65).unwrap(),
                DeviceFacts {
                    max_shared_memory_bytes: 16 * 1024,
                    max_workgroup_invocations: 64,
                    max_workgroup_count: [64, 64, 1],
                    max_workgroup_size: [8, 8, 1],
                    max_storage_buffer_range: 1024 * 1024,
                },
                3,
            )
            .unwrap();
        assert!(!plan.shared_input_canvas());
        let names = plan
            .stages()
            .iter()
            .map(|stage| stage.contract.name)
            .collect::<Vec<_>>();
        for required in [
            "expose",
            "develop",
            "dir_correction",
            "dir_gaussian",
            "dir_tail",
            "develop_final",
            "grain",
        ] {
            assert!(names.contains(&required), "missing {required}");
        }
        let maximum_planes = plan
            .stages()
            .iter()
            .map(|stage| stage.contract.persistent_plane)
            .max()
            .unwrap();
        assert_eq!(maximum_planes, PersistentPlane::Rgb);
        let grain = plan
            .stages()
            .iter()
            .find(|stage| stage.contract.name == "grain")
            .unwrap();
        assert_eq!(grain.contract.persistent_plane, PersistentPlane::Scalar);
        // Grain still consumes the post-DIR density and keeps its identity.
        assert_eq!(
            grain.contract.input_domain,
            crate::execution::ImageDomain::FilmDensity
        );
        assert_eq!(
            grain
                .contract
                .stochastic_identity
                .map(|identity| identity.effect),
            Some("grain")
        );
    }

    #[test]
    fn fitted_spatial_envelope_covers_2048_and_caps_larger_geometry() {
        use super::diffusion::{DiffusionFit, MAX_FITTED_RADIUS};
        use super::halation::{HalationFit, MAX_RADIUS};

        let parameters = spatial_envelope_fixture();
        let film_format_um = parameters.camera.film_format_mm * 1000.0;
        let fit_diffusion = |diffusion: &spektrafilm::params::DiffusionFilterParams,
                             width: usize,
                             height: usize| {
            let pixel_size_um = film_format_um / width.max(height) as f64;
            DiffusionFit::new(diffusion, width, height, pixel_size_um)
        };

        // The 2048-class target fits every fitted operator.
        let camera = fit_diffusion(&parameters.camera.diffusion_filter, 2048, 1536)
            .unwrap()
            .expect("camera diffusion is active");
        let enlarger = fit_diffusion(&parameters.enlarger.diffusion_filter, 2048, 1536)
            .unwrap()
            .expect("enlarger diffusion is active");
        let halation = HalationFit::new(&parameters, 2048, 1536).unwrap();
        assert!(camera.reference_radius <= MAX_FITTED_RADIUS as u32);
        assert!(enlarger.reference_radius <= MAX_FITTED_RADIUS as u32);
        assert!(halation.maximum_radius() <= MAX_RADIUS as u32);
        for channel in 0..3 {
            assert!((camera.channel_energy(channel) - 1.0).abs() < 1.0e-6);
            assert!((enlarger.channel_energy(channel) - 1.0).abs() < 1.0e-6);
        }
        eprintln!(
            "2048 radii: camera {} px, enlarger {} px, halation {} px",
            camera.reference_radius,
            enlarger.reference_radius,
            halation.maximum_radius()
        );

        // At 3072 the native-pitch camera Pro-Mist halo grows past the
        // 1024-pixel construction envelope, but the canonical-2048 long-range
        // fit is admitted and remains bounded. The enlarger kernel and the
        // 128-pixel halation support still fit.
        let camera_3072 = fit_diffusion(&parameters.camera.diffusion_filter, 3072, 2304)
            .unwrap()
            .expect("3072 camera diffusion is admitted by the canonical fit");
        assert!(camera_3072.reference_radius > MAX_FITTED_RADIUS as u32);
        assert!(camera_3072.canonical);
        assert!(camera_3072.canonical_radius <= MAX_FITTED_RADIUS as u32);
        for channel in 0..3 {
            assert!((camera_3072.channel_energy(channel) - 1.0).abs() < 1.0e-6);
        }
        fit_diffusion(&parameters.enlarger.diffusion_filter, 3072, 2304)
            .unwrap()
            .expect("3072 enlarger diffusion fits");
        HalationFit::new(&parameters, 3072, 2304).unwrap();

        // A 50 MP frame still fits the halation support; a 200 MP frame does not.
        // Diffusion is already outside its reference-radius envelope at both.
        HalationFit::new(&parameters, 8160, 6120).unwrap();
        let error = HalationFit::new(&parameters, 16320, 12240)
            .expect_err("200 MP halation must leave the 128-pixel support");
        assert!(
            format!("{error:?}").contains("128-pixel fitted envelope"),
            "unexpected 200 MP rejection: {error:?}"
        );
    }

    #[test]
    fn default_3072_fits_the_execution_envelope_and_full_sensor_is_rejected() {
        let parameters = bounded_test_parameters("kodak_portra_400", "kodak_portra_endura");
        let recipe = BalancedRecipe::new(&parameters).unwrap();
        let device = DeviceFacts {
            max_shared_memory_bytes: 64 * 1024,
            max_workgroup_invocations: 1024,
            max_workgroup_count: [65535, 65535, 1],
            max_workgroup_size: [256, 256, 64],
            max_storage_buffer_range: u32::MAX as u64,
        };
        let plan = recipe
            .plan_for_input(
                FrameGeometry::new(3072, 2304).unwrap(),
                device,
                ResourceBudget::native_working_set(WORKING_SET_BUDGET),
                1,
                FrameInputMemory::DirectF32 {
                    bytes: 3072u64 * 2304 * 12,
                },
            )
            .expect("direct f32 3072 must fit the 256 MiB envelope");
        assert!(plan.shared_input_canvas());
        assert!(
            plan.certificate().total_predicted_bytes <= 256 * 1024 * 1024,
            "3072 predicted {} bytes",
            plan.certificate().total_predicted_bytes
        );
        assert_eq!(plan.certificate().owner_bytes["frame_local_device"], 0);
        assert_eq!(
            plan.certificate().owner_bytes["host_staging"],
            3072u64 * 2304 * 12
        );
        assert!(
            recipe
                .plan(FrameGeometry::new(3072, 2304).unwrap(), device, 1)
                .is_err(),
            "unspecified source 3072 conservatively exceeds 256 MiB due to f64->f32 conversion"
        );
        let adaptive_plan = recipe
            .plan_with_budget(
                FrameGeometry::new(3072, 2304).unwrap(),
                device,
                ResourceBudget::native_working_set(512 * 1024 * 1024),
                1,
            )
            .expect("adaptive 512 MiB admits unspecified-source 3072");
        assert!(adaptive_plan.shared_input_canvas());

        let error = recipe
            .plan(FrameGeometry::new(8160, 6120).unwrap(), device, 1)
            .expect_err("full sensor must exceed the 256 MiB Balanced envelope");
        let message = format!("{error:?}");
        assert!(message.contains("8160x6120"), "{message}");
        assert!(message.contains("256 MiB"), "{message}");
        assert!(message.contains("accepted envelope"), "{message}");
        assert!(message.contains("needs"), "{message}");
    }

    #[test]
    fn full_spatial_3072_is_admitted_by_the_canonical_diffusion_fit() {
        let parameters = spatial_envelope_fixture();
        let recipe = BalancedRecipe::new(&parameters).unwrap();
        let device = DeviceFacts {
            max_shared_memory_bytes: 64 * 1024,
            max_workgroup_invocations: 1024,
            max_workgroup_count: [65535, 65535, 1],
            max_workgroup_size: [256, 256, 64],
            max_storage_buffer_range: u32::MAX as u64,
        };
        // The fixed 256 MiB test/fallback budget still rejects this heavy
        // combined recipe for a genuine resource reason, not the obsolete
        // native-radius fit envelope.
        let error = recipe
            .plan(FrameGeometry::new(3072, 2304).unwrap(), device, 1)
            .expect_err("full spatial 3072 exceeds the fixed 256 MiB envelope");
        let message = format!("{error:?}");
        assert!(
            message.contains("256 MiB"),
            "expected a resource-budget rejection, got: {message}"
        );
        assert!(!message.contains("fitted radius envelope"), "{message}");

        // An adaptive device budget that fits admits the same complete plan
        // with every diffusion/halation stage present.
        let plan = recipe
            .plan_with_budget(
                FrameGeometry::new(3072, 2304).unwrap(),
                device,
                ResourceBudget::native_working_set(512 * 1024 * 1024),
                1,
            )
            .expect("full spatial 3072 must fit an admitting device budget");
        assert!(
            plan.certificate().total_predicted_bytes <= 512 * 1024 * 1024,
            "3072 predicted {} bytes",
            plan.certificate().total_predicted_bytes
        );
        let names = plan
            .stages()
            .iter()
            .map(|stage| stage.contract.name)
            .collect::<Vec<_>>();
        assert!(names.contains(&"camera_diffusion"));
        assert!(names.contains(&"enlarger_diffusion"));
        assert!(names.contains(&"halation"));

        // A genuinely over-budget geometry still rejects before submission.
        let error = recipe
            .plan(FrameGeometry::new(16320, 12240).unwrap(), device, 1)
            .expect_err("200 MP must exceed the fixed Balanced envelope");
        assert!(
            format!("{error:?}").contains("256 MiB") || format!("{error:?}").contains("halation"),
            "unexpected rejection: {error:?}"
        );
    }

    #[test]
    fn canonical_diffusion_admits_4096_and_bounds_6144_by_resources() {
        let mut parameters = grain_only_fixture();
        parameters.camera.diffusion_filter.active = true;
        parameters.camera.diffusion_filter.filter_family = "pro_mist".to_string();
        parameters.camera.diffusion_filter.strength = 1.0;
        let device = DeviceFacts {
            max_shared_memory_bytes: 64 * 1024,
            max_workgroup_invocations: 1024,
            max_workgroup_count: [65535, 65535, 1],
            max_workgroup_size: [256, 256, 64],
            max_storage_buffer_range: u32::MAX as u64,
        };
        for family in spektrafilm::model::diffusion::DIFFUSION_FAMILIES {
            parameters.camera.diffusion_filter.filter_family = family.to_string();
            let recipe = BalancedRecipe::new(&parameters).unwrap();
            let plan = recipe
                .plan_with_budget(
                    FrameGeometry::new(4096, 3072).unwrap(),
                    device,
                    ResourceBudget::native_working_set(ADAPTIVE_CEILING),
                    1,
                )
                .unwrap_or_else(|error| panic!("{family} 4096 plan: {error:?}"));
            assert!(plan
                .stages()
                .iter()
                .any(|stage| stage.contract.name == "camera_diffusion"));
            assert!(
                plan.certificate().total_predicted_bytes <= ADAPTIVE_CEILING,
                "{family} 4096 predicted {} bytes",
                plan.certificate().total_predicted_bytes
            );
            eprintln!(
                "{family} 4096 diffusion plan predicted {} bytes",
                plan.certificate().total_predicted_bytes
            );
        }
        // The widest family drives the 6144 boundary check.
        parameters.camera.diffusion_filter.filter_family = "cinebloom".to_string();
        let recipe = BalancedRecipe::new(&parameters).unwrap();

        // 6144 is a validation target, not an automatic admission. If the
        // adaptive ceiling rejects it, the failure must be a resource/ledger
        // rejection, never the obsolete fitted-radius envelope.
        let large = recipe.plan_with_budget(
            FrameGeometry::new(6144, 4096).unwrap(),
            device,
            ResourceBudget::native_working_set(2 * 1024 * 1024 * 1024),
            1,
        );
        eprintln!(
            "6144 halation 2 GiB plan: {:?}",
            large
                .as_ref()
                .map(|plan| plan.certificate().total_predicted_bytes)
        );
        match recipe.plan_with_budget(
            FrameGeometry::new(6144, 4096).unwrap(),
            device,
            ResourceBudget::native_working_set(ADAPTIVE_CEILING),
            1,
        ) {
            Ok(plan) => {
                assert!(plan
                    .stages()
                    .iter()
                    .any(|stage| stage.contract.name == "camera_diffusion"));
                eprintln!(
                    "6144 diffusion plan admitted at {} bytes",
                    plan.certificate().total_predicted_bytes
                );
            }
            Err(error) => {
                let message = format!("{error:?}");
                eprintln!("6144 diffusion plan rejected: {message}");
                assert!(
                    message.contains("MiB") || message.contains("envelope"),
                    "unexpected 6144 rejection: {message}"
                );
                assert!(
                    !message.contains("canonical fitted radius"),
                    "6144 must not fail on the fitted radius: {message}"
                );
            }
        }
    }

    #[test]
    fn positive_scanning_skips_the_enlarger_print_placement() {
        let mut parameters = positive_fixture();
        parameters.debug.deactivate_spatial_effects = false;
        parameters.film_render.halation.active = false;
        parameters.film_render.grain.active = false;
        parameters.film_render.dir_couplers.active = false;
        parameters.print_render.glare.active = false;
        parameters.camera.lens_blur_um = 0.0;
        parameters.enlarger.lens_blur = 0.0;
        parameters.scanner.lens_blur = 0.0;
        parameters.scanner.unsharp_mask = [0.0, 0.0];
        parameters.camera.diffusion_filter.active = true;
        parameters.camera.diffusion_filter.filter_family = "pro_mist".to_string();
        parameters.enlarger.diffusion_filter.active = true;
        parameters.enlarger.diffusion_filter.filter_family = "cinebloom".to_string();
        let recipe = BalancedRecipe::new(&parameters).unwrap();
        let plan = recipe
            .plan(
                FrameGeometry::new(2048, 1536).unwrap(),
                DeviceFacts {
                    max_shared_memory_bytes: 64 * 1024,
                    max_workgroup_invocations: 1024,
                    max_workgroup_count: [65535, 65535, 1],
                    max_workgroup_size: [256, 256, 64],
                    max_storage_buffer_range: u32::MAX as u64,
                },
                1,
            )
            .unwrap();
        let names = plan
            .stages()
            .iter()
            .map(|stage| stage.contract.name)
            .collect::<Vec<_>>();
        assert!(names.contains(&"camera_diffusion"));
        assert!(!names.contains(&"enlarger_diffusion"), "{names:?}");
        assert!(!names.contains(&"print"), "{names:?}");
        assert!(!names.contains(&"print_expose"), "{names:?}");
        assert!(!names.contains(&"print_develop"), "{names:?}");
        let spatial = super::spatial::get(&parameters, "positive", 2048, 1536).unwrap();
        assert!(spatial.enlarger_diffusion.is_none());
    }

    #[test]
    fn combined_camera_and_enlarger_diffusion_preserve_domains_and_order() {
        let mut parameters = grain_only_fixture();
        parameters.camera.diffusion_filter.active = true;
        parameters.camera.diffusion_filter.filter_family = "pro_mist".to_string();
        parameters.enlarger.diffusion_filter.active = true;
        parameters.enlarger.diffusion_filter.filter_family = "black_pro_mist".to_string();
        let recipe = BalancedRecipe::new(&parameters).unwrap();
        let plan = recipe
            .plan(
                FrameGeometry::new(2048, 1536).unwrap(),
                DeviceFacts {
                    max_shared_memory_bytes: 64 * 1024,
                    max_workgroup_invocations: 1024,
                    max_workgroup_count: [65535, 65535, 1],
                    max_workgroup_size: [256, 256, 64],
                    max_storage_buffer_range: u32::MAX as u64,
                },
                1,
            )
            .unwrap();
        let names = plan
            .stages()
            .iter()
            .map(|stage| stage.contract.name)
            .collect::<Vec<_>>();
        let position = |name: &str| {
            names
                .iter()
                .position(|candidate| *candidate == name)
                .unwrap()
        };
        assert!(
            position("camera_diffusion") < position("print_expose"),
            "{names:?}"
        );
        assert!(
            position("print_expose") < position("enlarger_diffusion"),
            "{names:?}"
        );
        assert!(
            position("enlarger_diffusion") < position("print_develop"),
            "{names:?}"
        );
        let camera = plan
            .stages()
            .iter()
            .find(|stage| stage.contract.name == "camera_diffusion")
            .unwrap();
        let enlarger = plan
            .stages()
            .iter()
            .find(|stage| stage.contract.name == "enlarger_diffusion")
            .unwrap();
        assert_eq!(
            camera.contract.input_domain,
            crate::execution::ImageDomain::FilmExposure
        );
        assert_eq!(
            camera.contract.output_domain,
            crate::execution::ImageDomain::FilmExposure
        );
        assert_eq!(
            enlarger.contract.input_domain,
            crate::execution::ImageDomain::PrintExposure
        );
        assert_eq!(
            enlarger.contract.output_domain,
            crate::execution::ImageDomain::PrintExposure
        );
        assert!(camera.contract.finite_support_scratch_bytes.unwrap() > 0);
        assert!(enlarger.contract.finite_support_scratch_bytes.unwrap() > 0);
        assert_eq!(camera.contract.persistent_plane, PersistentPlane::None);
        assert_eq!(enlarger.contract.persistent_plane, PersistentPlane::None);
        // No double application: each placement owns one prepared fit.
        let spatial = super::spatial::get(&parameters, "combined", 2048, 1536).unwrap();
        assert!(spatial.camera_diffusion.is_some());
        assert!(spatial.enlarger_diffusion.is_some());
        assert_ne!(
            spatial.camera_diffusion.as_ref().unwrap(),
            spatial.enlarger_diffusion.as_ref().unwrap()
        );
    }

    #[test]
    fn striped_canonical_halation_certifies_grid_and_dispatch_limits() {
        use crate::execution::{FrameInputMemory, ScheduleOverride};

        let mut parameters = grain_only_fixture();
        parameters.film_render.grain.active = false;
        parameters.film_render.dir_couplers.active = false;
        parameters.film_render.halation.active = true;
        let recipe = BalancedRecipe::new(&parameters).unwrap();
        let geometry = FrameGeometry::new(3072, 2304).unwrap();
        let device = DeviceFacts {
            max_shared_memory_bytes: 16 * 1024,
            max_workgroup_invocations: 64,
            max_workgroup_count: [384, 192, 1],
            max_workgroup_size: [8, 8, 1],
            max_storage_buffer_range: 2048 * 1536 * 12,
        };
        let plan = |device| {
            recipe.plan_for_input_with_override(
                geometry,
                device,
                ResourceBudget::native_working_set(320 * 1024 * 1024),
                0,
                FrameInputMemory::DirectF32 {
                    bytes: (geometry.pixels() * 12) as u64,
                },
                ScheduleOverride::ForceStriped { stripe_height: 127 },
            )
        };
        let admitted = plan(device).unwrap();
        assert!(
            admitted.certificate().owner_bytes["finite_support_scratch"]
                >= device.max_storage_buffer_range * 3
        );
        let automatic = recipe
            .plan_for_input(
                geometry,
                DeviceFacts {
                    max_workgroup_count: [384, 288, 1],
                    max_storage_buffer_range: (geometry.pixels() * 12) as u64,
                    ..device
                },
                ResourceBudget::native_working_set(320 * 1024 * 1024),
                0,
                FrameInputMemory::DirectF32 {
                    bytes: (geometry.pixels() * 12) as u64,
                },
            )
            .unwrap();
        assert!(matches!(
            automatic.schedule(),
            crate::execution::ExecutionScheduleKind::StripedFiniteSupport { .. }
        ));
        for (device, limit) in [
            (
                DeviceFacts {
                    max_storage_buffer_range: device.max_storage_buffer_range - 1,
                    ..device
                },
                "maxStorageBufferRange",
            ),
            (
                DeviceFacts {
                    max_workgroup_count: [384, 191, 1],
                    ..device
                },
                "maxComputeWorkGroupCountY",
            ),
            (
                DeviceFacts {
                    max_workgroup_count: [383, 192, 1],
                    ..device
                },
                "maxComputeWorkGroupCountX",
            ),
            (
                DeviceFacts {
                    max_shared_memory_bytes: 2063,
                    ..device
                },
                "maxComputeSharedMemorySize",
            ),
        ] {
            let error = plan(device).unwrap_err().to_string();
            assert!(error.contains(limit), "{error}");
        }
    }

    #[test]
    fn canonical_halation_plan_admits_strong_4608_and_bounds_6144_by_resources() {
        let mut parameters = halation_fixture();
        parameters.film_render.grain.active = false;
        parameters.debug.deactivate_stochastic_effects = true;
        parameters.film_render.dir_couplers.active = false;
        parameters.print_render.glare.active = false;
        parameters.film_render.halation.halation_spatial_scale = 2.0;
        let recipe = BalancedRecipe::new(&parameters).unwrap();
        let device = DeviceFacts {
            max_shared_memory_bytes: 64 * 1024,
            max_workgroup_invocations: 1024,
            max_workgroup_count: [65535, 65535, 1],
            max_workgroup_size: [256, 256, 64],
            max_storage_buffer_range: u32::MAX as u64,
        };
        let plan = recipe
            .plan_with_budget(
                FrameGeometry::new(4608, 3072).unwrap(),
                device,
                ResourceBudget::native_working_set(ADAPTIVE_CEILING),
                1,
            )
            .expect("strong halation at 4608 must use the canonical fit");
        let halation = plan
            .stages()
            .iter()
            .find(|stage| stage.contract.name == "halation")
            .expect("halation stage");
        assert!(
            halation.contract.finite_support_scratch_bytes.unwrap() > 0,
            "canonical halation must declare its scratch"
        );
        // The full-frame fit can run at 6144 with enough memory. A budget
        // below the decoded input conversion peak rules out either schedule.
        let large = recipe
            .plan_with_budget(
                FrameGeometry::new(6144, 4096).unwrap(),
                device,
                ResourceBudget::native_working_set(2 * 1024 * 1024 * 1024),
                1,
            )
            .expect("6144 canonical halation must fit a 2 GiB budget");
        assert!(large
            .stages()
            .iter()
            .any(|stage| stage.contract.name == "halation"));
        assert!(
            large.certificate().total_predicted_bytes > ADAPTIVE_CEILING,
            "6144 predicted {} bytes",
            large.certificate().total_predicted_bytes
        );
        let error = recipe
            .plan_with_budget(
                FrameGeometry::new(6144, 4096).unwrap(),
                device,
                ResourceBudget::native_working_set(768 * 1024 * 1024),
                1,
            )
            .expect_err("6144 conversion must exceed 768 MiB");
        let message = format!("{error:?}");
        assert!(
            message.contains("768 MiB"),
            "unexpected 6144 rejection: {message}"
        );
        assert!(
            !message.contains("128-pixel fitted envelope"),
            "6144 must not fail on the native halation tap cap: {message}"
        );
    }

    #[test]
    fn complete_recipe_plan_matrix_certifies_retained_levels_and_canonical_scratch() {
        let parameters = complete_recipe_fixture();
        let recipe = BalancedRecipe::new(&parameters).unwrap();
        let device = DeviceFacts {
            max_shared_memory_bytes: 64 * 1024,
            max_workgroup_invocations: 1024,
            max_workgroup_count: [65535, 65535, 1],
            max_workgroup_size: [256, 256, 64],
            max_storage_buffer_range: u32::MAX as u64,
        };
        let budget = 2 * 1024 * 1024 * 1024;
        let expected = [
            "expose",
            "camera_diffusion",
            "camera_lens_blur",
            "halation",
            "develop",
            "dir_correction",
            "dir_gaussian",
            "dir_tail",
            "develop_final",
            "grain",
            "grain_blur",
            "print_expose",
            "enlarger_diffusion",
            "print_develop",
            "scan",
            "print_glare",
            "transform",
            "scanner_lens_blur",
            "scanner_unsharp",
            "output",
        ];
        let cases = [
            (2048usize, 2048usize, "1:1"),
            (2048, 1536, "4:3"),
            (3072, 2048, "3:2"),
            (2048, 1152, "16:9"),
            (2445, 1024, "2.39:1"),
            (3072, 1024, "3:1"),
            (1024, 3072, "3:1 tall"),
            (2049, 1366, "odd"),
            (3073, 2049, "odd 3073"),
            (4096, 1024, "4:1"),
            (6144, 512, "12:1"),
        ];
        for (width, height, label) in cases {
            let plan = recipe
                .plan_with_budget(
                    FrameGeometry::new(width, height).unwrap(),
                    device,
                    ResourceBudget::native_working_set(budget),
                    1,
                )
                .unwrap_or_else(|error| panic!("{label}: {error:?}"));
            let names = plan
                .stages()
                .iter()
                .map(|stage| stage.contract.name)
                .collect::<Vec<_>>();
            assert_eq!(names, expected, "{label}: stage order");
            let certificate = plan.certificate();
            assert!(
                certificate.total_predicted_bytes <= budget,
                "{label}: {} bytes",
                certificate.total_predicted_bytes
            );
            for owner in crate::execution::RESERVATION_ORDER {
                assert!(
                    certificate.owner_bytes.contains_key(owner),
                    "{label}: missing owner {owner}"
                );
            }
            let declared: u64 = plan
                .stages()
                .iter()
                .filter_map(|stage| stage.contract.finite_support_scratch_bytes)
                .sum();
            assert!(
                certificate.owner_bytes["finite_support_scratch"] >= declared,
                "{label}: retained scratch {} < declared {declared}",
                certificate.owner_bytes["finite_support_scratch"]
            );
            let halation = plan
                .stages()
                .iter()
                .find(|stage| stage.contract.name == "halation")
                .expect("halation stage");
            let scratch = halation
                .contract
                .finite_support_scratch_bytes
                .expect("halation scratch");
            if width.max(height) > 2048 {
                assert!(
                    scratch > 0,
                    "{label}: canonical halation must declare retained scratch"
                );
            }
            eprintln!(
                "{label} {width}x{height}: {} bytes predicted",
                certificate.total_predicted_bytes
            );
        }
    }

    #[test]
    fn complete_recipe_storage_range_checks_the_largest_single_allocation() {
        let parameters = complete_recipe_fixture();
        let recipe = BalancedRecipe::new(&parameters).unwrap();
        let width = 3072usize;
        let height = 2048usize;
        let canvas = (width as u64 * height as u64 * 12).div_ceil(256) * 256;
        let device = DeviceFacts {
            max_shared_memory_bytes: 64 * 1024,
            max_workgroup_invocations: 1024,
            max_workgroup_count: [65535, 65535, 1],
            max_workgroup_size: [256, 256, 64],
            // The canvas is the largest single allocation; retained scratch is
            // several buffers and must not be compared against this limit.
            max_storage_buffer_range: canvas,
        };
        let plan = recipe
            .plan_with_budget(
                FrameGeometry::new(width, height).unwrap(),
                device,
                ResourceBudget::native_working_set(2 * 1024 * 1024 * 1024),
                1,
            )
            .expect("summed retained scratch must not be treated as one allocation");
        let retained = plan.certificate().owner_bytes["finite_support_scratch"];
        assert!(
            retained > canvas,
            "test needs summed scratch {retained} above the canvas {canvas}"
        );
    }

    #[test]
    fn complete_recipe_strong_spatial_3072_is_admitted_by_canonical_fits() {
        let mut parameters = complete_recipe_fixture();
        parameters.camera.diffusion_filter.strength = 1.0;
        parameters.film_render.halation.halation_spatial_scale = 2.0;
        let recipe = BalancedRecipe::new(&parameters).unwrap();
        let device = DeviceFacts {
            max_shared_memory_bytes: 64 * 1024,
            max_workgroup_invocations: 1024,
            max_workgroup_count: [65535, 65535, 1],
            max_workgroup_size: [256, 256, 64],
            max_storage_buffer_range: u32::MAX as u64,
        };
        let plan = recipe
            .plan_with_budget(
                FrameGeometry::new(3072, 2048).unwrap(),
                device,
                ResourceBudget::native_working_set(ADAPTIVE_CEILING),
                1,
            )
            .expect("strong 3072 complete Recipe must use canonical fits");
        for name in ["camera_diffusion", "halation", "enlarger_diffusion"] {
            let stage = plan
                .stages()
                .iter()
                .find(|stage| stage.contract.name == name)
                .unwrap_or_else(|| panic!("missing {name}"));
            assert!(
                stage.contract.finite_support_scratch_bytes.unwrap_or(0) > 0,
                "{name} must declare canonical/prepared scratch"
            );
        }
    }

    #[test]
    fn highlight_boost_adds_one_pointwise_stage_and_no_plane() {
        let mut parameters = vertical_fixture();
        parameters.film_render.halation.active = false;
        parameters.film_render.halation.boost_ev = 1.0;
        parameters.film_render.halation.boost_range = 0.3;
        parameters.film_render.halation.protect_ev = 0.0;
        let recipe = BalancedRecipe::new(&parameters).unwrap();
        let plan = recipe
            .plan(
                FrameGeometry::new(131, 65).unwrap(),
                DeviceFacts {
                    max_shared_memory_bytes: 16 * 1024,
                    max_workgroup_invocations: 64,
                    max_workgroup_count: [64, 64, 1],
                    max_workgroup_size: [8, 8, 1],
                    max_storage_buffer_range: 1024 * 1024,
                },
                1,
            )
            .unwrap();
        let boost = plan
            .stages()
            .iter()
            .find(|stage| stage.contract.name == "boost")
            .expect("boost stage");
        assert_eq!(boost.contract.persistent_plane, PersistentPlane::None);
        assert!(plan.shared_input_canvas());
        assert_eq!(
            boost.contract.input_domain,
            crate::execution::ImageDomain::FilmExposure
        );
        assert_eq!(
            boost.contract.output_domain,
            crate::execution::ImageDomain::FilmExposure
        );
        assert_eq!(
            plan.stages()
                .iter()
                .map(|stage| stage.contract.name)
                .collect::<Vec<_>>(),
            vec![
                "expose",
                "boost",
                "develop",
                "grain",
                "print",
                "scan",
                "transform",
                "output"
            ]
        );
    }

    #[test]
    fn boost_precedes_camera_spatial_and_halation() {
        let mut parameters = halation_fixture();
        parameters.film_render.halation.boost_ev = 1.0;
        parameters.film_render.halation.boost_range = 0.3;
        parameters.film_render.halation.protect_ev = 0.0;
        parameters.camera.diffusion_filter.active = true;
        parameters.camera.diffusion_filter.filter_family = "pro_mist".to_string();
        parameters.camera.diffusion_filter.strength = 0.5;
        let recipe = BalancedRecipe::new(&parameters).unwrap();
        let plan = recipe
            .plan(
                FrameGeometry::new(131, 65).unwrap(),
                DeviceFacts {
                    max_shared_memory_bytes: 16 * 1024,
                    max_workgroup_invocations: 64,
                    max_workgroup_count: [64, 64, 1],
                    max_workgroup_size: [8, 8, 1],
                    max_storage_buffer_range: 1024 * 1024,
                },
                1,
            )
            .unwrap();
        let names = plan
            .stages()
            .iter()
            .map(|stage| stage.contract.name)
            .collect::<Vec<_>>();
        let position = |name: &str| {
            names
                .iter()
                .position(|candidate| *candidate == name)
                .unwrap()
        };
        assert!(position("boost") < position("camera_diffusion"));
        assert!(position("camera_diffusion") < position("halation"));
        assert!(position("halation") < position("develop"));
    }

    #[test]
    fn isolated_layered_grain_at_3072_stripes_within_the_envelope() {
        let device = DeviceFacts {
            max_shared_memory_bytes: 64 * 1024,
            max_workgroup_invocations: 1024,
            max_workgroup_count: [65535, 65535, 1],
            max_workgroup_size: [256, 256, 64],
            max_storage_buffer_range: u32::MAX as u64,
        };
        let geometry = FrameGeometry::new(3072, 2304).unwrap();
        let grain = BalancedRecipe::new(&layered_grain_fixture()).unwrap();
        let plan = grain
            .plan_for_input(
                geometry,
                device,
                ResourceBudget::native_working_set(WORKING_SET_BUDGET),
                1,
                FrameInputMemory::DirectF32 {
                    bytes: (geometry.pixels() * 12) as u64,
                },
            )
            .unwrap();
        assert!(matches!(
            plan.schedule(),
            crate::execution::ExecutionScheduleKind::StripedFiniteSupport { .. }
        ));
        assert_eq!(plan.certificate().persistent_plane, PersistentPlane::Scalar);
        assert!(plan.certificate().total_predicted_bytes <= WORKING_SET_BUDGET);

        let dir = BalancedRecipe::new(&dir_fixture(false, true)).unwrap();
        let message = dir.plan(geometry, device, 1).unwrap_err().to_string();
        assert!(
            message.contains("3072x2304") && message.contains("256 MiB"),
            "{message}"
        );
    }

    #[test]
    fn sensor_chroma_denoise_precedes_film_and_rejects_the_3072_envelope() {
        let mut parameters = vertical_fixture();
        parameters.debug.deactivate_spatial_effects = false;
        parameters.camera.sensor_chroma_denoise = 1.0;
        let recipe = BalancedRecipe::new(&parameters).unwrap();
        let device = DeviceFacts {
            max_shared_memory_bytes: 64 * 1024,
            max_workgroup_invocations: 1024,
            max_workgroup_count: [65535, 65535, 1],
            max_workgroup_size: [256, 256, 64],
            max_storage_buffer_range: u32::MAX as u64,
        };
        let plan = recipe
            .plan(FrameGeometry::new(2048, 1536).unwrap(), device, 1)
            .expect("2048 spatial denied plan must fit the fixed envelope");
        assert_eq!(plan.stages()[0].contract.name, "sensor_chroma_denoise");
        assert!(matches!(plan.stages()[1].contract.name, "base" | "expose"));
        assert!(!plan.shared_input_canvas());

        let error = recipe
            .plan(FrameGeometry::new(3072, 2304).unwrap(), device, 1)
            .expect_err("3072 cleanup plan must exceed the fixed envelope");
        let message = format!("{error:?}");
        assert!(message.contains("3072x2304"), "{message}");
        assert!(message.contains("256 MiB"), "{message}");
    }

    #[test]
    fn sensor_denoise_auto_adds_chroma_then_luma_before_film() {
        let mut parameters = vertical_fixture();
        parameters.debug.deactivate_spatial_effects = false;
        parameters.camera.sensor_denoise = true;
        let recipe = BalancedRecipe::new(&parameters).unwrap();
        let device = DeviceFacts {
            max_shared_memory_bytes: 64 * 1024,
            max_workgroup_invocations: 1024,
            max_workgroup_count: [65535, 65535, 1],
            max_workgroup_size: [256, 256, 64],
            max_storage_buffer_range: u32::MAX as u64,
        };
        let plan = recipe
            .plan(FrameGeometry::new(2048, 1536).unwrap(), device, 1)
            .expect("automatic two-stage denoise must fit the fixed 2048 envelope");
        assert_eq!(plan.stages()[0].contract.name, "sensor_chroma_denoise");
        assert_eq!(plan.stages()[1].contract.name, "sensor_luma_denoise");
        assert!(matches!(plan.stages()[2].contract.name, "base" | "expose"));
        assert!(!plan.shared_input_canvas());
        assert_eq!(plan.stages()[0].contract.finite_support_halo, Some(3));
        assert_eq!(plan.stages()[1].contract.finite_support_halo, Some(2));

        let error = recipe
            .plan(FrameGeometry::new(3072, 2304).unwrap(), device, 1)
            .expect_err("3072 automatic denoise must exceed the fixed envelope");
        let message = format!("{error:?}");
        assert!(message.contains("3072x2304"), "{message}");
        assert!(message.contains("256 MiB"), "{message}");
    }

    #[test]
    fn diagnostic_spatial_deactivation_removes_the_chroma_cleanup() {
        let mut parameters = vertical_fixture();
        parameters.debug.deactivate_spatial_effects = true;
        parameters.camera.sensor_chroma_denoise = 1.0;
        parameters.camera.sensor_denoise = true;
        let recipe = BalancedRecipe::new(&parameters).unwrap();
        let plan = recipe
            .plan(
                FrameGeometry::new(2048, 1536).unwrap(),
                DeviceFacts {
                    max_shared_memory_bytes: 64 * 1024,
                    max_workgroup_invocations: 1024,
                    max_workgroup_count: [65535, 65535, 1],
                    max_workgroup_size: [256, 256, 64],
                    max_storage_buffer_range: u32::MAX as u64,
                },
                1,
            )
            .unwrap();
        assert!(!plan
            .stages()
            .iter()
            .any(|stage| stage.contract.name == "sensor_chroma_denoise"));
        assert!(!plan
            .stages()
            .iter()
            .any(|stage| stage.contract.name == "sensor_luma_denoise"));
    }

    #[test]
    fn max_geometry_scales_with_the_available_budget() {
        let recipe = BalancedRecipe::new(&vertical_fixture()).unwrap();
        let device = DeviceFacts {
            max_shared_memory_bytes: 64 * 1024,
            max_workgroup_invocations: 1024,
            max_workgroup_count: [65535, 65535, 1],
            max_workgroup_size: [256, 256, 64],
            max_storage_buffer_range: u32::MAX as u64,
        };
        let small = recipe
            .max_geometry(
                device,
                ResourceBudget::native_working_set(64 * 1024 * 1024),
                2048,
                1536,
            )
            .expect("64 MiB admits a small geometry");
        let large = recipe
            .max_geometry(
                device,
                ResourceBudget::native_working_set(512 * 1024 * 1024),
                2048,
                1536,
            )
            .expect("512 MiB admits a larger geometry");
        assert!(small.width() <= large.width());
        assert!(large.width() > 2048);
        assert!((small.height() as f64 / small.width() as f64 - 0.75).abs() < 0.01);
    }

    #[test]
    fn dir_couplers_and_layered_grain_at_2048_fit_the_execution_envelope() {
        let device = DeviceFacts {
            max_shared_memory_bytes: 64 * 1024,
            max_workgroup_invocations: 1024,
            max_workgroup_count: [65535, 65535, 1],
            max_workgroup_size: [256, 256, 64],
            max_storage_buffer_range: u32::MAX as u64,
        };
        for (label, parameters) in [
            ("DIR", dir_fixture(false, true)),
            ("layered grain", layered_grain_fixture()),
        ] {
            let recipe = BalancedRecipe::new(&parameters).unwrap();
            let plan = recipe
                .plan(FrameGeometry::new(2048, 1536).unwrap(), device, 1)
                .unwrap_or_else(|error| panic!("{label}: {error:?}"));
            assert!(!plan.shared_input_canvas(), "{label}");
            assert!(
                plan.certificate().total_predicted_bytes <= 256 * 1024 * 1024,
                "{label}: {}",
                plan.certificate().total_predicted_bytes
            );
            assert!(
                plan.certificate().owner_bytes["frame_local_device"] > 0,
                "{label} must still own its persistent plane"
            );
        }
    }
}
