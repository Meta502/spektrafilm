pub mod balanced;
mod shell;
mod stochastic;

pub(crate) use balanced::simulate_decoded as simulate_balanced_decoded;
pub(crate) use balanced::simulate_f32 as simulate_balanced_f32;
pub use balanced::BalancedOutput;

use std::collections::{BTreeMap, BTreeSet};

pub use shell::{
    DeviceGeneration, ExecutionAdapter, ExecutionReport, ExecutionShell, ResourceReservation,
    ShellError,
};

use sha2::{Digest, Sha256};

const TILE_WIDTH: usize = 128;
const TILE_HEIGHT: usize = 128;
const MAX_PLAN_TILES: usize = 64 * 1024;
const PREPARED_RECIPE_BYTES: u64 = 4 * 1024 * 1024;
const RUNTIME_RESERVE_BYTES: u64 = 16 * 1024 * 1024;
pub(crate) const HOST_CONVERSION_SCRATCH_BYTES: u64 = 4096 * std::mem::size_of::<f32>() as u64;

/// The upload is reserved immediately after the decoded input so a shared
/// input/canvas can release the decoded host image before the remaining
/// full-frame buffers are allocated.
const RESERVATION_ORDER: [&str; 9] = [
    "decoded_input",
    "host_staging",
    "prepared_recipe",
    "frame_local_device",
    "final_readback",
    "finite_support_scratch",
    "host_conversion_scratch",
    "runtime_native_reserve",
    "schedule_metadata",
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PipelineProfile {
    MobileBalanced,
    Reference,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PlanError {
    ZeroDimension,
    AddressOverflow,
    EmptyStages,
    DuplicateStageName,
    UnknownStageName(&'static str),
    InvalidStageContract(&'static str),
    UnsupportedModelRevision(u32),
    InvalidDomainTransition,
    InvalidFiniteSupport,
    InvalidStochasticIdentity,
    UnsupportedDependency,
    PlanTooLarge,
    Multiple(Vec<PlanError>),
    DeviceLimit {
        field: &'static str,
        requested: u64,
        limit: u64,
    },
    BudgetExceeded {
        budget: u64,
        requested: u64,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FrameGeometry {
    width: usize,
    height: usize,
    pixel_count: usize,
}

impl FrameGeometry {
    pub fn new(width: usize, height: usize) -> Result<Self, PlanError> {
        if width == 0 || height == 0 {
            return Err(PlanError::ZeroDimension);
        }
        let pixel_count = width
            .checked_mul(height)
            .ok_or(PlanError::AddressOverflow)?;
        Ok(Self {
            width,
            height,
            pixel_count,
        })
    }

    pub fn width(self) -> usize {
        self.width
    }

    pub fn height(self) -> usize {
        self.height
    }

    pub fn pixels(self) -> usize {
        self.pixel_count
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ResourceBudget {
    pub native_working_set_bytes: u64,
}

impl ResourceBudget {
    pub fn native_working_set(bytes: u64) -> Self {
        Self {
            native_working_set_bytes: bytes,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DeviceFacts {
    pub max_shared_memory_bytes: u32,
    pub max_workgroup_invocations: u32,
    pub max_workgroup_count: [u32; 3],
    pub max_workgroup_size: [u32; 3],
    pub max_storage_buffer_range: u64,
}

impl DeviceFacts {
    pub fn from_context(context: &crate::context::GpuContext) -> Self {
        Self {
            max_shared_memory_bytes: context.max_compute_shared_memory_bytes(),
            max_workgroup_invocations: context.max_compute_workgroup_invocations(),
            max_workgroup_count: context.max_compute_workgroup_count(),
            max_workgroup_size: [
                context.max_compute_workgroup_size_x(),
                context.max_compute_workgroup_size_y(),
                context.max_compute_workgroup_size_z(),
            ],
            max_storage_buffer_range: context.max_binding_bytes(),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ImageDomain {
    SceneLinearRgb,
    FilmExposure,
    FilmDensity,
    PrintExposure,
    PrintDensity,
    LinearXyz,
    ScalarDiagnostics,
    EncodedRgb,
}

impl ImageDomain {
    fn can_transition_to(self, output: Self) -> bool {
        if output == Self::ScalarDiagnostics {
            return true;
        }
        self == output
            || matches!(
                (self, output),
                (Self::SceneLinearRgb, Self::FilmDensity)
                    | (Self::SceneLinearRgb, Self::FilmExposure)
                    | (Self::FilmExposure, Self::FilmDensity)
                    | (Self::FilmDensity, Self::PrintExposure)
                    | (Self::PrintExposure, Self::PrintDensity)
                    | (Self::FilmDensity, Self::PrintDensity)
                    | (Self::FilmDensity, Self::LinearXyz)
                    | (Self::PrintDensity, Self::LinearXyz)
                    | (Self::LinearXyz, Self::EncodedRgb)
            )
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DependencyKind {
    Pointwise,
    FiniteSupport,
    Reduction,
    AxisRecurrence,
    GlobalTransform,
    AbsoluteStochastic,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StochasticIdentity {
    pub effect: &'static str,
    pub channel: u32,
    pub sublayer: u32,
    pub seed: u64,
    pub draw: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NumericalContract {
    StrictF32,
    ReassociatedF32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PreparationLifetime {
    FrameLocal,
    RecipeLocal,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReductionMerge {
    DeterministicGlobalSequence,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ReductionContract {
    pub merge: ReductionMerge,
}

/// Capacity of the single extra plane shared by stages with disjoint lifetimes.
/// Ordered by capacity so the plan can reserve the largest requirement.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub enum PersistentPlane {
    #[default]
    None,
    Scalar,
    Rgb,
}

impl PersistentPlane {
    fn buffer_bytes(self, geometry: FrameGeometry) -> Result<u64, PlanError> {
        let bytes_per_pixel = match self {
            Self::None => 0,
            Self::Scalar => 4,
            Self::Rgb => 12,
        };
        (geometry.pixels() as u64)
            .checked_mul(bytes_per_pixel)
            .ok_or(PlanError::AddressOverflow)
    }

    fn certified_bytes(self, geometry: FrameGeometry) -> Result<u64, PlanError> {
        checked_align(self.buffer_bytes(geometry)?, 256)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StageContract {
    pub name: &'static str,
    pub dependency: DependencyKind,
    pub input_domain: ImageDomain,
    pub output_domain: ImageDomain,
    pub finite_support_halo: Option<u32>,
    /// Actual additional image scratch, when the fitted lowering does not use
    /// the generic expanded-tile reservation.
    pub finite_support_scratch_bytes: Option<u64>,
    pub persistent_plane: PersistentPlane,
    pub stochastic_identity: Option<StochasticIdentity>,
    pub numerical_contract: NumericalContract,
    pub preparation_lifetime: PreparationLifetime,
    pub reduction_contract: Option<ReductionContract>,
    pub shared_memory_bytes: u32,
}

impl StageContract {
    pub fn spectral(name: &'static str) -> Self {
        Self {
            name,
            dependency: DependencyKind::Pointwise,
            input_domain: ImageDomain::SceneLinearRgb,
            output_domain: ImageDomain::FilmDensity,
            finite_support_halo: None,
            finite_support_scratch_bytes: None,
            persistent_plane: PersistentPlane::None,
            stochastic_identity: None,
            numerical_contract: NumericalContract::StrictF32,
            preparation_lifetime: PreparationLifetime::RecipeLocal,
            reduction_contract: None,
            shared_memory_bytes: 0,
        }
    }

    pub fn pointwise(name: &'static str) -> Self {
        Self {
            name,
            dependency: DependencyKind::Pointwise,
            input_domain: ImageDomain::FilmDensity,
            output_domain: ImageDomain::LinearXyz,
            finite_support_halo: None,
            finite_support_scratch_bytes: None,
            persistent_plane: PersistentPlane::None,
            stochastic_identity: None,
            numerical_contract: NumericalContract::StrictF32,
            preparation_lifetime: PreparationLifetime::FrameLocal,
            reduction_contract: None,
            shared_memory_bytes: 0,
        }
    }

    pub fn finite_support(name: &'static str, finite_support_halo: u32) -> Self {
        Self {
            name,
            dependency: DependencyKind::FiniteSupport,
            input_domain: ImageDomain::FilmDensity,
            output_domain: ImageDomain::FilmDensity,
            finite_support_halo: Some(finite_support_halo),
            finite_support_scratch_bytes: None,
            persistent_plane: PersistentPlane::None,
            stochastic_identity: None,
            numerical_contract: NumericalContract::StrictF32,
            preparation_lifetime: PreparationLifetime::FrameLocal,
            reduction_contract: None,
            shared_memory_bytes: 0,
        }
    }

    pub fn absolute_stochastic(name: &'static str) -> Self {
        Self {
            name,
            dependency: DependencyKind::AbsoluteStochastic,
            input_domain: ImageDomain::FilmDensity,
            output_domain: ImageDomain::FilmDensity,
            finite_support_halo: None,
            finite_support_scratch_bytes: None,
            persistent_plane: PersistentPlane::None,
            stochastic_identity: Some(StochasticIdentity {
                effect: name,
                channel: 0,
                sublayer: 0,
                seed: 0,
                draw: 0,
            }),
            numerical_contract: NumericalContract::StrictF32,
            preparation_lifetime: PreparationLifetime::FrameLocal,
            reduction_contract: None,
            shared_memory_bytes: 0,
        }
    }

    pub fn reduction(name: &'static str) -> Self {
        Self {
            name,
            dependency: DependencyKind::Reduction,
            input_domain: ImageDomain::FilmDensity,
            output_domain: ImageDomain::ScalarDiagnostics,
            finite_support_halo: None,
            finite_support_scratch_bytes: None,
            persistent_plane: PersistentPlane::None,
            stochastic_identity: None,
            numerical_contract: NumericalContract::StrictF32,
            preparation_lifetime: PreparationLifetime::FrameLocal,
            reduction_contract: Some(ReductionContract {
                merge: ReductionMerge::DeterministicGlobalSequence,
            }),
            shared_memory_bytes: 0,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PlanRequest {
    pub geometry: FrameGeometry,
    pub profile: PipelineProfile,
    pub model_revision: u32,
    pub recipe_sha256: String,
    pub device: DeviceFacts,
    pub budget: ResourceBudget,
    pub stages: Vec<StageContract>,
    /// The upload buffer becomes the single in-place canvas after the first
    /// stage. The certificate counts it once and separates the decoder and
    /// execution peaks. Only set when every stage is pointwise and no later
    /// stage needs distinct source/destination or scratch buffers.
    pub shared_input_canvas: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Tile {
    pub x0: usize,
    pub y0: usize,
    pub x1: usize,
    pub y1: usize,
}

impl Tile {
    pub fn area(self) -> u64 {
        (self.x1 - self.x0) as u64 * (self.y1 - self.y0) as u64
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PlannedStage {
    pub contract: StageContract,
    pub epoch: usize,
    pub tiles: Vec<Tile>,
}

/// Host inputs live before full-frame execution allocations are reserved.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FrameInputMemory {
    /// No source-specific facts are available. Assume one cropped f64 RGB input.
    UnspecifiedSource,
    /// The caller already owns an f32 RGB vector (including spare capacity).
    DirectF32 { bytes: u64 },
    /// The f64 RGB vector survives until a distinct f32 vector is filled.
    DecodedF64 {
        bytes: u64,
        preparation_peak_bytes: u64,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ResourcePhases {
    pub source_preparation_bytes: u64,
    pub conversion_bytes: u64,
    pub upload_bytes: u64,
    pub execution_bytes: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResourceCertificate {
    pub persistent_plane: PersistentPlane,
    pub budget: ResourceBudget,
    pub owner_bytes: BTreeMap<&'static str, u64>,
    pub total_predicted_bytes: u64,
    pub input: FrameInputMemory,
    pub phases: ResourcePhases,
    pub unmeasured_exclusions: [&'static str; 4],
    pub plan_id: String,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResultConsumer {
    Stage(usize),
    FinalReadback,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EpochImageResult {
    pub name: String,
    pub domain: ImageDomain,
    pub producer_epoch: usize,
    pub consumer: ResultConsumer,
    pub estimated_bytes: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExecutionPlan {
    geometry: FrameGeometry,
    profile: PipelineProfile,
    model_revision: u32,
    device: DeviceFacts,
    stages: Vec<PlannedStage>,
    cross_epoch_results: Vec<EpochImageResult>,
    certificate: ResourceCertificate,
    shared_input_canvas: bool,
}

impl ExecutionPlan {
    pub fn geometry(&self) -> FrameGeometry {
        self.geometry
    }

    pub fn profile(&self) -> PipelineProfile {
        self.profile
    }

    pub fn model_revision(&self) -> u32 {
        self.model_revision
    }

    pub fn device(&self) -> DeviceFacts {
        self.device
    }

    pub fn stages(&self) -> &[PlannedStage] {
        &self.stages
    }

    pub fn cross_epoch_results(&self) -> &[EpochImageResult] {
        &self.cross_epoch_results
    }

    pub fn certificate(&self) -> &ResourceCertificate {
        &self.certificate
    }

    pub fn shared_input_canvas(&self) -> bool {
        self.shared_input_canvas
    }
}

pub struct ExecutionPlanner;

impl ExecutionPlanner {
    pub fn plan(request: PlanRequest) -> Result<ExecutionPlan, PlanError> {
        Self::plan_with_input(request, FrameInputMemory::UnspecifiedSource)
    }

    pub fn plan_with_input(
        request: PlanRequest,
        input: FrameInputMemory,
    ) -> Result<ExecutionPlan, PlanError> {
        if request.model_revision != 1 {
            return Err(PlanError::UnsupportedModelRevision(request.model_revision));
        }
        if request.profile == PipelineProfile::Reference
            && request
                .stages
                .iter()
                .any(|stage| stage.numerical_contract != NumericalContract::StrictF32)
        {
            return Err(PlanError::InvalidStageContract(request.stages[0].name));
        }
        let mut violations = Vec::new();
        if let Err(error) = validate_stages(&request.stages) {
            append_plan_error(&mut violations, error);
        }
        let tile_count = request
            .geometry
            .width()
            .div_ceil(TILE_WIDTH)
            .checked_mul(request.geometry.height().div_ceil(TILE_HEIGHT))
            .ok_or(PlanError::AddressOverflow)?;
        let operation_count = tile_count
            .checked_mul(request.stages.len())
            .ok_or(PlanError::AddressOverflow)?;
        if operation_count > MAX_PLAN_TILES {
            append_plan_error(&mut violations, PlanError::PlanTooLarge);
        }
        if !violations.is_empty() {
            if let Err(error) = resource_certificate(&request, tile_count, input) {
                append_plan_error(&mut violations, error);
            }
            return Err(accumulated_errors(violations));
        }
        let certificate = resource_certificate(&request, tile_count, input)?;
        let tiles = generate_tiles(request.geometry);
        let stages = request
            .stages
            .into_iter()
            .enumerate()
            .map(|(epoch, contract)| PlannedStage {
                tiles: tiles.clone(),
                contract,
                epoch,
            })
            .collect::<Vec<_>>();
        let pixels = request.geometry.pixels() as u64;
        let cross_epoch_results = stages
            .iter()
            .enumerate()
            .map(|(index, stage)| {
                let consumer = if index + 1 < stages.len() {
                    ResultConsumer::Stage(index + 1)
                } else {
                    ResultConsumer::FinalReadback
                };
                let estimated_bytes = match (stage.contract.output_domain, consumer) {
                    (ImageDomain::ScalarDiagnostics, _) => 256,
                    // The packing stage owns its packed GPU readback and final
                    // RGB8 host conversion rather than another RGB canvas.
                    (ImageDomain::EncodedRgb, ResultConsumer::FinalReadback) => checked_align(
                        checked_align(
                            pixels.checked_mul(4).ok_or(PlanError::AddressOverflow)?,
                            256,
                        )?
                        .checked_add(16)
                        .ok_or(PlanError::AddressOverflow)?,
                        256,
                    )?
                    .checked_add(pixels.checked_mul(3).ok_or(PlanError::AddressOverflow)?)
                    .ok_or(PlanError::AddressOverflow)?,
                    // Every other stage result is an f32 RGB canvas consumed by
                    // the following epoch, including encoded output before pack.
                    _ => checked_align(
                        pixels.checked_mul(12).ok_or(PlanError::AddressOverflow)?,
                        256,
                    )?,
                };
                Ok(EpochImageResult {
                    name: format!("{}.out", stage.contract.name),
                    domain: stage.contract.output_domain,
                    producer_epoch: stage.epoch,
                    consumer,
                    estimated_bytes,
                })
            })
            .collect::<Result<Vec<_>, PlanError>>()?;
        Ok(ExecutionPlan {
            geometry: request.geometry,
            profile: request.profile,
            model_revision: request.model_revision,
            device: request.device,
            stages,
            cross_epoch_results,
            certificate,
            shared_input_canvas: request.shared_input_canvas,
        })
    }
}

fn accumulated_errors(errors: Vec<PlanError>) -> PlanError {
    if errors.len() == 1 {
        errors.into_iter().next().unwrap()
    } else {
        PlanError::Multiple(errors)
    }
}

fn append_plan_error(errors: &mut Vec<PlanError>, error: PlanError) {
    match error {
        PlanError::Multiple(nested) => {
            for nested_error in nested {
                append_plan_error(errors, nested_error);
            }
        }
        error => {
            if !errors.contains(&error) {
                errors.push(error);
            }
        }
    }
}

fn validate_named_contract(stage: &StageContract) -> Result<(), PlanError> {
    if !matches!(
        stage.name,
        "base"
            | "expose"
            | "develop"
            | "sensor_chroma_denoise"
            | "sensor_luma_denoise"
            | "halation"
            | "boost"
            | "camera_diffusion"
            | "print_expose"
            | "print_develop"
            | "enlarger_diffusion"
            | "print"
            | "scan"
            | "transform"
            | "output"
            | "spatial"
            | "large-halo"
            | "grain"
            | "grain_blur"
            | "camera_lens_blur"
            | "scanner_lens_blur"
            | "scanner_unsharp"
            | "print_glare"
            | "dir_correction"
            | "dir_gaussian"
            | "dir_tail"
            | "develop_final"
            | "metering"
    ) {
        return Err(PlanError::UnknownStageName(stage.name));
    }
    if stage.name == "grain"
        && !matches!(
            stage.stochastic_identity,
            Some(StochasticIdentity {
                effect: "grain",
                ..
            })
        )
    {
        return Err(PlanError::InvalidStochasticIdentity);
    }
    let valid = match stage.name {
        "base" => {
            stage.dependency == DependencyKind::Pointwise
                && stage.input_domain == ImageDomain::SceneLinearRgb
                && stage.output_domain == ImageDomain::FilmDensity
                && stage.preparation_lifetime == PreparationLifetime::RecipeLocal
        }
        "expose" => {
            stage.dependency == DependencyKind::Pointwise
                && stage.input_domain == ImageDomain::SceneLinearRgb
                && stage.output_domain == ImageDomain::FilmExposure
                && stage.preparation_lifetime == PreparationLifetime::RecipeLocal
        }
        "sensor_chroma_denoise" | "sensor_luma_denoise" => {
            stage.dependency == DependencyKind::FiniteSupport
                && stage.input_domain == ImageDomain::SceneLinearRgb
                && stage.output_domain == ImageDomain::SceneLinearRgb
                && stage.preparation_lifetime == PreparationLifetime::RecipeLocal
                && stage.finite_support_scratch_bytes == Some(0)
        }
        "develop" => {
            stage.dependency == DependencyKind::Pointwise
                && stage.input_domain == ImageDomain::FilmExposure
                && stage.output_domain == ImageDomain::FilmDensity
                && stage.preparation_lifetime == PreparationLifetime::RecipeLocal
        }
        "dir_correction" | "develop_final" => {
            stage.dependency == DependencyKind::Pointwise
                && stage.input_domain == ImageDomain::FilmDensity
                && stage.output_domain == ImageDomain::FilmDensity
                && stage.preparation_lifetime == PreparationLifetime::RecipeLocal
        }
        "dir_gaussian" | "dir_tail" => {
            stage.dependency == DependencyKind::FiniteSupport
                && stage.input_domain == ImageDomain::FilmDensity
                && stage.output_domain == ImageDomain::FilmDensity
                && stage.preparation_lifetime == PreparationLifetime::RecipeLocal
                && stage.finite_support_scratch_bytes == Some(0)
        }
        "halation" | "camera_diffusion" => {
            stage.dependency == DependencyKind::FiniteSupport
                && stage.input_domain == ImageDomain::FilmExposure
                && stage.output_domain == ImageDomain::FilmExposure
                && stage.preparation_lifetime == PreparationLifetime::RecipeLocal
        }
        "boost" => {
            stage.dependency == DependencyKind::Pointwise
                && stage.input_domain == ImageDomain::FilmExposure
                && stage.output_domain == ImageDomain::FilmExposure
                && stage.preparation_lifetime == PreparationLifetime::RecipeLocal
        }
        "print_expose" => {
            stage.dependency == DependencyKind::Pointwise
                && stage.input_domain == ImageDomain::FilmDensity
                && stage.output_domain == ImageDomain::PrintExposure
                && stage.preparation_lifetime == PreparationLifetime::RecipeLocal
        }
        "enlarger_diffusion" => {
            stage.dependency == DependencyKind::FiniteSupport
                && stage.input_domain == ImageDomain::PrintExposure
                && stage.output_domain == ImageDomain::PrintExposure
                && stage.preparation_lifetime == PreparationLifetime::RecipeLocal
        }
        "print_develop" => {
            stage.dependency == DependencyKind::Pointwise
                && stage.input_domain == ImageDomain::PrintExposure
                && stage.output_domain == ImageDomain::PrintDensity
                && stage.preparation_lifetime == PreparationLifetime::RecipeLocal
        }
        "print" => {
            stage.dependency == DependencyKind::Pointwise
                && stage.input_domain == ImageDomain::FilmDensity
                && stage.output_domain == ImageDomain::PrintDensity
                && stage.preparation_lifetime == PreparationLifetime::RecipeLocal
        }
        "scan" => {
            stage.dependency == DependencyKind::Pointwise
                && matches!(
                    stage.input_domain,
                    ImageDomain::FilmDensity | ImageDomain::PrintDensity
                )
                && stage.output_domain == ImageDomain::LinearXyz
                && stage.preparation_lifetime == PreparationLifetime::RecipeLocal
        }
        "transform" => {
            stage.dependency == DependencyKind::Pointwise
                && stage.input_domain == ImageDomain::LinearXyz
                && stage.output_domain == ImageDomain::EncodedRgb
                && stage.preparation_lifetime == PreparationLifetime::RecipeLocal
        }
        "output" => {
            stage.dependency == DependencyKind::Pointwise
                && stage.preparation_lifetime == PreparationLifetime::FrameLocal
                && ((stage.input_domain == ImageDomain::FilmDensity
                    && stage.output_domain == ImageDomain::LinearXyz)
                    || (stage.input_domain == ImageDomain::EncodedRgb
                        && stage.output_domain == ImageDomain::EncodedRgb))
        }
        "camera_lens_blur" => {
            stage.dependency == DependencyKind::FiniteSupport
                && stage.input_domain == ImageDomain::FilmExposure
                && stage.output_domain == ImageDomain::FilmExposure
                && stage.preparation_lifetime == PreparationLifetime::RecipeLocal
        }
        "grain_blur" => {
            stage.dependency == DependencyKind::FiniteSupport
                && stage.input_domain == ImageDomain::FilmDensity
                && stage.output_domain == ImageDomain::FilmDensity
                && stage.preparation_lifetime == PreparationLifetime::RecipeLocal
        }
        "scanner_lens_blur" | "scanner_unsharp" => {
            stage.dependency == DependencyKind::FiniteSupport
                && stage.input_domain == ImageDomain::EncodedRgb
                && stage.output_domain == ImageDomain::EncodedRgb
                && stage.preparation_lifetime == PreparationLifetime::RecipeLocal
        }
        "spatial" | "large-halo" => {
            stage.dependency == DependencyKind::FiniteSupport
                && stage.input_domain == ImageDomain::FilmDensity
                && stage.output_domain == ImageDomain::FilmDensity
                && stage.preparation_lifetime == PreparationLifetime::FrameLocal
        }
        "grain" => {
            stage.dependency == DependencyKind::AbsoluteStochastic
                && stage.input_domain == ImageDomain::FilmDensity
                && stage.output_domain == ImageDomain::FilmDensity
                && stage.preparation_lifetime == PreparationLifetime::FrameLocal
                && matches!(
                    stage.stochastic_identity,
                    Some(StochasticIdentity {
                        effect: "grain",
                        ..
                    })
                )
        }
        // Print glare draws one absolute RNG field per pixel and owns its own
        // separable blur internally. It is declared stochastic so the plan
        // records the draw identity; the blur is deliberately not a tile halo.
        "print_glare" => {
            stage.dependency == DependencyKind::AbsoluteStochastic
                && stage.input_domain == ImageDomain::LinearXyz
                && stage.output_domain == ImageDomain::LinearXyz
                && stage.preparation_lifetime == PreparationLifetime::RecipeLocal
                && matches!(
                    stage.stochastic_identity,
                    Some(StochasticIdentity {
                        effect: "print_glare",
                        ..
                    })
                )
        }
        "metering" => {
            stage.dependency == DependencyKind::Reduction
                && stage.input_domain != ImageDomain::ScalarDiagnostics
                && stage.output_domain == ImageDomain::ScalarDiagnostics
                && stage.preparation_lifetime == PreparationLifetime::FrameLocal
                && matches!(
                    stage.reduction_contract,
                    Some(ReductionContract {
                        merge: ReductionMerge::DeterministicGlobalSequence
                    })
                )
        }
        _ => false,
    };
    if !valid
        || (stage.dependency != DependencyKind::Reduction && stage.reduction_contract.is_some())
    {
        return Err(PlanError::InvalidStageContract(stage.name));
    }
    Ok(())
}

fn validate_stages(stages: &[StageContract]) -> Result<(), PlanError> {
    if stages.is_empty() {
        return Err(PlanError::EmptyStages);
    }
    let mut errors = Vec::new();
    let mut names = BTreeSet::new();
    for (index, stage) in stages.iter().enumerate() {
        if !names.insert(stage.name) {
            errors.push(PlanError::DuplicateStageName);
        }
        if matches!(
            stage.dependency,
            DependencyKind::AxisRecurrence | DependencyKind::GlobalTransform
        ) {
            errors.push(PlanError::UnsupportedDependency);
            continue;
        }
        let domain_valid = stage.input_domain.can_transition_to(stage.output_domain);
        if !domain_valid {
            errors.push(PlanError::InvalidDomainTransition);
        }
        if matches!(stage.dependency, DependencyKind::FiniteSupport)
            != stage.finite_support_halo.is_some()
        {
            errors.push(PlanError::InvalidFiniteSupport);
        }
        if domain_valid {
            if let Err(error) = validate_named_contract(stage) {
                errors.push(error);
            }
        }
        if stage.stochastic_identity.is_some()
            && stage.dependency != DependencyKind::AbsoluteStochastic
        {
            errors.push(PlanError::InvalidStochasticIdentity);
        }
        if stage.dependency == DependencyKind::AbsoluteStochastic
            && stage.stochastic_identity.is_none()
        {
            errors.push(PlanError::InvalidStochasticIdentity);
        }
        if let Some(next) = stages.get(index + 1) {
            if next.input_domain != stage.output_domain {
                errors.push(PlanError::InvalidDomainTransition);
            }
        }
    }
    if errors.is_empty() {
        Ok(())
    } else {
        Err(accumulated_errors(errors))
    }
}

fn generate_tiles(geometry: FrameGeometry) -> Vec<Tile> {
    let mut tiles = Vec::new();
    for y in (0..geometry.height()).step_by(TILE_HEIGHT) {
        for x in (0..geometry.width()).step_by(TILE_WIDTH) {
            tiles.push(Tile {
                x0: x,
                y0: y,
                x1: (x + TILE_WIDTH).min(geometry.width()),
                y1: (y + TILE_HEIGHT).min(geometry.height()),
            });
        }
    }
    tiles
}

fn checked_align(bytes: u64, alignment: u64) -> Result<u64, PlanError> {
    let remainder = bytes % alignment;
    if remainder == 0 {
        return Ok(bytes);
    }
    bytes
        .checked_add(alignment - remainder)
        .ok_or(PlanError::AddressOverflow)
}

fn add_owner_bytes(
    owners: &mut BTreeMap<&'static str, u64>,
    owner: &'static str,
    bytes: u64,
) -> Result<(), PlanError> {
    let current = owners.get_mut(owner).ok_or(PlanError::AddressOverflow)?;
    *current = current
        .checked_add(bytes)
        .ok_or(PlanError::AddressOverflow)?;
    Ok(())
}

fn finite_support_workspace_bytes(stages: &[StageContract]) -> Result<(u64, u64), PlanError> {
    // Explicit scratch is retained for the whole invocation by the Balanced
    // adapter, so every declared owner must be summed even when stages have
    // disjoint lifetimes. Generic expanded-tile halo workspaces are transient
    // per stage and only need the maximum.
    let mut retained = 0u64;
    let mut halo_maximum = 0u64;
    for stage in stages {
        if let Some(halo) = stage.finite_support_halo {
            if let Some(bytes) = stage.finite_support_scratch_bytes {
                retained = retained
                    .checked_add(checked_align(bytes, 256)?)
                    .ok_or(PlanError::AddressOverflow)?;
                continue;
            }
            let padding = u64::from(halo)
                .checked_mul(2)
                .ok_or(PlanError::AddressOverflow)?;
            let width = (TILE_WIDTH as u64)
                .checked_add(padding)
                .ok_or(PlanError::AddressOverflow)?;
            let height = (TILE_HEIGHT as u64)
                .checked_add(padding)
                .ok_or(PlanError::AddressOverflow)?;
            let bytes = width
                .checked_mul(height)
                .and_then(|pixels| pixels.checked_mul(12))
                .ok_or(PlanError::AddressOverflow)?;
            halo_maximum = halo_maximum.max(checked_align(bytes, 256)?);
        }
    }
    Ok((retained, halo_maximum))
}

fn resource_certificate(
    request: &PlanRequest,
    tile_count: usize,
    input: FrameInputMemory,
) -> Result<ResourceCertificate, PlanError> {
    let pixels = request.geometry.pixels() as u64;
    let canvas_bytes = PersistentPlane::Rgb.certified_bytes(request.geometry)?;
    let rgb_f32_bytes = pixels.checked_mul(12).ok_or(PlanError::AddressOverflow)?;
    let rgb_f64_bytes = pixels.checked_mul(24).ok_or(PlanError::AddressOverflow)?;
    let (decoded_input_bytes, f64_bytes, source_preparation_bytes) = match input {
        FrameInputMemory::UnspecifiedSource => (rgb_f32_bytes, rgb_f64_bytes, 0),
        FrameInputMemory::DirectF32 { bytes } => (bytes.max(rgb_f32_bytes), 0, 0),
        FrameInputMemory::DecodedF64 {
            bytes,
            preparation_peak_bytes,
        } => (
            rgb_f32_bytes,
            bytes.max(rgb_f64_bytes),
            preparation_peak_bytes,
        ),
    };
    let upload_bytes = checked_align(
        pixels.checked_mul(12).ok_or(PlanError::AddressOverflow)?,
        256,
    )?;
    let packed_readback_bytes = checked_align(
        checked_align(
            pixels.checked_mul(4).ok_or(PlanError::AddressOverflow)?,
            256,
        )?
        .checked_add(16)
        .ok_or(PlanError::AddressOverflow)?,
        256,
    )?;
    let rgb8_bytes = pixels.checked_mul(3).ok_or(PlanError::AddressOverflow)?;
    let final_readback_bytes = packed_readback_bytes
        .checked_add(rgb8_bytes)
        .ok_or(PlanError::AddressOverflow)?;
    let (retained_scratch, halo_single) = finite_support_workspace_bytes(&request.stages)?;
    let halo_bytes = retained_scratch
        .checked_add(halo_single)
        .ok_or(PlanError::AddressOverflow)?;
    let mut violations = Vec::new();
    // Retained scratch is several distinct buffers; only the canvas and the
    // generic expanded-tile workspace are single allocations subject to
    // maxStorageBufferRange. Comparing the summed scratch here would reject
    // valid combined diffusion+halation plans.
    for largest_single_allocation in [canvas_bytes, halo_single] {
        if largest_single_allocation > request.device.max_storage_buffer_range {
            append_plan_error(
                &mut violations,
                PlanError::DeviceLimit {
                    field: "maxStorageBufferRange",
                    requested: largest_single_allocation,
                    limit: request.device.max_storage_buffer_range,
                },
            );
        }
    }
    let mut stage_shared_memory = 0;
    for stage in &request.stages {
        if stage.dependency == DependencyKind::AbsoluteStochastic {
            let next_facts = stage.shared_memory_bytes;
            if next_facts > request.device.max_shared_memory_bytes {
                append_plan_error(
                    &mut violations,
                    PlanError::DeviceLimit {
                        field: "maxComputeSharedMemorySize",
                        requested: next_facts as u64,
                        limit: request.device.max_shared_memory_bytes as u64,
                    },
                );
            }
        }
        for axis in 0..3 {
            let required_size = if axis < 2 { 8 } else { 1 };
            let actual_size = request.device.max_workgroup_size[axis];
            if actual_size < required_size {
                append_plan_error(
                    &mut violations,
                    PlanError::DeviceLimit {
                        field: [
                            "maxComputeWorkGroupSizeX",
                            "maxComputeWorkGroupSizeY",
                            "maxComputeWorkGroupSizeZ",
                        ][axis],
                        requested: required_size as u64,
                        limit: actual_size as u64,
                    },
                );
            }
            let uses_full_frame_dispatch = matches!(
                stage.name,
                "boost"
                    | "halation"
                    | "camera_diffusion"
                    | "enlarger_diffusion"
                    | "print_glare"
                    | "dir_gaussian"
                    | "dir_tail"
            );
            let groups = if uses_full_frame_dispatch {
                [
                    request.geometry.width().div_ceil(8),
                    request.geometry.height().div_ceil(8),
                    1,
                ][axis] as u64
            } else {
                [TILE_WIDTH.div_ceil(8), TILE_HEIGHT.div_ceil(8), 1][axis] as u64
            };
            let maximum_groups = request.device.max_workgroup_count[axis];
            if groups > maximum_groups as u64 {
                append_plan_error(
                    &mut violations,
                    PlanError::DeviceLimit {
                        field: [
                            "maxComputeWorkGroupCountX",
                            "maxComputeWorkGroupCountY",
                            "maxComputeWorkGroupCountZ",
                        ][axis],
                        requested: groups,
                        limit: maximum_groups as u64,
                    },
                );
            }
        }
        if 64 > request.device.max_workgroup_invocations {
            append_plan_error(
                &mut violations,
                PlanError::DeviceLimit {
                    field: "maxComputeWorkGroupInvocations",
                    requested: 64,
                    limit: request.device.max_workgroup_invocations as u64,
                },
            );
        }
        stage_shared_memory = stage_shared_memory.max(stage.shared_memory_bytes);
    }
    if stage_shared_memory > request.device.max_shared_memory_bytes {
        append_plan_error(
            &mut violations,
            PlanError::DeviceLimit {
                field: "maxComputeSharedMemorySize",
                requested: stage_shared_memory as u64,
                limit: request.device.max_shared_memory_bytes as u64,
            },
        );
    }
    // The two RGB canvases are separate from the plane reused by spatial DIR
    // and layered grain at different stages.
    let persistent_plane = request
        .stages
        .iter()
        .map(|stage| stage.persistent_plane)
        .max()
        .unwrap_or_default();
    let canvases = if request.shared_input_canvas { 0 } else { 2 };
    let persistent_bytes = persistent_plane.certified_bytes(request.geometry)?;
    let device_bytes = canvas_bytes
        .checked_mul(canvases)
        .and_then(|bytes| bytes.checked_add(persistent_bytes))
        .ok_or(PlanError::AddressOverflow)?;
    let schedule_metadata_bytes = checked_align(
        (tile_count as u64)
            .checked_mul(256)
            .ok_or(PlanError::AddressOverflow)?,
        256,
    )?;
    let mut owner_bytes = BTreeMap::from([
        ("decoded_input", 0),
        ("prepared_recipe", 0),
        ("frame_local_device", 0),
        ("host_conversion_scratch", 0),
        ("host_staging", 0),
        ("final_readback", 0),
        ("finite_support_scratch", 0),
        ("runtime_native_reserve", 0),
        ("schedule_metadata", 0),
    ]);
    add_owner_bytes(&mut owner_bytes, "decoded_input", decoded_input_bytes)?;
    add_owner_bytes(&mut owner_bytes, "prepared_recipe", PREPARED_RECIPE_BYTES)?;
    add_owner_bytes(&mut owner_bytes, "frame_local_device", device_bytes)?;
    add_owner_bytes(
        &mut owner_bytes,
        "host_conversion_scratch",
        HOST_CONVERSION_SCRATCH_BYTES,
    )?;
    add_owner_bytes(&mut owner_bytes, "host_staging", upload_bytes)?;
    add_owner_bytes(&mut owner_bytes, "final_readback", final_readback_bytes)?;
    add_owner_bytes(&mut owner_bytes, "finite_support_scratch", halo_bytes)?;
    add_owner_bytes(
        &mut owner_bytes,
        "schedule_metadata",
        schedule_metadata_bytes,
    )?;
    add_owner_bytes(
        &mut owner_bytes,
        "runtime_native_reserve",
        RUNTIME_RESERVE_BYTES
            .checked_add(tile_count as u64)
            .ok_or(PlanError::AddressOverflow)?,
    )?;
    let execution_peak_bytes = owner_bytes
        .iter()
        .filter(|(owner, _)| **owner != "decoded_input")
        .try_fold(0u64, |total, (_, bytes)| total.checked_add(*bytes))
        .ok_or(PlanError::AddressOverflow)?;
    // Recipe/cache and runtime allowances may already be resident on a warm
    // request. Charge them across lifetimes, independent of cache warmth.
    let resident_bytes = owner_bytes["prepared_recipe"]
        + owner_bytes["runtime_native_reserve"]
        + owner_bytes["schedule_metadata"];
    let including_resident = |bytes: u64| {
        bytes
            .checked_add(resident_bytes)
            .ok_or(PlanError::AddressOverflow)
    };
    let phases = ResourcePhases {
        source_preparation_bytes: including_resident(source_preparation_bytes)?,
        conversion_bytes: if f64_bytes == 0 {
            0
        } else {
            including_resident(
                f64_bytes
                    .checked_add(decoded_input_bytes)
                    .ok_or(PlanError::AddressOverflow)?,
            )?
        },
        upload_bytes: including_resident(
            decoded_input_bytes
                .checked_add(upload_bytes)
                .ok_or(PlanError::AddressOverflow)?,
        )?,
        execution_bytes: execution_peak_bytes,
    };
    let total_predicted_bytes = phases
        .execution_bytes
        .max(phases.source_preparation_bytes)
        .max(phases.conversion_bytes)
        .max(phases.upload_bytes);
    if total_predicted_bytes > request.budget.native_working_set_bytes {
        append_plan_error(
            &mut violations,
            PlanError::BudgetExceeded {
                budget: request.budget.native_working_set_bytes,
                requested: total_predicted_bytes,
            },
        );
    }
    if !violations.is_empty() {
        return Err(accumulated_errors(violations));
    }
    let identity_payload = format!(
        "{:?}:{}:{}:{}x{}:{:?}:{}:{}:{:?}:{:?}:{}:{input:?}",
        request.profile,
        request.model_revision,
        request.recipe_sha256,
        request.geometry.width(),
        request.geometry.height(),
        request.device,
        request.budget.native_working_set_bytes,
        request.shared_input_canvas,
        owner_bytes,
        request.stages,
        tile_count,
    );
    Ok(ResourceCertificate {
        persistent_plane,
        budget: request.budget,
        owner_bytes,
        total_predicted_bytes,
        input,
        phases,
        unmeasured_exclusions: [
            "third-party decoder and JPEG encoder buffers outside declared bounded staging",
            "shader compiler, pipeline and descriptor allocations outside Vulkan buffer telemetry",
            "driver-internal heaps and unobserved Android system allocations",
            "other live device contexts and OS-reported observations outside this ledger",
        ],
        plan_id: format!("{:x}", Sha256::digest(identity_payload.as_bytes())),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn has_violation(
        result: Result<ExecutionPlan, PlanError>,
        predicate: impl Fn(&PlanError) -> bool,
    ) -> bool {
        match result {
            Err(PlanError::Multiple(errors)) => errors.iter().any(predicate),
            Err(error) => predicate(&error),
            Ok(_) => false,
        }
    }

    fn request(width: usize, height: usize, stages: Vec<StageContract>) -> PlanRequest {
        PlanRequest {
            geometry: FrameGeometry::new(width, height).unwrap(),
            profile: PipelineProfile::MobileBalanced,
            model_revision: 1,
            recipe_sha256: "a".repeat(64),
            device: DeviceFacts {
                max_shared_memory_bytes: 16 * 1024,
                max_workgroup_invocations: 64,
                max_workgroup_count: [64, 64, 1],
                max_workgroup_size: [8, 8, 1],
                max_storage_buffer_range: 1024 * 1024,
            },
            budget: ResourceBudget::native_working_set(64 * 1024 * 1024),
            shared_input_canvas: false,
            stages,
        }
    }

    fn ordinary_stages() -> Vec<StageContract> {
        vec![
            StageContract::spectral("base"),
            StageContract::finite_support("spatial", 8),
            StageContract::absolute_stochastic("grain"),
            StageContract::pointwise("output"),
        ]
    }

    #[test]
    fn plan_covers_odd_tiles_and_accounts_for_every_resource_owner() {
        let plan = ExecutionPlanner::plan(request(144, 76, ordinary_stages())).unwrap();
        assert_eq!(plan.geometry.width(), 144);
        assert_eq!(plan.geometry.height(), 76);
        for stage in &plan.stages {
            let mut pixels = BTreeSet::new();
            for tile in &stage.tiles {
                for y in tile.y0..tile.y1 {
                    for x in tile.x0..tile.x1 {
                        assert!(pixels.insert((x, y)), "duplicate ownership of ({x}, {y})");
                    }
                }
            }
            assert_eq!(pixels.len(), 144 * 76, "{}", stage.contract.name);
        }
        assert_eq!(plan.stages.len(), 4);
        let owners = &plan.certificate.owner_bytes;
        let decoded = owners["decoded_input"];
        let execution: u64 = owners.values().sum::<u64>() - decoded;
        let phases = plan.certificate().phases;
        assert_eq!(
            plan.certificate.total_predicted_bytes,
            execution
                .max(phases.upload_bytes)
                .max(phases.conversion_bytes)
        );
        assert!(plan.certificate.total_predicted_bytes <= 64 * 1024 * 1024);
    }

    #[test]
    fn source_preparation_and_f64_conversion_are_budgeted_independently() {
        let mut request = request(3072, 2304, vec![StageContract::pointwise("output")]);
        request.shared_input_canvas = true;
        request.device.max_storage_buffer_range = u32::MAX as u64;
        request.budget = ResourceBudget::native_working_set(256 * 1024 * 1024);
        let direct = FrameInputMemory::DirectF32 {
            bytes: 81 * 1024 * 1024,
        };
        let decoded = FrameInputMemory::DecodedF64 {
            bytes: 162 * 1024 * 1024,
            preparation_peak_bytes: 0,
        };
        let fixed = ExecutionPlanner::plan_with_input(request.clone(), direct).unwrap();
        assert_eq!(fixed.certificate().phases.conversion_bytes, 0);
        assert!(matches!(
            ExecutionPlanner::plan_with_input(request.clone(), decoded),
            Err(PlanError::BudgetExceeded { .. })
        ));
        request.budget = ResourceBudget::native_working_set(512 * 1024 * 1024);
        let larger = ExecutionPlanner::plan_with_input(request.clone(), decoded).unwrap();
        assert_eq!(
            larger.certificate().phases.conversion_bytes - fixed.certificate().phases.upload_bytes,
            81 * 1024 * 1024
        );
        assert_eq!(
            larger.certificate().phases.execution_bytes,
            fixed.certificate().phases.execution_bytes
        );
        let large_source = FrameInputMemory::DecodedF64 {
            bytes: 162 * 1024 * 1024,
            preparation_peak_bytes: 500 * 1024 * 1024,
        };
        assert!(matches!(
            ExecutionPlanner::plan_with_input(request, large_source),
            Err(PlanError::BudgetExceeded { .. })
        ));
    }

    #[test]
    fn resource_certificate_covers_known_host_images_and_final_conversion() {
        let mut request = request(2048, 1536, ordinary_stages());
        request.device.max_storage_buffer_range = u32::MAX as u64;
        request.budget = ResourceBudget::native_working_set(256 * 1024 * 1024);
        let plan = ExecutionPlanner::plan(request).unwrap();
        let pixels = 2048u64 * 1536;
        let owners = &plan.certificate.owner_bytes;
        assert_eq!(owners["decoded_input"], pixels * 3 * 4);
        assert_eq!(owners["host_staging"], pixels * 3 * 4);
        assert_eq!(
            owners["host_conversion_scratch"],
            HOST_CONVERSION_SCRATCH_BYTES
        );
        assert_eq!(
            owners["final_readback"],
            ((pixels * 4).div_ceil(256) * 256 + 16).div_ceil(256) * 256 + pixels * 3
        );
        assert_eq!(owners["frame_local_device"], 2 * pixels * 3 * 4);
        assert_eq!(owners["schedule_metadata"], 16 * 12 * 256);
        assert!(plan.certificate.total_predicted_bytes <= 256 * 1024 * 1024);
    }

    #[test]
    fn recurrence_and_global_transforms_require_a_separate_lowering() {
        for dependency in [
            DependencyKind::AxisRecurrence,
            DependencyKind::GlobalTransform,
        ] {
            let request = request(
                127,
                65,
                vec![StageContract {
                    name: "global",
                    dependency,
                    input_domain: ImageDomain::FilmDensity,
                    output_domain: ImageDomain::FilmDensity,
                    finite_support_halo: None,
                    finite_support_scratch_bytes: None,
                    persistent_plane: PersistentPlane::None,
                    stochastic_identity: None,
                    numerical_contract: NumericalContract::StrictF32,
                    preparation_lifetime: PreparationLifetime::FrameLocal,
                    reduction_contract: None,
                    shared_memory_bytes: 0,
                }],
            );
            assert_eq!(
                ExecutionPlanner::plan(request),
                Err(PlanError::UnsupportedDependency)
            );
        }
    }

    #[test]
    fn budget_checks_include_the_exact_boundary() {
        let request = request(127, 65, ordinary_stages());
        let required = ExecutionPlanner::plan(request.clone())
            .unwrap()
            .certificate
            .total_predicted_bytes;
        let mut under_budget = request.clone();
        under_budget.budget.native_working_set_bytes = required - 1;
        assert_eq!(
            ExecutionPlanner::plan(under_budget),
            Err(PlanError::BudgetExceeded {
                budget: required - 1,
                requested: required,
            })
        );
        let mut exact = request;
        exact.budget.native_working_set_bytes = required;
        assert!(ExecutionPlanner::plan(exact).is_ok());
    }

    #[test]
    fn full_frame_spatial_dispatch_is_certified_before_execution() {
        let mut halation = StageContract::finite_support("halation", 3);
        halation.input_domain = ImageDomain::FilmExposure;
        halation.output_domain = ImageDomain::FilmExposure;
        halation.preparation_lifetime = PreparationLifetime::RecipeLocal;
        let mut print_glare = StageContract::absolute_stochastic("print_glare");
        print_glare.input_domain = ImageDomain::LinearXyz;
        print_glare.output_domain = ImageDomain::LinearXyz;
        print_glare.preparation_lifetime = PreparationLifetime::RecipeLocal;
        for stage in [halation, print_glare] {
            let name = stage.name;
            let mut facts = request(257, 129, vec![stage]);
            facts.device.max_storage_buffer_range = u32::MAX as u64;
            facts.device.max_workgroup_count = [16, 16, 1];
            facts.budget = ResourceBudget::native_working_set(1024 * 1024 * 1024);
            let error = ExecutionPlanner::plan(facts).unwrap_err();
            assert!(
                has_violation(Err(error), |violation| {
                    matches!(
                        violation,
                        PlanError::DeviceLimit {
                            field: "maxComputeWorkGroupCountX",
                            requested: 33,
                            limit: 16,
                        }
                    )
                }),
                "{name} was not certified against its full-frame dispatch"
            );
        }
    }

    #[test]
    fn geometry_rejects_empty_dimensions() {
        assert_eq!(FrameGeometry::new(0, 65), Err(PlanError::ZeroDimension));
        assert_eq!(FrameGeometry::new(127, 0), Err(PlanError::ZeroDimension));
        assert_eq!(
            request(u32::MAX as usize, u32::MAX as usize, ordinary_stages())
                .geometry
                .pixels(),
            (u32::MAX as usize) * (u32::MAX as usize)
        );
    }

    #[test]
    fn identity_covers_profile_revision_device_and_recipe() {
        let mut request = request(127, 65, ordinary_stages());
        let id = ExecutionPlanner::plan(request.clone())
            .unwrap()
            .certificate
            .plan_id;
        assert_eq!(
            id,
            ExecutionPlanner::plan(request.clone())
                .unwrap()
                .certificate
                .plan_id
        );
        let mut larger_budget = request.clone();
        larger_budget.budget.native_working_set_bytes *= 2;
        assert_ne!(
            id,
            ExecutionPlanner::plan(larger_budget)
                .unwrap()
                .certificate
                .plan_id
        );
        let mut reference = request.clone();
        reference.profile = PipelineProfile::Reference;
        assert_ne!(
            id,
            ExecutionPlanner::plan(reference)
                .unwrap()
                .certificate
                .plan_id
        );
        let mut revision = request.clone();
        revision.model_revision += 1;
        assert_eq!(
            ExecutionPlanner::plan(revision),
            Err(PlanError::UnsupportedModelRevision(2))
        );
        let mut device = request.clone();
        device.device.max_storage_buffer_range += 1;
        assert_ne!(
            id,
            ExecutionPlanner::plan(device).unwrap().certificate.plan_id
        );
        request.stages[2].stochastic_identity.as_mut().unwrap().draw = 7;
        assert_ne!(
            id,
            ExecutionPlanner::plan(request.clone())
                .unwrap()
                .certificate
                .plan_id
        );
        let mut recipe = request;
        recipe.recipe_sha256 = "b".repeat(64);
        assert_ne!(
            id,
            ExecutionPlanner::plan(recipe).unwrap().certificate.plan_id
        );
    }

    #[test]
    fn device_resource_limits_fail_before_plan_construction() {
        let mut small_range = request(127, 65, ordinary_stages());
        small_range.device.max_storage_buffer_range = 127 * 65 * 12 - 1;
        assert!(has_violation(
            ExecutionPlanner::plan(small_range),
            |error| matches!(
                error,
                PlanError::DeviceLimit {
                    field: "maxStorageBufferRange",
                    ..
                }
            )
        ));

        let mut small_invocations = request(127, 65, ordinary_stages());
        small_invocations.device.max_workgroup_invocations = 63;
        assert!(matches!(
            ExecutionPlanner::plan(small_invocations),
            Err(PlanError::DeviceLimit {
                field: "maxComputeWorkGroupInvocations",
                ..
            })
        ));

        let mut small_shared = request(127, 65, ordinary_stages());
        small_shared.stages[0].shared_memory_bytes = 32 * 1024;
        assert!(matches!(
            ExecutionPlanner::plan(small_shared),
            Err(PlanError::DeviceLimit {
                field: "maxComputeSharedMemorySize",
                ..
            })
        ));
    }

    #[test]
    fn finite_support_workspace_is_checked_including_halo_bytes() {
        let request = request(
            127,
            65,
            vec![StageContract::finite_support("large-halo", 16 * 1024)],
        );
        assert!(has_violation(
            ExecutionPlanner::plan(request),
            |error| matches!(
                error,
                PlanError::DeviceLimit {
                    field: "maxStorageBufferRange",
                    ..
                }
            )
        ));
    }

    #[test]
    fn finite_support_scratch_is_counted_only_once() {
        let plan = ExecutionPlanner::plan(request(144, 76, ordinary_stages())).unwrap();
        let pixels = (144 * 76 * 12) as u64;
        let canvas = pixels.div_ceil(256) * 256;
        let expected_device = 2 * canvas;
        assert_eq!(
            plan.certificate.owner_bytes["frame_local_device"],
            expected_device
        );
        let scratch = plan.certificate.owner_bytes["finite_support_scratch"];
        assert!(scratch > 0);
        let owners = &plan.certificate.owner_bytes;
        let decoded = owners["decoded_input"];
        let execution: u64 = owners.values().sum::<u64>() - decoded;
        let phases = plan.certificate().phases;
        assert_eq!(
            plan.certificate.total_predicted_bytes,
            execution
                .max(phases.upload_bytes)
                .max(phases.conversion_bytes)
        );
    }

    #[test]
    fn named_epoch_results_have_explicit_consumers_and_ownership_contracts() {
        let plan = ExecutionPlanner::plan(request(144, 76, ordinary_stages())).unwrap();
        assert_eq!(
            plan.cross_epoch_results
                .iter()
                .map(|result| result.consumer)
                .collect::<Vec<_>>(),
            vec![
                ResultConsumer::Stage(1),
                ResultConsumer::Stage(2),
                ResultConsumer::Stage(3),
                ResultConsumer::FinalReadback,
            ]
        );
        assert!(plan
            .cross_epoch_results
            .iter()
            .all(|result| result.estimated_bytes > 0));
        assert_eq!(
            plan.stages[0].contract.preparation_lifetime,
            PreparationLifetime::RecipeLocal
        );
        for stage in &plan.stages[1..] {
            assert_eq!(
                stage.contract.preparation_lifetime,
                PreparationLifetime::FrameLocal
            );
        }
        assert!(plan
            .stages
            .iter()
            .all(|stage| stage.contract.numerical_contract == NumericalContract::StrictF32));
        assert_eq!(plan.cross_epoch_results[0].name, "base.out");
    }

    #[test]
    fn per_axis_workgroup_limits_reject_under_sized_devices() {
        let request = request(144, 76, ordinary_stages());
        let mut limited = request.clone();
        limited.device.max_workgroup_size[0] = 4;
        assert!(matches!(
            ExecutionPlanner::plan(limited),
            Err(PlanError::DeviceLimit {
                field: "maxComputeWorkGroupSizeX",
                ..
            })
        ));
        let mut dispatch_limited = request.clone();
        dispatch_limited.device.max_workgroup_count[0] = 4;
        assert!(matches!(
            ExecutionPlanner::plan(dispatch_limited),
            Err(PlanError::DeviceLimit {
                field: "maxComputeWorkGroupCountX",
                ..
            })
        ));
    }

    #[test]
    fn unsupported_names_and_missing_rng_identity_are_rejected() {
        let mut unknown = ordinary_stages();
        unknown[0].name = "not-a-registered-stage";
        assert_eq!(
            ExecutionPlanner::plan(request(144, 76, unknown)),
            Err(PlanError::UnknownStageName("not-a-registered-stage"))
        );
        let mut missing = ordinary_stages();
        missing[2].stochastic_identity = None;
        assert_eq!(
            ExecutionPlanner::plan(request(144, 76, missing)),
            Err(PlanError::InvalidStochasticIdentity)
        );
        let mut wrong = ordinary_stages();
        wrong[2].stochastic_identity.as_mut().unwrap().effect = "different-effect";
        assert_eq!(
            ExecutionPlanner::plan(request(144, 76, wrong)),
            Err(PlanError::InvalidStochasticIdentity)
        );
    }

    #[test]
    fn reduction_has_a_merge_contract_scalar_size_and_final_consumer() {
        let plan =
            ExecutionPlanner::plan(request(144, 76, vec![StageContract::reduction("metering")]))
                .unwrap();
        assert_eq!(
            plan.stages[0].contract.reduction_contract.unwrap().merge,
            ReductionMerge::DeterministicGlobalSequence
        );
        assert_eq!(
            plan.stages[0].contract.output_domain,
            ImageDomain::ScalarDiagnostics
        );
        assert_eq!(
            plan.cross_epoch_results[0].consumer,
            ResultConsumer::FinalReadback
        );
        assert_eq!(plan.cross_epoch_results[0].estimated_bytes, 256);
        assert!(plan
            .certificate
            .unmeasured_exclusions
            .iter()
            .any(|entry| entry.contains("driver-internal")));
        assert!(plan
            .certificate
            .unmeasured_exclusions
            .iter()
            .any(|entry| entry.contains("descriptor")));
    }

    #[test]
    fn registered_names_must_match_their_complete_semantics() {
        for invalid_name in ["base", "output"] {
            let stage = if invalid_name == "base" {
                StageContract::pointwise("base")
            } else {
                StageContract::spectral("output")
            };
            assert_eq!(
                ExecutionPlanner::plan(request(144, 76, vec![stage])),
                Err(PlanError::InvalidStageContract(invalid_name))
            );
        }
    }

    #[test]
    fn independent_validation_failures_are_aggregated() {
        let mut request = request(144, 76, ordinary_stages());
        request.stages[0].dependency = DependencyKind::FiniteSupport;
        request.device.max_workgroup_invocations = 63;
        request.budget.native_working_set_bytes = 0;
        let error = match ExecutionPlanner::plan(request) {
            Err(error) => error,
            Ok(_) => panic!("invalid request produced a plan"),
        };
        let violations = match error {
            PlanError::Multiple(violations) => violations,
            other => vec![other],
        };
        assert!(violations.contains(&PlanError::InvalidFiniteSupport));
        assert!(violations.contains(&PlanError::InvalidStageContract("base")));
        assert!(violations
            .iter()
            .any(|error| matches!(error, PlanError::BudgetExceeded { .. })));
        assert!(violations.iter().any(|error| matches!(
            error,
            PlanError::DeviceLimit {
                field: "maxComputeWorkGroupInvocations",
                requested: 64,
                limit: 63,
            }
        )));
    }

    #[test]
    fn z_axis_device_limit_diagnostics_report_the_actual_violation() {
        let mut request = request(144, 76, ordinary_stages());
        request.device.max_workgroup_count[2] = 0;
        assert!(matches!(
            ExecutionPlanner::plan(request),
            Err(PlanError::DeviceLimit {
                field: "maxComputeWorkGroupCountZ",
                requested: 1,
                limit: 0,
            })
        ));
    }

    #[test]
    fn plan_size_is_bounded_before_tile_grid_allocation() {
        let request = request(65_536, 65_536, ordinary_stages());
        let result = ExecutionPlanner::plan(request);
        assert!(has_violation(result, |error| matches!(
            error,
            PlanError::PlanTooLarge
        )));
    }

    #[test]
    fn domain_and_stochastic_sequences_are_validated() {
        let mut illegal = ordinary_stages();
        illegal[1].output_domain = ImageDomain::EncodedRgb;
        assert_eq!(
            ExecutionPlanner::plan(request(127, 65, illegal)),
            Err(PlanError::InvalidDomainTransition)
        );

        let mut unsupported = ordinary_stages();
        unsupported[0].dependency = DependencyKind::FiniteSupport;
        assert!(has_violation(
            ExecutionPlanner::plan(request(127, 65, unsupported)),
            |error| matches!(error, PlanError::InvalidFiniteSupport)
        ));
    }
}
