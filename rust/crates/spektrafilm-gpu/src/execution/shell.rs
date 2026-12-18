use std::collections::BTreeMap;

use super::{DeviceFacts, ExecutionPlan, PlanError, StageContract};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DeviceGeneration {
    pub context: u64,
    pub validity_epoch: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ShellError {
    DeviceFactsMismatch,
    DeviceGenerationChanged {
        bound: DeviceGeneration,
        current: DeviceGeneration,
    },
    Plan(PlanError),
    DeviceEpochAlreadyLost(DeviceGeneration),
    Adapter(String),
    InvalidOutput(String),
    ResourceBudgetExceeded {
        budget: u64,
        requested: u64,
    },
    ResourcePredictionExceeded {
        owner: &'static str,
        predicted: u64,
        actual: u64,
    },
    InvalidPlanResult(String),
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ResourceReservation {
    pub predicted_bytes: BTreeMap<&'static str, u64>,
    pub actual_bytes: BTreeMap<&'static str, u64>,
}

impl ResourceReservation {
    fn record(&mut self, owner: &'static str, actual: u64, budget: u64) -> Result<(), ShellError> {
        let requested = self
            .actual_bytes
            .values()
            .try_fold(actual, |total, bytes| total.checked_add(*bytes))
            .ok_or(ShellError::ResourceBudgetExceeded {
                budget,
                requested: u64::MAX,
            })?;
        if requested > budget {
            return Err(ShellError::ResourceBudgetExceeded { budget, requested });
        }
        self.actual_bytes.insert(owner, actual);
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExecutionReport {
    pub plan_id: String,
    pub resources: ResourceReservation,
    pub prepared_stages: usize,
    pub executed_stages: usize,
    pub stage_names: Vec<&'static str>,
    /// The upload buffer is the single in-place canvas; no separate canvas was
    /// allocated. The gate uses this to distinguish a shared plan from a
    /// genuinely missing canvas.
    pub shared_input_canvas: bool,
    pub schedule: super::ExecutionScheduleKind,
    pub stripe_count: usize,
    pub budget_bytes: u64,
    pub predicted_phases: super::ResourcePhases,
    pub conversion_payload_bytes: u64,
    pub upload_reserved_bytes: u64,
    pub execution_reserved_bytes: u64,
}

pub trait ExecutionAdapter {
    fn generation(&self) -> DeviceGeneration;
    fn facts(&self) -> DeviceFacts;
    fn reserve(&mut self, owner: &'static str, bytes: u64) -> Result<u64, ShellError>;
    fn prepare(&mut self, stage: &StageContract) -> Result<(), ShellError>;
    fn begin_striped_execution(&mut self) -> Result<(), ShellError> {
        Ok(())
    }
    /// Prepare any device-resident inputs shared by the final stripe sweep.
    fn prepare_striped_passes(&mut self, _plan: &ExecutionPlan) -> Result<(), ShellError> {
        Ok(())
    }
    fn begin_stripe(&mut self, _stripe: super::Stripe) -> Result<(), ShellError> {
        Ok(())
    }
    fn execute(
        &mut self,
        stage: &super::PlannedStage,
        result: &super::EpochImageResult,
    ) -> Result<(), ShellError>;
    fn reserved_bytes(&self, owner: &'static str) -> Option<u64>;
    fn rollback(&mut self);
}

pub struct ExecutionShell<A: ExecutionAdapter> {
    adapter: A,
    plan: ExecutionPlan,
    bound_generation: DeviceGeneration,
    reservation_active: bool,
}

impl<A: ExecutionAdapter> Drop for ExecutionShell<A> {
    fn drop(&mut self) {
        if self.reservation_active {
            self.adapter.rollback();
            self.reservation_active = false;
        }
    }
}

impl<A: ExecutionAdapter> ExecutionShell<A> {
    pub fn bind(adapter: A, plan: &ExecutionPlan) -> Result<Self, ShellError> {
        if adapter.facts() != plan.device() {
            return Err(ShellError::DeviceFactsMismatch);
        }
        let bound_generation = adapter.generation();
        if bound_generation.validity_epoch != 0 {
            return Err(ShellError::DeviceEpochAlreadyLost(bound_generation));
        }
        Ok(Self {
            adapter,
            plan: plan.clone(),
            bound_generation,
            reservation_active: false,
        })
    }

    pub fn prepare_stages(&mut self) -> Result<ExecutionReport, ShellError> {
        self.validate_generation()?;
        let mut resources = ResourceReservation {
            predicted_bytes: self.plan.certificate.owner_bytes.clone(),
            actual_bytes: BTreeMap::new(),
        };
        self.reservation_active = true;
        let result = (|| {
            let mut deferred_decoded_input = None;
            for &owner in &super::RESERVATION_ORDER {
                let Some(&predicted) = self.plan.certificate.owner_bytes.get(owner) else {
                    continue;
                };
                self.validate_generation()?;
                let actual = self.adapter.reserve(owner, predicted)?;
                if actual > predicted {
                    return Err(ShellError::ResourcePredictionExceeded {
                        owner,
                        predicted,
                        actual,
                    });
                }
                if owner == "decoded_input" && !self.plan.retains_decoded_input() {
                    // The decoded host image is released during the upload and
                    // is not part of the execution peak. Record it after the
                    // budgeted owners so it does not enter their running sum;
                    // the certificate checks the ingestion peak separately.
                    deferred_decoded_input = Some(actual);
                } else {
                    resources.record(
                        owner,
                        actual,
                        self.plan.certificate.budget.native_working_set_bytes,
                    )?;
                }
            }
            if let Some(actual) = deferred_decoded_input {
                let upload = actual.saturating_add(
                    resources
                        .actual_bytes
                        .get("host_staging")
                        .copied()
                        .unwrap_or(0),
                );
                let predicted = self.plan.certificate.phases.upload_bytes;
                if upload > predicted {
                    return Err(ShellError::ResourcePredictionExceeded {
                        owner: "upload_phase",
                        predicted,
                        actual: upload,
                    });
                }
                resources.actual_bytes.insert("decoded_input", actual);
            }
            if self
                .plan
                .certificate
                .owner_bytes
                .keys()
                .any(|owner| !super::RESERVATION_ORDER.contains(owner))
            {
                return Err(ShellError::Adapter(
                    "execution plan has an owner outside the reservation order".to_string(),
                ));
            }
            for stage in &self.plan.stages {
                self.validate_generation()?;
                self.adapter.prepare(&stage.contract)?;
            }
            Ok(())
        })();
        if let Err(error) = result {
            self.adapter.rollback();
            self.reservation_active = false;
            return Err(error);
        }
        Ok(self.report(resources, 0))
    }

    pub fn execute_stages(&mut self) -> Result<ExecutionReport, ShellError> {
        if !self.reservation_active {
            return Err(ShellError::Adapter(
                "stage execution requires an active prepared reservation".to_string(),
            ));
        }
        let mut resources = ResourceReservation {
            predicted_bytes: self.plan.certificate.owner_bytes.clone(),
            actual_bytes: BTreeMap::new(),
        };
        for &owner in self.plan.certificate.owner_bytes.keys() {
            // Actual allocation sizes are fixed at reservation and retain their
            // owner identity through execution; stage arithmetic cannot replace them.
            resources
                .actual_bytes
                .insert(owner, self.adapter.reserved_bytes(owner).unwrap_or(0));
        }
        if self.plan.stages.len() != self.plan.cross_epoch_results.len() {
            return Err(ShellError::InvalidPlanResult(
                "stage and epoch-result counts differ".to_string(),
            ));
        }
        let result = (|| {
            if self.plan.stripes().is_empty() {
                for (index, (stage, result)) in self
                    .plan
                    .stages
                    .iter()
                    .zip(&self.plan.cross_epoch_results)
                    .enumerate()
                {
                    self.validate_generation()?;
                    let expected_consumer = if index + 1 < self.plan.stages.len() {
                        super::ResultConsumer::Stage(index + 1)
                    } else {
                        super::ResultConsumer::FinalReadback
                    };
                    if result.name != format!("{}.out", stage.contract.name)
                        || result.domain != stage.contract.output_domain
                        || result.producer_epoch != stage.epoch
                        || result.consumer != expected_consumer
                        || stage.tiles.is_empty()
                    {
                        return Err(ShellError::InvalidPlanResult(format!(
                            "epoch {} does not match its producer, consumer, domain or tile schedule",
                            stage.epoch
                        )));
                    }
                    self.adapter.execute(stage, result)?;
                }
            } else {
                self.validate_generation()?;
                self.adapter.begin_striped_execution()?;
                self.adapter.prepare_striped_passes(&self.plan)?;
                let stripes = self.plan.stripes().to_vec();
                for stripe in stripes {
                    self.validate_generation()?;
                    self.adapter.begin_stripe(stripe)?;
                    for (index, (stage, result)) in self
                        .plan
                        .stages
                        .iter()
                        .zip(&self.plan.cross_epoch_results)
                        .enumerate()
                    {
                        self.validate_generation()?;
                        let expected_consumer = if index + 1 < self.plan.stages.len() {
                            super::ResultConsumer::Stage(index + 1)
                        } else {
                            super::ResultConsumer::FinalReadback
                        };
                        if result.name != format!("{}.out", stage.contract.name)
                            || result.domain != stage.contract.output_domain
                            || result.producer_epoch != stage.epoch
                            || result.consumer != expected_consumer
                            || stage.tiles.is_empty()
                        {
                            return Err(ShellError::InvalidPlanResult(format!(
                                "epoch {} does not match its producer, consumer, domain or tile schedule",
                                stage.epoch
                            )));
                        }
                        self.adapter.execute(stage, result)?;
                    }
                }
            }
            self.validate_generation()?;
            Ok(())
        })();
        if let Err(error) = result {
            self.adapter.rollback();
            self.reservation_active = false;
            return Err(error);
        }
        Ok(self.report(resources, self.plan.stages.len()))
    }

    pub fn adapter(&self) -> &A {
        &self.adapter
    }

    pub fn adapter_mut(&mut self) -> &mut A {
        &mut self.adapter
    }

    fn report(&self, resources: ResourceReservation, executed_stages: usize) -> ExecutionReport {
        let upload_reserved_bytes = resources
            .actual_bytes
            .get("decoded_input")
            .copied()
            .unwrap_or(0)
            + resources
                .actual_bytes
                .get("host_staging")
                .copied()
                .unwrap_or(0);
        let retains_decoded_input = self.plan.retains_decoded_input();
        let execution_reserved_bytes = resources
            .actual_bytes
            .iter()
            .filter(|(owner, _)| retains_decoded_input || **owner != "decoded_input")
            .map(|(_, bytes)| bytes)
            .sum();
        ExecutionReport {
            budget_bytes: self.plan.certificate.budget.native_working_set_bytes,
            predicted_phases: self.plan.certificate.phases,
            conversion_payload_bytes: 0,
            upload_reserved_bytes,
            execution_reserved_bytes,
            plan_id: self.plan.certificate.plan_id.clone(),
            resources,
            prepared_stages: self.plan.stages.len(),
            executed_stages,
            stage_names: self
                .plan
                .stages
                .iter()
                .map(|stage| stage.contract.name)
                .collect(),
            shared_input_canvas: self.plan.shared_input_canvas(),
            schedule: self.plan.schedule(),
            stripe_count: self.plan.stripes().len(),
        }
    }

    fn validate_generation(&self) -> Result<(), ShellError> {
        let current = self.adapter.generation();
        if current != self.bound_generation {
            return Err(ShellError::DeviceGenerationChanged {
                bound: self.bound_generation,
                current,
            });
        }
        Ok(())
    }

    #[cfg(test)]
    fn adapter_mut_for_test(&mut self) -> &mut A {
        &mut self.adapter
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::execution::{
        DeviceFacts, ExecutionPlanner, FrameGeometry, PipelineProfile, PlanRequest, ResourceBudget,
        StageContract,
    };

    fn facts() -> DeviceFacts {
        DeviceFacts {
            max_shared_memory_bytes: 16 * 1024,
            max_workgroup_invocations: 64,
            max_workgroup_count: [64, 64, 1],
            max_workgroup_size: [8, 8, 1],
            max_storage_buffer_range: 1024 * 1024,
        }
    }

    fn plan() -> crate::execution::ExecutionPlan {
        ExecutionPlanner::plan(PlanRequest {
            geometry: FrameGeometry::new(19, 13).unwrap(),
            profile: PipelineProfile::MobileBalanced,
            model_revision: 1,
            recipe_sha256: "a".repeat(64),
            device: facts(),
            budget: ResourceBudget::native_working_set(32 * 1024 * 1024),
            shared_input_canvas: false,
            sensor_denoise_global_estimate: false,
            print_glare_finite_support_halo: None,
            halation_canonical: None,
            stages: vec![
                StageContract::spectral("base"),
                StageContract::absolute_stochastic("grain"),
                StageContract::pointwise("output"),
            ],
        })
        .unwrap()
    }

    #[derive(Default)]
    struct FakeAdapter {
        generation: u64,
        preparations: usize,
        fail_on_preparation: Option<usize>,
        reserved: BTreeMap<&'static str, u64>,
        rollbacks: usize,
        executed_results: Vec<String>,
        prediction_overflow: bool,
    }

    impl ExecutionAdapter for FakeAdapter {
        fn generation(&self) -> DeviceGeneration {
            DeviceGeneration {
                context: 3,
                validity_epoch: self.generation,
            }
        }

        fn facts(&self) -> DeviceFacts {
            facts()
        }

        fn reserve(&mut self, owner: &'static str, bytes: u64) -> Result<u64, ShellError> {
            let actual = bytes + u64::from(self.prediction_overflow);
            self.reserved.insert(owner, actual);
            Ok(actual)
        }

        fn prepare(&mut self, _stage: &StageContract) -> Result<(), ShellError> {
            if self.fail_on_preparation == Some(self.preparations) {
                return Err(ShellError::Adapter(
                    "injected preparation failure".to_string(),
                ));
            }
            self.preparations += 1;
            Ok(())
        }

        fn execute(
            &mut self,
            _stage: &crate::execution::PlannedStage,
            result: &crate::execution::EpochImageResult,
        ) -> Result<(), ShellError> {
            self.executed_results.push(result.name.clone());
            Ok(())
        }

        fn reserved_bytes(&self, owner: &'static str) -> Option<u64> {
            self.reserved.get(owner).copied()
        }

        fn rollback(&mut self) {
            self.reserved.clear();
            self.rollbacks += 1;
        }
    }

    #[test]
    fn failed_preparation_releases_every_owned_reservation() {
        let plan = plan();
        let adapter = FakeAdapter {
            generation: 0,
            ..FakeAdapter::default()
        };
        let mut shell = ExecutionShell::bind(adapter, &plan).unwrap();
        shell.adapter_mut_for_test().fail_on_preparation = Some(1);
        assert_eq!(
            shell.prepare_stages(),
            Err(ShellError::Adapter(
                "injected preparation failure".to_string()
            ))
        );
        assert!(shell.adapter_mut_for_test().reserved.is_empty());
        assert_eq!(shell.adapter_mut_for_test().rollbacks, 1);
    }

    #[test]
    fn execution_consumes_the_sealed_epoch_results() {
        let plan = plan();
        let adapter = FakeAdapter::default();
        let mut shell = ExecutionShell::bind(adapter, &plan).unwrap();
        shell.prepare_stages().unwrap();
        let report = shell.execute_stages().unwrap();
        assert_eq!(report.executed_stages, plan.stages().len());
        assert_eq!(
            shell.adapter_mut_for_test().executed_results,
            plan.cross_epoch_results()
                .iter()
                .map(|result| result.name.clone())
                .collect::<Vec<_>>()
        );
    }

    #[test]
    fn actual_requirements_above_the_certificate_roll_back_before_preparation() {
        let plan = plan();
        let first_owner = *plan.certificate().owner_bytes.keys().next().unwrap();
        let predicted = plan.certificate().owner_bytes[first_owner];
        let adapter = FakeAdapter {
            prediction_overflow: true,
            ..FakeAdapter::default()
        };
        let mut shell = ExecutionShell::bind(adapter, &plan).unwrap();
        assert_eq!(
            shell.prepare_stages(),
            Err(ShellError::ResourcePredictionExceeded {
                owner: first_owner,
                predicted,
                actual: predicted + 1,
            })
        );
        assert!(shell.adapter_mut_for_test().reserved.is_empty());
        assert_eq!(shell.adapter_mut_for_test().preparations, 0);
        assert_eq!(shell.adapter_mut_for_test().rollbacks, 1);
    }

    #[test]
    fn an_already_lost_epoch_cannot_be_rebound_for_execution() {
        let adapter = FakeAdapter {
            generation: 1,
            ..FakeAdapter::default()
        };
        assert_eq!(
            ExecutionShell::bind(adapter, &plan()).err(),
            Some(ShellError::DeviceEpochAlreadyLost(DeviceGeneration {
                context: 3,
                validity_epoch: 1,
            }))
        );
    }

    #[test]
    fn device_loss_before_preparation_invalidates_the_bound_epoch() {
        let plan = plan();
        let adapter = FakeAdapter {
            generation: 0,
            ..FakeAdapter::default()
        };
        let mut shell = ExecutionShell::bind(adapter, &plan).unwrap();
        shell.adapter_mut_for_test().generation = 1;
        assert_eq!(
            shell.prepare_stages(),
            Err(ShellError::DeviceGenerationChanged {
                bound: DeviceGeneration {
                    context: 3,
                    validity_epoch: 0,
                },
                current: DeviceGeneration {
                    context: 3,
                    validity_epoch: 1,
                },
            })
        );
        assert_eq!(shell.adapter_mut_for_test().preparations, 0);
    }

    #[test]
    fn striped_execution_initializes_output_once_and_rolls_back_on_epoch_loss_mid_stripe() {
        use crate::execution::{
            ExecutionScheduleKind, ImageDomain, PreparationLifetime, ScheduleOverride,
        };
        let mut base = StageContract::spectral("base");
        base.output_domain = ImageDomain::FilmDensity;
        let mut scan = StageContract::pointwise("scan");
        scan.input_domain = ImageDomain::FilmDensity;
        scan.output_domain = ImageDomain::LinearXyz;
        scan.preparation_lifetime = PreparationLifetime::RecipeLocal;
        let mut transform = StageContract::pointwise("transform");
        transform.input_domain = ImageDomain::LinearXyz;
        transform.output_domain = ImageDomain::EncodedRgb;
        transform.preparation_lifetime = PreparationLifetime::RecipeLocal;
        let mut output = StageContract::pointwise("output");
        output.input_domain = ImageDomain::EncodedRgb;
        output.output_domain = ImageDomain::EncodedRgb;

        let plan = ExecutionPlanner::plan_with_override(
            PlanRequest {
                geometry: FrameGeometry::new(19, 13).unwrap(),
                profile: PipelineProfile::MobileBalanced,
                model_revision: 1,
                recipe_sha256: "a".repeat(64),
                device: facts(),
                budget: ResourceBudget::native_working_set(32 * 1024 * 1024),
                shared_input_canvas: true,
                sensor_denoise_global_estimate: false,
                print_glare_finite_support_halo: None,
                halation_canonical: None,
                stages: vec![base, scan, transform, output],
            },
            crate::execution::FrameInputMemory::UnspecifiedSource,
            ScheduleOverride::ForceStriped { stripe_height: 8 },
        )
        .unwrap();
        assert_eq!(
            plan.schedule(),
            ExecutionScheduleKind::StripedPointwise { stripe_height: 8 }
        );
        assert_eq!(plan.stripes().len(), 2);

        let adapter = FakeAdapter::default();
        let mut shell = ExecutionShell::bind(adapter, &plan).unwrap();
        shell.prepare_stages().unwrap();
        let report = shell.execute_stages().unwrap();
        assert_eq!(
            report.schedule,
            ExecutionScheduleKind::StripedPointwise { stripe_height: 8 }
        );
        assert_eq!(report.stripe_count, 2);
        assert_eq!(
            report.execution_reserved_bytes,
            plan.certificate().phases.execution_bytes
        );

        // Now simulate device epoch loss mid-execution: must roll back cleanly.
        let mut losing_shell = ExecutionShell::bind(FakeAdapter::default(), &plan).unwrap();
        losing_shell.prepare_stages().unwrap();
        losing_shell.adapter_mut_for_test().generation = 1;
        assert!(matches!(
            losing_shell.execute_stages(),
            Err(ShellError::DeviceGenerationChanged { .. })
        ));
        assert_eq!(losing_shell.adapter_mut_for_test().rollbacks, 1);
    }
}
