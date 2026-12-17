import hashlib
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from PIL import Image


SCRIPT = Path(__file__).with_name("gpu_mobile_gate.py")


class GpuMobileGateTest(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.artifact = self.root / "developed.jpg"
        Image.new("RGB", (4, 3), (32, 64, 96)).save(self.artifact, format="JPEG")
        self.reference = self.root / "reference.jpg"
        Image.new("RGB", (4, 3), (32, 64, 96)).save(self.reference, format="JPEG")
        self.report = self.root / "develop.json"
        self.write_report(
            {
                "ok": True,
                "film": "kodak_portra_400",
                "print": "kodak_portra_endura",
                "width": 4,
                "height": 3,
                "elapsedMs": 100,
                "backend": "gpu",
                "gpuError": None,
                "effectiveRecipeSha256": "a" * 64,
                "shaderBundleSha256": "b" * 64,
                "resourceUsage": {
                    "adapter": "Mali-G68",
                    "nativePeakRssBytes": 64,
                    "gpuLiveBytes": 32,
                    "gpuPeakLiveBytes": 48,
                    "gpuLiveHostMappedBytes": 16,
                    "gpuPeakHostMappedBytes": 24,
                    "gpuLiveUnmappedBytes": 16,
                    "gpuPeakUnmappedBytes": 24,
                    "queueSubmissions": 3,
                    "workingSetPeakBytes": 88,
                },
            }
        )

    def tearDown(self):
        self.temporary.cleanup()

    def write_report(self, value):
        self.report.write_text(json.dumps(value), encoding="utf-8")

    def evaluate(self, *extra, use_reference=True):
        command = [
            sys.executable,
            str(SCRIPT),
            "evaluate",
            "--report",
            str(self.report),
            "--artifact",
            str(self.artifact),
            "--expect-adapter",
            "mali-g68",
            "--expect-width",
            "4",
            "--expect-height",
            "3",
            "--max-elapsed-ms",
            "100",
            "--max-working-set-bytes",
            "88",
            "--require-nonblack",
            *(["--reference-artifact", str(self.reference)] if use_reference else []),
            *extra,
        ]
        completed = subprocess.run(command, text=True, capture_output=True, check=False)
        try:
            verdict = json.loads(completed.stdout)
        except json.JSONDecodeError:
            self.fail(
                f"gate did not emit JSON: status={completed.returncode}, "
                f"stdout={completed.stdout!r}, stderr={completed.stderr!r}"
            )
        return completed.returncode, verdict

    def test_valid_gpu_develop_and_artifact_pass(self):
        status, verdict = self.evaluate()
        self.assertEqual(status, 0, verdict)
        self.assertTrue(verdict["ok"], verdict)
        self.assertEqual(verdict["failures"], [])

    def test_reference_profile_and_revision_can_be_proven(self):
        report = json.loads(self.report.read_text(encoding="utf-8"))
        report["pipelineProfile"] = "reference"
        report["modelRevision"] = 1
        self.write_report(report)
        status, verdict = self.evaluate(
            "--expect-pipeline-profile", "reference", "--expect-model-revision", "1"
        )
        self.assertEqual(status, 0, verdict)

    def test_balanced_request_cannot_be_served_by_reference(self):
        report = json.loads(self.report.read_text(encoding="utf-8"))
        report["pipelineProfile"] = "reference"
        report["modelRevision"] = 1
        self.write_report(report)
        status, verdict = self.evaluate(
            "--expect-pipeline-profile", "mobileBalanced", "--expect-model-revision", "1"
        )
        self.assertEqual(status, 1, verdict)
        self.assertTrue(
            any("pipeline profile" in failure for failure in verdict["failures"]),
            verdict,
        )

    def test_balanced_execution_evidence_is_required_and_accepted(self):
        report = json.loads(self.report.read_text(encoding="utf-8"))
        report["pipelineProfile"] = "mobileBalanced"
        report["modelRevision"] = 1
        self.write_report(report)
        status, verdict = self.evaluate("--expect-pipeline-profile", "mobileBalanced")
        self.assertEqual(status, 1, verdict)
        self.assertTrue(any("Balanced" in failure for failure in verdict["failures"]))
        report["resourceUsage"]["execution"] = {
            "planId": "c" * 64,
            "modelRevision": 1,
            "preparedStages": 6,
            "executedStages": 6,
            "sharedInputCanvas": False,
            "predictedOwnerBytes": {"frame_local_device": 16, "final_readback": 8},
            "actualOwnerBytes": {"frame_local_device": 32, "final_readback": 16},
        }
        self.write_report(report)
        status, verdict = self.evaluate("--expect-pipeline-profile", "mobileBalanced")
        self.assertEqual(status, 1, verdict)
        self.assertTrue(
            any("decoded_input" in failure for failure in verdict["failures"]),
            verdict,
        )
        report["resourceUsage"]["execution"]["actualOwnerBytes"].update(
            {
                "decoded_input": 48,
                "host_conversion_scratch": 16,
                "host_staging": 24,
                "schedule_metadata": 1,
            }
        )
        self.write_report(report)
        status, verdict = self.evaluate("--expect-pipeline-profile", "mobileBalanced")
        self.assertEqual(status, 0, verdict)

    def test_balanced_stage_sequence_contract_is_verified(self):
        report = json.loads(self.report.read_text(encoding="utf-8"))
        report["pipelineProfile"] = "mobileBalanced"
        report["modelRevision"] = 1
        names = ["base", "print", "scan", "transform", "output"]
        report["resourceUsage"]["execution"] = {
            "planId": "c" * 64,
            "modelRevision": 1,
            "preparedStages": len(names),
            "executedStages": len(names),
            "stageNames": names,
            "sharedInputCanvas": False,
            "predictedOwnerBytes": {},
            "actualOwnerBytes": {
                "decoded_input": 48,
                "frame_local_device": 32,
                "host_conversion_scratch": 16,
                "host_staging": 24,
                "final_readback": 16,
                "schedule_metadata": 1,
            },
        }
        self.write_report(report)
        arguments = ["--expect-pipeline-profile", "mobileBalanced"]
        for name in names:
            arguments.extend(["--expect-stage", name])
        status, verdict = self.evaluate(*arguments)
        self.assertEqual(status, 0, verdict)
        report["resourceUsage"]["execution"]["stageNames"] = names[:1] + ["halation"] + names[1:]
        report["resourceUsage"]["execution"]["preparedStages"] = len(names) + 1
        report["resourceUsage"]["execution"]["executedStages"] = len(names) + 1
        self.write_report(report)
        status, verdict = self.evaluate(*arguments)
        self.assertEqual(status, 1, verdict)
        self.assertIn("Balanced executed stage sequence does not match the required contract", verdict["failures"])

    def test_comparison_reference_recipe_must_match_mobile(self):
        native = json.loads(self.report.read_text(encoding="utf-8"))
        native["comparisonRecipeSha256"] = "d" * 64
        self.write_report(native)
        oracle = self.write_oracle_report()
        status, verdict = self.evaluate(
            "--require-reference-recipe-match", f"--reference-report={oracle}"
        )
        self.assertEqual(status, 0, verdict)
        oracle = self.write_oracle_report(comparison_recipe="e" * 64)
        status, verdict = self.evaluate(
            "--require-reference-recipe-match", f"--reference-report={oracle}"
        )
        self.assertEqual(status, 1, verdict)
        self.assertIn("mobile and direct-Reference comparison Recipes diverge", verdict["failures"])
        del native["comparisonRecipeSha256"]
        self.write_report(native)
        oracle = self.write_oracle_report()
        status, verdict = self.evaluate(
            "--require-reference-recipe-match", f"--reference-report={oracle}"
        )
        self.assertEqual(status, 1, verdict)
        self.assertTrue(any("comparison-Recipe digests" in failure for failure in verdict["failures"]))

    def test_spatial_oracle_model_is_recorded_and_enforced(self):
        native = json.loads(self.report.read_text(encoding="utf-8"))
        native["comparisonRecipeSha256"] = "d" * 64
        native["pipelineProfile"] = "mobileBalanced"
        native["modelRevision"] = 1
        names = ["expose", "halation", "develop", "print", "scan", "transform", "output"]
        native["resourceUsage"]["execution"] = {
            "planId": "c" * 64,
            "modelRevision": 1,
            "preparedStages": len(names),
            "executedStages": len(names),
            "stageNames": names,
            "sharedInputCanvas": False,
            "predictedOwnerBytes": {},
            "actualOwnerBytes": {
                "decoded_input": 48,
                "frame_local_device": 32,
                "host_conversion_scratch": 16,
                "host_staging": 24,
                "final_readback": 16,
                "schedule_metadata": 1,
            },
        }
        self.write_report(native)
        oracle = self.write_oracle_report(model="scalar-scientific")
        arguments = [
            "--expect-pipeline-profile", "mobileBalanced",
            "--expect-reference-model", "scalar-scientific",
            "--require-reference-recipe-match",
            f"--reference-report={oracle}",
        ]
        for name in names:
            arguments.extend(["--expect-stage", name])
        status, verdict = self.evaluate(*arguments)
        self.assertEqual(status, 0, verdict)
        self.assertEqual(verdict["measurements"]["referenceModel"], "scalar-scientific")
        self.assertEqual(verdict["measurements"]["comparisonRecipeSha256"], "d" * 64)
        self.assertEqual(verdict["measurements"]["actualStageNames"], names)
        self.assertEqual(verdict["measurements"]["expectedStageNames"], names)
        self.assertEqual(len(verdict["measurements"]["referenceArtifactSha256"]), 64)
        self.assertEqual(len(verdict["measurements"]["referenceReportSha256"]), 64)
        status, verdict = self.evaluate(
            "--expect-reference-model", "unified-gpu", f"--reference-report={oracle}"
        )
        self.assertEqual(status, 1, verdict)
        self.assertIn("compared oracle model does not match", verdict["failures"][0])

    def test_grain_statistical_reference_checks_moments_not_random_stream_identity(self):
        status, verdict = self.evaluate(
            "--grain-statistical-reference",
            "--grain-mean-abs-channel-delta", "2",
            "--grain-variance-relative-delta", "0.25",
        )
        self.assertEqual(status, 0, verdict)
        self.assertIn("grainMeanAbsChannelDelta", verdict["measurements"])
        self.assertIn("grainVarianceRelativeDelta", verdict["measurements"])

    def test_grain_statistical_reference_rejects_variance_mismatch(self):
        with Image.new("RGB", (4, 3)) as varied:
            values = [(0, 0, 0) if index % 2 else (255, 255, 255) for index in range(12)]
            varied.putdata(values)
            varied.save(self.artifact, format="JPEG")
        Image.new("RGB", (4, 3), (128, 128, 128)).save(self.reference, format="JPEG")
        status, verdict = self.evaluate(
            "--grain-statistical-reference",
            "--grain-mean-abs-channel-delta", "2",
            "--grain-variance-relative-delta", "0.25",
        )
        self.assertEqual(status, 1, verdict)
        self.assertTrue(any("variance" in failure for failure in verdict["failures"]))

    def test_developed_artifact_cannot_be_its_own_reference(self):
        status, verdict = self.evaluate("--reference-artifact", str(self.artifact))
        self.assertEqual(status, 1, verdict)
        self.assertTrue(any("independent" in failure for failure in verdict["failures"]))

    def test_independent_reference_is_required(self):
        status, verdict = self.evaluate(use_reference=False)
        self.assertEqual(status, 1, verdict)
        self.assertTrue(any("Reference" in failure for failure in verdict["failures"]))

    def test_effective_recipe_and_shader_bundle_identity_are_required(self):
        report = json.loads(self.report.read_text(encoding="utf-8"))
        del report["effectiveRecipeSha256"]
        self.write_report(report)
        status, verdict = self.evaluate()
        self.assertEqual(status, 1, verdict)
        self.assertTrue(
            any("effectiveRecipeSha256" in failure for failure in verdict["failures"]),
            verdict,
        )

    def test_failed_native_process_cannot_pass_with_stale_artifacts(self):
        status, verdict = self.evaluate("--process-status", "124")
        self.assertEqual(status, 1, verdict)
        self.assertFalse(verdict["ok"], verdict)
        self.assertTrue(
            any("124" in failure for failure in verdict["failures"]), verdict
        )

    def test_combined_byte_count_does_not_replace_resource_evidence(self):
        report = json.loads(self.report.read_text(encoding="utf-8"))
        report["resourceUsage"] = {
            "adapter": "Mali-G68",
            "workingSetPeakBytes": 88,
        }
        self.write_report(report)
        status, verdict = self.evaluate()
        self.assertEqual(status, 1, verdict)
        self.assertFalse(verdict["ok"], verdict)
        self.assertTrue(
            any("nativePeakRssBytes" in failure for failure in verdict["failures"]),
            verdict,
        )
        self.assertTrue(
            any("gpuPeakLiveBytes" in failure for failure in verdict["failures"]),
            verdict,
        )

    def test_tiff_named_as_jpeg_is_rejected(self):
        Image.new("RGB", (4, 3), (32, 64, 96)).save(self.artifact, format="TIFF")
        status, verdict = self.evaluate()
        self.assertEqual(status, 1, verdict)
        self.assertTrue(any("JPEG" in failure for failure in verdict["failures"]))

    def test_missing_artifact_returns_a_failure_verdict(self):
        self.artifact.unlink()
        status, verdict = self.evaluate()
        self.assertEqual(status, 1, verdict)
        self.assertFalse(verdict["ok"], verdict)
        self.assertTrue(verdict["failures"])

    def test_identical_reference_artifact_passes(self):
        status, verdict = self.evaluate(
            "--reference-artifact",
            str(self.reference),
            "--max-mean-abs-channel-delta",
            "0",
        )
        self.assertEqual(status, 0, verdict)
        self.assertTrue(verdict["ok"], verdict)

    def test_reference_tail_bounds_supplement_the_mean_delta(self):
        arguments = (
            "--max-mean-abs-channel-delta",
            "255",
            "--max-abs-channel-delta",
            "0",
            "--max-p99-abs-channel-delta",
            "0",
        )
        status, verdict = self.evaluate(*arguments)
        self.assertEqual(status, 0, verdict)
        self.assertEqual(verdict["measurements"]["referenceMaxAbsChannelDelta"], [0, 0, 0])
        self.assertEqual(
            verdict["measurements"]["referenceP99AbsChannelDelta"], [0, 0, 0]
        )

        with Image.open(self.artifact) as artifact:
            values = list(artifact.convert("RGB").getdata())
        shifted = Image.new("RGB", (4, 3))
        shifted.putdata(
            [
                tuple(min(255, value + 1) for value in pixel)
                for pixel in values
            ]
        )
        shifted.save(self.reference, format="JPEG")
        status, verdict = self.evaluate(*arguments)
        self.assertEqual(status, 1, verdict)
        self.assertTrue(
            any("maximum absolute" in failure for failure in verdict["failures"]),
            verdict,
        )
        self.assertTrue(
            any("p99 absolute" in failure for failure in verdict["failures"]), verdict
        )

    def test_nonblack_reference_mismatch_fails(self):
        reference = self.root / "reference.jpg"
        Image.new("RGB", (4, 3), (33, 64, 96)).save(reference, format="JPEG")
        status, verdict = self.evaluate(
            "--reference-artifact",
            str(reference),
            "--max-mean-abs-channel-delta",
            "0",
        )
        self.assertEqual(status, 1, verdict)
        self.assertTrue(any("Reference" in failure for failure in verdict["failures"]))

    def test_native_device_loss_is_not_replaced_by_missing_artifact_error(self):
        self.report.write_text(
            json.dumps({"ok": False, "error": "ERROR_DEVICE_LOST"}),
            encoding="utf-8",
        )
        self.artifact.unlink()
        status, verdict = self.evaluate()
        self.assertEqual(status, 1, verdict)
        self.assertIn("ERROR_DEVICE_LOST", verdict["failures"])
        self.assertFalse(any("No such file" in failure for failure in verdict["failures"]))

    def test_latency_overrun_fails(self):
        report = json.loads(self.report.read_text(encoding="utf-8"))
        report["elapsedMs"] = 101
        self.write_report(report)
        status, verdict = self.evaluate()
        self.assertEqual(status, 1, verdict)
        self.assertTrue(any("elapsedMs" in failure for failure in verdict["failures"]))

    def test_negative_resource_observations_are_invalid(self):
        report = json.loads(self.report.read_text(encoding="utf-8"))
        report["resourceUsage"]["gpuPeakUnmappedBytes"] = -100
        report["resourceUsage"]["workingSetPeakBytes"] = -36
        self.write_report(report)
        status, verdict = self.evaluate()
        self.assertEqual(status, 1, verdict)
        self.assertTrue(any("invalid" in failure for failure in verdict["failures"]))

    def test_boolean_elapsed_time_is_not_an_integer_measurement(self):
        report = json.loads(self.report.read_text(encoding="utf-8"))
        report["elapsedMs"] = True
        self.write_report(report)
        status, verdict = self.evaluate()
        self.assertEqual(status, 1, verdict)
        self.assertTrue(any("elapsedMs" in failure for failure in verdict["failures"]))

    def test_working_set_overrun_fails(self):
        report = json.loads(self.report.read_text(encoding="utf-8"))
        report["resourceUsage"]["workingSetPeakBytes"] += 1
        self.write_report(report)
        status, verdict = self.evaluate()
        self.assertEqual(status, 1, verdict)
        self.assertTrue(
            any("workingSetPeakBytes" in failure for failure in verdict["failures"]),
            verdict,
        )

    def test_decode_only_report_does_not_count_as_gpu(self):
        report = json.loads(self.report.read_text(encoding="utf-8"))
        report["backend"] = "decode-only"
        self.write_report(report)
        status, verdict = self.evaluate()
        self.assertEqual(status, 1, verdict)
        self.assertTrue(any("GPU execution" in failure for failure in verdict["failures"]))

    def test_dng_ingestion_evidence_and_optional_decode_budget(self):
        report = json.loads(self.report.read_text(encoding="utf-8"))
        arguments = (
            "--expect-raw-decoder",
            "ahd",
            "--max-raw-decode-working-set-bytes",
            "536870912",
        )
        self.write_report(report)
        status, verdict = self.evaluate(*arguments)
        self.assertEqual(status, 1, verdict)
        self.assertTrue(any("LibRaw" in failure for failure in verdict["failures"]))
        report.update(
            {
                "demosaic": "ahd",
                "exposureCount": 1,
                "rawWidth": 4,
                "rawHeight": 3,
                "rawMs": 2,
            }
        )
        report["resourceUsage"].update(
            {
                "rawDecodeNativePeakRssBytes": 64,
                "executionObservedNativeRssPeakBytes": 32,
                "executionObservedWorkingSetPeakBytes": 56,
                "executionWorkingSetSampleCount": 4,
            }
        )
        self.write_report(report)
        # No declared ceiling: the observed peak is diagnostic, and the explicit
        # diagnostic bound is the only raw-ingestion limit applied.
        status, verdict = self.evaluate(*arguments)
        self.assertEqual(status, 0, verdict)
        self.assertEqual(verdict["measurements"]["rawDecodeNativePeakRssBytes"], 64)

        report["resourceUsage"]["rawDecodeBudgetBytes"] = 536870912
        self.write_report(report)
        status, verdict = self.evaluate(*arguments)
        self.assertEqual(status, 0, verdict)

        # A disjoint decoder high-water is not charged again to the execution
        # budget merely because the process-wide VmHWM cannot be reset.
        report["resourceUsage"].update(
            {
                "rawDecodeNativePeakRssBytes": 210616320,
                "nativePeakRssBytes": 210616320,
                "workingSetPeakBytes": 210616344,
            }
        )
        self.write_report(report)
        status, verdict = self.evaluate(*arguments)
        self.assertEqual(status, 0, verdict)
        self.assertEqual(verdict["measurements"]["workingSetPeakBytes"], 56)
        self.assertEqual(
            verdict["measurements"]["globalWorkingSetPeakBytes"], 210616344
        )

        report["resourceUsage"]["rawDecodeNativePeakRssBytes"] = 536870913
        self.write_report(report)
        status, verdict = self.evaluate(*arguments)
        self.assertEqual(status, 1, verdict)
        self.assertTrue(
            any("raw-decode" in failure for failure in verdict["failures"]), verdict
        )

        # An absent budget does not relax an explicitly requested diagnostic
        # bound, and a malformed declared budget is still rejected.
        del report["resourceUsage"]["rawDecodeBudgetBytes"]
        self.write_report(report)
        status, verdict = self.evaluate(*arguments)
        self.assertEqual(status, 1, verdict)
        self.assertTrue(
            any("requested limit" in failure for failure in verdict["failures"]), verdict
        )
        report["resourceUsage"]["rawDecodeBudgetBytes"] = 0
        self.write_report(report)
        status, verdict = self.evaluate(*arguments)
        self.assertEqual(status, 1, verdict)
        self.assertIn("DNG raw-decode budget is invalid", verdict["failures"])

    def test_double_exposure_requires_count_and_post_sum_execution_observations(self):
        report = json.loads(self.report.read_text(encoding="utf-8"))
        report["exposureCount"] = 2
        self.write_report(report)
        status, verdict = self.evaluate("--expect-exposure-count", "2")
        self.assertEqual(status, 1, verdict)
        self.assertTrue(
            any("execution-phase" in failure for failure in verdict["failures"]),
            verdict,
        )

        report["resourceUsage"].update(
            {
                "executionObservedNativeRssPeakBytes": 32,
                "executionObservedWorkingSetPeakBytes": 56,
                "executionWorkingSetSampleCount": 4,
            }
        )
        self.write_report(report)
        status, verdict = self.evaluate("--expect-exposure-count", "2")
        self.assertEqual(status, 0, verdict)
        self.assertEqual(verdict["measurements"]["workingSetPeakBytes"], 56)
        self.assertEqual(verdict["measurements"]["globalWorkingSetPeakBytes"], 88)
        self.assertEqual(verdict["measurements"]["exposureCount"], 2)

        report["exposureCount"] = 1
        self.write_report(report)
        status, verdict = self.evaluate("--expect-exposure-count", "2")
        self.assertEqual(status, 1, verdict)
        self.assertTrue(
            any("2-exposure" in failure for failure in verdict["failures"]), verdict
        )

    def write_oracle_report(
        self,
        film="kodak_portra_400",
        print_stock="kodak_portra_endura",
        scan_film=False,
        exposure_count=1,
        artifact_sha256=None,
        comparison_recipe="d" * 64,
        model="unified-gpu",
    ):
        report = self.root / "oracle-report.json"
        report.write_text(
            json.dumps(
                {
                    "ok": True,
                    "kind": "directReference",
                    "film": film,
                    "print": print_stock,
                    "scanFilm": scan_film,
                    "exposureCount": exposure_count,
                    "artifactSha256": artifact_sha256
                    or hashlib.sha256(self.reference.read_bytes()).hexdigest(),
                    "comparisonRecipeSha256": comparison_recipe,
                    "model": model,
                }
            ),
            encoding="utf-8",
        )
        return report

    def test_expected_film_and_print_are_enforced(self):
        oracle = self.write_oracle_report()
        status, verdict = self.evaluate(
            "--expect-film=kodak_portra_400",
            "--expect-print=kodak_portra_endura",
            f"--reference-report={oracle}",
        )
        self.assertEqual(status, 0, verdict)
        self.assertEqual(verdict["measurements"]["film"], "kodak_portra_400")
        self.assertEqual(
            verdict["measurements"]["print"], "kodak_portra_endura"
        )

        oracle = self.write_oracle_report(film="kodak_ektachrome_100", scan_film=True)
        status, verdict = self.evaluate(
            "--expect-film=kodak_ektachrome_100", f"--reference-report={oracle}"
        )
        self.assertEqual(status, 1, verdict)
        self.assertTrue(
            any(
                "expected film stock kodak_ektachrome_100" in failure
                for failure in verdict["failures"]
            ),
            verdict,
        )
        oracle = self.write_oracle_report(print_stock="kodak_supra_endura")
        status, verdict = self.evaluate(
            "--expect-print=kodak_supra_endura", f"--reference-report={oracle}"
        )
        self.assertEqual(status, 1, verdict)
        self.assertTrue(
            any(
                "expected print stock kodak_supra_endura" in failure
                for failure in verdict["failures"]
            ),
            verdict,
        )

    def test_direct_reference_stock_scan_and_exposure_cannot_diverge(self):
        status, verdict = self.evaluate("--expect-film=kodak_portra_400")
        self.assertEqual(status, 1, verdict)
        self.assertTrue(
            any("requires --reference-report" in failure for failure in verdict["failures"]),
            verdict,
        )

        oracle = self.write_oracle_report(film="kodak_ektachrome_100")
        status, verdict = self.evaluate(
            "--expect-film=kodak_portra_400", f"--reference-report={oracle}"
        )
        self.assertEqual(status, 1, verdict)
        self.assertIn("mobile and direct-Reference film selections diverge", verdict["failures"])

        oracle = self.write_oracle_report(print_stock="kodak_supra_endura")
        status, verdict = self.evaluate(
            "--expect-film=kodak_portra_400", f"--reference-report={oracle}"
        )
        self.assertEqual(status, 1, verdict)
        self.assertIn("mobile and direct-Reference print selections diverge", verdict["failures"])

        native = json.loads(self.report.read_text(encoding="utf-8"))
        positive_native = dict(
            native,
            film="kodak_ektachrome_100",
            print="kodak_supra_endura",
        )
        self.write_report(positive_native)
        oracle = self.write_oracle_report(
            film="kodak_ektachrome_100",
            print_stock="kodak_supra_endura",
            scan_film=False,
        )
        status, verdict = self.evaluate(
            "--expect-film=kodak_ektachrome_100",
            "--expect-print=kodak_supra_endura",
            f"--reference-report={oracle}",
        )
        self.assertEqual(status, 1, verdict)
        self.assertIn(
            "direct-Reference scan/print semantics do not match the stock contract",
            verdict["failures"],
        )

        self.write_report(native)
        oracle = self.write_oracle_report(exposure_count=2)
        status, verdict = self.evaluate(
            "--expect-film=kodak_portra_400",
            "--expect-exposure-count=1",
            f"--reference-report={oracle}",
        )
        self.assertEqual(status, 1, verdict)
        self.assertIn("mobile and direct-Reference exposure counts diverge", verdict["failures"])

    def test_oracle_report_is_bound_to_artifact_and_actual_scan_law(self):
        oracle = self.write_oracle_report(artifact_sha256="0" * 64)
        status, verdict = self.evaluate(
            "--expect-film=kodak_portra_400", f"--reference-report={oracle}"
        )
        self.assertEqual(status, 1, verdict)
        self.assertIn(
            "direct-Reference report does not describe the compared JPEG artifact",
            verdict["failures"],
        )

        oracle = self.write_oracle_report(scan_film=True)
        status, verdict = self.evaluate(
            "--expect-print=kodak_portra_endura", f"--reference-report={oracle}"
        )
        self.assertEqual(status, 1, verdict)
        self.assertIn(
            "direct-Reference scan/print semantics do not match the stock contract",
            verdict["failures"],
        )

    def test_black_channel_fails_nonblack_fixture_gate(self):
        Image.new("RGB", (4, 3), (0, 64, 96)).save(self.artifact, format="JPEG")
        status, verdict = self.evaluate()
        self.assertEqual(status, 1, verdict)
        self.assertTrue(any("black RGB channel" in failure for failure in verdict["failures"]))

    def test_single_nonzero_pixel_does_not_prove_channel_coverage(self):
        artifact = Image.new("RGB", (32, 32), (0, 0, 0))
        artifact.putpixel((10, 12), (255, 255, 255))
        artifact.save(self.artifact, format="JPEG")
        report = json.loads(self.report.read_text(encoding="utf-8"))
        report["width"] = 32
        report["height"] = 32
        self.write_report(report)
        status, verdict = self.evaluate(
            "--expect-width",
            "32",
            "--expect-height",
            "32",
            "--min-channel-nonzero-fraction",
            "0.1",
        )
        self.assertEqual(status, 1, verdict)
        self.assertTrue(
            any("nonzero coverage" in failure for failure in verdict["failures"]),
            verdict,
        )

    def test_unexpected_adapter_fails(self):
        report = json.loads(self.report.read_text(encoding="utf-8"))
        report["resourceUsage"]["adapter"] = "Different GPU"
        self.write_report(report)
        status, verdict = self.evaluate()
        self.assertEqual(status, 1, verdict)
        self.assertTrue(any("adapter" in failure for failure in verdict["failures"]))

    def run_device(
        self,
        reports=None,
        *extra,
        sleep=None,
        use_reference=True,
        warm_artifact=None,
        process_exit=0,
        process_exit_on_run=None,
        invalid_json_on_run=-1,
        secondary_negative=None,
        alternate_artifact=None,
        alternate_on_run=-1,
    ):
        fake_adb = self.root / "fake-adb.py"
        log = self.root / "adb-calls.json"
        fake_adb.write_text(
            r"""#!/usr/bin/env python3
import json, os, re, shutil, sys, time
with open(os.environ['FAKE_ADB_LOG'], 'a', encoding='utf-8') as output:
    output.write(json.dumps(sys.argv[1:]) + '\n')
operation = sys.argv[3] if len(sys.argv) > 3 else ''
if operation == 'shell' and './develop' in sys.argv[4]:
    time.sleep(float(os.environ['FAKE_ADB_PROCESS_SLEEP']))
    counter = os.environ['FAKE_ADB_RUN_COUNTER']
    run = int(open(counter, encoding='utf-8').read() or '0') + 1
    open(counter, 'w', encoding='utf-8').write(str(run))
    if run == int(os.environ['FAKE_ADB_INVALID_JSON_RUN']):
        print('{ this is not valid json')
        sys.exit(0)
    exit_code = int(os.environ.get('FAKE_ADB_PROCESS_EXIT', '0'))
    exit_runs = {int(value) for value in os.environ.get('FAKE_ADB_EXIT_RUNS', '').split(',') if value}
    if exit_code and (not exit_runs or run in exit_runs):
        sys.exit(exit_code)
    match = re.search(r'--repeat (\d+)', sys.argv[4])
    repetitions = int(match.group(1)) if match else 1
    reports = json.load(open(os.environ['FAKE_ADB_REPORTS'], encoding='utf-8'))
    for report in reports[:repetitions]:
        print(json.dumps(report))
elif operation == 'pull':
    with open(os.environ['FAKE_ADB_RUN_COUNTER'], encoding='utf-8') as counter:
        run = int(counter.read() or '0')
    if 'warm-' in sys.argv[4]:
        source = os.environ['FAKE_ADB_WARM_ARTIFACT']
    elif run == int(os.environ['FAKE_ADB_ALTERNATE_RUN']):
        source = os.environ['FAKE_ADB_ALTERNATE_ARTIFACT']
    else:
        source = os.environ['FAKE_ADB_ARTIFACT']
    shutil.copyfile(source, sys.argv[5])
""",
            encoding="utf-8",
        )
        fake_adb.chmod(0o755)
        binary = self.root / "develop"
        binary.write_bytes(b"arm64 test executable")
        output = self.root / "output"
        report_sequence = self.root / "reports.json"
        if reports is None:
            reports = [json.loads(self.report.read_text(encoding="utf-8"))]
        report_sequence.write_text(json.dumps(reports), encoding="utf-8")
        run_counter = self.root / "develop-count.txt"
        run_counter.write_text("0", encoding="utf-8")
        environment = dict(
            FAKE_ADB_LOG=str(log),
            FAKE_ADB_REPORTS=str(report_sequence),
            FAKE_ADB_ARTIFACT=str(self.artifact),
            FAKE_ADB_PROCESS_SLEEP=str(sleep or 0),
            FAKE_ADB_PROCESS_EXIT=str(process_exit),
            FAKE_ADB_RUN_COUNTER=str(run_counter),
            FAKE_ADB_EXIT_RUNS=",".join(map(str, process_exit_on_run or [])),
            FAKE_ADB_INVALID_JSON_RUN=str(invalid_json_on_run),
            FAKE_ADB_ALTERNATE_ARTIFACT=str(alternate_artifact or self.artifact),
            FAKE_ADB_ALTERNATE_RUN=str(alternate_on_run),
            FAKE_ADB_WARM_ARTIFACT=str(warm_artifact or self.artifact),
            **os.environ,
        )
        command = [
            sys.executable,
            str(SCRIPT),
            "run",
            "--adb",
            str(fake_adb),
            "--serial",
            "garnet-test",
            "--develop-binary",
            str(binary),
            "--negative",
            str(self.artifact),
            "--output-dir",
            str(output),
            "--expect-adapter",
            "mali-g68",
            "--expect-width",
            "4",
            "--expect-height",
            "3",
            "--max-elapsed-ms",
            "100",
            "--max-working-set-bytes",
            "88",
            "--require-nonblack",
            *(["--reference-artifact", str(self.reference)] if use_reference else []),
            *(
                ["--secondary-negative", str(secondary_negative)]
                if secondary_negative is not None
                else []
            ),
            "--develop-arg=--fast",
            *extra,
        ]
        completed = subprocess.run(
            command,
            text=True,
            capture_output=True,
            check=False,
            env=environment,
        )
        try:
            verdict = json.loads(completed.stdout)
        except json.JSONDecodeError:
            self.fail(completed.stdout + completed.stderr)
        calls = (
            [json.loads(line) for line in log.read_text().splitlines()]
            if log.exists()
            else []
        )
        return completed, verdict, calls, output

    def test_ten_warm_runs_are_supported_and_summarized(self):
        cold = json.loads(self.report.read_text(encoding="utf-8"))
        reports = [cold] + [dict(cold, elapsedMs=80 + index) for index in range(10)]
        completed, verdict, _, _ = self.run_device(
            reports,
            "--warm-runs=10",
            "--max-warm-elapsed-ms=89",
        )
        self.assertEqual(completed.returncode, 0, verdict)
        self.assertEqual(verdict["warm"]["count"], 10)
        self.assertEqual(verdict["warm"]["medianMs"], 84.5)
        self.assertEqual(verdict["warm"]["p95Ms"], 89)

    def test_warm_runs_use_fresh_identical_negative_paths(self):
        cold = json.loads(self.report.read_text(encoding="utf-8"))
        warm = dict(cold, elapsedMs=80)
        completed, verdict, calls, output = self.run_device(
            [cold, warm],
            "--warm-runs=1",
            "--max-warm-elapsed-ms=80",
        )
        self.assertEqual(completed.returncode, 0, verdict)
        pushed_negatives = [
            call[4]
            for call in calls
            if call[2] == "push" and call[3].endswith(".jpg")
        ]
        self.assertEqual(len(pushed_negatives), 2)
        self.assertNotEqual(*pushed_negatives)
        self.assertTrue(any("negative.cold.jpg" in path for path in pushed_negatives))
        self.assertTrue(any("negative.warm-1.jpg" in path for path in pushed_negatives))
        provenance = json.loads((output / "provenance.json").read_text())
        self.assertEqual(
            {entry["path"] for entry in provenance["negativeRuns"]},
            set(pushed_negatives),
        )
        self.assertEqual(
            {entry["sha256"] for entry in provenance["negativeRuns"]},
            {provenance["files"]["negative"]},
        )

    def test_double_exposure_warm_runs_refresh_and_hash_both_negatives(self):
        cold = json.loads(self.report.read_text(encoding="utf-8"))
        cold["exposureCount"] = 2
        cold["resourceUsage"].update(
            {
                "executionObservedNativeRssPeakBytes": 32,
                "executionObservedWorkingSetPeakBytes": 56,
                "executionWorkingSetSampleCount": 4,
            }
        )
        warm = dict(cold, elapsedMs=80)
        completed, verdict, calls, output = self.run_device(
            [cold, warm],
            "--warm-runs=1",
            "--max-warm-elapsed-ms=80",
            secondary_negative=self.artifact,
        )
        self.assertEqual(completed.returncode, 0, verdict)
        pushed_negatives = [
            call[4]
            for call in calls
            if call[2] == "push" and call[3].endswith(".jpg")
        ]
        self.assertEqual(len(pushed_negatives), 4)
        primary = {path for path in pushed_negatives if "secondary-negative" not in path}
        secondary = {path for path in pushed_negatives if "secondary-negative" in path}
        self.assertEqual(len(primary), 2)
        self.assertEqual(len(secondary), 2)
        self.assertTrue(any("secondary-negative.cold.jpg" in path for path in secondary))
        self.assertTrue(any("secondary-negative.warm-1.jpg" in path for path in secondary))
        command = next(call[3] for call in calls if "./develop" in call[3])
        self.assertIn("--repeat-secondary-input-template", command)
        provenance = json.loads((output / "provenance.json").read_text())
        self.assertEqual(
            {entry["path"] for entry in provenance["secondaryNegativeRuns"]},
            secondary,
        )
        self.assertEqual(
            {entry["sha256"] for entry in provenance["secondaryNegativeRuns"]},
            {provenance["files"]["secondaryNegative"]},
        )

    def test_two_exposure_runs_cannot_bypass_secondary_provenance(self):
        for option in ("--secondary-input", "--repeat-secondary-input-template"):
            completed, verdict, calls, _ = self.run_device(
                [json.loads(self.report.read_text(encoding="utf-8"))],
                f"--develop-arg={option}",
                "--develop-arg=/host/secondary.jpg",
            )
            self.assertEqual(completed.returncode, 1, verdict)
            self.assertIn("--secondary-negative", verdict["failures"][0])
            self.assertEqual(calls, [])

        completed, verdict, calls, _ = self.run_device(
            [json.loads(self.report.read_text(encoding="utf-8"))],
            "--expect-exposure-count=2",
        )
        self.assertEqual(completed.returncode, 1, verdict)
        self.assertIn("require --secondary-negative", verdict["failures"][0])
        self.assertEqual(calls, [])

    def test_reference_tolerance_does_not_weaken_cold_warm_bit_identity(self):
        cold = json.loads(self.report.read_text(encoding="utf-8"))
        warm = dict(cold)
        warm["elapsedMs"] = 80
        changed = self.root / "changed-warm.jpg"
        Image.new("RGB", (4, 3), (33, 64, 96)).save(changed, format="JPEG")
        completed, verdict, _, _ = self.run_device(
            [cold, warm],
            "--warm-runs=1",
            "--max-warm-elapsed-ms=80",
            "--max-mean-abs-channel-delta",
            "2",
            warm_artifact=changed,
        )
        self.assertEqual(completed.returncode, 1, verdict)
        self.assertTrue(
            any("bit-identical" in failure for failure in verdict["failures"]),
            verdict,
        )

    def test_cold_invocations_are_aggregated_independently(self):
        cold = json.loads(self.report.read_text(encoding="utf-8"))
        warm = dict(cold)
        warm["elapsedMs"] = 80
        completed, verdict, _, output = self.run_device(
            [cold, warm],
            "--cold-runs=2",
            "--warm-runs=1",
            "--max-warm-elapsed-ms=80",
        )
        self.assertEqual(completed.returncode, 0, verdict)
        self.assertEqual(verdict["cold"]["count"], 2)
        self.assertEqual(verdict["cold"]["medianMs"], 100)
        self.assertEqual(verdict["cold"]["p95Ms"], 100)
        self.assertEqual(verdict["warm"]["count"], 1)
        self.assertTrue((output / "cold-2" / "developed.jpg").is_file())

    def test_nan_reference_tolerance_is_rejected(self):
        status, verdict = self.evaluate("--max-mean-abs-channel-delta", "nan")
        self.assertEqual(status, 1, verdict)
        self.assertTrue(any("finite" in failure for failure in verdict["failures"]))

    def test_later_cold_failure_preserves_previous_samples_and_error(self):
        completed, verdict, _, _ = self.run_device(
            None,
            "--cold-runs=2",
            process_exit=137,
            process_exit_on_run=[2],
        )
        self.assertEqual(completed.returncode, 1, verdict)
        self.assertTrue(any("137" in failure for failure in verdict["failures"]))
        self.assertEqual(verdict["cold"]["count"], 1)
        self.assertEqual(len(verdict["cold"]["samples"]), 2)
        self.assertEqual(verdict["cold"]["samples"][0]["elapsedMs"], 100)
        self.assertEqual(verdict["cold"]["samples"][1]["elapsedMs"], None)

    def test_later_cold_exception_preserves_previous_samples_and_error(self):
        completed, verdict, _, _ = self.run_device(
            None,
            "--cold-runs=2",
            invalid_json_on_run=2,
        )
        self.assertEqual(completed.returncode, 1, verdict)
        self.assertTrue(
            any("Expecting property name" in failure for failure in verdict["failures"]),
            verdict,
        )
        self.assertEqual(verdict["cold"]["count"], 1)
        self.assertEqual(len(verdict["cold"]["samples"]), 2)
        self.assertEqual(verdict["cold"]["samples"][0]["elapsedMs"], 100)

    def test_cold_matrix_preserves_the_native_failure(self):
        completed, verdict, _, _ = self.run_device(
            None,
            "--cold-runs=2",
            "--warm-runs=1",
            process_exit=137,
        )
        self.assertEqual(completed.returncode, 1, verdict)
        self.assertTrue(
            any("137" in failure for failure in verdict["failures"]), verdict
        )
        self.assertEqual(verdict["cold"]["count"], 0)
        self.assertEqual(verdict["cold"]["samples"][0]["elapsedMs"], None)

    def test_fresh_cold_outputs_must_also_be_bit_identical(self):
        cold = json.loads(self.report.read_text(encoding="utf-8"))
        changed = self.root / "changed-cold.jpg"
        Image.new("RGB", (4, 3), (33, 64, 96)).save(changed, format="JPEG")
        completed, verdict, _, _ = self.run_device(
            [cold],
            "--cold-runs=2",
            "--max-mean-abs-channel-delta",
            "2",
            alternate_artifact=changed,
            alternate_on_run=2,
        )
        self.assertEqual(completed.returncode, 1, verdict)
        self.assertTrue(any("exact same-request output" in failure for failure in verdict["failures"]))

    def test_one_device_run_pushes_executes_and_verifies_the_artifact(self):
        completed, verdict, calls, output = self.run_device()
        self.assertEqual(completed.returncode, 0, verdict)
        self.assertTrue(verdict["ok"], verdict)
        develop = next(call for call in calls if operation_in_call(call, "./develop"))
        self.assertIn("--engine gpu", develop[3])
        self.assertIn("timeout -s KILL", develop[3])
        self.assertIn("--fast", develop[3])
        self.assertIn("SPEKTRAFILM_PIPELINE_CACHE_DIR=/data/local/tmp/spektrafilm-gate-", develop[3])
        self.assertIn("/pipeline-cache", develop[3])
        self.assertTrue((output / "developed.jpg").is_file())
        provenance = json.loads((output / "provenance.json").read_text())
        self.assertTrue(provenance["files"]["referenceArtifact"])
        evidence = provenance["platformEvidence"]
        self.assertEqual(evidence["memoryPressure"], "unknown")
        self.assertEqual(evidence["thermalState"], "unknown")
        self.assertEqual(evidence["gpuTimestamps"]["status"], "unknown")
        self.assertEqual(evidence["privilegedDriverEvidence"]["adrenoKgsl"], "unknown")
        self.assertEqual(evidence["privilegedDriverEvidence"]["vendorCapture"], "unknown")

    def test_outer_timeout_preserves_failure_evidence(self):
        completed, verdict, _, output = self.run_device(
            None,
            "--host-timeout-seconds",
            "1",
            sleep=2,
        )
        self.assertEqual(completed.returncode, 1, verdict)
        self.assertTrue(
            any("outer timeout" in failure for failure in verdict["failures"]),
            verdict,
        )
        self.assertTrue((output / "provenance.json").is_file())
        self.assertTrue((output / "device.log").is_file())
        self.assertTrue((output / "verdict.json").is_file())

    def test_provenance_covers_recipe_and_reference_artifacts(self):
        recipe = self.root / "recipe.json"
        recipe.write_text('{"camera":{"exposure_compensation_ev":0}}', encoding="utf-8")
        completed, verdict, calls, output = self.run_device(
            None,
            "--reference-artifact",
            str(self.reference),
            "--develop-arg=--recipe-params",
            f"--develop-arg={recipe}",
        )
        self.assertEqual(completed.returncode, 0, verdict)
        provenance = json.loads((output / "provenance.json").read_text())
        self.assertEqual(
            provenance["files"]["recipeParameters"],
            hashlib.sha256(recipe.read_bytes()).hexdigest(),
        )
        self.assertEqual(
            provenance["files"]["referenceArtifact"],
            hashlib.sha256(self.reference.read_bytes()).hexdigest(),
        )
        self.assertEqual(provenance["files"]["effectiveRecipeSha256"], "a" * 64)
        self.assertEqual(provenance["files"]["shaderBundleSha256"], "b" * 64)
        develop = next(call for call in calls if operation_in_call(call, "./develop"))
        self.assertIn("/recipe-params.json", develop[3])
        self.assertNotIn(str(recipe), develop[3])

    def test_cold_and_warm_reports_have_separate_artifacts_and_percentiles(self):
        cold = json.loads(self.report.read_text(encoding="utf-8"))
        warm = dict(cold)
        warm["elapsedMs"] = 80
        completed, verdict, calls, output = self.run_device(
            [cold, warm], "--warm-runs=1", "--max-warm-elapsed-ms=80"
        )
        self.assertEqual(completed.returncode, 0, verdict)
        self.assertTrue(verdict["ok"], verdict)
        self.assertEqual(verdict["cold"]["elapsedMs"], 100)
        self.assertEqual(verdict["warm"]["count"], 1)
        self.assertEqual(verdict["warm"]["medianMs"], 80)
        self.assertEqual(verdict["warm"]["p95Ms"], 80)
        self.assertTrue((output / "developed.cold.jpg").is_file())
        self.assertTrue((output / "developed.warm-1.jpg").is_file())
        develop = next(call for call in calls if operation_in_call(call, "./develop"))
        self.assertIn("--repeat 2", develop[3])


def operation_in_call(call, text):
    return len(call) > 3 and call[2] == "shell" and text in call[3]


if __name__ == "__main__":
    unittest.main()
