#!/usr/bin/env python3
"""Independent verdicts for real mobile saved-frame development artifacts."""

import argparse
import hashlib
import json
import math
import shlex
import statistics
import subprocess
import uuid
from pathlib import Path

from PIL import Image, ImageChops, ImageStat


def load_json(path):
    with Path(path).open(encoding="utf-8") as source:
        return json.load(source)


def load_json_documents(path):
    text = Path(path).read_text(encoding="utf-8")
    decoder = json.JSONDecoder()
    documents = []
    offset = 0
    while offset < len(text):
        while offset < len(text) and text[offset].isspace():
            offset += 1
        if offset >= len(text):
            break
        document, offset = decoder.raw_decode(text, offset)
        documents.append(document)
    if not documents:
        raise ValueError("development produced no JSON report")
    return documents


def write_verdict(output_dir, verdict):
    (output_dir / "verdict.json").write_text(
        json.dumps(verdict, indent=2), encoding="utf-8"
    )
    return verdict


def decoded_pixels_identical(first, second):
    with Image.open(first) as first_image, Image.open(second) as second_image:
        first_rgb = first_image.convert("RGB")
        second_rgb = second_image.convert("RGB")
        if first_rgb.size != second_rgb.size:
            return False
        return ImageChops.difference(first_rgb, second_rgb).getbbox() is None


def evaluate(arguments):
    failures = []
    report = load_json(arguments.report)
    reference_metadata = (
        load_json(arguments.reference_report) if arguments.reference_report else None
    )
    usage = report.get("resourceUsage", {})
    elapsed_ms = report.get("elapsedMs")
    working_set = usage.get("workingSetPeakBytes")
    expected_exposures = arguments.expect_exposure_count
    if expected_exposures is None and arguments.expect_raw_decoder:
        expected_exposures = 1
    require_execution_observation = (
        bool(arguments.expect_raw_decoder)
        or expected_exposures == 2
        or arguments.require_execution_observation
    )
    budgeted_working_set = (
        usage.get("executionObservedWorkingSetPeakBytes")
        if require_execution_observation
        else working_set
    )
    queue_submissions = usage.get("queueSubmissions")
    if type(queue_submissions) is not int or queue_submissions <= 0:
        failures.append("queueSubmissions is missing or invalid")

    if arguments.process_status != 0:
        failures.append(f"native development process exited with status {arguments.process_status}")
    if report.get("ok") is False:
        failures.append(str(report.get("error", "development returned an error")))
    if report.get("backend") != "gpu":
        failures.append("GPU execution was not proved by the development report")
    if report.get("gpuError") is not None:
        failures.append(str(report["gpuError"]))
    for field in ("effectiveRecipeSha256", "shaderBundleSha256"):
        value = report.get(field)
        if not is_sha256(value):
            failures.append(f"{field} is missing or invalid")
    if (
        type(report.get("width")) is not int
        or type(report.get("height")) is not int
        or report["width"] <= 0
        or report["height"] <= 0
        or report["width"] != arguments.expect_width
        or report["height"] != arguments.expect_height
    ):
        failures.append("developed dimensions do not match the request")
    expected_adapter = arguments.expect_adapter.casefold()
    if expected_adapter not in usage.get("adapter", "").casefold():
        failures.append("expected Vulkan adapter was not proved by the report")
    if not math.isfinite(arguments.max_mean_abs_channel_delta) or arguments.max_mean_abs_channel_delta < 0:
        failures.append("Reference tolerance must be finite and nonnegative")
    for field in ("max_abs_channel_delta", "max_p99_abs_channel_delta"):
        value = getattr(arguments, field)
        if value is not None and (type(value) is not int or not 0 <= value <= 255):
            failures.append(f"{field} must be an integer code value between zero and 255")
    if not math.isfinite(arguments.min_channel_nonzero_fraction) or not 0 <= arguments.min_channel_nonzero_fraction <= 1:
        failures.append("nonzero channel fraction must be finite and between zero and one")
    if not math.isfinite(arguments.grain_mean_abs_channel_delta) or arguments.grain_mean_abs_channel_delta < 0:
        failures.append("grain mean-channel tolerance must be finite and nonnegative")
    if not math.isfinite(arguments.grain_variance_relative_delta) or arguments.grain_variance_relative_delta < 0:
        failures.append("grain variance tolerance must be finite and nonnegative")
    if type(elapsed_ms) is not int or elapsed_ms < 0 or elapsed_ms > arguments.max_elapsed_ms:
        failures.append(
            f"elapsedMs is invalid or exceeds {arguments.max_elapsed_ms} ms"
        )
    if type(budgeted_working_set) is not int or budgeted_working_set < 0 or budgeted_working_set > arguments.max_working_set_bytes:
        metric = (
            "executionObservedWorkingSetPeakBytes"
            if require_execution_observation
            else "workingSetPeakBytes"
        )
        failures.append(
            f"{metric} is invalid or exceeds {arguments.max_working_set_bytes} bytes"
        )
    if type(working_set) is not int or working_set < 0:
        failures.append("workingSetPeakBytes is missing or invalid")
    if not arguments.reference_artifact:
        failures.append("an independent Reference artifact is required")
    if (
        arguments.expect_pipeline_profile is not None
        and report.get("pipelineProfile") != arguments.expect_pipeline_profile
    ):
        failures.append("development did not execute the expected pipeline profile")
    if (
        arguments.expect_model_revision is not None
        and report.get("modelRevision") != arguments.expect_model_revision
    ):
        failures.append("development did not execute the expected numerical model revision")
    for field, expected in (
        ("film", arguments.expect_film),
        ("print", arguments.expect_print),
    ):
        if expected is not None and report.get(field) != expected:
            failures.append(f"development did not execute the expected {field} stock {expected}")
    if (
        expected_exposures is not None
        and report.get("exposureCount") != expected_exposures
    ):
        failures.append(
            f"development did not execute the expected {expected_exposures}-exposure request"
        )
    if (
        (arguments.expect_film is not None or arguments.expect_print is not None)
        and reference_metadata is None
    ):
        failures.append(
            "stock-specific acceptance requires --reference-report with independent direct-Reference provenance"
        )
    if reference_metadata is not None:
        if not reference_metadata.get("ok") or reference_metadata.get("kind") != "directReference":
            failures.append("Reference provenance is not a successful direct-Reference report")
        for field in ("film", "print"):
            if report.get(field) != reference_metadata.get(field):
                failures.append(f"mobile and direct-Reference {field} selections diverge")
            expected = getattr(arguments, f"expect_{field}")
            if expected is not None and reference_metadata.get(field) != expected:
                failures.append(f"direct-Reference did not use the expected {field} stock {expected}")
        if (
            arguments.reference_artifact
            and reference_metadata.get("artifactSha256")
            != sha256(Path(arguments.reference_artifact))
        ):
            failures.append("direct-Reference report does not describe the compared JPEG artifact")
        expected_scan = {
            "kodak_portra_400": False,
            "kodak_ektachrome_100": True,
        }.get(report.get("film"))
        if expected_scan is not None and reference_metadata.get("scanFilm") is not expected_scan:
            failures.append("direct-Reference scan/print semantics do not match the stock contract")
        requirement = expected_exposures if expected_exposures is not None else report.get("exposureCount")
        if (
            type(requirement) is int
            and reference_metadata.get("exposureCount") != requirement
        ):
            failures.append("mobile and direct-Reference exposure counts diverge")
    if arguments.expect_reference_model and (
        reference_metadata is None
        or reference_metadata.get("model") != arguments.expect_reference_model
    ):
        failures.append("compared oracle model does not match the required scientific mode")
    if arguments.require_reference_recipe_match:
        if reference_metadata is None:
            failures.append("comparison-Recipe acceptance requires --reference-report")
        else:
            native_digest = report.get("comparisonRecipeSha256")
            oracle_digest = reference_metadata.get("comparisonRecipeSha256")
            if not is_sha256(native_digest) or not is_sha256(oracle_digest):
                failures.append("mobile and direct-Reference comparison-Recipe digests are required")
            elif native_digest != oracle_digest:
                failures.append("mobile and direct-Reference comparison Recipes diverge")
    if arguments.expect_raw_decoder:
        if report.get("demosaic") != arguments.expect_raw_decoder:
            failures.append("expected LibRaw demosaic ingestion was not proved")
        for field in ("rawWidth", "rawHeight", "rawMs"):
            if type(report.get(field)) is not int or report[field] <= 0:
                failures.append(f"DNG ingestion evidence is missing or invalid for {field}")
        raw_peak = usage.get("rawDecodeNativePeakRssBytes")
        raw_budget = usage.get("rawDecodeBudgetBytes")
        if type(raw_peak) is not int or raw_peak <= 0:
            failures.append("DNG raw-decode native peak is missing or invalid")
        # The mobile raw-ingestion ceiling is currently disabled by owner
        # direction, so an absent budget is valid evidence. A report that does
        # declare one is still held to it, and the explicit diagnostic bound is
        # always applied when supplied.
        if raw_budget is not None and (type(raw_budget) is not int or raw_budget <= 0):
            failures.append("DNG raw-decode budget is invalid")
        if (
            type(raw_peak) is int
            and type(raw_budget) is int
            and raw_peak > raw_budget
        ):
            failures.append("DNG raw-decode native peak exceeds its declared budget")
        if arguments.max_raw_decode_working_set_bytes is not None and type(raw_peak) is int:
            if raw_peak > arguments.max_raw_decode_working_set_bytes:
                failures.append("DNG raw-decode native peak exceeds the requested limit")
        if type(native_peak := usage.get("nativePeakRssBytes")) is int and type(raw_peak) is int:
            if native_peak < raw_peak:
                failures.append("DNG raw-decode peak exceeds the final process high-water")

    if require_execution_observation:
        observed_native = usage.get("executionObservedNativeRssPeakBytes")
        observed_working_set = usage.get("executionObservedWorkingSetPeakBytes")
        sample_count = usage.get("executionWorkingSetSampleCount")
        native_peak = usage.get("nativePeakRssBytes")
        if type(observed_native) is not int or observed_native <= 0:
            failures.append("DNG/double-exposure execution-phase native RSS evidence is missing or invalid")
        if type(observed_working_set) is not int or observed_working_set <= 0:
            failures.append("DNG/double-exposure execution working-set evidence is missing or invalid")
        if type(sample_count) is not int or sample_count < 2:
            failures.append("DNG/double-exposure execution resource observation has insufficient samples")
        if type(native_peak) is int and type(observed_native) is int:
            if observed_native > native_peak:
                failures.append("execution native observation exceeds the process high-water")
        if all(type(value) is int for value in (observed_native, observed_working_set)):
            if observed_working_set < observed_native:
                failures.append("execution working set is below its native observation")
        if type(working_set) is int and type(observed_working_set) is int:
            if observed_working_set > working_set:
                failures.append("execution observation exceeds the global working-set estimate")

    if arguments.expect_pipeline_profile == "mobileBalanced":
        execution = usage.get("execution", {})
        if not is_sha256(execution.get("planId")):
            failures.append("Balanced execution plan identity is missing or invalid")
        if execution.get("modelRevision") != report.get("modelRevision"):
            failures.append("Balanced execution and report model revisions disagree")
        executed_stages = execution.get("executedStages")
        if type(executed_stages) is not int or executed_stages <= 0:
            failures.append("Balanced executed-stage evidence is missing or invalid")
        if execution.get("preparedStages") != executed_stages:
            failures.append("Balanced prepared and executed stages disagree")
        if arguments.expect_stages:
            if execution.get("stageNames") != arguments.expect_stages:
                failures.append("Balanced executed stage sequence does not match the required contract")
        actual = execution.get("actualOwnerBytes", {})
        for owner in (
            "decoded_input",
            "frame_local_device",
            "host_conversion_scratch",
            "host_staging",
            "final_readback",
            "schedule_metadata",
        ):
            allocation = actual.get(owner)
            # A shared-input plan has no separate canvas: the upload buffer is
            # the canvas, so frame_local_device is a real zero. Every other
            # owner must still prove a positive allocation.
            minimum = 0 if owner == "frame_local_device" else 1
            if type(allocation) is not int or allocation < minimum:
                failures.append(f"Balanced actual allocation evidence is missing for {owner}")
        if actual.get("frame_local_device") == 0 and (actual.get("host_staging") or 0) <= 0:
            failures.append(
                "Balanced shared-input plan has neither a canvas nor an upload buffer"
            )
        shared_input_canvas = execution.get("sharedInputCanvas")
        if type(shared_input_canvas) is not bool:
            failures.append("Balanced shared-input evidence is missing or invalid")
        elif shared_input_canvas:
            if actual.get("frame_local_device") != 0:
                failures.append(
                    "Balanced shared-input plan still allocated a separate canvas"
                )
        elif actual.get("frame_local_device") == 0:
            failures.append(
                "Balanced missing-canvas evidence is not a declared shared-input plan"
            )

    resource_fields = (
        "nativePeakRssBytes",
        "gpuLiveBytes",
        "gpuPeakLiveBytes",
        "gpuLiveHostMappedBytes",
        "gpuPeakHostMappedBytes",
        "gpuLiveUnmappedBytes",
        "gpuPeakUnmappedBytes",
    )
    for field in resource_fields:
        value = usage.get(field)
        if (
            type(value) is not int
            or value < 0
            or (field in ("nativePeakRssBytes", "gpuPeakLiveBytes") and value <= 0)
        ):
            failures.append(f"{field} is missing or invalid")
    if all(isinstance(usage.get(field), int) for field in (
        "gpuLiveBytes",
        "gpuLiveHostMappedBytes",
        "gpuLiveUnmappedBytes",
    )):
        if usage["gpuLiveBytes"] != (
            usage["gpuLiveHostMappedBytes"] + usage["gpuLiveUnmappedBytes"]
        ):
            failures.append("gpuLiveBytes is inconsistent with its allocation classes")
    for live, peak in (
        ("gpuLiveBytes", "gpuPeakLiveBytes"),
        ("gpuLiveHostMappedBytes", "gpuPeakHostMappedBytes"),
        ("gpuLiveUnmappedBytes", "gpuPeakUnmappedBytes"),
    ):
        if all(isinstance(usage.get(field), int) for field in (live, peak)):
            if usage[peak] < usage[live]:
                failures.append(f"{peak} is below {live}")
    native_rss = usage.get("nativePeakRssBytes")
    gpu_unmapped = usage.get("gpuPeakUnmappedBytes")
    if all(isinstance(value, int) for value in (native_rss, gpu_unmapped, working_set)):
        if working_set != native_rss + gpu_unmapped:
            failures.append("workingSetPeakBytes is inconsistent with native and Vulkan evidence")

    measurements = {
        "elapsedMs": elapsed_ms,
        "workingSetPeakBytes": budgeted_working_set,
        "queueSubmissions": queue_submissions,
    }
    if require_execution_observation:
        measurements["globalWorkingSetPeakBytes"] = working_set
        measurements["executionWorkingSetSampleCount"] = usage.get(
            "executionWorkingSetSampleCount"
        )
    for field, expected in (
        ("film", arguments.expect_film),
        ("print", arguments.expect_print),
    ):
        if expected is not None:
            measurements[field] = report.get(field)
    if expected_exposures is not None:
        measurements["exposureCount"] = report.get("exposureCount")
    if reference_metadata is not None:
        measurements["referenceModel"] = reference_metadata.get("model", "unspecified")
        if arguments.reference_artifact:
            measurements["referenceArtifactSha256"] = sha256(Path(arguments.reference_artifact))
        if arguments.reference_report:
            measurements["referenceReportSha256"] = sha256(Path(arguments.reference_report))
        if arguments.require_reference_recipe_match:
            measurements["comparisonRecipeSha256"] = report.get("comparisonRecipeSha256")
    if arguments.expect_stages:
        measurements["expectedStageNames"] = arguments.expect_stages
        measurements["actualStageNames"] = usage.get("execution", {}).get("stageNames")
    if arguments.expect_raw_decoder:
        measurements["rawDecodeNativePeakRssBytes"] = usage.get(
            "rawDecodeNativePeakRssBytes"
        )
    if (
        arguments.reference_artifact
        and Path(arguments.reference_artifact).resolve() == Path(arguments.artifact).resolve()
    ):
        failures.append("Reference artifact must be independent of developed output")
    if not any("dimensions" in failure for failure in failures):
        with Image.open(arguments.artifact) as image:
            image.load()
            if image.format != "JPEG":
                failures.append("staged artifact is not encoded as JPEG")
            rgb = image.convert("RGB")
            if rgb.size != (arguments.expect_width, arguments.expect_height):
                failures.append("decoded JPEG dimensions do not match the request")
            if arguments.require_nonblack:
                statistics = ImageStat.Stat(rgb)
                channel_means = statistics.mean
                channel_extrema = rgb.getextrema()
                if any(
                    mean <= 0.0 or maximum <= 0
                    for mean, (_, maximum) in zip(channel_means, channel_extrema)
                ):
                    failures.append("decoded JPEG has an unwritten or black RGB channel")
                pixel_count = rgb.width * rgb.height
                nonzero_coverage = [
                    sum(channel.histogram()[1:]) / pixel_count for channel in rgb.split()
                ]
                measurements["nonzeroChannelCoverage"] = nonzero_coverage
                if any(
                    coverage < arguments.min_channel_nonzero_fraction
                    for coverage in nonzero_coverage
                ):
                    failures.append(
                        "decoded JPEG nonzero coverage is below the required channel fraction"
                    )
                measurements["channelMeans"] = channel_means
            if arguments.reference_artifact:
                with Image.open(arguments.reference_artifact) as reference_image:
                    reference = reference_image.convert("RGB")
                    if reference.size != rgb.size:
                        failures.append("Reference dimensions do not match developed output")
                    else:
                        difference = ImageChops.difference(rgb, reference)
                        deltas = ImageStat.Stat(difference).mean
                        measurements["referenceMeanAbsChannelDelta"] = deltas
                        if not arguments.grain_statistical_reference and any(
                            delta > arguments.max_mean_abs_channel_delta for delta in deltas
                        ):
                            failures.append(
                                "Reference mean absolute channel delta fails the independent no-grain check"
                            )
                        if not arguments.grain_statistical_reference:
                            if arguments.max_abs_channel_delta is not None:
                                maxima = [maximum for _, maximum in difference.getextrema()]
                                measurements["referenceMaxAbsChannelDelta"] = maxima
                                if any(
                                    delta > arguments.max_abs_channel_delta
                                    for delta in maxima
                                ):
                                    failures.append(
                                        "Reference maximum absolute channel delta exceeds its bound"
                                    )
                            if arguments.max_p99_abs_channel_delta is not None:
                                pixel_count = rgb.width * rgb.height
                                rank = max(1, math.ceil(pixel_count * 0.99))
                                percentiles = []
                                for channel in difference.split():
                                    histogram = channel.histogram()
                                    cumulative = 0
                                    percentile = 255
                                    for value, count in enumerate(histogram):
                                        cumulative += count
                                        if cumulative >= rank:
                                            percentile = value
                                            break
                                    percentiles.append(percentile)
                                measurements["referenceP99AbsChannelDelta"] = percentiles
                                if any(
                                    delta > arguments.max_p99_abs_channel_delta
                                    for delta in percentiles
                                ):
                                    failures.append(
                                        "Reference p99 absolute channel delta exceeds its bound"
                                    )
                        if arguments.grain_statistical_reference:
                            actual_stats = ImageStat.Stat(rgb)
                            reference_stats = ImageStat.Stat(reference)
                            mean_deltas = [abs(a - b) for a, b in zip(actual_stats.mean, reference_stats.mean)]
                            actual_variances = [value * value for value in actual_stats.stddev]
                            reference_variances = [value * value for value in reference_stats.stddev]
                            variance_deltas = [
                                abs(actual - reference) / max(reference, 1.0)
                                for actual, reference in zip(actual_variances, reference_variances)
                            ]
                            measurements["grainMeanAbsChannelDelta"] = mean_deltas
                            measurements["grainVarianceRelativeDelta"] = variance_deltas
                            if any(delta > arguments.grain_mean_abs_channel_delta for delta in mean_deltas):
                                failures.append("grain per-channel mean difference exceeds the statistical bound")
                            if any(delta > arguments.grain_variance_relative_delta for delta in variance_deltas):
                                failures.append("grain per-channel variance difference exceeds the statistical bound")

    return {
        "ok": not failures,
        "failures": failures,
        "measurements": measurements,
    }


def is_sha256(value):
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdefABCDEF" for character in value)
    )


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def recipe_parameter_path(develop_arguments):
    for index, value in enumerate(develop_arguments):
        if value == "--recipe-params":
            if index + 1 >= len(develop_arguments):
                raise ValueError("--recipe-params requires a JSON file")
            return Path(develop_arguments[index + 1])
        if value.startswith("--recipe-params="):
            return Path(value.split("=", 1)[1])
    return None


def device_develop_arguments(develop_arguments, recipe_parameters, remote):
    if recipe_parameters is None:
        return list(develop_arguments)
    remote_recipe = f"{remote}/recipe-params.json"
    rewritten = []
    index = 0
    while index < len(develop_arguments):
        value = develop_arguments[index]
        if value == "--recipe-params":
            index += 1
            if index >= len(develop_arguments):
                raise ValueError("--recipe-params requires a JSON file")
            rewritten.extend((value, remote_recipe))
        elif value.startswith("--recipe-params="):
            rewritten.append(f"--recipe-params={remote_recipe}")
        else:
            rewritten.append(value)
        index += 1
    return rewritten


def adb(arguments, *arguments_for_device, timeout=30):
    completed = subprocess.run(
        [arguments.adb, "-s", arguments.serial, *arguments_for_device],
        text=True,
        capture_output=True,
        check=False,
        timeout=timeout,
    )
    if completed.returncode != 0:
        raise RuntimeError(
            f"adb {arguments_for_device[0]} failed with status "
            f"{completed.returncode}: {completed.stderr.strip()}"
        )
    return completed


def cleanup_matching_develop(arguments, remote):
    try:
        processes = subprocess.run(
            [arguments.adb, "-s", arguments.serial, "shell", "ps -A -o PID,ARGS"],
            text=True,
            capture_output=True,
            check=False,
            timeout=5,
        )
    except (OSError, subprocess.TimeoutExpired):
        return []
    if processes.returncode != 0:
        return []
    killed = []
    for line in processes.stdout.splitlines():
        if remote not in line or "develop" not in line:
            continue
        fields = line.strip().split(None, 1)
        if not fields or not fields[0].isdigit():
            continue
        pid = fields[0]
        try:
            stopped = subprocess.run(
                [arguments.adb, "-s", arguments.serial, "shell", f"kill -KILL {pid}"],
                text=True,
                capture_output=True,
                check=False,
                timeout=5,
            )
        except (OSError, subprocess.TimeoutExpired):
            continue
        if stopped.returncode == 0:
            killed.append(int(pid))
    return killed


def optional_device_text(arguments, command):
    try:
        completed = subprocess.run(
            [arguments.adb, "-s", arguments.serial, "shell", command],
            text=True,
            capture_output=True,
            check=False,
            timeout=3,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if completed.returncode != 0 or not completed.stdout.strip():
        return None
    return completed.stdout.strip()


def collect_platform_evidence(arguments):
    return {
        "observation": "device state captured after the native development process",
        "memoryPressure": optional_device_text(
            arguments, "cat /proc/pressure/memory"
        )
        or "unknown",
        "thermalState": optional_device_text(arguments, "dumpsys thermalservice")
        or "unknown",
        "gpuTimestamps": {
            "status": "unknown",
            "reason": "not-collected",
        },
        "privilegedDriverEvidence": {
            "adrenoKgsl": optional_device_text(
                arguments,
                "dmesg | grep -i -E 'kgsl|adreno|gpu.*(fault|reset)|gpu.*timeout' | tail -n 40",
            )
            or "unknown",
            "vendorCapture": "unknown",
        },
    }


def timing_summary(elapsed_samples):
    ordered = sorted(elapsed_samples)
    if not ordered:
        return {"count": 0, "medianMs": None, "p95Ms": None}
    return {
        "count": len(ordered),
        "medianMs": statistics.median(ordered),
        "p95Ms": ordered[(95 * len(ordered) + 99) // 100 - 1],
    }


def run_cold_matrix(arguments):
    if not 1 <= arguments.cold_runs <= 8:
        raise ValueError("cold runs must be between 1 and 8")
    if arguments.cold_runs == 1:
        return run_device(arguments)
    output_root = Path(arguments.output_dir)
    cold_samples = []
    failures = []
    invocations = []
    first_verdict = None
    for invocation in range(arguments.cold_runs):
        values = vars(arguments).copy()
        values["output_dir"] = str(output_root / f"cold-{invocation + 1}")
        values["warm_runs"] = arguments.warm_runs if invocation == 0 else 0
        try:
            verdict = run_device(argparse.Namespace(**values))
        except Exception as error:
            verdict = {
                "ok": False,
                "failures": [str(error)],
                "measurements": {},
            }
        if invocation == 0:
            first_verdict = verdict
        invocations.append(verdict)
        failures.extend(f"cold-{invocation + 1}: {failure}" for failure in verdict["failures"])
        if not verdict["ok"]:
            cold_samples.append(
                {"invocation": invocation + 1, "elapsedMs": None, "ok": False}
            )
            break
        if arguments.warm_runs and invocation == 0:
            elapsed_ms = verdict["cold"]["elapsedMs"]
            ok = verdict["cold"]["ok"]
        else:
            elapsed_ms = verdict["measurements"].get("elapsedMs")
            ok = verdict["ok"]
        cold_samples.append(
            {"invocation": invocation + 1, "elapsedMs": elapsed_ms, "ok": ok}
        )
        if not isinstance(elapsed_ms, int):
            failures.append(f"cold-{invocation + 1}: elapsedMs is missing")
            break
    cold_elapsed = [
        sample["elapsedMs"]
        for sample in cold_samples
        if isinstance(sample["elapsedMs"], int)
    ]
    if not failures and len(cold_samples) == arguments.cold_runs:
        first_artifact = output_root / "cold-1" / (
            "developed.cold.jpg" if arguments.warm_runs else "developed.jpg"
        )
        for invocation in range(1, arguments.cold_runs):
            other = output_root / f"cold-{invocation + 1}" / "developed.jpg"
            if not decoded_pixels_identical(first_artifact, other):
                failures.append(
                    f"cold-{invocation + 1}: exact same-request output differs from cold-1"
                )
    result = {
        "ok": not failures and len(cold_samples) == arguments.cold_runs,
        "failures": failures,
        "cold": {
            **timing_summary(cold_elapsed),
            "samples": cold_samples,
        },
        "invocations": invocations,
    }
    if arguments.warm_runs:
        if first_verdict is not None and "warm" in first_verdict:
            result["warm"] = first_verdict["warm"]
        else:
            result["warm"] = {
                "count": 0,
                "medianMs": None,
                "p95Ms": None,
                "samples": [],
            }
    return write_verdict(output_root, result)


def run_device(arguments):
    if not 0 <= arguments.warm_runs <= 31:
        raise ValueError("warm runs must be between 0 and 31")
    repetitions = arguments.warm_runs + 1
    output_dir = Path(arguments.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    remote = arguments.remote_dir or f"/data/local/tmp/spektrafilm-gate-{uuid.uuid4().hex}"
    if not remote.startswith("/data/local/tmp/"):
        raise ValueError("remote directory must be under /data/local/tmp")
    binary = Path(arguments.develop_binary)
    negative = Path(arguments.negative)
    secondary_negative = (
        Path(arguments.secondary_negative) if arguments.secondary_negative else None
    )
    for option in ("--secondary-input", "--repeat-secondary-input-template"):
        if any(
            value == option or value.startswith(f"{option}=")
            for value in arguments.develop_arg
        ):
            raise ValueError(f"use --secondary-negative instead of a caller-supplied {option}")
    if arguments.expect_exposure_count == 2 and secondary_negative is None:
        raise ValueError("two-exposure device runs require --secondary-negative")
    if secondary_negative is not None:
        if arguments.expect_exposure_count not in (None, 2):
            raise ValueError("a secondary Negative requires --expect-exposure-count=2")
        arguments.expect_exposure_count = 2
    if secondary_negative is not None and not secondary_negative.is_file():
        raise ValueError("--secondary-negative must name an existing Negative")
    recipe_parameters = recipe_parameter_path(arguments.develop_arg)
    if recipe_parameters is not None and not recipe_parameters.is_file():
        raise ValueError("--recipe-params must name an existing JSON file")
    # Inputs live apart from the fixed `developed*.jpg` output names.
    remote_negative = f"{remote}/negative{negative.suffix}"
    remote_secondary = (
        f"{remote}/secondary-negative{secondary_negative.suffix}"
        if secondary_negative is not None
        else None
    )
    artifacts = []
    for repetition in range(repetitions):
        if repetitions == 1:
            label = None
        elif repetition == 0:
            label = "cold"
        else:
            label = f"warm-{repetition}"
        suffix = f".{label}" if label else ""
        artifacts.append(
            (
                label or "single",
                f"{remote}/developed{suffix}.jpg",
                output_dir / f"developed{suffix}.jpg",
            )
        )

    remote_negatives = []
    remote_secondaries = []
    for label, _, _ in artifacts:
        if repetitions == 1:
            remote_negatives.append(remote_negative)
            if remote_secondary is not None:
                remote_secondaries.append(remote_secondary)
        else:
            remote_negatives.append(
                f"{remote}/negative.{label}{negative.suffix}"
            )
            if remote_secondary is not None:
                remote_secondaries.append(
                    f"{remote}/secondary-negative.{label}{secondary_negative.suffix}"
                )

    adb(arguments, "shell", f"mkdir -p {shlex.quote(remote)}")
    adb(arguments, "push", str(binary), f"{remote}/develop")
    for fresh_negative in remote_negatives:
        adb(arguments, "push", str(negative), fresh_negative)
    if secondary_negative is not None:
        for fresh_secondary in remote_secondaries:
            adb(arguments, "push", str(secondary_negative), fresh_secondary)
    if recipe_parameters is not None:
        adb(arguments, "push", str(recipe_parameters), f"{remote}/recipe-params.json")
    for library in arguments.library:
        adb(arguments, "push", library, f"{remote}/{Path(library).name}")
    adb(arguments, "shell", f"chmod 700 {shlex.quote(remote + '/develop')}")

    develop_arguments = device_develop_arguments(
        arguments.develop_arg, recipe_parameters, remote
    )
    if remote_secondary is not None:
        develop_arguments.extend(("--secondary-input", remote_secondary))
    if repetitions > 1:
        develop_arguments.extend(("--repeat", str(repetitions)))
        develop_arguments.extend(
            (
                "--repeat-input-template",
                f"{remote}/negative.{{label}}{negative.suffix}",
            )
        )
        if secondary_negative is not None:
            develop_arguments.extend(
                (
                    "--repeat-secondary-input-template",
                    f"{remote}/secondary-negative.{{label}}{secondary_negative.suffix}",
                )
            )
    command_arguments = " ".join(shlex.quote(value) for value in develop_arguments)
    command = (
        f"cd {shlex.quote(remote)} && "
        f"SPEKTRAFILM_PIPELINE_CACHE_DIR={shlex.quote(remote + '/pipeline-cache')} "
        f"LD_LIBRARY_PATH={shlex.quote(remote)} "
        f"timeout -s KILL {arguments.timeout_seconds}s ./develop "
        f"{shlex.quote(remote_negative)} {shlex.quote(remote + '/developed.jpg')} "
        f"--engine gpu {command_arguments}"
    )
    host_timeout = arguments.host_timeout_seconds or arguments.timeout_seconds + 30
    if host_timeout <= 0:
        raise ValueError("host timeout must be positive")
    outer_timeout = False
    try:
        completed = subprocess.run(
            [arguments.adb, "-s", arguments.serial, "shell", command],
            text=True,
            capture_output=True,
            check=False,
            timeout=host_timeout,
        )
    except subprocess.TimeoutExpired as error:
        outer_timeout = True
        stdout = error.stdout or ""
        stderr = error.stderr or ""
        if isinstance(stdout, bytes):
            stdout = stdout.decode("utf-8", errors="replace")
        if isinstance(stderr, bytes):
            stderr = stderr.decode("utf-8", errors="replace")
        completed = subprocess.CompletedProcess(error.cmd, 124, stdout, stderr)
    (output_dir / "report.json").write_text(completed.stdout, encoding="utf-8")
    (output_dir / "device.log").write_text(completed.stderr, encoding="utf-8")

    files = {
        "developBinary": sha256(binary),
        "negative": sha256(negative),
        "libraries": {library: sha256(library) for library in arguments.library},
    }
    if secondary_negative is not None:
        files["secondaryNegative"] = sha256(secondary_negative)
    if arguments.reference_artifact:
        files["referenceArtifact"] = sha256(arguments.reference_artifact)
    if arguments.reference_report:
        files["referenceReport"] = sha256(arguments.reference_report)
    if recipe_parameters is not None:
        files["recipeParameters"] = sha256(recipe_parameters)
    reference_evidence = {}
    if arguments.reference_report:
        reference_metadata = load_json(arguments.reference_report)
        reference_evidence = {
            "model": reference_metadata.get("model", "unspecified"),
            "comparisonRecipeSha256": reference_metadata.get("comparisonRecipeSha256"),
        }
    provenance = {
        "serial": arguments.serial,
        "remoteDirectory": remote,
        "timeoutSeconds": arguments.timeout_seconds,
        "developArguments": develop_arguments,
        "files": files,
        "reference": reference_evidence,
        "negativeRuns": [
            {"path": path, "sha256": files["negative"]} for path in remote_negatives
        ],
        "secondaryNegativeRuns": [
            {"path": path, "sha256": files["secondaryNegative"]}
            for path in remote_secondaries
        ],
        "platformEvidence": collect_platform_evidence(arguments),
    }
    (output_dir / "provenance.json").write_text(
        json.dumps(provenance, indent=2), encoding="utf-8"
    )
    if outer_timeout:
        killed = cleanup_matching_develop(arguments, remote)
        return write_verdict(
            output_dir,
            {
                "ok": False,
                "failures": [
                    f"host outer timeout expired after {host_timeout}s; "
                    f"see {output_dir / 'device.log'}"
                ],
                "measurements": {"cleanupPids": killed},
            },
        )
    if completed.returncode != 0:
        return write_verdict(
            output_dir,
            {
                "ok": False,
                "failures": [
                    f"native development process exited with status {completed.returncode}; "
                    f"see {output_dir / 'device.log'}"
                ],
                "measurements": {},
            },
        )

    reports = load_json_documents(output_dir / "report.json")
    if len(reports) != repetitions:
        return write_verdict(
            output_dir,
            {
                "ok": False,
                "failures": [
                    f"expected {repetitions} development reports, received {len(reports)}"
                ],
                "measurements": {},
            },
        )

    for field in ("effectiveRecipeSha256", "shaderBundleSha256"):
        identities = [report.get(field) for report in reports]
        if any(not is_sha256(identity) for identity in identities):
            return write_verdict(
                output_dir,
                {
                    "ok": False,
                    "failures": [f"{field} is missing or invalid"],
                    "measurements": {},
                },
            )
        if len(set(identities)) != 1:
            return write_verdict(
                output_dir,
                {
                    "ok": False,
                    "failures": [f"{field} changed within one acceptance run"],
                    "measurements": {},
                },
            )
        files[field] = identities[0]
    (output_dir / "provenance.json").write_text(
        json.dumps(provenance, indent=2), encoding="utf-8"
    )

    samples = []
    failures = []
    warm_elapsed = []
    for repetition, ((label, remote_artifact, local_artifact), report) in enumerate(
        zip(artifacts, reports)
    ):
        adb(arguments, "pull", remote_artifact, str(local_artifact))
        report_path = output_dir / f"report.{label}.json"
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        values = vars(arguments).copy()
        values.update(
            report=report_path,
            artifact=local_artifact,
            process_status=completed.returncode,
        )
        if repetition > 0 and arguments.max_warm_elapsed_ms is not None:
            values["max_elapsed_ms"] = arguments.max_warm_elapsed_ms
        verdict = evaluate(argparse.Namespace(**values))
        measurements = {"label": label, **verdict["measurements"]}
        measurements["artifactSha256"] = hashlib.sha256(
            local_artifact.read_bytes()
        ).hexdigest()
        measurements["platformEvidence"] = provenance["platformEvidence"]
        measurements["ok"] = verdict["ok"]
        samples.append(measurements)
        failures.extend(f"{label}: {failure}" for failure in verdict["failures"])
        if repetition > 0:
            warm_elapsed.append(report["elapsedMs"])

    if repetitions > 1:
        for label, _, warm_artifact in artifacts[1:]:
            if not decoded_pixels_identical(artifacts[0][2], warm_artifact):
                failures.append(f"{label}: cold/warm output is not bit-identical")
    if repetitions == 1:
        measurements = samples[0].copy()
        del measurements["label"]
        del measurements["ok"]
        return write_verdict(
            output_dir,
            {
                "ok": not failures,
                "failures": failures,
                "measurements": measurements,
            },
        )
    cold_elapsed = reports[0]["elapsedMs"]
    return write_verdict(
        output_dir,
        {
            "ok": not failures,
            "failures": failures,
            "cold": {
                "elapsedMs": cold_elapsed,
                "ok": samples[0]["ok"],
            },
            "warm": {
                **timing_summary(warm_elapsed),
                "samples": samples[1:],
            },
            "measurements": {"samples": samples},
        },
    )


def add_acceptance_arguments(command):
    command.add_argument("--expect-adapter", required=True)
    command.add_argument("--expect-width", type=int, required=True)
    command.add_argument("--expect-height", type=int, required=True)
    command.add_argument("--max-elapsed-ms", type=int, required=True)
    command.add_argument("--max-working-set-bytes", type=int, required=True)
    command.add_argument("--require-execution-observation", action="store_true")
    command.add_argument("--expect-pipeline-profile")
    command.add_argument("--expect-model-revision", type=int)
    command.add_argument("--expect-film")
    command.add_argument("--expect-print")
    command.add_argument("--reference-report")
    command.add_argument("--expect-reference-model", choices=("unified-gpu", "scalar-scientific"))
    command.add_argument("--require-reference-recipe-match", action="store_true")
    command.add_argument("--expect-stage", dest="expect_stages", action="append", default=[])
    command.add_argument("--expect-exposure-count", type=int, choices=(1, 2))
    command.add_argument(
        "--expect-raw-decoder", choices=("ahd", "ppg", "vng", "dcb", "linear")
    )
    command.add_argument("--max-raw-decode-working-set-bytes", type=int)
    command.add_argument("--reference-artifact")
    command.add_argument("--max-mean-abs-channel-delta", type=float, default=0.0)
    command.add_argument("--max-abs-channel-delta", type=int)
    command.add_argument("--max-p99-abs-channel-delta", type=int)
    command.add_argument("--grain-statistical-reference", action="store_true")
    command.add_argument("--grain-mean-abs-channel-delta", type=float, default=2.0)
    command.add_argument("--grain-variance-relative-delta", type=float, default=0.25)
    command.add_argument("--min-channel-nonzero-fraction", type=float, default=0.01)
    command.add_argument("--require-nonblack", action="store_true")


def parser():
    root = argparse.ArgumentParser(description=__doc__)
    commands = root.add_subparsers(dest="command", required=True)
    evaluate_parser = commands.add_parser("evaluate")
    evaluate_parser.add_argument("--report", required=True)
    evaluate_parser.add_argument("--artifact", required=True)
    evaluate_parser.add_argument("--process-status", type=int, default=0)
    add_acceptance_arguments(evaluate_parser)

    run_parser = commands.add_parser("run")
    run_parser.add_argument("--adb", default="adb")
    run_parser.add_argument("--serial", required=True)
    run_parser.add_argument("--develop-binary", required=True)
    run_parser.add_argument("--negative", required=True)
    run_parser.add_argument("--secondary-negative")
    run_parser.add_argument("--output-dir", required=True)
    run_parser.add_argument("--remote-dir")
    run_parser.add_argument("--library", action="append", default=[])
    run_parser.add_argument("--develop-arg", action="append", default=[])
    run_parser.add_argument("--timeout-seconds", type=int, default=180)
    run_parser.add_argument("--host-timeout-seconds", type=int)
    run_parser.add_argument("--cold-runs", type=int, default=1)
    run_parser.add_argument("--warm-runs", type=int, default=0)
    run_parser.add_argument("--max-warm-elapsed-ms", type=int)
    add_acceptance_arguments(run_parser)
    return root


def main():
    arguments = parser().parse_args()
    try:
        if arguments.command == "evaluate":
            verdict = evaluate(arguments)
        elif arguments.command == "run":
            verdict = run_cold_matrix(arguments)
    except Exception as error:
        verdict = {"ok": False, "failures": [str(error)], "measurements": {}}
        if arguments.command == "run":
            try:
                write_verdict(Path(arguments.output_dir), verdict)
            except OSError:
                pass
    print(json.dumps(verdict, indent=2))
    return 0 if verdict["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
