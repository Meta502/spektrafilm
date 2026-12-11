# Mobile saved-frame acceptance gate

`gpu_mobile_gate.py` evaluates the real mobile saved-frame development path from a Negative to a staged JPEG. It never substitutes a synthetic image-processing request for the production request builder, installs an APK, or reads an app Roll. Its `run` command works only in a unique `/data/local/tmp/spektrafilm-gate-*` directory and requires one explicit ADB serial.

The command emits a JSON verdict and returns nonzero for a native process error, timeout, `DEVICE_LOST`, missing expected adapter, GPU-skipped/decode-only report, missing or undecodable artifact, non-JPEG staged content, wrong dimensions, black fixture channel, invalid or missing resource/provenance evidence, non-identical same-request outputs, or latency/working-set overrun. A completed Vulkan fence or a JPEG file alone is not a passing result.

`evaluate` also runs independently on an existing report/JPEG pair. `run` preserves `report.json`, per-sample reports, `device.log`, `provenance.json`, `verdict.json`, and independently named JPEGs. Its provenance records local SHA-256 values for the ARM64 binary, primary and optional secondary Negatives, optional shared libraries, supplied Recipe overrides, and supplied Reference artifact. Keep failed output directories for diagnosis.

## Requirements

- Python with Pillow available in an isolated project environment when it is not already installed.
- ADB connected to the intended physical phone, addressed by an explicit `--serial`.
- An ARM64 `spektrafilm-mobile` development example from the separate application
  repository, and any runtime libraries it needs. JPEG-only runs do not need
  LibRaw; DNG runs normally do.

Build it from the application repository's `rust/` workspace (this engine
repository no longer contains the mobile crate) with the NDK linker selected:

```sh
cd <application-repo>/rust
CARGO_TARGET_AARCH64_LINUX_ANDROID_LINKER="$NDK/toolchains/llvm/prebuilt/linux-x86_64/bin/aarch64-linux-android29-clang" \
  cargo build --release --target aarch64-linux-android \
  -p spektrafilm-mobile --example develop
```

## One bounded device run

Run from the repository root. Substitute the actual dimensions, adapter substring, Negative, and output directory. Each development argument is passed as a separate `--develop-arg=VALUE`; preserve separate option/value tokens as shown here.

```sh
python3 rust/tools/gpu_mobile_gate.py run \
  --serial <ADB_SERIAL> \
  --develop-binary rust/target/aarch64-linux-android/release/examples/develop \
  --negative /tmp/opencode/negative.jpg \
  --output-dir /tmp/opencode/spektrafilm-gate-result \
  --expect-adapter <ADAPTER_SUBSTRING> \
  --expect-width 128 --expect-height 96 \
  --max-elapsed-ms 10000 \
  --max-working-set-bytes 268435456 \
  --timeout-seconds 45 \
  --reference-artifact /tmp/opencode/reference.jpg \
  --develop-arg=--max-dim --develop-arg=128 \
  --develop-arg=--fast \
  --require-nonblack
```

The runner always supplies `--engine gpu`. `--fast` is only the small ordinary/no-effects sanity case; it is not evidence that a heavy Recipe or Balanced performance target passed. Start with a small known-safe fixture and require repeated focused success before a heavy or full-resolution run.

Add `--library /path/to/libraw.so` for each shared library needed on the device. `--remote-dir` may select another unique directory under `/data/local/tmp`; the default is unique per invocation. No directory is deleted automatically, which preserves evidence between runs.

`--timeout-seconds` sets the device-side bound; `--host-timeout-seconds` independently overrides the default outer ADB bound of device timeout plus 30 seconds. Both signals are failure evidence, not GPU cancellation. If the outer bound expires, the pipeline attempts targeted cleanup only for PIDs whose command line includes the invocation's unique remote paths, records their IDs in the verdict, and retains the same report/provenance/log artifacts. Always verify that the test `develop` PID is gone before another physical-device run; no retry is automatic.

Supply independent Reference comparison with `--reference-artifact /path/to/reference.jpg`; it is mandatory and must differ from the developed output path. `--max-mean-abs-channel-delta` is zero by default for an exact decoded-pixel comparison; set an explicit positive bound only when the intended arithmetic or visual contract permits it. A positive Reference tolerance never relaxes separate exact decoded-pixel equality between the cold artifact and every same-request warm or fresh-cold artifact. A Recipe override passed as `--develop-arg=--recipe-params --develop-arg=/path/to/recipe.json` is pushed beside the Negative as `recipe-params.json`, its Android argument is rewritten to that remote path, and the local source remains hashed into provenance. The harness never forwards the host-only pathname. For deterministic inputs, optionally add `--max-p99-abs-channel-delta` and `--max-abs-channel-delta` (integer code values from 0 through 255). These bounds catch tail/outlier errors independently of the whole-image mean and do not relax exact same-request artifact identity.

For explicit experimental profiles use `--expect-pipeline-profile` and
`--expect-model-revision`. Selecting `mobileBalanced` additionally requires
proof of Balanced plan identity, executed stages, and actual frame/readback
allocations. The native `--pipeline-profile mobile-balanced` option is separate
from `--engine gpu`, which still requires strict Vulkan execution.

For ordinary DNG acceptance add `--expect-raw-decoder ahd` (or the explicitly selected `ppg`, `vng`, `dcb`, or `linear`). These require one exposure by default, or two with `--expect-exposure-count 2`, plus valid positive raw geometry/timing, the selected demosaic report, and `rawDecodeNativePeakRssBytes`. The 512 MiB DNG-ingestion ceiling is currently **not enforced** by the mobile path (owner direction, 2026-12-10) until the decoder-memory work lands: the peak is still reported as a diagnostic, `rawDecodeBudgetBytes` is absent, and `--max-raw-decode-working-set-bytes` remains available as an optional diagnostic bound when a run declares one. The raw high-water is sampled after the complete one- or two-DNG ingestion interval and is checked independently of the 256 MiB Balanced execution/staged-output ceiling. DNG runs and every two-exposure run additionally require `executionObservedWorkingSetPeakBytes` and at least two samples from `executionObservedNativeRssPeakBytes`/`executionWorkingSetSampleCount`, covering post-sum crop/metering, execution and staged encoding after decoder teardown. The gate applies the 256 MiB execution ceiling to that observation while retaining the global `workingSetPeakBytes` as a separate cross-check. Current-RSS observations are sampled rather than guaranteed instantaneous maxima; exact owner/Vulkan evidence remains mandatory. JPEG doubles require these execution observations but no raw-only fields. A decode-only report still cannot satisfy a development gate.

Independent random streams must not be judged as pixel-identical grain. Use
`--grain-statistical-reference` to compare, instead, per-channel means within
`--grain-mean-abs-channel-delta` (2 code values by default) and variances within
`--grain-variance-relative-delta` (0.25 relative to the Reference variance by
default). Measurements include raw mean absolute differences for diagnostics,
but those per-pixel stochastic deltas do not determine this verdict. The
statistical comparison requires same-request cold/warm artifact identity and
independent non-black validation just like the no-grain exact comparison.

`--require-nonblack` additionally checks per-channel means, extrema and nonzero coverage. `--min-channel-nonzero-fraction` defaults to 0.01 and may be tightened for a known fixture. This is a fixture sanity check, not a proof of complete photographic correctness; use the Reference comparison for that purpose.

For a real cold/warm sequence, add for example `--warm-runs=10 --max-warm-elapsed-ms=4000` for JPEG, or the explicitly approved `--max-warm-elapsed-ms=8000` for DNG; cold requests use `--max-elapsed-ms=10000` for both. The user increased future warm-JPEG acceptance from 3000 to 4000 ms during ticket 07, without changing earlier verdicts. The runner appends native `--repeat 11`: the first result is cold and ten subsequent runs reuse only declared prepared state. It pushes byte-identical copies to distinct `negative.cold.*` and `negative.warm-N.*` paths, supplies the corresponding `--repeat-input-template`, and records every path plus the common content hash in `negativeRuns` provenance. Thus each repetition decodes a fresh Negative pathname rather than benefiting from an undeclared pathname-keyed decoder cache; the retained prepared GPU state remains warm. The output names remain independent `developed.cold.jpg` plus `developed.warm-1.jpg` through `developed.warm-10.jpg`; a single run remains `developed.jpg`. The verdict evaluates every cold/warm artifact and report independently and reports every warm sample, median and deterministic nearest-rank p95. Prepared reuse in a warm repetition is never relabeled as a fresh cold run.

Use `--expect-film STOCK` and `--expect-print STOCK` when acceptance depends on an exact stock selection. Either option also requires `--reference-report /path/to/oracle.json`, generated by the direct-Reference harness's `--report` argument. The harness emits `directReference` kind, SHA-256 of the generated JPEG, film, print, `scanFilm`, exposure count, dimensions and adapter only after writing a successful JPEG. The gate requires that digest to equal the exact compared `--reference-artifact`, preventing a correct report from being paired with a stale or different-stock JPEG. It also matches mobile and oracle film/paper/exposure count, checks their requested stocks, and verifies negative Portra printing versus positive Ektachrome scanning from the matched actual film. Positive-scan gates must pass `--expect-film kodak_ektachrome_100 --expect-print kodak_supra_endura` together with that oracle report; no valid non-black image alone is stock or positive-scan evidence.

For halation/diffusion/print-glare acceptance, repeat `--expect-stage NAME` in the exact required order. This checks Balanced's complete `stageNames` sequence, including the linear-exposure/development boundaries and any camera, halation, print-exposure, enlarger or `print_glare` stages between `scan` and `transform`. Add `--require-reference-recipe-match` to require matching `comparisonRecipeSha256` values in the mobile and direct-Reference reports. The comparison projection normalizes inactive filters and irrelevant enlarger/scanner LUT policy, so a different inactive default family cannot create a false divergence while a different active family, strength, warmth or group control is rejected. Both identity checks supplement, rather than replace, the exact artifact digest and numerical comparison.

The direct-Reference harness also accepts optional `--scalar-output /path/to/scalar.jpg` for non-production scientific differential debugging. It still generates its normal unified-GPU JPEG/report and additionally writes the scalar JPEG plus `/path/to/scalar.oracle.json` with `model: scalar-scientific`, the exact scalar artifact SHA-256 and comparison-Recipe identity. This uses the independent scalar scientific model only as a host test oracle: it is not mobile development, a CPU fallback, a replacement Reference implementation, or physical GPU evidence. If unified-GPU and scalar artifacts disagree materially, preserve and investigate both rather than selecting whichever artifact is more convenient. When acceptance depends on a specific model, pass `--expect-reference-model unified-gpu` or `--expect-reference-model scalar-scientific`; the gate rejects a different or missing model. Verdict measurements record the model, SHA-256 of both artifact and report, matched comparison digest, and expected/actual stage sequences. Device provenance also records the oracle model and comparison digest beside their hashes.

For a double exposure also pass `--secondary-negative /path/to/second.dng` (or JPEG). The runner supplies remote `--secondary-input` and `--repeat-secondary-input-template` paths, pushes fresh byte-identical `secondary-negative.cold.*` and `secondary-negative.warm-N.*` copies, and records their paths and common hash in `secondaryNegativeRuns` and `files.secondaryNegative`. Presence of the secondary automatically makes `--expect-exposure-count 2` mandatory, activating count and post-sum observation checks even when that flag is omitted. Every two-exposure device run requires `--secondary-negative`; requesting count two without it is rejected. Caller-supplied `--secondary-input` and `--repeat-secondary-input-template` values are rejected unconditionally rather than allowing an untracked host/remote path. Independent primary/secondary rotations remain native develop options.

The runner sets `SPEKTRAFILM_PIPELINE_CACHE_DIR` to a new empty per-invocation directory, isolating every nominally cold run from any existing named driver cache. It does not delete that state afterward, preserving provenance; it never claims cache reuse from another invocation.

The default `--warm-runs=0` executes no repetition flag and preserves the original one-result behavior. At most 31 warm runs are accepted (32 total requests); larger sweeps must be split into separate output directories. Add `--cold-runs=3` for the required fresh-cold sequence: the first invocation includes any requested warm runs and later invocations are independent fresh cold runs. Their `medianMs` and `p95Ms` are aggregated in the outer verdict, and additional invocations stop on the first failure.

## Evaluate a saved result

```sh
python3 rust/tools/gpu_mobile_gate.py evaluate \
  --report /tmp/opencode/spektrafilm-gate-result/report.json \
  --artifact /tmp/opencode/spektrafilm-gate-result/developed.jpg \
  --expect-adapter <ADAPTER_SUBSTRING> \
  --expect-width 128 --expect-height 96 \
  --max-elapsed-ms 10000 \
  --max-working-set-bytes 268435456 \
  --process-status 0 \
  --reference-artifact /tmp/opencode/reference.jpg \
  --require-nonblack
```

`evaluate` reads one native development JSON object, not logcat or a sequence of repeated-harness documents. The `run` command additionally parses concatenated documents from repeated native runs and writes named per-sample report files. Create a separate invocation/output directory for each independent case so every result has immutable outputs and a verdict.

## Execution provenance

Every normal GPU report includes `effectiveRecipeSha256`, a SHA-256 of the finalized runtime Recipe actually simulated after mobile parameter preparation, and `shaderBundleSha256`, a build-generated SHA-256 covering all WGSL sources in the GPU crate. The gate requires both values and rejects a change within a cold/warm sequence. They are recorded alongside the input binary, Recipe override (when supplied), primary and optional secondary Negatives, libraries, and decoded Reference artifact hashes in `provenance.json`.

`resourceUsage.adapter` comes from the exact context acquired to run simulation, including nondefault execution options; it is not reconstructed through the default adapter context afterward. `resourceUsage.queueSubmissions` is the delta in successfully completed Vulkan queue submissions between development start/end markers. This is an exact process-wide interval measurement, includes concurrent work from other contexts, and is a cumulative-total delta—not an attribution solely to one request or an estimated operation count. The dedicated serialized device gate has one development workload, so its interval delta measures that workload directly.

Every device-run `provenance.json` also contains `platformEvidence`: post-process Android memory-pressure (`/proc/pressure/memory`), thermal-service state, and GPU timestamp information. Timestamp state is explicitly `unknown / not-collected` for ordinary production reports. `privilegedDriverEvidence.adrenoKgsl` attempts a bounded targeted kernel-log query and becomes `unknown` when permission or evidence is unavailable; `privilegedDriverEvidence.vendorCapture` is explicitly `unknown` when no vendor capture mechanism is available. These distinct fields do not conflate missing queue timestamps with missing fault/reset evidence. Read failures and unsupported observations are recorded as `unknown` rather than zero; these are post-process observations, not claims to sample peak thermal state exactly during the final dispatch.

## Resource semantics

Successful mobile reports include `resourceUsage`:

- `adapter`: actual Vulkan adapter selected by native development.
- `nativePeakRssBytes`: process `VmHWM`, including native host state rather than only JPEG/Rust vectors, conservatively raised to any greater current-RSS sample observed by the execution monitor; omitted when the platform cannot supply it.
- `rawDecodeNativePeakRssBytes`: for explicit Balanced DNG requests, the same monotonic process high-water observed immediately after raw ingestion. It is checked against the separate raw ceiling rather than presented as exact LibRaw ownership.
- `rawDecodeBudgetBytes`: declared DNG-ingestion ceiling. Absent while the ceiling is disabled; when absent, only an explicit `--max-raw-decode-working-set-bytes` diagnostic bound is applied.
- `executionObservedNativeRssPeakBytes`: highest observed current `VmRSS` from the DNG/double-exposure execution/staging observer, excluding use of disjoint raw-decoder and secondary-input transients as execution measurements.
- `executionObservedWorkingSetPeakBytes`: highest observed current `VmRSS + gpuPeakUnmappedBytes` sample during that execution interval. The DNG/double-exposure gate applies its execution working-set ceiling here and retains the next global field separately.
- `executionWorkingSetSampleCount`: number of execution-phase observations; the DNG/double-exposure gate requires at least two and reports the count in its verdict.
- `gpuLiveBytes` / `gpuPeakLiveBytes`: live and high-water actual Vulkan buffer allocation sizes across the process.
- `gpuLiveHostMappedBytes` / `gpuPeakHostMappedBytes`: the subset with a permanent application host mapping.
- `gpuLiveUnmappedBytes` / `gpuPeakUnmappedBytes`: GPU-access allocations without a permanent application host mapping.
- `workingSetPeakBytes`: `nativePeakRssBytes + gpuPeakUnmappedBytes` using saturating arithmetic; omitted when native RSS is unknown.

The combined value is a conservative estimate intended to avoid adding permanently mapped Vulkan memory to process RSS a second time. It is not an exact concurrent snapshot or a complete measurement of every driver allocation. Shader/pipeline code, some driver-internal heaps, and OS accounting may remain outside the Vulkan counters. Preserve the separate fields and available Android memory evidence rather than presenting the estimate as a universal device-memory truth.

Counters are process-wide high-water values, not automatically reset between warm requests. Use fresh processes for cold comparisons and retain cumulative/peak context when interpreting warm values. Missing native RSS makes the combined estimate unknown; the gate rejects that missing evidence rather than treating it as zero allocated bytes.

`--warm-runs=N` writes `cold` and `warm` verdict sections. `warm` contains all samples plus `count`, `medianMs`, and `p95Ms`; `measurements.samples` retains per-sample artifact/reference/resource results. Default single-run verdicts keep their original top-level `ok`, `failures`, and `measurements` fields.

## Gate unit tests

```sh
python3 -m unittest discover -s rust/tools -p 'test_gpu_mobile_gate.py' -v
```

Tests use literal development reports and independently generated JPEGs exercise the external verdict behavior. A local ADB substitute verifies one-device orchestration and distinct cold/warm artifacts without treating that mock as physical-device acceptance.
