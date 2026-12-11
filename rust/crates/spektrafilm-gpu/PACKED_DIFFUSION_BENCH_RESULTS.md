# Packed real-channel diffusion FFT prototype

Follow-up: the current supported-device default also uses a real-input B FFT.
This report is retained as the independent R+G milestone and comparison history;
see [REAL_B_DIFFUSION_BENCH_RESULTS.md](REAL_B_DIFFUSION_BENCH_RESULTS.md) for the
newer transform and production measurements.

Status: **accepted packed R+G path on devices whose descriptor range can address
both transformed R/G PSFs**. Acceptance is defined by the existing scientific
reference tolerances and deterministic packed output, not byte identity with the
former scalar schedule. Devices that cannot bind the paired view retain scalar
GPU execution. `SPEKTRAFILM_DIFFUSION_PACKED=0` selects the legacy Scalar path for
baseline comparisons. This is not a recipe setting, cache claim, CPU fallback,
precision reduction, or viewfinder behavior.

## Transform and ownership

The candidate loads one complex plane as `R + iG` and leaves B in an ordinary
scalar complex plane. Hermitian symmetry recovers the two actual real-input
spectra at each frequency bin:

```text
Rhat[k] = (Z[k] + conj(Z[-k])) / 2
Ghat[k] = (Z[k] - conj(Z[-k])) / (2i)
```

The complete, independently transformed R and G PSFs multiply those spectra.
Their products are recombined before one packed inverse FFT. PSF radius,
4096x2048 geometry, FP32 arithmetic, grain, scanner calibration and all other
model stages are unchanged. The prepared cache still owns the same bounded
three-channel PSF allocation. An R/G descriptor view spans its first two planes
and is checked against the device's storage-buffer range; no second persistent
cache or signal plane is created.

The pointwise recovery cannot write in place: peer invocations for `k` and `-k`
read each other's source bins. Packed multiplication therefore writes the other
signal ping-pong plane, and the inverse schedule advances its source side by one.
This removes the same-dispatch race without a submission or readback.

The one-tile fused/global-line graph drops from 36 to 29 dispatches. On the real
four-tile frame the maximum signal schedule drops from 84 to 56 dispatches; PSF
construction and cache-hit rules are unchanged. Scalar graph capacity remains a
conservative upper bound. Tests continue to require one submission and zero
intermediate host copies.

## Differential validation

Host Vulkan tests cover all four PSF families, non-uniform RGB values, split
borders, distinct warmth-modified channel PSFs, cold/warm/fresh-cache execution,
shared-memory fused transforms and a mixed 4096-wide global-line transform.

- Packed versus scientific CPU diffusion: worst observed max absolute error
  **4.17e-7** in the direct four-family comparison.
- Packed versus scalar GPU in that comparison: **2.38e-7** maximum.
- Packed fused versus scalar fused: **1.64e-7** maximum in the full targeted run.
- Packed cold, warm and fresh-cache runs are bit-identical to one another.
- Existing scalar global/fused bit-identity tests still pass.

## Correlated Mali result

Device: the current 2048x1536 Vision3 50D / 2383 test frame, four balanced
4096x2048 diffusion tiles. Each of three fresh app-process harnesses used the
same final ARM64 library, real recipe preparation and persistent pipeline blob.
The Scalar A / Packed / Scalar B sequence built PSFs on its first development,
then measured only subsequent `psf=hit` responses. All seven responses were
complete GPU responses, had no GPU error and decoded to non-black 2048x1536
JPEGs.

| Warm mode | Simulation times (ms) | Median (ms) |
|---|---:|---:|
| Scalar A/B | 4883, 5018 | 4950.5 |
| Packed R+jG / B | 3810, 3761 | 3785.5 |

This matched-process comparison saves **1165 ms**, or **23.5% of total warmed
simulation time** (not merely diffusion time). It is a two-sample-per-mode
prototype measurement, not a long-run thermal benchmark.

A separate original-library A / new-default / original-library A sequence checked
whether adding the dormant candidate penalized Scalar. Original warmed times were
4696 and 4745 ms; the new default was 4576 ms. Every output retained the original
baseline hash. Loaded persistent-cache prewarm across the packed-prototype runs
reported 323 / 143 / 135 ms; PSF prewarm was not fabricated by dummy-frame work.

## Installed production roll

After tolerance-based acceptance, a no-environment-override default smoke test
reported `packing=rg+b`, `psf=build` then `psf=hit`, and simulation times of 4383
and 3504 ms. Both JPEGs reproduced the packed candidate hash. The APK and its
native ARM64 library were then installed, and a real 17-frame roll developed
completely through the production foreground service.

| 2048x1536 roll #58 metric | Scalar | Packed production |
|---|---:|---:|
| First native request to final `roll.json` commit | 89.631 s | **73.288 s** |
| Sum of 17 `developMs` values | 88.808 s | **72.529 s** |
| Sum of `simulateMs` values | 76.828 s | **61.556 s** |
| Mean frame development time | 5.224 s | **4.266 s** |
| Median frame development time | 5.184 s | **4.153 s** |

The production run saved **16.343 s (18.23%)** on the same request-to-commit
boundary, or 18.33% by summed `developMs`. All 17 complete responses reported GPU
without errors, all images decoded non-black, and frame 1 matched the validated
packed harness bytes. The application's cold restart reported
`Shader prewarm: loaded blob, 261 ms`.

Installed APK SHA-256:
`44f17b925c3cb88d02d073a0be4239d4f30679e1dc63a4f2521295a0ed947d73`.
Installed native ARM64 SHA-256:
`986a1d1fa7ec2127e1e34039ba7ca10bf1c89e0ff9b8d639ad5641fdae9cb458`.
The timing boundary begins at the first logged native request; the initiating UI
tap was not observed by the guarded timing harness.

## Output difference and tolerance-based acceptance

All Scalar outputs retained SHA-256:

```text
02638e9a02fba86b364bb408c40a37255b02429c295f187a9de53f10f1d8c84b
```

Packed cold and warm outputs were mutually byte-identical, but retained this
*different* SHA-256:

```text
5c580fcb6aff5f312584b3bfc919f396bb4a84d3e0f215a4f0c48dd43db768f9
```

Compared with Scalar, the packed JPEG has 142,683 changed decoded channel samples
across 62,555 of 3,145,728 pixels (1.99% of pixels). Mean absolute channel difference
is 0.01873 code values and maximum JPEG-domain difference is 9 code values.
This is not a metadata-only hash change. Different floating-point association in
packed Hermitian recovery cannot be advertised as byte-identical to independent
scalar FFTs.

Across the complete installed 17-frame production roll, 1,185,831 of 53,477,376
pixels differed from Scalar (2.22%). The mean of per-frame mean absolute channel
differences was 0.02181 code values; the worst individual JPEG-domain delta was
13 code values. Every frame's decoded image statistics and per-frame difference
measurement is recorded in the production evidence below. These deltas are part
of the accepted numerical contract, not an asserted visual/hash equivalence.

The packed candidate was initially rejected under a byte-identical-output
requirement. That requirement was subsequently relaxed explicitly in favor of
the existing scientific reference tolerances. The supported-device default is
therefore packed, while the established Scalar hash remains available through
the environment override for differential investigation. Persisted state still
contains no rendered-image cache: every roll develops from its immutable recipe
and RAW frame. Do not compare new packed JPEG hashes against the old Scalar hash
as if the arithmetic were expected to be bit-identical.

## Evidence and checks

- `/tmp/opencode/spektrafilm-pipeline-bench/packed-prototype-device.json`
- `/tmp/opencode/spektrafilm-pipeline-bench/scalar-a-packed-prototype-device.log`
- `/tmp/opencode/spektrafilm-pipeline-bench/packed-packed-prototype-device.log`
- `/tmp/opencode/spektrafilm-pipeline-bench/scalar-b-packed-prototype-device.log`
- `/tmp/opencode/spektrafilm-pipeline-bench/scalar-current-default-regression-device.json`
- Original/new default logs matching `*-scalar-regression-device.log` in that
  directory.
- `/tmp/opencode/spektrafilm-pipeline-bench/production-default-device.log`
- `/tmp/opencode/spektrafilm-pipeline-bench/packed-production-roll.json`
- `/tmp/opencode/spektrafilm-pipeline-bench/packed-production-roll.log`
- `/tmp/opencode/spektrafilm-pipeline-bench/packed-production-roll-final.json`

Final default-path checks: 175 GPU library tests, 21 integration tests, 26 mobile
tests, Python fixtures, Android host tests, strict WGSL compilation, clippy,
formatting and diff checks pass. Process-global allocation/cache accounting tests
are run with
`--test-threads=1`; their parallel shared-state failures were also isolated and
passed individually.
