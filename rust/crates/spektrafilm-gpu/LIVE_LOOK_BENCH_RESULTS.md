# Live-look LUT fidelity and spatial-preview experiment

Status: **65³ pointwise LUT adopted; unvalidated spatial effects rejected**.
The final device-install/throughput/hash check is pending because the test
phone's Wi-Fi ADB endpoint became unavailable before installation. Earlier 30
FPS screenshots used other candidate builds and are not final validation.

## Production decision

The live viewfinder now uses a **65³** logarithmic RGB-to-RGB LUT rather than
33³. `FilmLook.CACHE_VERSION` is bumped to `look-v4-pointwise`; the binary format
and JNI interface remain the original single cube. Larger grids are evaluated
once per recipe in the existing background cache.

The old four-tap orange addition after the LUT is **not used** by the camera.
Its display-space operation and effective strength did not match the reference
pipeline. The viewfinder deliberately communicates pointwise color only;
there is no split-LUT schema, metadata header, special kernel mode, hidden
per-frame calibration, dummy frame, or new cache in production. Saved frames
retain the complete strict-GPU scientific stages and do not use this LUT.

## 1. Pointwise density result

`look_fidelity_prototype.rs` builds one identical linear-sRGB test image per
profile and compares `BakedLut.sample` with a direct **digested, pointwise**
scientific simulation. The input contains skin/grey/color patches, continuous
ramps, off-axis log channels and highlights within the existing 0–8 shaper.
Spatial and stochastic effects are disabled in both paths. Results are display
8-bit channel differences, not a claim about full-developed scene fidelity.

| Film / print | LUT | MAE / 255 | 99th-percentile ΔE76 | Maximum / 255 |
|---|---:|---:|---:|---:|
| Portra 400 / Endura | 33³ | 0.1228 | 0.383 | 1.50 |
| Portra 400 / Endura | 65³ | **0.0357** | **0.142** | **0.72** |
| Ektar 100 / Supra Endura | 33³ | 0.1403 | 0.463 | 2.79 |
| Ektar 100 / Supra Endura | 65³ | **0.0413** | **0.156** | **1.59** |
| Vision3 50D / 2383 | 33³ | 0.1118 | 0.359 | 2.05 |
| Vision3 50D / 2383 | 65³ | **0.0330** | **0.108** | **0.86** |

The three MAE reductions are about **71%, 71%, and 70%**. A 65³ cube is
**3.143 MiB**, versus 0.411 MiB at 33³. This is a measured interpolation
accuracy tradeoff, not a larger production prepared-simulation cache.

Direct ARM64 `bakeLook` measurements on the same real recipe were:

| LUT | First invocation | Repeated invocation | Binary size |
|---|---:|---:|---:|
| 33³ | 447 ms | 104 ms | 431,244 B |
| 49³ | 227 ms | 311 ms | 1,411,788 B |
| 65³ | 369 ms | 335 ms | 3,295,500 B |

Scheduler and thermal history affect the ordering, so these are observations,
not a claimed monotonic cold-cost curve. Every invocation was well below one
second, and the existing background bake/cache semantics remain unchanged.

## 2. What the spatial probes actually tested

`look_halation_prototype.rs` converts one real DNG into camera-style
CCTF-encoded sRGB, linearizes an explicit copy for the direct simulator, and
uses that same information for every candidate. A direct-pointwise consistency
assertion must pass before scene comparisons are meaningful.

For isolated halation tests, grain/glare, **DIR density-layer diffusion**, and
**scanner sharpening** are explicitly excluded. This exclusion is important:
the first naive comparisons accidentally compared halation plus these separate
stages against halation-only candidates. The final reports in this section are
not full-recipe/no-effects equivalence claims.

The former preview used a four-tap blur, a `0.34` luminance threshold and a
post-LUT `(1, 0.29, 0.08)` display-space addition, with approximately
`halation_amount × 0.06`. The actual Vision3 parameters differ by profile and
include film-light blur plus normalization; they cannot be represented by that
operation. The old effect had higher MAE than even no halation on all four
isolated scenes:

| Scene | No spatial effect | Old display-space effect |
|---|---:|---:|
| TransJakarta | 0.0922 | 0.2395 |
| Portrait | 0.0545 | 0.4071 |
| Cafe | 0.0741 | 0.1197 |
| Shibuya | 0.0501 | 0.0763 |

A bounded nine-tap, energy-normalized **scene-linear positive** prototype was
also rejected. Linear scene RGB is not the pipeline's spectral film-light RGB.
On the complete Vision3 reference (with other spatial effects still present),
it did not improve the MAE over doing no spatial effect on any of the four
scenes.

## 3. Why the two-LUT experiment was not adopted

A second experiment used existing stage boundaries:

```text
linear sRGB -> RGB-to-log-film LUT
            -> exponentiate -> approximate linear-film halation -> log
            -> log-film-to-output LUT
```

This puts the blur in a scientifically meaningful domain. An exact scientific
CPU halation at that same boundary reproduced the full CPU reference to at
most about **7.5e-13 display units** in all four scenes, validating the stage
decomposition itself rather than an empirical color fit.

With deliberately scene-specific log domains (not a deployable contract), a
small approximate blur reduced RMS error by roughly 20–39% over no halation.
But a production preview cannot secretly calibrate its domain from each live
image.

A bounded per-recipe alternative derived the second domain from the **entire
first cube**, with a 10% guard. Near-black spectral colors force a very wide
range; ordinary-image interpolation is poor at 65³. Mean errors across the
four isolated scenes became **0.312–0.650/255**. Restricting the first cube to
the camera's 0–1 linear RGB extent did not solve this: TransJakarta still
measured about **0.578/255** rather than the tested scene-domain result.
Those regressions reject the split candidate; more LUT segments or learned
domains are out of scope for this iteration and were not silently adopted.
The failed split code was removed from the public request/response schema and
from the production renderer rather than left as an undiscoverable preview
mode.

## 4. Remaining evidence and gates

The prototype examples are explicitly throwaway diagnostics, not saved-frame
entry points or parts of the APK. They read real native-harness fixtures and
measure on the CPU reference; they do not introduce mobile CPU rendering or
fallback behavior.

Host checks include original pointwise LUT-vs-direct comparison, look/schema
round trips, WGSL validation, transformation tests, and a Vulkan 1.1 SPIR-V
compile check. The extended `cargo test --workspace -- --test-threads=1` run
completed with **283 passing tests across 18 suites and no failures**, including
177 GPU-library, 21 GPU-integration and 26 mobile tests. The Android host suite
also passes all exposed roll/lifecycle/store/develop/camera/recipe checks.
Clippy, formatting and `git diff --check` pass. The initial workspace attempt
was terminated by its tool timeout during the last serialized GPU test; it was
rerun with a longer timeout and is not counted as an independent test result.

Final APK generated before the ADB interruption:

- SHA-256: `b32e46db44d4dcec9976a261578f10ec27f7d4e05f0671456223e1faa295fc5c`
- Native ARM64 SHA-256: `16fa4020530838242d36246f8b8b9a23dd1f5600625d77e961c58ea14761fb8e`

The earlier rejected one-pass RGB candidate was installed before the final
rollback. This final APK has not yet replaced it. Required device acceptance
when ADB returns:

1. Install without deleting roll data and confirm the 65³ cache reload.
2. Verify a complete camera stream, non-black image, no renderer errors and
   sustained acquisition/presentation frame pacing—not a single screenshot.
3. Confirm the existing saved-frame real-B SHA-256
   `ad9ced059cd1b2a9878fa1915cc5182e32428e9b3e0d305b1a786090458412e5`
   is unchanged on the installed production pipeline.
4. Record final duration/timing variance and logcat evidence before claiming
   the 30 FPS preview.

Artifacts are under `/tmp/opencode/spektrafilm-pipeline-bench/`, notably
`look-fidelity-host.json`, `look-bake-device-baseline.log`,
`look-recipe-domain-*.json` and `look-camera-domain-transjakarta.json`.
The `look-halation-only-*` files use the earlier explicitly scene-bounded
experiment and must not be confused with a production-domain result.

## 5. Preview-only exposure calibration

A separate roll-83 complaint exposed an exposure-domain mismatch, not an LUT
interpolation failure. With identical linear scene values, pointwise scientific
development and the real 65³ LUT differed by only **0.895982/255 MAE** and had a
**1.000008** display-luma ratio. In contrast, the phone's processed preview fed
through that LUT was **1.755279×** as bright as saved development in display
luma (43.786/255 MAE). `BaselineExposure` in the DNG was zero, so this was not a
missing standard DNG EV tag.

A positive develop correction was evaluated but rejected: it increases sensor
noise visibility and sacrifices some highlight headroom. Instead,
`measurePreviewExposure` computes `processed_preview_ev - negative_ev` from an
existing RAW/processed-thumbnail pair, using the roll's metering method. It
performs no film simulation and submits no GPU work. The Vulkan preview applies
that signed correction **only when LOOK is enabled**, in linear light before the
same LUT. Saved Auto/Capture development never reads this correction.

For roll 83, the measured preview correction was **−1.286732 EV**. It reduced
preview/developed display-luma error from 1.755279× to **1.213887×**. Positive
saved-frame settings remained untouched. This is an exposure approximation,
not an inverse of the phone's scene-dependent local tone map and not a claim of
pixel-identical RAW output. Both double-exposure references must be present;
they are decoded, linearized and summed before crop/metering, otherwise the
calibration is rejected rather than metering half the frame.

Physical-lens calibration is cached in camera preferences and refreshed on
camera/lens open and switch. A missing calibration is 0 EV; no arbitrary fixed
offset is invented. Reopening the app restored this value, and real logs showed
`previewExposureEv` followed by `Live-look RAW exposure calibration lens 2`
without a camera/LUT failure. Capturing another reference can replace the value,
so per-scene OEM processing is not represented as a universal constant.

An isolated full-recipe ARM64 run of roll 83 used the original seed and develop
settings. Its saved JPEG remained byte-identical to the original:

- SHA-256: `f93742e92b7a0151e681927c7705bdaa9da5f520bb28df5c052a2676579910e1`.

The calibrated APK was installed through `adb install -r` with roll data
retained. Current APK SHA-256:
`a228424f0b70d41cbaae151ca16f3e1d925d1b75dff42a7f21d21fd7e332b907`.
No develop prewarm was added to the camera UI, and no commits were created.

For this calibrated build, the complete Cargo workspace passed: **177 GPU
library**, **21 GPU integration**, **28 mobile**, all 21 Python fixtures, every
remaining crate and documentation test. Android host tests, crate-wide Clippy,
formatting and `git diff --check` also pass.
