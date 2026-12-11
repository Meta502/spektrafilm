# Throwaway hybrid camera-diffusion mip prototype

Status: **measured and rejected as an 1080p30 or faithful full-pipeline preview**.
The source is retained only as an isolated experiment. It does not replace the
existing baked-LUT viewfinder, is not enabled in any installed production APK,
and performs no persistent image/mipmap caching.

## Question and bounded experiment

Can full-resolution look plus a coarse camera-diffusion operator yield a useful
hybrid preview? The prototype adds optional `2`, `4`, and `8` integer scales via
`SPEKTRAFILM_HYBRID_CAMERA_MIP`. Any other value preserves ordinary execution.

The insertion point is the actual nonlinear stage boundary:

```text
full-resolution spectral RGB-to-film / exposure
  -> box-minified linear RGB
  -> complete coarse-level camera PSF / packed R+G + real-B FFT
  -> bilinear full-resolution reconstruction
  -> halation / film / print / scan / display continuation
```

This is not a resize shortcut applied after development, and it does not claim
that nonlinear stages commute with resizing. The coarse camera kernel is complete
at that mip's physical pixel pitch; no taps are selectively dropped. The enlarger
stays full-resolution. The two resize dispatches occur in the same sole frame
submission with no intermediate host readback. The minification weights cover
source pixels once, and reconstruction is bilinear—not bilateral filtering.

The added shader is fetched lazily by the shared immutable kernel cache.
Hybrid input, FFT workspaces and reconstructed images remain frame-local. PSF
keys still include exact dimensions, radius and geometry. The prototype does not
allocate a dummy development or persist recipes, PSFs or captured images to a new
cache. `hybrid_mip.rs` and `hybrid_mip.wgsl` are explicitly marked throwaway.

## Device and request

Actual ARM64/Mali execution on the production strict unified path using the real
2048-wide test DNG, resized through normal preprocessing to **1920×1440**. Grain
and glare were disabled, while camera diffusion, halation, DIR, spectral
recovery, film/print, scanner processing, and color conversion were retained.
Every mip level used its own PSF-building development followed by two warm runs.
All complete responses reported GPU without errors and each mode's outputs were
deterministic.

| Camera level | Coarse geometry | Build (ms) | Warm runs (ms) | Warm median (ms) |
|---|---:|---:|---:|---:|
| Full (scale 1) | 1920×1440 | 2822 | 2035 / 2059 | **2047** |
| Scale 2 | 960×720 | 1171 | 809 / 810 | **809.5** |
| Scale 4 | 480×360 | 804 | 668 / 676 | **672** |
| Scale 8 | 240×180 | 743 | 646 / 650 | **648** |

The most aggressive level is only about 3.2× faster than the full operator's
unified frame, not the roughly 64× speedup needed for 33 ms. This demonstrates
why measuring the full hybrid frame matters: the FFT is no longer the only
bottleneck. Removing camera diffusion entirely still measured **687 / 630 ms**
for this 1920×1440 request (grain/glare also off).

## Fidelity result

Pixel statistics compare each 1920×1440 hybrid JPEG against the byte-reproducible
full-camera result at the same size. Repeated values were identical apart from
the repetition identifiers, which were excluded correctly before checking them.

| Level | Mean absolute 8-bit channel delta | RMS channel delta | Maximum channel delta |
|---|---:|---:|---:|
| Scale 2 | 3.29 | 4.74 | 88 |
| Scale 4 | 3.94 | 5.87 | 109 |
| Scale 8 | 4.61 | 7.27 | 116 |

These are substantial differences, especially around high-contrast content.
The rescaling can track very broad energy, but its small cores/high-frequency
halo structure and downstream nonlinear response do not faithfully match native
full-resolution diffusion. It is not evidence of a visually interchangeable
approximation.

Toy seeded full-effects checks with camera+enlarger stages active were finite,
same-seed deterministic, and retained one frame submission plus the normal
final readback. Tiny 2×1 and 8×4 coarse cases completed as well as the ordinary
geometry tests. Those checks validate bounded execution, not native-frame
fidelity or 30 FPS.

## Disabled/default guard

The same final prototype library was run without `SPEKTRAFILM_HYBRID_CAMERA_MIP`.
Two real developments produced SHA-256
`ad9ced059cd1b2a9878fa1915cc5182e32428e9b3e0d305b1a786090458412e5`,
matching the prior real-B baseline byte-for-byte. No `[hybrid-mip]` trace was
present. The previously installed real-B production APK was not replaced by this
prototype.

## Verdict and next architectural question

This particular high-resolution-pointwise/low-resolution-FFT split resolves the
mip concept insufficiently: it misses the 33.3 ms budget by about 19× even at the
coarsest measured level and has large observed image changes.

A further experiment would need to move most full-resolution color work into an
already prepared pointwise preview transform and derive an *explicitly
approximate* upsampled spatial residual, with its own visual-tolerance and
sustained-camera-stream gates. That is a different approximation contract, not a
justification for adopting this failed variant or for using it through the live
preview LUT. Acquisition, GPU-to-GPU presentation, newest-frame-wins scheduling,
and display composition would then also have to fit the same 33.3 ms budget.

## Evidence

- `/tmp/opencode/spektrafilm-pipeline-bench/hybrid-mip-device.json`
- `/tmp/opencode/spektrafilm-pipeline-bench/hybrid-mip-1-device.log`
- `/tmp/opencode/spektrafilm-pipeline-bench/hybrid-mip-2-device.log`
- `/tmp/opencode/spektrafilm-pipeline-bench/hybrid-mip-4-device.log`
- `/tmp/opencode/spektrafilm-pipeline-bench/hybrid-mip-8-device.log`
- `/tmp/opencode/spektrafilm-pipeline-bench/hybrid-no-camera.json`
- `/tmp/opencode/spektrafilm-pipeline-bench/hybrid-no-camera-device.log`
- `/tmp/opencode/spektrafilm-pipeline-bench/hybrid-off-device.log`
- Actual comparison images matching `hybrid-mip-*-1.jpg` in that directory
