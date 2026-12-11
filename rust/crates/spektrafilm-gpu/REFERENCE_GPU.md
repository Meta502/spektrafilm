# Fully GPU-resident reference simulation

Status: unified Vulkan execution is wired into `simulate_gpu*` and the GPU arm
of `simulate_with_backend`. The 21 checked-in deterministic Python fixtures
pass within `2e-4`. This is not unrestricted parameter acceptance; the explicit
limitations and distribution-equivalence boundaries below remain in force.

Measured release timings, memory high-water marks and the resource-pressure
investigation are recorded in [BENCHMARK_GPU.md](BENCHMARK_VULKAN.md). Scoped
filter/FFT scratch is reused across completed graph stages, while all result
buffers remain distinct. `GpuOptions::max_live_bytes` conservatively caps live
Vulkan buffer allocations at 3 GiB by default; excessive allocations return
`Unsupported` before the next allocation rather than risking a system-wide stall.
Guards use the driver's actual `VkMemoryRequirements::size`, for both mapped
host-access buffers and unmapped GPU-only intermediates. FFT signal workspaces
and transformed PSFs use unmapped GPU-only storage under the same placement
rollback; PSF retention is bounded by bytes and evicts before replacement
allocation.

Packed-capable frame execution retains the one-submission path below.
Descriptor-limited scalar diffusion selects exact global Stockham stages and
coarse production phases, with persistent GPU-only cross-phase images, per-phase
lifetime plans, and actual submission counts. Constrained execution isolates every
operation in its own fenced span when that device policy is selected, without
changing packed high-capability execution. Forced single-submission and phased
runs remain bit-identical and keep one logical final readback with no intermediate
image/statistics readback. `SPEKTRAFILM_DIFFUSION_GLOBAL_STAGES=1` forces global
stages; `SPEKTRAFILM_GPU_PHASED=0|1` explicitly selects frame ownership mode.

## Agreed target

The target is **algorithmic 1:1 parity with the Python CPU model**, not
byte-for-byte reproduction of NumPy/SciPy floating-point or random streams.
Deterministic Python fixtures should pass the existing `max_abs <= 2e-4`
reference threshold. Grain and glare must implement the same seeded models,
parameters, distributions and activation rules; their GPU counter streams may
differ from NumPy, as Rust's CPU streams already do.

Every stage of the saved-frame simulation belongs in Vulkan compute. There must
be no CPU spectral bake, CPU Gaussian-weight generation, CPU image/domain
preview, or intermediate image/statistics readback. The explicit CPU reference
backend remains available for validation and callers that request it, but a
strict GPU simulation must never silently perform part of the model on the CPU.

The live-viewfinder `bakeLook` cache is a separate repository invariant and is
outside this saved-frame redesign. `BakedLut` and `GpuContext::apply_lut` remain
available for that path.

## CPU versus GPU responsibilities

CPU work is limited to orchestration and representation:

- parse and validate profiles/recipes;
- select shader variants and calculate image dimensions/dispatch counts;
- flatten scalar parameters and immutable profile tables into bindings;
- convert the input `f64` allocation to uploadable `f32` storage and convert the
  final returned buffer back to `RgbImage`;
- upload once, record/submit the graph, wait once, and read the final image once.

GPU work includes all pixel processing and all derived simulation state:

- input adjustments, metering previews/statistics and auto-exposure;
- crop/rescale and every spectral transform;
- spectral/internal LUT generation when requested by `settings`;
- raw highlight maxima, black/white reference calculations and reductions;
- Gaussian/recursive/exponential/FFT filter coefficients and application;
- film/print development, DIR inhibitors and positive-film interpolation;
- layered/single-layer grain, micro-structure and glare;
- output colour transforms, gamut compression and CCTF encoding.

Recipe preparation may submit its own GPU setup graph and wait for it without
reading anything back. Those resources can then be reused across frames.

## Interface and seam

Keep the public entry point small and make the stage graph an implementation
behind one seam:

```rust,ignore
let output = simulate_gpu(&image, &params, &options)?;
let (output, used) = simulate_with_backend(&image, &params, &options)?;
```

The internal `UnifiedPreparedSimulation` owns shader/profile/setup state.
`simulate_gpu*` wraps one input upload and one logical final readback. The
packed-capable path has one frame submission, while constrained phased execution
reports its actual phase submissions. CPU fallback behavior in
`simulate_with_backend` is preserved for
compatibility but is never invoked by `simulate_gpu`; with
`fallback_to_cpu=false`, unsupported or failed GPU work returns an error.

Two alternatives were considered:

1. **One mega-kernel.** Fewer descriptors and trivial stage ordering, but very
   poor locality, invocation divergence, difficult recursive/FFT statistics,
   and almost no practical intermediate testing.
2. **A device-resident stage graph.** Independent pointwise, reduction,
   recursive-line and FFT kernels with recorded barriers. More Vulkan
   infrastructure, but reference functions map locally to kernels and each can
   be verified independently.

The stage graph is stronger: its public interface remains one simulation call,
while advanced filtering and spectral colour science do not all accumulate in
one unmaintainable shader. A test-only tap collector can inspect graph nodes;
production simulation does not expose or return intermediate buffers.

## Command and memory plan

Replace fence-per-effect execution with a recorded command graph:

1. Allocate/alias frame buffers for the exact selected recipe and dimensions.
2. Copy the input into its one frame buffer.
3. Record every setup/statistics/simulation dispatch with explicit
   compute-to-compute and transfer-to-compute memory dependencies.
4. Submit once and wait on one completion fence.
5. Pack only the selected final tap and diagnostics into host-visible readback
   storage, then perform the sole frame readback.

Production frame intermediates are explicitly GPU-only and prefer
`DEVICE_LOCAL` memory without a persistent host mapping. Uploads, uniforms and
final readback remain `HOST_VISIBLE | HOST_COHERENT`. Unified-memory adapters
without a separate device-local/host-access split still use compatible GPU
memory; this is not a CPU-model fallback. Shader arithmetic, descriptor ranges,
submission/readback counts and cold/warm output are unchanged.
`SPEKTRAFILM_GPU_DEVICE_LOCAL=0` is the explicit allocation-policy rollback for
device differentials; it restores host-coherent frame intermediates without
changing model arithmetic or permitting CPU image processing.

Intermediate storage must remain packed RGB `f32` wherever the public model
uses RGB. Spectral vectors must normally be fused inside an invocation rather
than materialized as full-frame `[width, height, 81]` images. Film density to
print raw, CMY to XYZ, and similar 81-wavelength transforms should loop within a
kernel and use compensated sums. Full spectral frames would cost hundreds of
MiB per megapixel and are not a practical default.

Allocate short-lived images from a device arena. Aliasing requires an explicit
last-read pass for each buffer so two live images can never overlap. FFT
scratch, recursive-line scratch and LUT grids have distinct lifetimes and
should not be treated as ordinary RGB ping-pong buffers. Exceeding device limits
is a strict-GPU error, not an invitation to move work back to the CPU.

A bounded one-entry prepared cache reuses immutable kernels, profile tables and
response state for the complete effective recipe on the same retained device.
Cold and warm results are required to be bit-identical. Input pixels, AE output,
RNG/diagnostic state, selected output and writable per-frame scratch are never
cached, and a recipe miss drops the previous entry before allocating another.

A separate bounded device entry shares only immutable pipelines across those
recipe misses, with distinct fast/full statistics variants. Profiles, LUTs,
PSFs, uniforms and frame state still belong to the complete recipe. Device
replacement is explicitly destruction-ordered: prepared buffers/pipelines and
shared kernels retire before their owning context; tests cover cross-device
replacement and mixed prepared/kernel cache ownership. A correlated Mali
sequence measured a 4110 ms initial recipe followed by one-field edit
preparations of **161 / 163 / 129 ms**. Complete responses still report a recipe
miss, not a false prepared hit. Subsequent 320×240 real develops completed in
757/682 ms including decode, and baseline plus feature JPEG hashes were
unchanged from the independent-kernel build.
All kernel creation also uses one process `VkPipelineCache`. Android config
optionally makes that driver cache persistent under an app-private directory;
native harnesses use `SPEKTRAFILM_PIPELINE_CACHE_DIR` or the explicit backend
configuration API. Only opaque driver pipeline data is serialized—never frame
input, recipes, LUTs, PSFs or prepared simulation state. Device/schema filename
keys and the 32-byte Vulkan v1 header (vendor/device/UUID) are validated before
use. Pipeline creation is serialized and successful work atomically replaces a
single temporary-write file per device. Missing, stale or corrupt data compiles
normally. Cache I/O never enables CPU fallback.

Fresh-process correlated Mali measurements reported a new 341,833-byte blob in
3782 ms, then loaded that blob from disk and prepared in **92 ms**. A later real
2048×1536 develop remained byte-identical to the nonpersistent baseline. The
actual Android startup prewarm reported **new / 3105 ms** and, after
force-stop/relaunch, **loaded / 118 ms**. Reports expose
`pipelineCacheStatus=disabled|new|loaded|rejected` and the blob byte count, so
load ownership does not have to be inferred from timing. Driver blob contents
can grow when newly exercised pipelines appear; cache-schema versioning is a
separate contract from recipe/schema compatibility.

The mobile `prewarmRecipe` API idempotently populates this cache on an explicit
background caller using production parameters, without allocating or executing
a synthetic frame. `prewarmDiffusion` separately builds only missing transformed
PSFs at the exact requested post-preprocess geometry using the same validated
normalization/forward-transform dispatches as a real frame. It binds tiny unread
source/destination placeholders, never uploads or convolves an image, performs no
output readback and makes no submission on a complete hit. Both operations
retain only the same single process-local prepared recipe and reject CPU-only
requests.

A fresh-process Mali trace used explicit `CALL_BEGIN`/`CALL_END` identifiers
around five ordered native calls and parsed every complete JSON result. Cold
recipe preparation took 3412 ms; its duplicate reported a prepared hit in 1 ms.
The subsequent full-resolution PSF-only call took 721 ms with one setup
submission and no diffusion work in either recipe call. Its duplicate reported
both prepared/PSF hits, zero submissions and 1 ms. The subsequently identified
real develop hit both caches, simulated in 4664 ms, and produced non-black JPEG
bytes identical to the pre-prewarm baseline.
Within one prepared entry, a two-key LRU retains complete three-channel
transformed PSFs for camera/enlarger diffusion. The keys include every
PSF-affecting f32 bit pattern, radius and FFT geometry; they do not include or
capture frame input. Each entry's channels are descriptor views into one
allocation, and frame misses build in the same sole frame submission.

Saved-frame diffusion defaults to packed `R+iG` plus a real-input B transform
when the device can bind both existing transformed R/G PSFs and the geometry
supports real rows. B's real FFT retains `N/2+1` complex columns, applies the
complete independent B PSF, and uses its required `2/(N*height)` normalization.
Expansion, packing and R/G recovery write opposite ping-pong planes to avoid peer
races. Direct diffusion differences stay within `1e-5`, existing scientific
fixture thresholds still apply, and cold/warm results must be bit-identical.
Real-B output is not byte-identical to earlier packed or Scalar arithmetic;
tolerance-based acceptance was explicit. The real-B prototype saved 12.8% in a
matched warm run. The installed 17-frame production roll saved 13.00% over the
packed predecessor and 28.86% over the original Scalar run. Descriptor-limited
devices use Scalar GPU execution; real-width-unsupported plans retain packed
R+G/B, never CPU fallback. `SPEKTRAFILM_DIFFUSION_REAL_B=0` selects packed R+G/B;
`SPEKTRAFILM_DIFFUSION_PACKED=0` selects Scalar. See
[REAL_B_DIFFUSION_BENCH_RESULTS.md](REAL_B_DIFFUSION_BENCH_RESULTS.md) and
[PACKED_DIFFUSION_BENCH_RESULTS.md](PACKED_DIFFUSION_BENCH_RESULTS.md).

The isolated `SPEKTRAFILM_HYBRID_CAMERA_MIP` resize prototype is **not a supported
viewfinder or faithful reduced-resolution mode**. Its coarsest 240×180 camera
level still simulated the full 1920×1440 output in about 648 ms, and measured
image deltas were substantial. See
[HYBRID_MIP_BENCH_RESULTS.md](HYBRID_MIP_BENCH_RESULTS.md); do not enable it as a
1080p30 shortcut or confuse it with the existing baked-LUT preview. That camera
preview uses a 65³ pointwise LUT and no unvalidated spatial glow. A separate
per-lens EV correction, measured from a captured negative and its processed
thumbnail and refreshed on camera/lens open or switch, is applied linearly
before that LUT for LOOK only. It never brightens the saved negative or changes
saved Auto/Capture output. Its density measurements and rejected spatial/split
experiments are in [LIVE_LOOK_BENCH_RESULTS.md](LIVE_LOOK_BENCH_RESULTS.md);
full development does not use that cache.

For profiling only, `SPEKTRAFILM_GPU_TIMESTAMPS=1` adds query-pool timestamps at
`FrameRecorder::mark` boundaries and reads them after the completion fence.
Unsupported timestamp queues yield no timings. Production creates no query pool
and retains a single submission and final image/status readback.

## Precision strategy

Baseline shaders are Vulkan 1.1-compatible FP32 WGSL. WGSL has no native `f64`
scalar type, so selective FP64 initially uses:

- Neumaier/Kahan compensated accumulation for 81-wavelength sums and reductions;
- double-single (`vec2<f32>` high/low) arithmetic only where a measured fixture
  gap requires more precision than compensated FP32;
- guarded logarithms/exponentials and explicit NaN matching at model edges.

Native `shaderFloat64` is an optional later experiment, not a Vulkan 1.1
portable requirement. Introducing it would require a separate non-WGSL shader
source/backend and should not silently become necessary for correctness.

Measured implementation constraint: the RTX 3060 driver eliminates TwoSum,
FastTwoSum, Dekker/FMA residual calculations if they are emitted as ordinary
algebra, even with NoContraction and volatile local accesses. The reference
kernels therefore use conformance compilation plus workgroup-memory
checkpoints around individual rounding steps. The corresponding tests require
nonzero split-product residuals and exact `2^-24` retention; a visually close
result with a zero residual is not accepted as compensated arithmetic. These
checkpoints belong only in precision-sensitive code, not every image pass.

Each numerical kernel should also have a scalar Rust implementation of its
formula for deterministic unit fixtures, but this is a test oracle and not part
of production simulation.

## Required stage graph (coarse reference view)

The final graph needs finer internal nodes than the public CPU taps:

```text
rgb_in
  -> [metering reduction] -> auto exposure -> crop/rescale
  -> input adjust + input colour/CCTF conversion
  -> spectral RGB-to-film-raw
  -> exposure compensation + [raw max reduction] + highlight boost
  -> camera diffusion -> camera lens blur -> halation
  -> filming exposure correction -> log_e_film
  -> tentative density + DIR correction -> corrected log exposure
  -> film curve interpolation -> cmy_film
  -> single/layered grain and micro-structure
  -> film scan? -> CMY -> log XYZ -> XYZ -> output RGB
  -> print? -> CMY -> linear print raw -> print exposure/correction
              -> enlarger diffusion -> log_e_print
              -> print curve/morph -> cmy_print
              -> CMY -> XYZ -> black/white correction -> glare in XYZ
              -> XYZ -> linear output RGB -> gamut compression
  -> scanner lens blur/unsharp in linear output RGB
  -> optional output CCTF -> rgb_out
```

The public `rgb_pre`, `log_e_film`, `cmy_film`, `log_e_print`, `cmy_print`, and
`rgb_out` tap semantics must be retained. Internal raw/XYZ nodes are needed for
correct stage placement even if they do not become new public tap strings.

## Migration outline

### B0 — Infrastructure without model changes

Implemented so far: `graph.rs` records dependent dispatch/copy operations,
Arc-owns their buffers until fence completion, and submits them together. The
internal `record_*` methods keep old synchronous wrappers while allowing
`full.rs` to record the complete effects sequence and finish once. Horizontal
and vertical blur use immutable parameters. All 21 crate tests pass,
crate-local clippy is clean, and the post-refactor output remains bit-for-bit
identical to the saved pre-port golden kernels and full effects render.

- Add graph recording, resource lifetimes, aliasing, reductions and test taps.
- Add explicit single-upload/single-submission/single-readback accounting.
- Compile every WGSL module to SPIR-V 1.3 and validate device limits.
- Keep old segmented GPU tests as comparison fixtures during migration only.

### B1 — Deterministic, non-spatial reference

- Port preprocessing, spectral recovery, film/print development, CMY/XYZ,
  output colour/gamut/CCTF and internal LUT-on/off settings.
- Match every deterministic non-spatial Python fixture and the public taps.
- Remove CPU pointwise bake use from saved-frame GPU simulation only after this
  vertical slice passes. The viewfinder bake remains separate.

### B2 — Raw-domain filters and statistics

- Port recursive Gaussian and exponential filters with exact edge behavior.
- Move camera diffusion/lens/halation before the film log transform and
  enlarger diffusion before the print log transform.
- Implement GPU auto-exposure and raw-highlight reductions/statistics.
- Put DIR correction ahead of final curve interpolation.

### B3 — Full diffusion and scanning order

- Implement radial diffusion PSFs, including all advanced family controls, and
  the reflected FFT convolution path and precision requirements.
- Split scanning into CMY/XYZ, glare, linear RGB/gamut, scanner filters, CCTF.
- Match all spatial Python fixtures and phase-specific intermediate taps.

### B4 — Complete stochastic semantics

- Port single-layer and layered grain, positive film, sublayers, dye-cloud blur,
  micro-structure, glare and fast/full statistical sampling branches.
- Validate seeded reproducibility within Vulkan, parameter activation, and
  distribution/histogram/moment checks against Python. Do not claim identical
  NumPy noise streams.

### B5 — Compatibility and hardening

- Cover negative/positive/B&W stocks, scan/print, Hanatos/Mallett, all colour
  spaces/gamut algorithms/CCTFs, HDR, tiny images and large kernels.
- Validate on an FP32-only Vulkan 1.1 implementation and at least two hardware
  vendors. Profile memory and remove unnecessary graph allocations.
- Remove the temporary old-GPU comparison hooks after all reference suites pass.

## Validation and the no-readback invariant

Tests compare each new stage against the matching Rust/Python reference stage,
then run all 21 checked-in Python fixtures end-to-end. Intermediate test taps
are explicitly separate from production `simulate`.

A test execution report should assert:

```text
input uploads = 1
frame queue submissions = 1
intermediate host mappings/readbacks = 0
final readbacks = 1
CPU image/kernel/bake invocations = 0
```

Additional matrices include parameter toggles that current GPU approximations
ignore, custom injection/collection, full-resolution values outside preview LUT
ranges, seed reproducibility, and allocation-limit failures. Numerical parity
checks use `2e-4` for deterministic reference cases; tighter per-kernel bounds
are set from measured FP32 behavior rather than weakening the end-to-end gate.

## Consolidated reference findings

### Setup graphs, not hidden host processing

Several reference utilities are most naturally evaluated in host `f64`, but
moving their output to the CPU is incompatible with this Phase B contract.
Recipe setup therefore dispatches the following on the GPU and retains the
results for subsequent frames without a host readback:

1. Film sensitivity exponentiation and Hanatos adaptation-window construction.
   UV/IR filtering is normalized with the immutable scalar reference formula,
   then the same filtered table feeds Mallett coefficients and Hanatos setup;
   no frame stage runs on the host.
2. The 192×192×3 Hanatos response and its input-gamut remap when selected. Frame
   sampling reproduces the reference reflected Mitchell cubic interpolation,
   not coarse tetrahedral sampling.
3. One-pixel midgray densities for print balancing (including camera-EV
   compensation when enabled).
4. DIR matrices and pre-DIR corrected film curves; fitted print curves and
   active morph curves; black/white print and scan references.
5. Enlarger/scanner PCHIP cubes when their corresponding native LUT settings
   are active. These are reference algorithms, not the old coarse segment LUTs.
6. Viewing illuminants, CAT transforms, output gamut/C-max tables, diffusion
   family/component/PSF resolution and filter coefficients.

The CPU still selects immutable source profiles, packs recipe fields and computes
small recipe-only coefficients such as UV/IR normalization and the Mallett basis
matrix. It does not evaluate a frame's film, print or scan model as a substitute
for GPU execution.

### Exact preprocessing and device-resident scalars

Auto-exposure uses an order-0 preview with a 256-pixel longest edge and computes
luminance after the input colour/CCTF conversion, while multiplying the original
unconverted input by the resulting exposure. The seven methods are average,
median, center-weighted, partial, matrix, multi-zone and highlight-weighted,
including the reference empty-region and nonfinite fallbacks. Crop/rescale and
physical pixel-size derivation follow that multiplication; physical scale is
based on pre-crop dimensions and then the upscale factor.

Mean and weighted statistics use deterministic workgroup/tree reductions with
fixed merge order and compensated sums. Median uses GPU order selection (radix
selection or a padded bitonic sort), including the central-pair average for an
even count. Region cells/rings preserve integer truncation and omitted remainders.
There is no scalar host synchronization: the EV factor remains a tiny binding
consumed by the full-image pass.

Raw highlight boost similarly uses a hierarchical maximum over all RGB values,
a device-side curve-constant evaluation, then an elementwise boost. Maximum is
computed after spectral exposure and camera EV and before camera diffusion.
Disabling `halation.active` does not implicitly disable `boost_ev`.

### Reference filtering is not one generic blur

A shared filter module must implement all reference dispatch branches:

- `sigma < 3`: finite Gaussian FIR, radius `int(3*sigma+0.5)`, whole-sample
  reflection, vertical then horizontal accumulation.
- `sigma >= 3`: exact Young–van Vliet coefficients and forward/backward
  initialization, one invocation per complete row/channel and column/channel.
  Line intermediates remain on the GPU between passes.
- Exponential tail: independent Gaussian results weighted by
  `0.1633/0.6496/0.1870` at `0.5360/1.5236/2.7684` times lambda; the optional
  two-component definition also remains available.
- Halation bounces all blur the same scatter output, with widths scaled by
  `sqrt(k)` and normalized decay. They are not a blur feedback loop.
- Old `MAX_BLUR_RADIUS` truncation and clamp-edge sampling are removed.

Each filter plan owns immutable coefficients/bindings. Long recursions are the
first candidates for double-single internal state if measured error exceeds the
local error budget.

Independent recurrence rows and columns use all 64 lanes through launch-grid
linearization without changing recurrence order. If every channel is FIR-only
(or zero-sigma), setup plus vertical and horizontal FIR is sufficient: no IIR
sweep is launched. Exponential accumulation in that mode occurs in the finalized
horizontal pass under a distinct operation ID. Mixed FIR/IIR plans retain the
full five-pass implementation. Differential tests require bit-identical image
and accumulator output for both forms.

### Reflected FFT diffusion

True diffusion needs a per-channel sampled PSF, not representative Gaussians.
Implement strength interpolation, every stock family, all six intensity/size
overrides, zero-total fallback, warmth redistribution, lambda spreads and
per-channel discrete-grid normalization. The radius rule is capped by the image
half-size; the image is whole-sample reflected before linear convolution.

The GPU generates/normalizes the PSF, procedurally reflects the source at global
image coordinates, executes row/column Stockham FFT passes, multiplies the
PSF/image spectra, normalizes inverse output, crops, and mixes
`(1-strength)*input + strength*filtered`. There is no built-in Vulkan FFT.
Fast-transform dimensions may differ from SciPy's implementation choice as long
as the discrete linear convolution and end tolerance match.

Channel-at-a-time overlap-save processing keeps one complex image plane live,
with two signal ping-pong buffers and immutable transformed-PSF channel views.
A per-prepared-recipe, two-key LRU reuses completed PSF spectra across frames;
frame-local signal scratch and image input are never retained by that cache.
Balanced tile scheduling preserves the complete `4 * radius` linear-convolution
extent. On eligible adapters, each fused axis replaces its whole log₂-stage
sequence with one 256-invocation workgroup Stockham dispatch. Axes through 1024
use a compact 16,384-byte shared-memory pipeline; axes through 2048 use the
32,768-byte pipeline. The compact pipeline's existing whole-line global-memory
branch remains valid above 1024, so a 16 KiB adapter can execute 2048 and larger
axes without the full shared allocation. Only invocation/shared-memory limits
below the compact requirement retain the original global-stage implementation.
Supported 4096 and 8192 axes default to two four-step dispatches: 64-factor
workgroup-shared sub-transforms per line, a cross twiddle, then complementary
small transforms. Workgroups hold 1024 complex values across eight or sixteen
independent sub-transforms, using all 256 lanes for two butterflies per stage.
Row I/O batches adjacent transforms and column I/O batches adjacent physical
columns; both transpose only their shared-memory I/O lanes for wider coalesced
global access. Complete tail batches preserve real-B's `N/2+1` columns. The two phases use opposite ping-pong planes,
so every axis finishes in its original source plane and the next multiply/crop
keeps its expected binding. Compact real-B setup finishes a hierarchical full
PSF in the opposite signal plane before compact copying, avoiding aliasing
between transposed phase-one reads and its temporary `signal_a` cache binding.
The existing graph barrier supplies the global phase
dependency without an additional frame submission. This changes FP32 association:
long-axis acceptance uses the `1e-5` diffusion differential, not old-arithmetic
hash parity, while independent recordings and cold/warm output must be exact.
`SPEKTRAFILM_DIFFUSION_HIERARCHICAL=0` restores the whole-line rollback. Other
larger power-of-two axes retain that same whole-line algorithm: identical
butterflies/twiddles and storage barriers between every stage, with no grid-wide
synchronization or nonportable approximation. Compact/full output through 1024,
including scalar and real-B processing, is bit-identical.
`SPEKTRAFILM_DIFFUSION_COMPACT=0` disables the compact variant for matched device
differentials, using the full shared pipeline where supported or global stages.
Scalar differentials cover 4096×256, 512×4096 and 8192×128 within `1e-5`;
packed/real-B coverage adds odd physical column tails and compact-PSF copying.
This is not an approximate, Gaussian or CPU fallback.

Global reflection uses original source coordinates, and overlap accumulation
uses a deterministic order. An allocation failure must not fall back to
separable approximations. Large custom kernels remain the main resource risk.

### Film and print development boundaries

The canonical tap `cmy_film` includes initial development, DIR redevelopment,
and grain. Its internal sequence is:

1. Normalize curves by channel minima and evaluate initial density.
2. Use density or `density_max-density` (positive film) as donor silver.
3. Project donor-to-receiver through the amount-scaled DIR matrix.
4. Gaussian/exponential-mixture blur the log-exposure correction when active.
5. Subtract the correction from log exposure and interpolate through the
   prepared pre-DIR corrected curves.
6. Apply the selected grain model and final density blur.

Printing converts film CMY through density/transmission and print sensitivity,
including filtered illuminants, exposure normalization, preflash and optional
native CMY LUT evaluation. Print exposure and black/white correction happen in
linear exposure; enlarger diffusion happens before print log conversion.
`enlarger.lens_blur` is inert in the active runtime and should remain so.

Print development uses the fitted/morphed CDF model, not the ordinary print
curve array. There is no paper DIR or paper grain.

### Stochastic semantics

Both grain branches are required:

- Single-density mode: apportioned sublayer repetitions, average, then final
  blur only for `grain.blur > 0.4`. Note that the Python single-layer helper's
  direct SciPy branch is independent of the runtime fast-stats setting.
- Default layered mode: three interpolated densities per channel, fractional
  per-sublayer density minima and areas, nine generation passes, optional
  per-sublayer dye blur, summed sublayers, RGB-independent lognormal
  microstructure, total density-min subtraction and final blur for any positive
  blur value. `grain_blur_dye_clouds_um` is used directly by the active code;
  do not invent a pixel-size conversion.

`poisson_binomial` and optional `gamma_beta` methods are preserved. The fast
Poisson/binomial algorithms use the reference thresholds and recurrences; full
SciPy-compatible distribution branches use inversion/PTRS/BTPE or corresponding
gamma/beta algorithms from a pinned reference description. Rejection loops may
not silently truncate or return clamped variates. A high watchdog limit must
produce an error, not bias the result.

A stateless high-quality counter RNG (Philox or Threefry) is keyed by effect,
frame seed, channel, sublayer, pixel and draw index. Box–Muller or an accurate
inverse normal replaces the current four-uniform surrogate. Streams are
reproducible independent of workgroup scheduling; no NumPy stream-identity
claim is made. Fast lognormal keeps the reference mean/std conversion, and glare
always uses that path.

The global-indexed stochastic pixel kernel defaults to 16×8 workgroups when its
limits permit, and selects 8×8 on baseline 64-invocation/8×8 adapters.
`SPEKTRAFILM_STOCHASTIC_WORKGROUP=8x8` is the launch-shape rollback. Odd-sized
frames and every stochastic effect remain bit-identical across 8×8, 16×4, 16×8,
8×16 and 16×16. Local-indexed numerical kernels are not reshaped because their
64-slot scratch arrays and lane mappings depend on the original launch size.

Print glare is one scalar lognormal field, Gaussian blurred, divided by 100,
and added as `field * illuminant_xyz` before XYZ→RGB. Film scans skip glare.

### Scanning order

After direct or native-PCHIP CMY→XYZ conversion and non-log black/white
correction, printing-only glare is applied. XYZ is whitepoint adapted and
converted to output RGB, then output gamut compression runs. Scanner lens blur
and unsharp operate on that linear, gamut-compressed RGB; optional CCTF encoding
is last. No implicit final clamp is added.

Negative-film scans skip the black/white XYZ correction. Positive-film scans may
depend on the earlier color-reference calibration, which is stateful recipe
math—not an image min/max reduction.

### Observability and compatibility

Existing public taps keep their precise meanings and all canonical injection/
collection combinations must be considered by the graph compiler. Raw/XYZ nodes
are optional test-only captures, not required frame-sized spectral buffers.
A capture is recorded before resource lifetime analysis so later aliases cannot
overwrite observed data. Production has no capture exports.

B0's compatibility graph may still upload `rgb_pre` because the old CPU
preprocess/bake remains intact there. Only B1+ strict execution gets the
`cpu_model_invocations = 0`, `source_domain = rgb_in` assertion. This prevents a
partial infrastructure port from masquerading as full reference execution.

Mobile RAW decoding and the outer camera invariant remain upstream of the film
simulation. RAW double-exposure denoise/add and bounded mobile AE have their own
GPU sub-graphs if the strict contract is extended there: per-capture denoise
statistics and 7×7 bilateral filtering, linear-light addition, tele crop, then
bounded mobile AE before core preprocessing. Camera JPEGs still skip denoise.
These outer stages are not used to relax the core Python fixture acceptance.

## Source-specific parity traps and table contracts

These details came out of the spectral/colour audit and are deliberately kept as
implementation requirements rather than assumptions for later cleanup:

- Characteristic-curve interpolation is linear with a right-biased interval
  search and endpoint handling, **not PCHIP**. The optional native spectral
  cubes are the parts that use sequential PCHIP slopes/Hermite evaluation.
- Film, DIR-corrected and print axes remain explicit arrays; DIR-corrected axes
  are not guaranteed to be uniformly spaced.
- Hanatos uses a 192×192×3 TC response (110,592 floats). Its immutable source is
  192×192×81 and its float16 quantization is significant. Setup generation and
  any input-gamut remap run on the GPU per this contract, even though reusing a
  host generator would be easier.
- Mitchell TC lookup is a reflected 16-tap two-dimensional lookup, distinct
  from the earlier coarse Vulkan LUT interpolation.
- The input reproduction locus must follow Python (65 samples through 700 nm
  plus closure); the current Rust 66-sample/705 nm variant must not silently be
  substituted.
- `poly4` and `poly4_warp_xy` are separate Hanatos surface variants. The latter
  is not covered by asserting that the current Rust direct `poly4` path passes.
- Unknown CCTF identifiers must fail rather than silently become identity.
  BT.2020 and all signed-power branch boundaries get targeted differential
  fixtures before sharing transfer code.
- Creative print morphing uses fitted speed layers, while black/white reference
  development uses original measured print curves. Do not combine those tables.
- Perceptual output gamut tables are 64×720 (`L × hue`). Enlarger/scanner native
  cube storage includes original samples, three slope arrays and cell min/max;
  it is prepared at the requested resolution on the GPU.
- Direct spectral evaluation and native enlarger/scanner LUT approximation are
  separate model configurations. Pass direct-vs-Python-direct and
  LUT-vs-Python-LUT independently; requiring direct and LUT output to be equal
  within `2e-4` would test the wrong contract.
- Monochrome normalization is a Rust extension. Validate it against the Rust
  reference and profile invariants rather than labelling it Python parity.

A uniform block carries dimensions, branches, matrices and scalar corrections;
large curves/spectra/cubes/C-max arrays use read-only storage bindings. A frame
bind group and a recipe bind group are sufficient in principle, but optional
extensions use separate layouts/placeholder descriptors so the largest possible
recipe does not consume every device's entire binding budget.

### B1 implementation sub-slices

To make the large B1 stage reviewable without weakening the final goal:

Initial completed slice (test-only pending a complete strict interface):
WGSL double-single arithmetic with required workgroup rounding checkpoints,
add/multiply/divide differential tests against f64, and characteristic-curve
interpolation against `interp_value`. It covers nonuniform axes, duplicate
intervals, endpoints, nonzero residual checks and Vulkan 1.1 SPIR-V generation.
Additional completed vertical slices:

- Initial development and pointwise DIR correction against normalized profiles,
  including negative, positive and inactive branches. Positive-film f32 table
  quantization has a measured component gate of `5e-5`.
- Fused 81-band CMY→XYZ integration with compensated sums for film and print
  scans, without full-frame spectral allocations. Null profile entries use the
  reference zero-transmission rule; NaN checks use IEEE-754 bit inspection
  because this driver's ordinary comparison folds under optimization.
- CMY→log XYZ→CAT02→linear RGB in one `ComputeGraph` submission. CPU oracles
  are evaluated separately, but no intermediate device result is read.
- Output `off` and ACES RGC paths, including reinhard knee behavior and
  achromatic/nonpositive edge cases.

Further completed vertical slices:

- Mallett forward exposure: input decode, saturation/contrast/brightness order,
  CAT02/output transforms and green-midgray normalization for encoded sRGB,
  graded sRGB and linear ProPhoto RGB.
- All eight core output CCTFs, including their threshold, signed-power, ROMM,
  BT.2020, V-Log, S-Log3 and RIMM-clip branches.
- GPU-resident Oklch C-max generation using 64 lightness × 720 hue cells and 18
  bisection passes. The table matches a CPU bisection within `1e-5`. Oklch
  passes with and without optional lightness compression: critically, C-max is
  looked up at the lightness-compressed value, not the original Oklab lightness.

The core primitives and additional module-specific suites feed a complete
unified simulation. Stage tests remain differential oracles; public execution
uses `UnifiedPreparedSimulation`, not these independent harnesses.

## Parallel B1 packages

Independent subagents implemented these additional packages:

- Oklrab: exact `L ↔ Lr` conversion, GPU 64×720 bisection table and periodic
  lookup, optional lightness and inverse reconstruction. Table max error below
  `4e-6`; output max error below `5e-5` for default and disabled lightness.
- CAM16-UCS: full viewing-context forward/inverse transforms, GPU 64×720 Cmax
  generation and output reconstruction for neutral, HDR, primary/secondary,
  gamut-corner, negative and near-achromatic pixels. Output and table-generation
  tests pass for default lightness and `None`.
- Hanatos: GPU 192×192×3 TC generation and forward TC→B recovery for bundled
  Portra sensitivity using an erf4 adaptation window and direct poly4 surface.
  All four window/surface switch combinations pass with TC max error below
  `1.7e-5`; final default ProPhoto and encoded-sRGB raw max errors are below
  `3.3e-6`.
- Hanatos IO remap: common and changed-sensitivity settings now generate the
  original TC, remap/resample it and recover raw on-device. Default active `xy`
  produces ΔTC `4.48` and forward Δraw `7.43`, so assertions cannot conceal a
  skipped remap. TC max error is below `3e-5`; forward errors are below `1e-5`.
  Oklch also builds its spectral-locus Cmax table with 18 GPU bisection passes.
  Remaining explicit exclusions are source-spectrum Gaussian blur,
  `poly4_warp_xy`, and custom `logiflex8` windows.

- JzAzBz: absolute XYZ×100, forward/inverse PQ, residual RGB matrix layouts,
  GPU bisection with the `0.002..0.18` lightness range and output Cmax lookup.
  Direct forward/inverse max errors are `6.4e-8` and `1.79e-7`; table max error
  is `8.6e-5`; output max error is `9.8e-5` with lightness and `4.2e-5` without.
- Device reductions: compensated sum and hierarchical maximum, including
  consumption of partial results in a subsequent GPU dispatch with no scalar
  host synchronization.

For composition, CAM16 currently consumes linear output RGB rather than the
existing output pass’s log-XYZ; its input stage must preserve RGB→XYZ before
UCS and XYZ→RGB afterward. JzAzBz uses a one-f32-per-pixel compensated-arithmetic
scratch binding in addition to recipe/frame resources. Both details are part of
the prepared-pipeline integration work, not reasons to bypass direct GPU math.

- Native scanner PCHIP: static spectral packs feed GPU cube/slope/cell generation
  plus sequential Hermite evaluation. N=4 and N=9 both pass scan-film and print
  modes with endpoint/out-of-domain clamps. Maximum observed cube, slope, cell
  and sample error is below `1e-6`, and setup/evaluation uses one submission.

- Native enlarger PCHIP: GPU construction of the Portra/Endura spectral cube,
  X/Y/Z slopes and local cell extrema, with nonzero midgray compensation, filter
  shifts and preflash. Sequential Hermite evaluation plus endpoint and exterior
  clamps matches `Simulator.process_between` with native LUT mode enabled. N=4
  and N=9 image max errors are below `3.4e-7`, with no intermediate host reads.

- Prepared negative-film scan: a crate-internal `PreparedReferenceSimulation`
  now composes Mallett exposure, log-film encoding, characteristic-curve
  development, fused 81-band XYZ transport and CAT02/output/CCTF conversion in
  five dependent dispatches and one frame submission. There are no intermediate
  host reads. ProPhoto-linear negative-scan input passes for both original sRGB
  and ProPhoto output encodings with max output error below `2.2e-7`. The slice
  explicitly rejects printing, Hanatos recovery, PCHIP scanner LUT, spatial and
  stochastic effects, output gamut compression and CPU preprocessing variants.

- Literal reference spatial filters: normalized FIR with whole-sample
  reflection, Young–van Vliet recurrences and exact edge initialization, and
  three-Gaussian exponential mixtures. Coefficient generation and horizontal /
  vertical intermediate buffers stay on-device. FIR/IIR/mixture/tiny-image
  comparisons pass with max error `1.42e-5`. The initial implementation uses
  per-line serial recursion for correctness rather than a parallel approximation
  and rejects non-default truncations (`truncate != 3`).

- Full printing composition: CMY_FILM → LOG_E_PRINT → CMY_PRINT → RGB_OUT uses
  native enlarger and scanner PCHIP cube/slope/cell tables, GPU filter/exposure /
  preflash and fitted/morphed print-curve evaluation. All 11 dispatches share one
  frame submission with no intermediate readbacks. Default fitted, default
  active-morph and nontrivial exhaustion cases stay below `2.1e-6`, including
  physical endpoints and exterior CMY samples. Other stocks/direct-spectral
  paths, output perceptual compression, scanner B/W correction and
  spatial/stochastic stages remain explicitly rejected.

- Halation and DIR: raw highlight maxima and curve constants stay on-device;
  per-channel scatter/tails, same-source normalized bounce accumulation and both
  renormalization modes match with error below `2.7e-6`. DIR uses true initial
  development, donor silver, log-exposure inhibition, filter correction and
  corrected-curve redevelopment; negative max error is `6.3e-7`, positive is
  `1.6e-5`. Inactive and zero-effect paths remain identity and reject no valid
  `boost_ev` configuration.

- Reflected full-PSF diffusion: GPU exponential core/halo/bloom PSFs, all four
  families, intensity/size controls and warmth redistribution use discrete grid
  normalization and reflected Stockham FFT convolution. Exact balanced overlap-
  save tiles stream RGB through one complex plane with two signal workspaces
  and a bounded, per-recipe two-key transformed-PSF cache. Eligible axes through 2048 use bit-identical
  fused workgroup Stockham; oversized axes or insufficient device limits retain
  global Stockham. Dimensions and memory requirements are preflighted and return
  Unsupported rather than spill to CPU or silently truncate the PSF. All 21
  public Python fixtures remain within `2e-4`, with worst error `6.632418075e-5`.

- Stochastic grain/glare: single-density repetition averaging, nine-pass layered
  grain, RGB-independent microstructure and filtered scalar XYZ glare use a
  Philox4x32-10 counter stream, open-interval uniforms and Box–Muller normals.
  Exact fast Poisson/binomial branches, dye-cloud thresholds, density fractions,
  independence, determinism and distribution moments/histograms pass. Print
  glare adds its blurred scalar field as amount / 100 × illuminant XYZ; film scans
  bypass glare. `gamma_beta`, unknown distributions and full SciPy
  `use_fast_stats=false` are now supplied by the independent full-statistics
  package: legacy Poisson PTRS, inversion/BTPE binomial and gamma-beta sampling.
  Its counter stream is distribution-equivalent, not NumPy-stream-identical,
  and explicit domain/watchdog failures never produce capped samples.
- Preprocess: device preview geometry, CCTF-luminance preparation and all seven
  metering paths use deterministic reductions/radix selection, including median
  and region fallbacks. Original-RGB exposure, exact crop geometry and nearest/
  cubic rescale run without intermediate statistics readback; AE errors stay
  below `6e-7`, and crop/rescale output errors stay below `1.4e-5`.
- Hanatos extras: source-spectrum blur precedes TC contraction;
  `poly4_warp_xy` goes through the active radial Mobius xy warp; `logiflex8`
  implements sparse locked logistics, compensation and normalization. All are
  implemented rather than mapped to erf4. Combined active variants pass with TC
  error below `2.5e-5` and forward error below `1.2e-4`.

The parent package also adds compensated device reductions and per-graph
execution reports covering submissions, operations, dispatches and copies.

## Production validation and remaining limits

The preprocessing and full-statistics slices are connected to the unified frame
and public backend. Original-frame AE/crop/cubic-rescale/full simulation passes
at `5.146258681e-6`. Both `use_fast_stats` settings execute their intended
models on-device. All 21 checked-in Python fixtures pass the unified engine,
with worst error `6.632418075e-5`; the seeded full-effects frame uses 215
dispatches in one submission and one final readback. Independent advanced
Hanatos variants do not imply support until their unified validation is present;
output and full statistics are wired and measured below. No CPU model
fallback is substituted for an unsupported strict-GPU branch.



### Measured acceptance results

- On klimt (Xiaomi 15T Pro, unified-memory Mali), the exact ARM64 mobile harness
  with the seeded 1020×680 full-effects DNG recipe reduced warm simulation from
  **571.5/575.5 ms to 459.5/462.0 ms** using compact FFT dispatches. The camera
  diffusion interval reduced from **211.6/212.0 ms to 102.4/102.1 ms**.
  Selecting 16×8 stochastic workgroups then measured **448.0/449.0 ms** warm
  simulation, approximately 22% below the original baseline. Every matched
  output retained SHA-256
  `35618c39149e710203b62cfd19cd91b59a97aaf60e4c12dfbd9d1687062329d2`.
  Device-local allocation was neutral on this unified-memory device and retains
  its explicit rollback; the host-discrete-GPU result is not claimed as mobile
  evidence. On garnet (Adreno 710), the same matched rollback/optimized protocol
  reduced warm simulation from **4117.0/4076.5 ms to 2916.0/2942.5 ms** (about
  29%), with diffusion reducing from approximately 2.1 s to 1.16 s and film
  development from 1.49 s to 1.27 s. Every output retained SHA-256
  `e8ae054660fa69838f5e5585d9fb91963.6fc70e352c93cf8274c86a1a81d003`.
  Adreno 16×8 and 16×16 stochastic launches were effectively tied; 16×4 and
  8×16 regressed. The common 16×8 default therefore is not a Mali-only
  assumption. The same default also completed the strict effects benchmark on
  NVIDIA RTX 3060. Selection uses extents and Vulkan limits, never vendor names.
- All **21/21 checked-in Python fixtures pass through public `simulate_gpu`**
  with no fallback. Worst error is `6.632418075e-5`, below `2e-4`.
- Original-frame AE/crop/cubic-rescale/full simulation composes in one frame
  submission with error `5.146258681e-6`.
- Oklrab scan/print errors are below `9.82e-6`; JzAzBz errors are below
  `6.73e-7`. These join the previously validated off, ACES RGC, Oklch and
  CAM16-UCS families with GPU-built CMax tables.
- A 256×192 default frame passes both statistics modes. Mean absolute error
  against the Rust reference is approximately `1.7e-3` at the independent-noise
  level, while CPU/GPU image averages differ by approximately `1.4e-5`.
  A 512×384 density-tap moment check keeps every fast/full channel mean within
  `0.00070`. Controlled stochastic-free and deterministic-glare cases remain
  within `3.6e-5` after illuminant normalization was validated.
- Sampler validation precedes filtering; four device status words are packed
  beside the selected final tap in the sole final readback. A rejected sample
  cannot be hidden by a later logarithmic or spectral stage.
- Legacy Poisson rates are explicitly limited to `16_777_215`, the FP32
  exact-integer domain shared with binomial continuation. Saturation-scaled
  particle counts above that domain produce an explicit error. Small-probability
  legacy binomial inversion uses a device `log1p(-p)` series; production-scale
  PMFs, moments and high-rate cases pass without changing the sampler.
  `use_fast_stats=false` selects this legacy Poisson/binomial model. Gamma-beta
  sampling also has an independent distribution suite, but current
  `RuntimePhotoParams::GrainParams` has no method selector exposing that mode.
- Full workspace Rust tests, Vulkan 1.1/SPIR-V 1.3 compile checks, crate-local
  clippy `-D warnings`, `cargo fmt --check`, `git diff --check`, and Android host
  tests pass. The standalone live-look bake/cache tests also pass and remain a
  separate API from saved-frame simulation.

### Device scanner black/white calibration

Negative-paper printing supports black-only, white-only and combined correction
in either direct or native-PCHIP enlarger/scanner configurations. Setup first
reproduces `PrintingStage`'s two explicit 1×1 log-raw references through the
**direct** enlarger, even when the frame itself uses the native enlarger LUT.
(The reference service's no-explicit-reference fallback remains two zero RGB
samples.) Original measured paper curves, rather than fitted/morphed frame
curves, develop those references with gamma 1. The existing compensated 81-band
spectrum kernel integrates their print-viewing XYZ response. A final setup
dispatch decodes the encoded sRGB levels on-device and packs `y_black`,
`y_white`, `m`, `q`, the midgray/density interpolation values and the print
exposure correction into 16 floats. No setup scalar or image is read by the
host.

The frame graph applies the exposure scalar once between enlarger exposure and
print diffusion, then performs log-XYZ exponentiation plus the clipped `m*y+q`
XYZ correction before printing glare, CAT02 and the existing output transforms.
Negative-film scans skip all calibration work and are bit-identical to the same
recipe with both flags disabled. The corrected 64×48 all-effects path retains
one frame submission/final status-image readback and bit-identical cold/warm
prepared-cache execution. Deterministic direct/native CPU differentials remain
below `2e-6`; stochastic CPU/GPU streams retain their documented independent,
distribution-equivalent comparison rules rather than a pixel-identity claim.

Positive-film scans use maximum measured film density as black and zero density
as white. Their two references are integrated in the existing setup graph;
the device pack applies the inverted positive-curve film exposure correction
before log exposure and the `m*y+q` XYZ correction after scanning. All three
black/white flag combinations match scalar reference output in direct and native
LUT modes (worst `max_abs = 5.14e-6`). UV/IR normalized sensitivity likewise
matches the scalar path for Mallett (`5.61e-6`) and Hanatos (`2.76e-6`). A fresh
Mali process with correlated call markers and complete JSON responses produced
non-black UV/IR and positive-calibration images on GPU, rejected a legacy CPU
request without an output file, and kept the ordinary 2048×1536 baseline JPEG
byte-identical (SHA-256 `02638e9a…8d8c84b`).

Print glare uses a dedicated `print_glare.wgsl` compute pipeline rather than the
combined grain/statistics dispatcher. Its bindings, workgroup shape, scalar
Philox log-normal field, blur ordering, XYZ add and nonfinite diagnostics are
bitwise-differential-tested against the original operations. This avoids a Mali
queue fault in the combined pipeline without disabling glare, reducing image
quality or moving any stage to the CPU.

### Preparation specialization and measured Mali result

Unused Hanatos and alternate output kernels are initialized on their first actual
use; a recipe does not compile the other colour-science branches. The fast
stochastic shader likewise omits the full legacy statistical library, while the
full_statistics case still builds it. The fast-only declarations for the
unselectable legacy branches return non-finite values so an invalid request
surfaces through existing device status rather than creating a fake sample.
The lazy-selection and fast/full execution tests cover both directions.

A matched Mali 64×48 cold preparation trace improved from **8.308 s to 3.978 s**
after the two specialization changes, with byte-identical before/after JPEGs and
noise-equivalent warm output (about 30–35 ms in this trace). At 2048×1536 the
remaining measured hotspots were 3.72 s reflected FFT diffusion and 0.78 s grain
in a 5.15 s warm simulation. An attempted standalone-multiply fusion was
rejected after slower same-device repeats, so the original FFT arithmetic and
operation sequence remain in the installed build.

### Transformed-PSF reuse and measured Mali result

A bounded two-key LRU now retains complete camera/enlarger PSF spectra within
each prepared device/recipe entry. A hit skips three channel constructions and
their forward transforms without changing the frame's multiply/inverse/crop
operations. The lock is held through frame completion, failed executions clear
partial entries, and all three channel descriptors share one backing allocation.
Unit tests prove a hit on new input is bit-identical to a fresh build, exercise
the two-key LRU bound, and check seeded full-effects repeatability with fewer
second-frame operations.

Three same-device 2048×1536 before/after processes measured median full
`simulateMs` at **5142 → 4582 ms (10.9% less)** and median sole-submit
`submit+read` at **4863 → 4324 ms (11.1% less)** on the repeated frame. A final
timestamped pair measured camera diffusion at **3755.474 ms** while building the
PSF and **3261.810 ms** on the hit. Every cold/warm JPEG at both 2048×1536 and
64×48 was byte-identical to the pre-change output and non-black, with no CPU
fallback or additional frame submission/readback. Cold preparation remained
highly variable, so these results claim a saved-frame improvement, not a general
cold-start improvement.

### Remaining explicit exclusions

- `U-INJECT`: custom tap injection. Original input and all collection taps are
  supported; injected intermediate frames are not silently reinterpreted.
- Negative-paper and positive-film scanned black/white calibration are
  implemented on-device; negative-film scans preserve the reference service's
  identity no-op. Calibrated positive-paper printing remains unsupported and is
  rejected before profile/scalar buffer allocation. UV/IR filtering is connected
  to both unified spectral recovery paths.
- `U-HANATOS-BLUR`, `U-HANATOS-WINDOW`, `U-HANATOS-SURFACE`: source-spectrum
  Gaussian blur, custom `logiflex8` windows and `poly4_warp_xy` have independent
  differential implementations, but are not yet selected by unified setup.
  Their presence as test-only kernels does not make them production-supported.
- Preview substitution/debug LUT remapping and oversized FFT/device workspaces
  remain explicit errors where applicable.

### Independent suite notes

The project-local Python 3.13 environment reports **839 passed / 5 failed**
across the complete Python suite. The five failures are outside the changed GPU
files and predate this integration: one stale GrainParams attribute assertion,
one GUI fake-layout signature mismatch, and three saved regression-baseline
mismatches that persist after Numba cache clearing. No baseline was regenerated
and no unrelated Python test was changed.
