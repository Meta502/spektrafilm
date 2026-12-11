# spektrafilm — Rust port

This directory contains a Rust port of the **core runtime** of spektrafilm:
the linear-in / linear-out physical pipeline that turns a scene-referred RGB
image into a simulated negative, print, and scan.  It ships as a native library,
a small command-line tool, and a GPUI desktop GUI; the Python package remains
the reference implementation.

```
rust/
├── crates/spektrafilm       # library: profiles, params, colour, model, runtime, image I/O
├── crates/spektrafilm-cli   # `spektrafilm` command
├── crates/spektrafilm-gpu   # direct Vulkan 1.1 compute backend with CPU fallback
├── crates/spektrafilm-gui   # GPUI desktop GUI
├── tests/fixtures           # deterministic parity fixtures generated from Python
└── tools/
    ├── gen_data.py          # regenerate embedded colour science / data-pack tables
    └── gen_parity.py        # regenerate parity fixtures from the Python runtime
```

## What is ported

The full runtime pipeline is ported, including:

- profile JSON loading and validation, including legacy keys and `null` values
- Hanatos 2025 spectral upsampling (with the 192×192×81 spectra LUT, window
  and surface adaptation, and input gamut compression)
- Mallett 2019 input recovery (legacy ART path)
- spectral sensitivity, film exposure, density curves, DIR couplers, grain
  (single- and multi-layer), halation/scatter, diffusion filters, highlight
  boost, glare, print exposure balancing, preflash, print density-curve morph,
  black/white correction, scanner model, unsharp mask, CCTF encodings, and
  input/output gamut compression (`xy`, `oklch`, `aces_rgc`, `oklrab`,
  `jzazbz`, `cam16ucs`)
- direct camera RAW import (DNG, CR2, CR3, NEF, ARW, RAF, ORF, RW2, ...)
  through the system LibRaw runtime, decoded to linear ProPhoto RGB

The desktop GUI is ported in `crates/spektrafilm-gui` (GPUI).  It covers the
same viewer/parameter workflow as `spektrafilm_gui`, including the Python GUI's
`gui_default_state.json` format.  The LUT bundle creator
(`spektrafilm_lut_creator`) is **not** part of this port.

## Build and test

```bash
cd rust
cargo build --release

# Core runtime (no desktop libraries required)
cargo test -p spektrafilm -p spektrafilm-cli

# Vulkan 1.1 backend (GPU tests skip themselves when no adapter is available)
cargo test -p spektrafilm-gpu

# GUI state/parameter tests (requires the desktop libraries below)
cargo test -p spektrafilm-gui
```

The release binaries are `target/release/spektrafilm` (CLI) and
`target/release/spektrafilm-gui` (GUI).

On Linux the GUI needs the usual GPUI desktop libraries: X11 or Wayland,
`libxkbcommon` (including the X11 backend), fontconfig, freetype, and a Vulkan
or GLES driver.  On Fedora, for example:

```bash
sudo dnf install libxkbcommon-devel libxkbcommon-x11-devel fontconfig-devel freetype-devel
```

The GUI build script also detects a runtime-only `libxkbcommon-x11.so.0` and
exposes it to the linker, so a missing `-devel` symlink does not block the build.

Run the GUI with the optimized (non-LTO) profile:

```bash
cargo run -p spektrafilm-gui --profile gui
```

or build the binary:

```bash
cargo build -p spektrafilm-gui --profile gui
./target/gui/spektrafilm-gui
```

The plain `dev` profile runs the simulation unoptimized, so expect previews to
be much slower.  GPUI is a large dependency tree.  The workspace dev/test profiles keep
dependency debug info out of the link, which keeps the GUI binary and the
linker's memory use manageable.  The first GUI build still compiles a lot of
crates; avoid running several cargo builds at once on a small machine.

Minimal library usage:

```rust
use spektrafilm::{init_params, simulate, RgbImage};

let mut params = init_params("kodak_portra_400", "kodak_portra_endura")?;
params.debug.deactivate_spatial_effects = true;      // optional fast path
params.debug.deactivate_stochastic_effects = true;
let image = RgbImage::filled(16, 16, [0.184, 0.184, 0.184]);
let out = simulate(&image, &params)?;
# Ok::<(), spektrafilm::Error>(())
```

## CLI

```bash
spektrafilm INPUT OUTPUT [options]

spektrafilm photo.tif render.tif \
  --film kodak_portra_400 \
  --print kodak_portra_endura \
  --input-color-space "ProPhoto RGB" \
  --output-color-space sRGB \
  --bit-depth 16

spektrafilm --list-profiles
```

Profiles are bundled in the binary.  Any profile JSON built for the Python
package can be used directly:

```bash
spektrafilm photo.tif render.tif \
  --film-file ./my_film.json \
  --print-file ./my_paper.json

spektrafilm photo.tif render.tif \
  --profiles-dir ./my_profile_pack \
  --film my_film --print my_paper
```

Run `spektrafilm --help` for the complete option list.

### RAW import

The CLI and GUI can read camera RAW files directly through the system LibRaw
runtime.  LibRaw is loaded dynamically with `libloading`, so the Rust build has
no LibRaw headers or link-time dependency; the runtime looks for
`libraw.so.23` / `libraw.dylib` / `libraw.dll`.

```bash
spektrafilm photo.dng render.tif \
  --film kodak_portra_400 --print kodak_portra_endura

spektrafilm photo.cr2 render.tif --raw-white-balance daylight
```

RAW files are decoded to **linear ProPhoto RGB** with AHD demosaicing and
as-shot white balance by default.  The CLI forces the input colour space to
ProPhoto and disables CCTF decoding; `--raw-white-balance` accepts `as_shot`
or `daylight`.  Because camera files are large, the CLI uses the bounded-memory
tiled engine by default for RAW input; pass `--full-frame` to force the
full-frame reference path.

In the GUI, the **Import Raw** panel uses the same loader and exposes the
white-balance mode.  Selecting a RAW file through **Import RGB** also works.

Current limitations: only as-shot and daylight white balance are implemented;
custom temperature/tint and lens correction are not yet ported.  LibRaw returns
the full sensor dimensions rather than applying the DNG default crop, and its
demosaic/exposure response differs from the Python `rawpy` path.  Install
LibRaw at runtime, or convert RAW files to TIFF/EXR if it is unavailable.

## GUI

`spektrafilm-gui` is a native GPUI application and does not require Python,
napari, Qt, or NumPy.  Its sidebar mirrors the Python GUI:

- **MAIN** — image import, crop/upscale, input colour space, camera, film and
  paper profiles, exposure, enlarger, scanner, output.
- **FILM** — halation, DIR couplers, grain, camera diffusion.
- **PRINT** — chemistry, glare, preflash, enlarger diffusion.
- **ADVANCED** — spectral upsampling, input/output gamut compression, tune,
  experimental channel swaps.
- **CONFIG** — state persistence and display settings.

The viewer supports fit/100/200/400% zoom, rotation, a neutral 18% canvas, a
white preview border, preview and full-resolution scans, and image export.  Film
and paper selection performs the same profile-default sync as the Python GUI.

### Full-resolution output

- **PREVIEW** is limited by `preview max size` (640 px by default).
- **FULL SCAN** processes the loaded source image at full resolution.
- **SAVE** writes the last completed output.

To export full resolution:

1. Set `crop` off and `upscale factor` to `1.0` if you want the original dimensions.
2. Click **FULL SCAN** and wait for `Full scan completed: W x H`.
3. Click **SAVE**. Use TIFF or EXR for 16-bit output; PNG/JPEG are 8-bit.

With `auto preview` enabled, a later parameter change replaces the displayed
output with a preview-sized result.  Either disable auto preview while
finishing, or run **FULL SCAN** again immediately before **SAVE**.  The save
status tells you whether the file was preview-sized or full-resolution.

State files are interchangeable with the Python GUI: the same flat
`input_image` / `special` / `simulation` / `display` sections, legacy aliases,
and nested section values are accepted.  The startup file is read from the
first existing candidate:

- `$XDG_CONFIG_HOME/spektrafilm/gui_default_state.json`
- `$XDG_CONFIG_HOME/gui_default_state.json`
- `~/.config/spektrafilm/gui_default_state.json`
- `~/.config/gui_default_state.json`
- `~/.config/python/gui_default_state.json` and `~/.config/napari/gui_default_state.json`
  (fallbacks for Qt's `QStandardPaths.AppConfigLocation`)

`gui_default_state.json` can also be loaded and saved explicitly from the
CONFIG tab.

External profile packs are available from the GUI as well:

```bash
spektrafilm-gui --profiles-dir ./my_profile_pack
spektrafilm-gui --film-file ./my_film.json --print-file ./my_paper.json
```

Profiles passed this way are added to the film/paper dropdowns; selecting one
runs the same loader as the Python-era data packs.

## Performance

The simulation is CPU-bound and uses `rayon` to spread independent work across
all available cores:

- per-pixel colour transforms, CCTF encoding, gamut compression, and 2-D/3-D
  LUT interpolation;
- grain layers (streamed one density plane at a time instead of materializing a
  nine-value struct per pixel);
- Gaussian/FIR/IIR filter rows and columns, plus halation channel work; and
- viewer raster and export conversion.

Colour-space matrices, CAM16 contexts, and gamut-compression tables are built
once per image instead of once per pixel.  These changes are arithmetic-order
preserving for deterministic output, and the Python parity fixtures still pass.
The deterministic pipeline is roughly 4× faster on a 12-core machine; exact
timings depend on image size, stock, and enabled spatial effects.

`FULL SCAN` is still a full simulation.  Very large images take proportionally
longer, and peak memory grows with resolution because the pipeline holds
floating-point intermediates.  Use `PREVIEW` while tuning and reserve
`FULL SCAN` for the final export.

## Tiled execution

The full-frame pipeline remains the reference implementation.  For mobile and
memory-constrained callers, the library also exposes an opt-in tiled engine:

```rust
use spektrafilm::tiled::{Precision, TiledOptions};
use spektrafilm::simulate_tiled_storage;

let options = TiledOptions::default()
    .with_precision(Precision::F32)
    .with_tile_size(384)
    .with_workers(6); // bounds peak memory on phones

let storage = simulate_tiled_storage(image, &params, &options)?; // owned RgbImage
```

`simulate_tiled_storage` returns the full-frame f32/f64 `RgbStorage` directly;
`simulate_tiled` and `simulate_tiled_owned` convert back to `RgbImage`.  Use
`RgbStorage::as_f32()` / `into_f32()` for a mobile FFI boundary.

How it works:

- auto-exposure, crop, and rescale are still global pre-passes;
- pointwise stages run on independent 2-D tiles;
- spatial stages run on the tile plus a halo computed from the active halation,
  DIR-coupler, diffusion, grain, glare, and scanner parameters;
- input and output storage are separate, so a tile's halo never reads another
  tile's already-written output;
- each tile gets a deterministic seed offset for grain and glare.

Current constraints:

- enlarger and scanner LUTs are required;
- `halation.boost_ev` must be `0` (its maximum is a full-frame statistic);
- grain/glare patterns are tile-local rather than the full-frame sequential
  stream; distributions are unchanged.

Tiled output is intended to be tolerance-compatible rather than bit-identical
when spatial effects are active.  On the 12-core development machine:

| Case | Time | Peak RSS |
|---|---:|---:|
| 12 MP, pointwise, 384 px tiles | ~2.8 s | ~1.1 GB |
| 12 MP, spatial, all workers | ~13.0 s | ~1.9 GB |
| 12 MP, spatial, 6 workers | ~14.7 s | ~1.0 GB |
| 24 MP, spatial, all workers | ~37.8 s | ~2.8 GB |
| 24 MP, spatial, 6 workers | ~43.3 s | ~2.0 GB |

Spatial tiled output stays within roughly `1.5e-4` of the full-frame path on
the test images.  The tiled engine is primarily a memory/pageability tool; on
desktop, the full-frame path may still be faster for small images.

## GPU execution (direct Vulkan 1.1)

`crates/spektrafilm-gpu` uses `ash` to create a Vulkan 1.1 compute device and
queue directly. Naga compiles its WGSL kernels to SPIR-V 1.3; the pointwise and
full-effects paths do not create a `wgpu` instance or device. Shader parameters
are supplied through WGSL uniform/storage bindings, and intermediate images
stay in Vulkan buffers. The same code supports Vulkan 1.1 on desktop and mobile
compute devices. No camera preview or swapchain device is shared with it.

Saved-frame simulation uses a **unified device-resident stage graph**, not a
CPU-baked segment LUT. Original-frame metering/auto-exposure, crop/rescale,
spectral transforms and table construction, development, spatial filtering,
stochastic models, printing, scanning and output conversion all execute in
compute shaders. Each frame has one input upload and one final selected-tap
readback. Packed-capable execution uses one simulation submission; constrained
phase execution reports its actual coarse-phase submissions. Intermediate images
and statistics stay in Vulkan buffers, and no CPU model stage runs inside strict
GPU simulation.

The implementation uses exact reference filters, camera/enlarger reflected FFT
diffusion, halation/DIR, single/layered grain, and native enlarger/scanner
PCHIP evaluation. Both fast statistics and the legacy `use_fast_stats=false`
Poisson PTRS and inversion/BTPE binomial branches are implemented. Philox RNG
is deterministic and distribution-equivalent, not NumPy-stream-identical. All
six output-compression families are connected: off, ACES RGC, Oklch, Oklrab,
JzAzBz and CAM16-UCS, with device-built CMax tables.

Immutable saved-frame preparation is retained in a bounded one-entry cache keyed
by the complete effective recipe and device context; cold and warm execution are
bit-identical. Per-frame input, metering, stochastic output, diagnostics and
signal workspaces are not cached. Debug-only per-stage Vulkan timestamps can be
enabled with `SPEKTRAFILM_GPU_TIMESTAMPS=1` and traced with
`SPEKTRAFILM_GPU_TRACE=1`; normal execution creates no timestamp query objects.

Sampler status is packed beside the selected final tap in the same final readback,
so domain/watchdog failures cannot be hidden by later log or spectral stages.
Saturation-scaled counts beyond the FP32 exact-integer limit `16_777_215`
return an explicit error rather than an approximate sample.

The full-frame CPU and tiled paths remain independent reference backends.
Unsupported unified configurations fail explicitly in strict GPU mode; they
are never replaced with an approximate GPU effect or a hidden CPU stage.

```rust
use spektrafilm::init_params;
use spektrafilm_gpu::{simulate_with_backend, Backend, GpuOptions};

let params = init_params("kodak_portra_400", "kodak_portra_endura")?;
let options = GpuOptions {
    backend: Backend::Auto,
    effects: true,
    ..GpuOptions::default()
};
let (image, used) = simulate_with_backend(&input, &params, &options)?;
println!("rendered with {used:?}");
```

Callers that already have preprocessed f32 storage (for example a mobile
camera pipeline) can bake once with `bake_pointwise` and reuse the resulting
`BakedLut` with `GpuContext::apply_lut` for each frame. This is the separate
preview/viewfinder cache, not the saved-frame simulation path. The caller is
then responsible for applying auto-exposure, crop and rescale before the GPU
pass.

The example binary is a convenient end-to-end check:

```bash
cargo run --release -p spektrafilm-gpu --example render -- input.tif output.tif
cargo run --release -p spektrafilm-gpu --example render -- input.tif output.tif --lut 33
cargo run --release -p spektrafilm-gpu --example render -- input.tif out.tif --full --gpu
cargo run --release -p spektrafilm-gpu --example render -- input.tif out.tif --gpu --diffusion 0.5
cargo run --release -p spektrafilm-gpu --example render -- input.tif output.tif --cpu
```

Backend selection:

- `Backend::Auto` uses the unified GPU graph for supported configurations when
  an adapter exists, with the configured CPU fallback on failure.
- `Backend::Gpu` requires the GPU; set `fallback_to_cpu` to recover from an
  initialisation or execution failure. Disable it for strict execution errors.
- `Backend::Cpu` always uses the full-frame CPU pipeline.
- `GpuOptions::effects = false` forces spatial/stochastic runs to the CPU
  reference while keeping deterministic pointwise GPU simulation available.
- Software adapters such as lavapipe or SwiftShader are rejected by default;
  the native `rayon` path is faster than software Vulkan.  Set
  `allow_software_adapter` to override.

A run is pointwise when `debug.deactivate_spatial_effects` and
`debug.deactivate_stochastic_effects` are both set (for example via
`debug.lut_mode`). Both pointwise and full-effects runs use the same unified
GPU engine; the former simply records fewer stages. Other runs use that engine
when enabled, otherwise the CPU or tiled reference.

Validation uses deterministic Python fixtures and differential Rust oracles.
All 21 checked-in Python cases meet `max_abs <= 2e-4` through public
`simulate_gpu`; the worst measured fixture error is `6.632418075e-5`. Original-frame
auto-exposure, crop, cubic rescale and full simulation compose in the same
submission with measured error `5.146258681e-6`. A seeded full-effects frame
runs its dependent simulation stages in one submission with one final readback.
These are correctness measurements, not megapixel throughput claims.

FFT diffusion uses exact balanced overlap-save tiles, channel streaming, two
signal ping-pong planes and one immutable PSF cache. Eligible power-of-two axes
through 2048 use a device-gated fused workgroup Stockham kernel. Supported 4096
and 8192 axes default to a two-dispatch four-step FFT using 64-element/64-or-128-
element shared sub-transforms, 1024-value workgroups with coalesced transform/column
I/O, and the existing graph barrier between phases.
`SPEKTRAFILM_DIFFUSION_HIERARCHICAL=0` restores the previous single-dispatch
whole-line global path. Other oversized axes use that 256-thread global-memory
Stockham implementation with storage barriers, preserving every butterfly and
twiddle while replacing each stage sequence with one dispatch. Insufficient workgroup limits
retain the original global-stage path with bit-identical output.
Descriptor-limited scalar plans use that exact global-stage implementation and
coarse production phases by default and can isolate every constrained operation
in its own fenced span while leaving packed high-capability execution unchanged.
`SPEKTRAFILM_DIFFUSION_GLOBAL_STAGES=1`
forces global stages for matched differentials; `SPEKTRAFILM_GPU_PHASED=0|1`
explicitly selects single-submission or phase-owned frame execution. Both modes
keep one final readback and no intermediate image/statistics readback. Scoped filter
and FFT scratch is reused across completed
graph stages. `GpuOptions::max_live_bytes` defaults to 3 GiB and rejects the next
allocation before live mapped buffers exceed that cap. Excessive dimensions,
memory requirements or unsupported numerical domains return `Unsupported`; work
is never spilled into a CPU image operation. Measured timing and memory results
are in `crates/spektrafilm-gpu/BENCHMARK_VULKAN.md`. Owned entry points avoid
an extra input clone. See
`crates/spektrafilm-gpu/REFERENCE_GPU.md` for the precise support tracker,
including calibrated scanner reference frames, UV/IR sensitivity filtering,
and any Hanatos variants not yet connected to unified execution.

The `execution` module provides deterministic, allocation-free execution planning:
typed photographic stage contracts, absolute-origin odd-tail tiling, checked
device/resource limits, named cross-epoch producers and consumers, owner-level
resource certificates, and explicit exclusions for measurements the ledger cannot
cover. Independent violations are collected rather than discarded behind the
first error, with exact per-axis device-limit diagnostics. Unsupported reduction modes, recurrences, global transforms,
stage names, and model revisions fail explicitly rather than receiving an
unvalidated plan. Contracts include precision/preparation lifetimes and absolute
effect/channel/sublayer/seed RNG identity. `DeviceFacts::from_context` mirrors
the selected Vulkan limits. The planning layer does not alter Reference output,
choose a profile, or promise mobile throughput; its certificates are predictions
that must be reconciled with actual allocation requirements and physical-device
acceptance before execution.

The explicitly experimental **MobileBalanced rev1** path consumes those plans
through `simulate_mobile_balanced_gpu_owned`, never as an implicit fallback.
Its current support is narrowly scoped to one or two same-format ordinary
negatives: sRGB JPEG+JPEG or LibRaw DNG+DNG (as-shot white balance, selected
demosaic, linear ProPhoto RGB and no denoise), including the corresponding
single-exposure requests, on either Portra 400 / Portra Endura negative printing
or Ektachrome 100 / Supra Endura positive-film scanning, with Mallett recovery,
direct physical print/scan and output stages as applicable, optional bounded
single-layer grain, fitted normalized halation, fitted camera/enlarger
diffusion, and print glare on negative printing. Positive scanning omits the
print stage and uses the film's spectral
tables and viewing illuminant directly; it cannot double-invert through paper.
Print glare is a dedicated stochastic XYZ stage between the print scan and the
output transform: the Reference Philox field, a bounded separable reflected FIR
blur (zero blur is an exact identity; the Reference IIR branch at sigma 3 is
rejected) and the normalized scan-illuminant addition, with no extra full-frame
allocation.
Halation executes between linear film exposure and nonlinear development through
bounded, full-resolution paired Gaussian components. Camera and enlarger diffusion
use an exact 5×5 full-resolution residual plus energy-normalized fitted levels at
decimations 4, 16, 64 and 256 before the corresponding nonlinear curves; supported
families are Glimmerglass, Black Pro-Mist, Pro-Mist and CineBloom. No FFT or coarse
image-only substitution is used. JPEG pairs are sRGB-linearized individually and
both pairs are summed in linear light before crop, metering or film; mixed formats
and mismatched dimensions are rejected. Other stocks, layered grain, unapproved
spatial/global transforms, scanner calibration, alternate output gamuts, non-DNG camera RAW, and TIFF are
unsupported rather than silently re-executed
in Reference or CPU. DNG ingestion has a separately reported 512 MiB raw-decode ceiling and
retires LibRaw's decoder state before final RGB allocation; it never changes to
reduced-size demosaic or row streaming implicitly. The Balanced execution and
staged-output budget remains 256 MiB. Native stage
LUT hints lower to these direct operators; Live look and its baked pointwise
LUT are never reused. Balanced prewarm currently rejects explicitly. Adapter
admission is model-independent: any non-software Vulkan 1.1 device that satisfies
the generic plan's workgroup, storage and resource checks may execute. Garnet and
Klimt are validation targets, not an allowlist, and untested devices receive no
physical-validation claim.

The execution shell binds a plan to a context plus validity epoch, preflights
its resource certificate against actual aligned Vulkan allocations, retained
f64 input, bounded host conversion scratch, and packed/RGB8 output ownership,
and returns packed RGB plus per-channel coverage/non-finite evidence. Production performs
no intermediate image/statistics readback. A worker performs development under
a ten-second finite wait. Timeout or device loss poisons the epoch without
returning output or freeing in-flight state on the waiting thread; a later
explicit request may use a new logical epoch from the original Negative, not
phase-local state.

`GpuContext::allocation_stats()` additionally separates permanently host-mapped
and unmapped live/high-water bytes. Mobile development reports these classes
beside process peak RSS and a conservative combined working-set estimate. For
Balanced DNG and double-exposure requests, a separate raw-ingestion high-water
for DNG requests coexists with a sampled current-RSS observation covering execution
and staged encoding after decoder teardown and linear-light summation. The
execution gate uses that observation without charging disjoint decoder or
secondary-input transients as concurrent GPU ownership; global RSS and exact
allocation counters remain visible, and sampling limitations stay declared.
Its adapter identity comes from the exact acquired simulation context rather than a
default-context lookup afterward. `queueSubmissions` measures successfully fenced
submissions added between the development start/end markers across process
contexts; concurrent work is included rather than attributed solely to this
request. Reports also carry SHA-256 identities for the
complete finalized runtime Recipe and the complete WGSL source bundle, generated
once by the GPU crate build script. Balanced execution additionally reports its
ordered stage names, and mobile reports include a comparison-Recipe digest that
normalizes inactive filters and the irrelevant LUT switches/resolution used by the
independent direct-physical oracle. None of these counters claims to measure
every shader, pipeline or driver-internal allocation. The synthetic full-pipeline
benchmark exits with failure on a
simulation error or its allocation-limit abort. For an adapter-required device
command that also verifies the staged JPEG and fails latency/resource overruns,
see `tools/GPU_MOBILE_GATE.md`.

The GUI and CLI still use the CPU/tiled paths directly; the GPU backend is a
library API plus the `render` example, so applications can opt in without
changing the default runtime behaviour.

## Data-pack compatibility

`spektrafilm::load_profile` / `load_profile_from_str` / `load_profile_path`
use the same JSON schema as `spektrafilm.profiles.io`:

- `metadata`, `info`, and `data` sections;
- legacy `info` keys such as `fitted_cmy_midscale_neutral_density` and
  `log_exposure_midscale_neutral` are ignored;
- `null` entries in numeric arrays are read as `NaN`;
- `density_curves_model` supports the fitted CDF model used by prints.

All profiles bundled with this repository are covered by the test
`all_bundled_profiles_load_and_roundtrip`.

## Parity with Python

`tests/parity.rs` compares Rust output against fixtures generated from the
Python reference runtime by `tools/gen_parity.py`.  The cases cover fast
deterministic renders, film/negative taps, scan-film mode, prints from two
stocks, input CCTF decoding, output colour spaces, all output-gamut algorithms,
enlarger/scanner LUT mode, preflash, print-curve morphing, spatial halation and
diffusion, and positive-film scanning.

For deterministic paths the maximum absolute difference is on the order of
`1e-5` to `6e-5` across the fixtures.  The small residual comes from
floating-point summation order and the scalar reimplementation of a few
vectorised colour-science routines.

Regenerate fixtures (requires the Python environment with the runtime
dependencies installed):

```bash
PYTHONPATH=src /path/to/venv/bin/python rust/tools/gen_parity.py
```

Regenerate the embedded colour constants and data tables:

```bash
PYTHONPATH=src /path/to/venv/bin/python rust/tools/gen_data.py
```

## Known differences

- **Stochastic effects.** Grain and glare use deterministic, seeded Rust RNGs
  with the same distributions and approximation thresholds as the reference.
  The stream is not bit-identical to NumPy/SciPy, so stochastic renders differ
  at the noise level even though the model is the same.  Disable stochastic
  effects (`debug.deactivate_stochastic_effects`) for byte-comparable output.
- **Unified Vulkan simulation.** Deterministic paths match the reference
  within the fixture tolerance. GPU random streams are not byte-identical to
  NumPy/SciPy, although their distribution families and controls are retained.
  Unsupported configurations are listed in `REFERENCE_GPU.md`; strict GPU
  callers receive an error, and fallback occurs only when requested.
 `simulate_preview` and preview downscaling use a local
  bilinear/nearest implementation instead of scikit-image.  Full-resolution
  paths are unaffected.
- **Image metadata.** Pixel data for PNG/JPEG/TIFF/EXR is supported; EXIF,
  IPTC, XMP, and embedded ICC metadata writing is not part of the Rust port.
- **GUI display transform.** The Python GUI can apply the monitor ICC profile
  through Pillow/ImageCms.  The Rust GUI converts the output colour space to
  sRGB for display; it does not read a monitor profile.  Saving still converts
  to the configured saving colour space and CCTF.
- **GUI-only visual effects.** The virtual paper watermark, the polaroid reveal
  animation, the napari layer list, and napari-specific interpolation modes are
  not ported.  The viewer keeps the white preview border, 18% gray canvas, and
  zoom controls.
- **RAW import.** Decoding is delegated to the system LibRaw runtime.  It
  supports as-shot and daylight white balance; custom temperature/tint and
  lensfun correction are not implemented.  The LibRaw path returns full sensor
  dimensions and may differ from the Python `rawpy` demosaic/exposure result.
- `AgXPhoto` is a Rust wrapper (`AgXPhoto::new(params)`) rather than a
  constructor overload.

## License

The ported runtime follows the repository's GPLv3 license.  Bundled profile
JSON and LUT data retain their upstream CC BY-SA 4.0 / spektrafilm LUT terms;
see the repository root for the full license texts.
