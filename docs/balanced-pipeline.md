# MobileBalanced pipeline

Visual map of the current MobileBalanced saved-frame stage graph and its
execution model. The graph reflects the `agent/gpu-mobile-rearchitecture`
pipeline, including the DIR coupler and layered-grain stages.

## Main stage graph

```mermaid
flowchart TD
    IN["Decoded Negative<br/>scene-linear RGB"] --> ADMIT["BalancedRecipe::new<br/>digest + structural validation"]
    ADMIT --> PLAN["ExecutionPlanner<br/>closed stage registry + resource certificate"]
    PLAN -->|"fits"| RUN["Strict Vulkan 1.1 GPU executor"]
    PLAN -->|"unsupported / over budget"| STOP["Explicit failure<br/>no submission, no output<br/>no CPU or Reference fallback"]

    subgraph CAM["Film exposure and development"]
        direction TB
        QSPLIT{"camera spatial effect, DIR,<br/>or highlight boost?"}
        QSPLIT -->|"no"| BASE["base<br/>spectral<br/>scene-linear → film density"]
        QSPLIT -->|"yes"| EXPOSE["expose<br/>spectral<br/>scene-linear → film exposure"]
        EXPOSE --> QB{"boost_ev != 0?"}
        QB -->|"yes"| BOOST["boost<br/>pointwise + serial max reduction"]
        QB -->|"no"| QCD
        BOOST --> QCD{"camera diffusion?"}
        QCD -->|"yes"| CD["camera_diffusion<br/>finite support"]
        QCD -->|"no"| QCL
        CD --> QCL{"camera lens blur?"}
        QCL -->|"yes"| CL["camera_lens_blur<br/>finite support"]
        QCL -->|"no"| QHAL
        CL --> QHAL{"halation?"}
        QHAL -->|"yes"| HAL["halation<br/>finite support"]
        QHAL -->|"no"| DEV
        HAL --> DEV["develop<br/>pointwise<br/>film exposure → film density"]
    end

    BASE --> QGRAIN
    DEV --> QDIR{"DIR couplers active?"}
    QDIR -->|"no"| QGRAIN
    QDIR -->|"yes"| DC["dir_correction<br/>pointwise<br/>initial density → donor-major correction"]

    subgraph DIRS["DIR couplers"]
        direction TB
        DC --> QDIFF{"diffusion_size_um > 0?"}
        QDIFF -->|"no"| DF
        QDIFF -->|"yes"| DG["dir_gaussian<br/>finite support<br/>one continuous area-integrated Gaussian (4.5σ support)"]
        DG --> QTAIL{"diffusion_tail_um > 0?"}
        QTAIL -->|"yes"| DT["dir_tail<br/>finite support<br/>three fitted Gaussians, accumulated"]
        QTAIL -->|"no"| DF
        DT --> DF["develop_final<br/>pointwise<br/>pre-DIR curve at log10(exposure) minus correction"]
    end

    DF --> QGRAIN{"grain.active?"}
    QGRAIN -->|"no"| QPRINT
    QGRAIN -->|"yes"| GRAIN["grain<br/>absolute stochastic"]
    GRAIN --> QGB{"grain blur filter?"}
    QGB -->|"yes"| GBL["grain_blur<br/>finite support"]
    QGB -->|"no"| QPRINT
    GBL --> QPRINT

    subgraph PRINT["Print or direct film scan"]
        direction TB
        QPRINT{"scan_film?<br/>positive stock"}
        QPRINT -->|"yes"| SCAN
        QPRINT -->|"no"| QENL{"enlarger diffusion?"}
        QENL -->|"no"| PRINTF["print<br/>pointwise<br/>film density → print density"]
        QENL -->|"yes"| PE["print_expose<br/>pointwise<br/>film density → print exposure"]
        PE --> ED["enlarger_diffusion<br/>finite support"]
        ED --> PD["print_develop<br/>pointwise<br/>print exposure → print density"]
        PRINTF --> SCAN["scan<br/>spectral tables<br/>density → linear XYZ"]
        PD --> SCAN
    end

    SCAN --> QGLARE{"negative AND glare.active<br/>AND percent > 0?"}
    QGLARE -->|"yes"| GLARE["print_glare<br/>absolute stochastic<br/>linear XYZ"]
    QGLARE -->|"no"| TR
    GLARE --> TR["transform<br/>pointwise<br/>linear XYZ → encoded RGB"]

    TR --> QSLENS{"scanner lens blur?"}
    QSLENS -->|"yes"| SLENS["scanner_lens_blur<br/>finite support"]
    QSLENS -->|"no"| QSUN
    SLENS --> QSUN{"scanner unsharp?"}
    QSUN -->|"yes"| SUN["scanner_unsharp<br/>finite support"]
    QSUN -->|"no"| OUT
    SUN --> OUT["output<br/>pack + coverage/status validation<br/>single final readback"]
    OUT --> FILE["Staged JPEG or DNG"]

    classDef decision fill:#fff8e1,stroke:#b7791f,stroke-width:2px,color:#1a202c
    classDef pointwise fill:#e6f2ff,stroke:#2b6cb0,color:#1a202c
    classDef spatial fill:#fff0e6,stroke:#c05621,color:#1a202c
    classDef stochastic fill:#e9f7ef,stroke:#2f855a,color:#1a202c
    classDef spectral fill:#f3e8ff,stroke:#6b46c1,color:#1a202c
    classDef terminal fill:#edf2f7,stroke:#4a5568,color:#1a202c
    classDef failure fill:#fff5f5,stroke:#c53030,color:#1a202c

    class QSPLIT,QB,QCD,QCL,QHAL,QDIR,QDIFF,QTAIL,QGRAIN,QGB,QPRINT,QENL,QGLARE,QSLENS,QSUN decision
    class DEV,DC,DF,PRINTF,PE,PD,TR,OUT,BOOST pointwise
    class CD,CL,HAL,DG,DT,GBL,ED,SLENS,SUN spatial
    class GRAIN,GLARE stochastic
    class BASE,EXPOSE,SCAN spectral
    class IN,ADMIT,PLAN,RUN,FILE terminal
    class STOP failure
```

### Conditional rules

- `sensor_chroma_denoise` is the first stage when `camera.sensor_denoise` is on
  or `camera.sensor_chroma_denoise > 0`: one luma-guided chroma bilateral pass
  over the uploaded scene-linear frame after metering and before `base`/`expose`.
  It uses the two-canvas spatial path, adds no persistent frame plane, and is
  absent at explicit strength zero when automatic denoise is off. In automatic
  mode it first runs one device-resident Laplacian-quantile reduction that
  estimates per-channel noise sigma and scales the gate from the estimate or
  capture ISO, matching the CPU denoise model; no statistic is read back to the
  host. When the mobile request carries Camera2 `SENSOR_NOISE_PROFILE` shot/read
  coefficients for a RAW capture, both denoise stages use that per-channel
  `S*signal + O` noise model directly and skip the Laplacian reduction; missing
  or JPEG input keeps the measured-estimate fallback.
- `sensor_luma_denoise` follows the chroma pass when `camera.sensor_denoise` is
  on: a radius-2 luma-guided self-guided filter regularised by the estimated
  luma sigma and shot-noise scale, blended as a low-strength residual over the
  whole RGB frame so chroma differences and edges stay intact. It uses the same
  two-canvas path, no persistent plane and no host readback.
- `base` is used only when there is no camera spatial effect, DIR or highlight
  boost. `expose` then `develop` is forced when any of camera diffusion, camera
  lens blur, halation, DIR or highlight boost is active.
- `boost` runs after `expose` and before camera diffusion/lens/halation when
  `boost_ev != 0`: one serial global-max/setup reduction and one pointwise
  apply in one stage. The 32-byte state is device-local and never read back;
  no extra frame plane is allocated.
- DIR adds `dir_correction`, optionally `dir_gaussian`, optionally `dir_tail`,
  then `develop_final`. The Gaussian/tail pair is skipped when
  `diffusion_size_um == 0`; `dir_tail` is skipped when `diffusion_tail_um == 0`.
- `grain_blur` uses the layered threshold (`blur > 0`) or the non-layered
  threshold (`blur > 0.4`).
- Positive stocks (`scan_film = true`) skip the entire print family and scan
  film density directly.
- `print_glare` is printing-only: negatives with `glare.active` and
  `percent > 0`.
- Scanner lens blur and unsharp run after `transform`, in encoded RGB, before
  `output`.
- `output` is always the final stage.

## Diffusion internals

Camera and enlarger diffusion share one fitted operator. At or below the
canonical 2048 long edge it is fitted on the native grid: an exact normalized
5×5 full-resolution residual (`r <= 2`) plus target-PSF-binned levels at
decimations 4/16/64/256 covering annuli through 16/64/256/the complete native
radius.

Above 2048 the long-range target is fitted on the **canonical-2048-equivalent
physical grid** instead of the native grid. The 5×5 residual remains an exact
native-pitch sample, preserving full-resolution core detail; the tail is
sampled at the 2048-equivalent pitch and binned into native-pitch level grids
whose factors (4/16/64/256 multiplied by `long_edge / 2048`) keep the level
dimensions and kernel radii canonical-sized. Fit construction therefore stops
growing with output radius: the fitted radius is the 2048 radius regardless of
3072/4096/6144, and level radii remain within the fixed 16-tap kernel envelope.
Source minification is area averaging, convolution uses whole-image reflection
at each level, and low-frequency contributions are reconstructed with
normalized reflected bilinear sampling before one scatter mix.

Every level's source/destination pair is transient scratch; there is no
persistent full-resolution effect pyramid and no host photographic readback.
The native path (≤ 2048) is unchanged, so established 2048 gates keep their
existing arithmetic.

All four admitted families (`glimmerglass`, `black_pro_mist`, `pro_mist`,
`cinebloom`) and their custom controls use this same fit at both camera and
enlarger placements; the enlarger stage remains in linear print exposure and is
skipped entirely for direct positive-film scanning. Tiled scientific execution
passes the complete-frame PSF radius into each worker
(`apply_diffusion_filter_um_with_radius`) so an expanded edge tile cannot
shrink the physical support; full-frame and tiled diffusion agree to f64
round-off for every family.

## Grain internals

```mermaid
flowchart TD
    D["Post-DIR film density"] --> LOOP["For each channel 0..3 and layer 0..2"]
    LOOP --> GEN["Generate<br/>layer curve plus min/max<br/>Poisson-thinning particle density"]
    GEN --> DYE{"blur_dye_clouds_um > 0?"}
    DYE -->|"yes"| DFILT["Area-integrated Gaussian<br/>sigma = blur_dye_clouds_um times sqrt(max / particles)"]
    DYE -->|"no"| ACC
    DFILT --> ACC["Accumulate into the upload-buffer plane"]
    ACC --> MORE{"more layers?"}
    MORE -->|"yes"| LOOP
    MORE -->|"no"| MICRO{"micro sigma > 0.05?"}
    MICRO -->|"yes"| MFIELD["Lognormal clumping field<br/>optional blur"]
    MICRO -->|"no"| FIN
    MFIELD --> FIN["Finish<br/>multiply if micro, subtract density_min"]
    FIN --> BLUR{"grain.blur > 0?"}
    BLUR -->|"yes"| GBLUR["grain_blur stage"]
    BLUR -->|"no"| OUT["Film density"]
    GBLUR --> OUT
```

The non-layered path is a single pointwise kernel with `n_sub_layers`
repetitions. The layered path always uses exactly three layers and ignores
`n_sub_layers`.

## Execution and buffer model

```mermaid
flowchart LR
    HOST["Decoded Negative<br/>host f64"] --> CTRL["f32 conversion<br/>release f64"]
    CTRL --> UP["Upload buffer<br/>full-frame f32"]
    UP --> MODE{"pointwise-only plan?"}
    MODE -->|"yes"| SINGLE["Single in-place canvas<br/>upload reused by every pointwise stage"]
    MODE -->|"no"| A["Canvas A<br/>full-frame RGB f32"]
    A <--> B["Canvas B<br/>full-frame RGB f32"]
    A --> P["Persistent plane<br/>max capacity over stages<br/>RGB for spatial DIR, scalar for layered grain"]
    P --> B
    SINGLE --> RB
    B --> RB["Final readback<br/>packed RGB8 + status"]
    RB --> ENC["JPEG/DNG staging<br/>validated and closed"]
    ENC --> PUB["NegativeStore publishes<br/>only the completed artifact"]
```

The planner certifies source preparation, conversion, upload, and execution
separately. It charges warm resident allowances to each applicable phase and
uses the largest phase for admission. Full-frame execution releases the host
f32 source after upload. Striped execution retains it for stripe uploads and
prefix replays. A pointwise-only plan can reuse the upload as the single
in-place canvas and reports `frame_local_device = 0`.

### Phase 4.12 complete striped Recipe validation

At 3072×2304, the Portra 400 / Endura fixture executes calibrated sensor
chroma and luma denoise, camera and enlarger diffusion, lens blur, canonical
halation, recursive DIR, layered grain and grain blur, recursive print glare,
scanner lens blur, and unsharp masking. Seed 42 is used for both schedules.
On the GeForce RTX 3060 (Vulkan driver 580.196.07), the full-frame control and
24 stripes of 96 core rows (106-row cumulative halo) produced identical
21,233,664 pre-encoding RGB8 bytes and status
`[7077888, 7077888, 7077888, 0]`. The full-frame control used a 1 GiB
test budget. Striped execution gives canonical halation its own source
buffer because it replays camera diffusion while building the halation
field.

- **Fixed 256 MiB (268,435,456 bytes)** rejects both direct f32 and decoded f64
  before GPU reservation or submission. The planner reports the full-frame
  requirement of 533,725,872 bytes after stripe fallback fails. Three
  stripe-height-independent charges alone total **304,460,032 bytes**:
  retained host f32 (84,934,656), final readback (49,545,472), and ordered
  sweep buffers for DIR and glare (169,979,904).
- **Adaptive on the tested adapter (1,073,741,824 bytes)** admits both
  input paths and selects full-frame. Both execute with a certified peak of
  **533,725,872 bytes** and observed execution reservations of
  **503,577,876 bytes**. The forced striped control fits that same envelope
  with **497,611,968 bytes** certified and **475,001,364 bytes** reserved.
  Adaptive admission depends on the host and adapter.

The table gives certified and observed reservation bytes by owner from the
resource certificate and engine execution report. The full-frame owner values
are identical for both input paths.

| Owner | Full-frame certified | Full-frame observed | Striped certified | Striped observed |
| --- | ---: | ---: | ---: | ---: |
| `decoded_input` (f32 source) | 84,934,656 | 84,934,656 | 84,934,656 | 84,934,656 |
| `host_staging` | 84,934,656 | 84,934,656 | 11,354,112 | 11,354,112 |
| `host_conversion_scratch` | 16,384 | 16,384 | 16,384 | 16,384 |
| `frame_local_device` | 254,803,968 | 254,803,968 | 34,062,336 | 34,062,336 |
| `finite_support_scratch` | 123,338,752 | 113,266,848 | 293,318,656 | 290,796,960 |
| `reduction_scratch` | 4,096 | 4,096 | 4,096 | 4,096 |
| `prepared_recipe` | 4,194,304 | 896,100 | 4,194,304 | 896,100 |
| `final_readback` | 49,545,472 | 49,545,232 | 49,545,472 | 49,545,232 |
| `runtime_native_reserve` | 16,777,648 | 0 | 16,790,464 | 0 |
| `schedule_metadata` | 110,592 | 110,592 | 3,391,488 | 3,391,488 |

`FrameInputMemory::DirectF32` declares the 84,934,656-byte input.
`FrameInputMemory::DecodedF64` declares 169,869,312 bytes of source payload
and the same source preparation peak for the already-cropped fixture.
The f64 source and f32 vector overlap for 254,803,968 bytes during conversion.
The report records that conversion payload and the upload reservation.
`ResourcePhases` also includes resident allowances.

| Input and schedule | Source preparation certified | Conversion certified | Upload certified | Upload reserved |
| --- | ---: | ---: | ---: | ---: |
| Direct f32, adaptive full-frame | 21,082,544 | 0 | 190,951,856 | 169,869,312 |
| Decoded f64, adaptive full-frame | 190,951,856 | 275,886,512 | 190,951,856 | 169,869,312 |
| Decoded f64, forced stripes | 194,245,568 | 279,180,224 | 120,665,024 | 96,288,768 |

These are engine ledger values. Third-party decoder and encoder buffers
outside declared staging, shader and descriptor allocations, driver
internals, and other contexts are excluded. The engine regression tests also
cover cancellation after one completed stripe, a real allocation guard
failure, simulated device epoch loss before validated readback, a timeout
after queue submission and before the fence wait, and an explicit retry on a
fresh context using the original input, Recipe, and seed.

### Phase 4.19 streaming I/O feasibility

[App issue #117](https://github.com/Meta502/spektrafilm-app/issues/117) compares
MobileBalanced revision 1 with a pointwise Portra 400 / Endura Recipe and the
complete spatial Recipe above. The study uses 3072×2304 and two engine-only
geometries. Codec behavior and the app's full-sensor policy stay unchanged.

#### Measured on RTX 3060

The Vulkan adapter ran driver 580.196.07, exposed a 4,294,967,295-byte storage
binding limit, and selected a 1,024 MiB adaptive budget. The table compares
planner certificates and observed engine reservations for full-frame
controls with a 3 GiB test budget. The f64 certificate assumes an already
cropped source. The direct f32 runs use prebuilt scene-linear RGB, seed 42,
and the existing validated RGB8 output. Values are in MiB.

| Recipe | Geometry | Certified f64 peak | Certified direct f32 peak | Observed f32 upload | Observed f32 execution |
| --- | --- | ---: | ---: | ---: | ---: |
| Pointwise | 3072×2304 | 263.11 | 182.11 | 162.00 | 128.66 |
| Pointwise | 4096×3072 | 452.19 | 308.19 | 288.00 | 228.49 |
| Pointwise | 6144×4608 | 992.42 | 668.42 | 648.00 | 513.73 |
| Complete | 3072×2304 | 509.00 | 509.00 | 162.00 | 480.25 |
| Complete | 4096×3072 | 797.83 | 797.83 | 288.00 | 769.08 |
| Complete | 6144×4608 | 1,623.07 | 1,623.07 | 648.00 | 1,594.32 |

Direct f32 eliminates the f64 conversion overlap. For pointwise full-frame
that lowers the certified peak by 81, 144, and 324 MiB respectively. With the
complete Recipe, the peak remains in execution. Full-frame releases the host
f32 after upload. The complete Recipe's execution peak is mostly upload
retained for execution (81 / 144 / 324 MiB), two RGB canvases and a persistent
plane (243 / 432 / 972 MiB), and finite-support scratch (117.62 MiB at each
size). The shared pointwise upload serves as its canvas and needs neither of
those additional owners. Both Recipes charge 47.25 / 84.00 / 189.00 MiB for
packed readback, status, alignment, and host RGB8. The remaining full-frame
charges total roughly 20 MiB for the recipe, runtime, metadata, and small
scratch. These are ledger reservations and allowances. Process RSS, driver
internals, and undeclared codec allocations are outside the measurement.

Under fixed 256 MiB, the current planner admits pointwise direct f32 at
3072×2304 full-frame and at 4096×3072 in 95-row stripes (252.73 MiB).
It rejects pointwise direct f32 at 6144×4608 and rejects all six f64 cases
and all three complete Recipe cases. Under adaptive admission, it selects
full-frame for both input types in every case except the complete Recipe at
6144×4608, which it rejects. That complete Recipe run uses the explicit
3 GiB control.

#### Projected engine peaks

The estimates hold the certified schedule and its other owners fixed and
recompute the maximum across phases. The bounded JPEG case uses 16 rows of
RGB8 plus 16 rows of linear RGB f32 (240 bytes per image column), writing to
the existing full-frame upload or feeding pointwise stripes in order. This
removes the separate full-frame host f32 vector. In complete spatial stripes,
DIR and glare need prefix replays and halo access. The estimate retains
replayable input and credits no JPEG saving there. Multiscan JPEGs, including
progressive files, can still need full-image codec coefficient storage. The
estimates also exclude compressed input, additional crop or orientation
storage, and codec workspaces. [libjpeg-turbo scanline and memory documentation](https://github.com/libjpeg-turbo/libjpeg-turbo/blob/main/doc/libjpeg.txt)

Direct RGBX JPEG encoding borrows the validated mapped packed bytes with a
four-byte pixel stride and removes only the separate 3-byte-per-pixel RGB8
vector (20.25 / 36 / 81 MiB). The 4-byte-per-pixel readback, status, and
alignment stay in the ledger. Savings require a borrowed buffer for the
encoder's entire read lifetime, with RGB byte order verified and no full-frame
copy across the call boundary. [libjpeg-turbo RGBX input support](https://github.com/libjpeg-turbo/libjpeg-turbo/blob/main/README.md#colorspace-extensions)

| Recipe and schedule | Geometry | Current direct f32 certificate (MiB) | Bounded JPEG rows (MiB) | Direct RGBX (MiB) | Both (MiB) |
| --- | --- | ---: | ---: | ---: | ---: |
| Pointwise full-frame | 3072×2304 | 182.11 | 148.37 | 182.11 | 128.12 |
| Pointwise full-frame | 4096×3072 | 308.19 | 248.20 | 308.19 | 212.20 |
| Pointwise full-frame | 6144×4608 | 668.42 | 533.44 | 668.42 | 452.44 |
| Pointwise 96-row stripes | 3072×2304 | 151.78 | 71.49 | 131.53 | 51.24 |
| Pointwise 96-row stripes | 4096×3072 | 252.77 | 109.70 | 216.77 | 73.70 |
| Pointwise 96-row stripes | 6144×4608 | 540.33 | 217.74 | 459.33 | 136.74 |
| Complete full-frame | 3072×2304 | 509.00 | 509.00 | 488.75 | 488.75 |
| Complete full-frame | 4096×3072 | 797.83 | 797.83 | 761.83 | 761.83 |
| Complete full-frame | 6144×4608 | 1,623.07 | 1,623.07 | 1,542.07 | 1,542.07 |
| Complete 96-row stripes | 3072×2304 | 474.56 | 474.56 | 454.31 | 454.31 |
| Complete 96-row stripes | 4096×3072 | 724.81 | 724.81 | 688.81 | 688.81 |
| Complete 96-row stripes | 6144×4608 | 1,436.72 | 1,436.72 | 1,355.72 | 1,355.72 |

The JPEG projection assumes matching scene-linear input and whole-frame
metering. If metering needs a preliminary pass, decode again or meter the
filled upload and account for any extra ownership. Keep LibRaw DNG demosaic
and its source preparation intact. Preserve double-exposure alignment and
sum both exposures in linear RGB before film processing, with existing
precision and order. JPEG row savings apply only where both sources can be
paired with bounded buffering. The table credits no RAW or double-exposure
codec-memory savings.

Keep one logical final readback. Wait for completion, check device epoch,
coverage, finite status, and the unwritten-pixel sentinel before borrowing the
mapped bytes for JPEG. Keep staged-file validation and publish only after
encoding succeeds and the staged file is closed. DNG output retains its
existing path.

**Verdict.** At 3072×2304, direct f32 already solves the fixed-budget pointwise
case. At 4096×3072, bounded JPEG rows are the candidate for full-frame
pointwise admission within 256 MiB (248.20 MiB projected, 212.20 MiB with
RGBX). At 6144×4608, bounded rows could bring sequential pointwise stripes
under that budget (217.74 MiB, or 136.74 MiB with RGBX). Those are
engine-only candidates and need codec-inclusive profiling and parity
validation. RGBX alone frees a copy but leaves pointwise full-frame peak at
upload. For the complete Recipe neither I/O option changes admission at the
tested geometries. At 6144×4608 the retained f32, ordered sweeps, and packed
readback alone total 1,080.21 MiB even after dropping host RGB8. Increasing
complete Recipe capacity requires reducing execution ownership.

From `rust/`, reproduce the exact-byte certificates, owner maps, observed
reservations, and projection arithmetic with a Vulkan adapter:

```sh
CARGO_INCREMENTAL=0 CARGO_TARGET_DIR=/tmp/spektrafilm-phase4-B110rZ/target-117 \
  cargo test -p spektrafilm-gpu --lib streaming_io_capacity_evidence \
  -- --ignored --nocapture --test-threads=1
```
