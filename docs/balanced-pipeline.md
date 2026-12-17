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
    B --> RB["Final readback<br/>packed RGB32F + status"]
    RB --> ENC["JPEG/DNG staging<br/>validated and closed"]
    ENC --> PUB["NegativeStore publishes<br/>only the completed artifact"]
```

The planner certifies the ingestion peak (`decoded + upload`) separately from
the execution peak, because the decoded host image is released after upload and
the two lifetimes are disjoint. The execution ledger counts the upload once. A
pointwise-only plan reports `frame_local_device = 0` and reuses the upload as
the single in-place canvas; otherwise the ledger counts both canvases plus the
maximum persistent-plane count, finite-support scratch, prepared recipe, final
readback, runtime reserve and schedule metadata.

Production uses a 256 MiB planner budget. The default pointwise recipe admits
3072×2304 under that budget; the heavy combined 3072 spatial recipe still
exceeds 256 MiB for a genuine resource reason (not the diffusion fit), and full
sensor is rejected by the ledger. The 2048 DIR/layered-grain plans are admitted
by the decoder/GPU split but exceed the 4 s warm target. A test APK can raise
only the budget without changing arithmetic or the stage graph.
