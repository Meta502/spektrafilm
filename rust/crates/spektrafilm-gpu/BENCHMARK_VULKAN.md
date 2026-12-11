# Unified Vulkan 1.1 benchmark

## Method

Measured on the local **NVIDIA GeForce RTX 3060, 12,288 MiB**, with 31 GiB
host RAM. These are release-mode single-frame runs, including unified profile
preparation, original-frame preprocessing, all simulation dispatches and final
readback.

```bash
cargo run --release -p spektrafilm-gpu --example benchmark -- --sizes 256,512
cargo run --release -p spektrafilm-gpu --example benchmark -- --no-diffusion --sizes 512,1024,1536,2048
```

The entry point requires strict GPU execution: there is no CPU fallback and no
CPU model stage in either variant. Runs use Kodak Gold 200 / Portra Endura,
native enlarger/scanner PCHIP LUT resolution 9, auto-exposure, halation, DIR,
layered grain, glare, scanner filtering and CAM16-UCS output. Full-diffusion runs
also enable camera Black Pro-Mist 0.5 and enlarger Black Pro-Mist 0.25. The
`--no-diffusion` variant is explicitly **not** an FFT-diffusion benchmark.

`peak live` is the high-water count of successfully mapped Vulkan buffers.
`process RSS` is the benchmark process's high-water resident set size.
`allocated` sums allocations made during the case, including setup resources and
allocations released before the high-water point. No runtime is extrapolated to
unmeasured dimensions.

## Measured results (pre-lifetime-aliasing baseline)

| Dimensions | Camera/enlarger FFT | Time | Throughput | Peak live | Allocated per case | Process peak RSS |
|---|---|---:|---:|---:|---:|---:|
| 256×192 | Enabled | 1.643 s | 0.0299 Mpx/s | 55.87 MiB | 67.86 MiB | 203.43 MiB |
| 512×384 | Enabled | 5.422 s | 0.0363 Mpx/s | 219.00 MiB | 230.99 MiB | 385.07 MiB |
| 768×576 | Enabled | **Rejected before allocation** | — | 100,663,296 B/plane needed | 413,270,016 B total needed | — |
| 512×384 | Disabled | 3.070 s | 0.0640 Mpx/s | 118.49 MiB | 130.48 MiB | 274.14 MiB |
| 1024×768 | Disabled | 11.220 s | 0.0701 Mpx/s | 469.49 MiB | 481.48 MiB | 668.72 MiB |
| 1536×1152 | Disabled | 24.944 s | 0.0709 Mpx/s | 1,054.49 MiB | 1,066.48 MiB | 1,299.30 MiB |
| 2048×1536 | Disabled | 43.934 s | 0.0716 Mpx/s | 1,873.49 MiB | 1,885.48 MiB | 2,184.62 MiB |

The former 768 full-flat FFT case exceeded its per-plane limit (64 MiB) and was
rejected rather than moved to a CPU implementation or Gaussian substitute.

A separate initial cold run took 31.999 s at 256×192, versus 1.643 s warm; a
repeated warm case measured 1.590 s. Cold-start shader/device effects require
care when interpreting a single seemingly stalled launch and do not justify
unbounded retries.

## Resource-pressure response

Before scoped scratch reuse, full-diffusion cases peaked at 99.56 MiB for
256×192 and 393.75 MiB for 512×384. Reusing filter scratch, FFT workspaces
and coefficient buffers reduced them to 55.87 MiB and 219.00 MiB, about 44%
less memory.

Two guards remain independent and explicit:

- `max_band_bytes` rejects an excessive reflected-FFT complex plane before its
  allocation.
- `GpuOptions::max_live_bytes` conservatively defaults to **3 GiB** and stops a
  further mapped allocation before exceeding that live total. Raise it only after
  measuring the intended device and frame size. Custom budgets cannot be
  overridden by the shared GPU context.

Telemetry is available through `GpuContext::allocation_stats()`; the guard test
proves that an over-budget allocation is rejected before allocating anything.
Live/high-water bytes are separated into permanently host-mapped and unmapped
classes as well as the combined Vulkan totals. The benchmark returns a failing
process status on simulation errors and on its 3 GiB abort condition; the unit
regression forces a one-byte aggregate guard to prove that these exits cannot
silently produce a successful process result. The regression runs only after a
real adapter is proved, so adapter absence cannot be mistaken for that guard.
Unavailable process peak RSS prints as `unknown`, never as zero bytes.

## Lifetime allocation and tiled FFT implementation

These mechanisms are now implemented behind the existing unified API:

- **Lifetime-based buffer aliasing:** `GpuBuffer::deferred` records an unbound
  intermediate. At graph completion, first/last operation uses are collected,
  nonoverlapping lifetimes share best-fit RAII backing, and only then are
  descriptors created. Distinct logical buffers may not share in the same
  operation, cancellation does not allocate, and final-tap readback is supported.
  Uploads, zero-initialized state and prepared spectral tables remain eager.
- **Exact overlap-save FFT diffusion:** output tiles have global coordinates and
  use expanded source samples reflected against the whole input image. Each tile
  computes a complete linear FFT convolution; PSF/workspace reuse follows the
  cache key across tiles and camera/enlarger passes. Tiling never applies local
  reflection or a Gaussian substitute. Eight dedicated tiled tests and the
  complete unified/test fixture matrix pass; worst dedicated custom-tile error
  is `3.63e-6`.

### Measured results with these changes

| Dimensions | Camera/enlarger FFT | Time | Peak live | Peak live buffers | Process peak RSS |
|---|---|---:|---:|---:|---:|
| 256×192 | Enabled, tiled | 1.578 s | 38.44 MiB | 320 | 205.63 MiB |
| 512×384 | Enabled, tiled | 7.275 s | 149.29 MiB | 586 | 340.35 MiB |
| 768×576 | Enabled, tiled | 16.484 s | 214.03 MiB | 1,016 | 418.55 MiB |
| 1024×768 | Enabled, tiled | 62.685 s | 305.05 MiB | 4,370 | 521.55 MiB |
| 512×384 | Disabled, lifetime alias | 3.010 s | 53.24 MiB | 237 | 201.61 MiB |
| 1024×768 | Disabled, lifetime alias | 10.938 s | 208.49 MiB | 237 | 397.49 MiB |

At 1024×768 without FFT diffusion, lifetime integration reduced live Vulkan
allocation from 469.49 MiB to 208.49 MiB, another 55% reduction, while parity
and throughput remained similar. At 768×576, tiling eliminated the former
full-flat allocation/clamp failure rather than hiding it. Tiling improves the
memory boundary, not necessarily dispatch throughput.

### Additional lifecycle, scheduler and fused-transform improvements

`UniformArena` packs per-stage parameters into aligned shared buffers rather than
allocating one mapped Vulkan object per FFT stage. This reduced live objects at
512/768 from 586/1,016 to 243 without changing output. Allocation telemetry
charges actual `vk::MemoryRequirements::size`, not merely requested logical
bytes.

Channel streaming reduces resident complex scratch from three RGB planes to one,
with channel-aware PSF cache keys. Input setup is row-parallel and deterministic
PSF row/total/normalize phases replace serial channel-wide scans. Each channel
also runs a dedicated forward Stockham FFT; its final stage writes the immutable
PSF cache directly. Two shared transform ping-pong buffers and one cache replace
four large complex buffers. Global-path dispatch metadata uses the full
`3 * (3 + log_width + log_height)` fixed cost plus per-tile transforms, matching
`DiffusionTiledPlan::maximum_operation_count`.

Shape-aware planning measures candidate balanced grids by scalar FFT work,
command count and complex-plane budget. The previous fixed large-radius 256×256
extent choice is not used for the 27 MP plan. A balanced 2×2 plan replaces that
shape's former 432 tiles with four tiles at the same 8192² FFT extent.

On this adapter, fused workgroup Stockham supports power-of-two axes through
2048 using 256 invocations and 32,768 shared bytes. Each complete row/column
axis becomes one dispatch; a fresh fused three-channel one-tile diffusion pass
uses 36 operations rather than 171 for 512×256 or 256×512 FFTs. The integrated
fused recorder is bit-identical to global Stockham for all six tested non-square
layouts and the 16-tile/25-tile border cases. A separate whole-line global-memory
implementation supports oversized power-of-two axes without workgroup row-array
allocation or grid-wide barriers. Its 4096×256 and 512×4096 comparisons are
bit-identical to global Stockham (36 operations versus 198/207 for one tile).
Insufficient workgroup resources retain the original global-stage path and its
operation accounting. Twiddle-table caching was rejected after the isolated
experiment showed no throughput benefit.

### Latest bounded full-pipeline measurements

| Dimensions | Mode | Time | Throughput | Peak live | Peak live buffers | Process peak RSS |
|---|---|---:|---:|---:|---:|---:|
| 512×384 | Streaming + parallel PSF, before three-plane/fused integration | 4.356 s | 0.0451 Mpx/s | 85.29 MiB | 243 | 259.98 MiB |
| 512×384 | Three-plane + integrated fused Stockham | **3.504 s** | 0.0561 Mpx/s | **77.26 MiB** | 242 | 252.26 MiB |
| 768×576 | Three-plane + integrated fused Stockham | **6.979 s** | 0.0634 Mpx/s | **165.95 MiB** | 242 | 364.60 MiB |

The combined three-plane and fused integration lowered the latest 512 repeat by
about **19.6%** and peak live buffers by 8.03 MiB. This comparison does not
attribute the entire improvement to fusion alone. Before channel streaming and
parallel setup, the comparable 768 case measured 16.149 s with 214.07 MiB peak
live buffers.

## Stage profiling and exact dispatch reductions

A bounded one-entry cache now retains immutable preparation for the complete
effective recipe on a retained context. Cache-key serialization is small in this
fixture (172,350 bytes, below the timer's millisecond display precision), and a
768×576 frame reused 512×384 preparation even though frame dimensions changed.
Cold/warm cache tests require identical output and exactly one preparation.
Per-frame input, AE/RNG state and writable signal workspaces are not retained.
`SPEKTRAFILM_GPU_TIMESTAMPS=1` enables debug stage timestamps without changing
production query/readback behavior.

The profile led to exact graph reductions: identity preprocessing uses the
original upload, dead DIR density storage is gone, unblurred layered generation
accumulates inline, stochastic producers emit diagnostics directly, exponential
vertical accumulation is fused, and independent IIR rows/columns use every lane.
Only the no-dye-filter grain branch uses the inline layer form; all other spatial
recurrences preserve their original order. A later three-pass FIR-only shortcut
skips mathematically inert IIR sweeps and performs exponential accumulation in the
finalized horizontal pass. Mixed FIR/IIR plans still use all five passes.
The three-pass image and accumulator outputs are bit-identical to legacy.

| Dimensions | Previous three-plane/fused | Optimized exact graph | Change | Peak live | Live buffers |
|---|---:|---:|---:|---:|---:|
| 512×384 | 3.504 s | **2.607 s** | 25.6% lower | 75.00 MiB | 190 |
| 768×576 | 6.979 s | **5.105 s** | 26.8% lower | 160.88 MiB | 190 |

These are production runs without timestamp collection; preparation was cold at
512 and hit the same prepared entry at 768. In the timestamped 512 decomposition,
the FIR-only shortcut reduced total operations from 236 to 194 and live buffer
objects from 232 to 190. Halation intervals were approximately 653→464 ms and
DIR/grain/micro intervals 1331→989 ms. All 21 public Python fixtures retain
worst error `6.632418075e-5`. These measurements do not establish a 27 MP
completion or a phone-side full-sensor latency target.

## Large-frame planning and guardrails

The 6000×4500 (27 MP) scalar plan checks exact tile counts, dispatch capacity,
workspace and zero image allocation. Its radius at physical pixel pitch requires
8192² FFTs for the benchmark's Black Pro-Mist settings: one streamed-channel
complex plane is 512 MiB and the two signal planes plus PSF cache total 1.5 GiB.
The oversized whole-line global-memory kernel can execute these axes without
shared row arrays, but it is not evidence of practical 27 MP completion.
Large-frame benchmark configuration explicitly uses a 2 GiB per-plane
allowance and an explicit global mapped-buffer budget. Hardware per-object
limits still apply separately. Aggregate validation uses `max_live_bytes`, not
the unrelated `maxStorageBufferRange` limit.

The budgeted configuration is not enabled by the default 3 GiB guard. Attempts
at 10, 11 and 12 GiB stopped before allocation when their actual resource
requirements crossed those limits. A full-memory-cap attempt was also cancelled
after 13.5 minutes at 100% GPU because continued host pressure was not a useful
acceptance test. **No successful 27 MP render is claimed**, and no exceeded cap
was silently bypassed with a CPU fallback.

A separate 2048×1536 run with camera/enlarger FFT disabled took **103.145 s**
with 829.49 MiB peak live buffers. Therefore broad non-FFT profiling is also
required; isolated PSF twiddle/setup work cannot by itself provide production
latency. Any further acceleration must first demonstrate small-bounded-input
memory and workload benefits before a large run is attempted again.

## Actual phone measurements

Measured through the installed optimized debug APK on **Mali-G925-Immortalis
MC12**, Vulkan 1.3.278, using the same on-device DNG and unchanged Portra 400 /
Endura recipe. The grain developer is active; this preset has halation and
camera/enlarger diffusion disabled. The output was subsequently restored to
2048, recipe/exposure were not changed, and all reports used the GPU backend,
`denoise: null`, and TurboJPEG.

| Output | First run total | Warm repeat(s) | GPU simulation | RAW decode | JPEG |
|---|---:|---:|---:|---:|---:|
| 2048×1536 | 10.873 s | **1.620 s / 1.625 s** | 10.193 s first; **0.947 / 0.945 s warm** | 0.572 / 0.574 / 0.585 s | 0.061 / 0.061 / 0.057 s |
| 4096×3072 | 15.203 s | **5.328 s** | 14.115 s first; **4.304 s warm** | 0.652 / 0.644 s | 0.296 / 0.260 s |

These show that prepared-state retention is decisive on this phone: the 2048
warm total is below two seconds and the full-sensor warm total is below ten
seconds. The first-run and warm runs are separated rather than averaged because
preparation and first-size resource creation dominate the initial execution.

The measurements do **not** establish full-sensor <10 s latency for a cold app
start, alternating recipes, or halation/diffusion-heavy custom looks. Those need
their own first/warm samples. Do not relabel the 0.947-second prepared repeat as
a cold development time.

### Halation, diffusion and calibrated negative-paper look

A separate heavy Vision3 50D / 2383 frame enables halation, Pro-Mist, grain,
print glare, scanner black correction and unsharp masking. Before calibration
support, unified initialization rejected `U-BW` and the app entered a prolonged
CPU-tiled fallback. Device-prepared direct/native calibration now keeps this
recipe on Vulkan, with differential errors at or below `1.95e-6` and bit-identical
cold/warm prepared output. Negative-film scans remain exact identity; positive
scanned calibration is still explicitly rejected.

Its detected transform shape is 4096×2048. The previous two warm 2048×1536
develops took 12.167 s and 11.730 s total; the first took 21.726 s, including
pipeline preparation. The whole-line large-axis kernel now traces
`mode=global-line` and replaces each oversized axis's stages in one dispatch:

| Case | Total | Simulation | RAW decode | JPEG |
|---|---:|---:|---:|---:|
| Previous warm develop | 12.167 / 11.730 s | 11.538 / 11.091 s | 0.548 / 0.563 s | 0.045 / 0.034 s |
| New first develop | 15.691 s | 15.024 s | 0.571 s | 0.054 s |
| New warm repeat | **5.521 s** | **4.851 s** | 0.583 s | 0.049 s |

The new first execution included 10.028 s preparation; the warm repeat retained
preparation but used the new whole-line transform. Both used the full active
recipe with no CPU fallback. The heavy-output JPEG was byte-for-byte identical
to the previous heavy develop (`da43518700bd1acba5e07563485cf5bef48f8278fde790cc2b1997bd909f7721`).
This is evidence for a heavy 2048 frame only, not a heavy 4096 frame or cold-app
target. Timestamp queries on this Mali driver returned `NOT_READY`; totals and
per-stage dispatch traces are reported rather than fabricated stage timings.

After the dedicated glare fix, another complete repeat measured **14.827 s**
first execution (9.020 s preparation) and **5.697 s** warm execution,
with **5.122 s simulation** and a valid non-black 2048×1536 image.
A separate external-benchmark process also emitted a Mali pthread teardown
warning after its JSON result and valid readback; that shutdown-lifecycle warning
is not hidden or misreported as a compute failure and does not affect the
persistent app's steady-state workflow.

A separate combined-statistics/glare driver fault could reset the Mali queue and
produce black output despite successful metadata. Print glare now executes from
`print_glare.wgsl`, with bitwise-identical Philox draws, field math, blur order,
XYZ addition and diagnostics. Dedicated parity passes plus an inspected valid
2048×1536 output prove the new pipeline. Previously black outputs are invalid
artifacts and must be regenerated with the corrected build.

## Constrained production execution update

Constrained execution uses descriptor-derived exact global Stockham stages, phase-local resource ownership, and fenced operation spans. The packed high-capability path retains its existing single submission. Memory and validation updates include mobile owned-input conversion through bounded scratch, byte-budgeted transformed-PSF replacement, unmapped FFT workspaces/PSFs, NaN-initialized diffusion destinations, and explicit workgroup-count preflights.

Real-device acceptance used the same 2048×1536 Vision3 50D / 2383 heavy Recipe and strict GPU execution with no execution overrides or CPU fallback. Ten fresh-process Garnet forced-global small/large-axis differentials all passed (44.56–69.75 s each). The final three-run heavy matrix then completed:

| Device | Cold total | Warm total 1 | Warm total 2 | Result |
|---|---:|---:|---:|---|
| Garnet / scalar constrained operations | 77.836 s | 53.259 s | 59.533 s | SHA-256 `364c50ff9c06899b77ce0a1e8937416e868825fff2480799a9e39db8aceddc76` |
| Klimt / packed four-step single submission | 15.757 s | 6.497 s | 6.481 s | SHA-256 `c93cd1bcd4366cfa112e4eab93dd3e1184d525b366eb5fe92a59d2480d4441ac` |

The Garnet artifact is 2048×1536 with valid RGB output and exactly reproduces the previously validated isolated-operation artifact. Klimt's hash is unchanged from its accepted predecessor. Both reports use the real ARM64 mobile develop harness with actual cold/warm cache state and no intermediate image readback. These are correctness/stability measurements, not a claim that every device reset shares one cause or that isolated operations are a latency target; queue-submission overhead is intentionally substantial on the constrained path.

A separate Garnet 256×192 no-effects request also passed cold and warm with a valid non-black JPEG. One preceding cold preparation exceeded its 240-second bound, while the fresh-process retry prepared/developed in 75.300 s and then completed warm in 1.078 s. This run-state-dependent cold-start variability is reported rather than hidden by quoting only the successful repeat.

## Interpretation

The unified reference implementation remains much slower than the former
approximate backend. It is currently a correctness-oriented serial/whole-frame
compute path, not evidence of production-level throughput. Large runs should use
explicit cumulative sizes, memory telemetry and exact budget checks rather than
immediately disabling every guard.
