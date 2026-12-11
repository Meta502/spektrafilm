# Fused workgroup-shared Stockham line experiment

This is the bounded follow-up to `FFT_BENCH_RESULTS.md`. It compares the
unchanged direct-trigonometry global per-stage kernel with a fused per-line
workgroup kernel. No production, unified, or diffusion source was modified, no
R2C/real-FFT design was attempted, and no large or 27 MP frame was launched.

## Files

- `examples/fft_bench.rs` — isolated launcher only.
- `src/reference/fft_bench.rs` — bounded Vulkan harness, capability preflight,
  direct global baseline, fused scheduling, CPU-only independent oracle, and
  timing/allocation accounting.
- `src/reference/fft_bench.wgsl` — original global per-stage direct/table shader;
  the measured comparison uses its direct path.
- `src/reference/fft_row_bench.wgsl` — **new isolated fused workgroup shader**.
- `FFT_ROW_BENCH_RAW.txt` — unedited full-run stdout containing min/median/mean/
  p95/max, setup and cold timings, allocation counts, correctness, and preflight.
- This report.

None of the host modules or WGSL files is declared by `reference/mod.rs` or used
by the production graph.

## Device capability preflight

The selected adapter was NVIDIA GeForce RTX 3060, Vulkan 1.1, driver version
2435908032. The harness queried and printed these actual Vulkan limits:

| Limit | Queried value | Fused kernel requirement |
|---|---:|---:|
| `maxComputeSharedMemorySize` | 49,152 bytes | 32,768 bytes/workgroup |
| `maxComputeWorkGroupInvocations` | 1,024 | 256 |
| `maxComputeWorkGroupSize` | [1024, 1024, 64] | [256, 1, 1] |
| `maxComputeWorkGroupCount` | [2147483647, 65535, 65535] | at most [2048, 1, 1] here |

Two `array<vec2<f32>, 2048>` workgroup arrays require exactly
`2*2048*8 = 32768` bytes, even for shorter lines. Preflight rejects insufficient
shared memory, invocation/x-size capacity, lines above 2048, and excessive line
workgroup counts before creating the fused workspace. All six requested layouts
were legal.

A separate scalar-only check called preflight with 4096x1. It returned explicit
`fused row unsupported`: two 4096-complex arrays would need **65,536 bytes**, above
both the fixed 2048-line shader capacity and the queried 49,152-byte device
allowance. No buffer, shader, FFT, or GPU dispatch was made for this rejection.

Both global and fused WGSL modules passed Naga validation and Vulkan pipeline
creation as SPIR-V 1.3 for Vulkan 1.1. The same strict no-contraction policy was
applied to both shaders.

## Fused algorithm and layout

One 256-invocation workgroup owns a whole row or column. For each `n`-element
axis it:

1. Loads the existing global source-side plane into shared `row_a` in natural
   row-major plane coordinates.
2. Executes all `log2(n)` Stockham stages in shared `row_a`/`row_b`.
3. Uses exactly the global shader's
   `half_span=(n/2)>>stage`, `block=n/(2*half_span)`, `j=butterfly/block`,
   `k=butterfly%block`, and `a_local`, `b_local`, `sum_local`,
   `difference_local` formulas. Lanes iterate butterflies with stride 256.
4. Evaluates the same direct `cos/sin(sign*PI*j/half_span)` expression and complex
   arithmetic, with forward sign -1 and inverse sign +1.
5. Executes a real `workgroupBarrier()` after initial loading and after every
   Stockham stage. There is no grid-wide synchronization or intermediate host
   readback.
6. Stores the natural-order shared result to global ping-pong side
   `source_side XOR (log2(n)&1)`, exactly matching the parity of the same number
   of global stages.

A complete forward+inverse pair therefore has four fused FFT dispatches: forward
rows, forward columns, inverse rows, inverse columns. The separate normalization
by `1/(width*height)`, input-reset copy, and global memory barriers between axes
are common to both variants. Two equal forward/inverse axis sequences finish in
signal A. There is **no alternative output ordering**: forward outputs were
bit-identical to the validated global implementation, not merely compared after
an additional permutation.

## Measurement method

The six fixed inputs are the same heterogeneous complex samples used for the
previous direct/table baseline. Axes are at most 2048 and planes at most
1,048,576 complex values. All transforms execute on the GPU; an independent f64
CPU decimation-in-time FFT is used only after completion as an error oracle.
Global buffers continue to use HOST_VISIBLE | HOST_COHERENT memory, matching the
production allocation policy.

For every variant and layout:

- **Repeated median** is 24 measured paired transforms after four warmups. Each
  timed sample includes command reset/recording, common input-reset copy, all
  FFT/normalization dispatches and barriers, queue submit, and fence wait. It
  excludes final readback and checking.
- **Cold pair** is the first pair in a fresh workspace, with the same inclusions
  as a repeated pair but without preceding transforms.
- **One-time setup**, reported raw, includes Vulkan context/device creation,
  Naga/SPIR-V and pipeline creation, buffer allocation/input upload, descriptors,
  and command/fence allocation.
- **Cold full** below is one-time setup + cold pair. Driver-cache state is not
  controlled, so these are fresh-workspace rather than machine-wide cold numbers.

## Warm and cold results

Times are milliseconds. Speedup is direct/fused; values above one favor fused.

| Layout | Direct median | Fused median | Warm speedup | Direct/fused cold pair | Cold-pair speedup | Direct/fused cold full |
|---|---:|---:|---:|---:|---:|---:|
| 512x256 | 11.769382 | 1.456441 | **8.0809x** | 12.104356 / 1.906099 | 6.3503x | 227.928462 / 148.923190 |
| 256x512 | 11.762467 | 1.432449 | **8.2114x** | 12.010125 / 1.880909 | 6.3853x | 155.481288 / 142.866997 |
| 1024x256 | 29.086678 | 2.973671 | **9.7814x** | 29.538037 / 3.351895 | 8.8123x | 172.963650 / 147.893260 |
| 256x1024 | 29.100548 | 2.785534 | **10.4470x** | 29.498547 / 3.211894 | 9.1842x | 175.442596 / 147.158922 |
| 2048x512 | 127.156338 | 14.665832 | **8.6702x** | 127.667139 / 15.133488 | 8.4361x | 277.509608 / 167.834477 |
| 512x2048 | 132.321732 | 15.491957 | **8.5413x** | 132.807492 / 15.742363 | 8.4363x | 286.688364 / 171.776007 |

The raw log contains all repetition distributions. For example, the largest
2048-axis cases had these min..max ranges:

- 2048x512: direct 127.007902..127.787160 ms, fused
  14.607132..15.169038 ms.
- 512x2048: direct 131.969584..132.730792 ms, fused
  15.221269..15.659173 ms.

Cold-full context creation is a large fixed component, so full cold speedups are
only 1.09–1.67x in this run even though cold pair speedups are 6.35–9.18x. The
full run's fused Naga/SPIR-V/pipeline creation took 1.735–1.819 ms; earlier
first-use compilation was not used as a steady-state number.

## Dispatches, barriers, and resources

| Layout | Global FFT dispatches/pair | Fused FFT dispatches/pair | Reduction | Pair workgroup count | Workgroup barrier executions/pair |
|---|---:|---:|---:|---:|---:|
| 512x256, 256x512 | 34 | 4 | 30 | 1,536 | 12,800 |
| 1024x256, 256x1024 | 36 | 4 | 32 | 2,560 | 21,504 |
| 2048x512, 512x2048 | 40 | 4 | 36 | 5,120 | 48,128 |

Pair workgroup count is `2*(width+height)`. Barrier executions are
`2*(height*log2(width)+width*log2(height))`, each involving one line workgroup.
Thus fusion removes global dispatches and global intermediate traffic but adds
real per-stage workgroup barriers; dispatch reduction alone does not explain or
guarantee the measured win.

| Layout | Direct requested/allocated buffer bytes | Fused requested/allocated buffer bytes | Additional shared storage |
|---|---:|---:|---:|
| 512x256, 256x512 | 3,149,056 / 3,149,056 | 3,146,176 / 3,146,176 | 32,768 bytes/workgroup |
| 1024x256, 256x1024 | 6,294,976 / 6,294,976 | 6,291,904 / 6,291,904 | 32,768 bytes/workgroup |
| 2048x512, 512x2048 | 25,169,728 / 25,169,728 | 25,166,272 / 25,166,272 | 32,768 bytes/workgroup |

Fused Vulkan buffers are slightly smaller only because the uniform arena has
fewer per-stage records. The three complex input/ping-pong planes have identical
sizes. The fixed 32 KiB workgroup allocation is **not** included in those buffer
byte counts. Vulkan does not report the number simultaneously resident, so no
fabricated aggregate "peak shared VRAM" is claimed. Its per-workgroup peak is
known exactly and its aggregate residency is scheduler-dependent. Static shared
allocation can constrain occupancy, including at shorter line lengths.

## Correctness

Every timed layout passed the independent forward oracle and tighter roundtrip
requirement:

- Worst forward `max_abs`: **9.769557e-5**; required <=2e-4.
- Worst normalized roundtrip `max_abs`: **2.095476e-9**; required <=1e-6.
- Direct versus fused forward output: **exact max_abs 0.0 for all six layouts**.

Additional fused-only 512x256 known-signal checks also passed:

| Signal | Forward max_abs | Normalized roundtrip max_abs |
|---|---:|---:|
| Heterogeneous real R/G/B rows with different channel formulas | 3.695415e-6 | 1.047738e-9 |
| Off-center complex impulse | 1.073502e-9 | 5.820766e-10 |
| Alternating reversed rows with heterogeneous imaginary component | 7.665905e-6 | 8.731149e-10 |

## Commands and scoped checks

From `rust/`:

```sh
rustfmt --edition 2021 --check \
  crates/spektrafilm-gpu/examples/fft_bench.rs \
  crates/spektrafilm-gpu/src/reference/fft_bench.rs
cargo clippy -p spektrafilm-gpu --example fft_bench --no-deps -- -D warnings
cargo build --release -p spektrafilm-gpu --example fft_bench
timeout 110s ./target/release/examples/fft_bench --warmups 4 --repetitions 24
```

All checks and the bounded run passed. No existing production tests were rerun
because no production file changed.

## Parent integration candidate (standalone evidence only)

The fused result is meaningfully faster in this isolated experiment and merits a
bounded tiled-diffusion candidate, **not unconditional adoption**:

1. Port the fused line kernel and source-side parity scheduling into a separate
   candidate using the real six-binding PSF/signal resources and strict compiler.
2. Keep the queried shared-memory, invocation/size, dispatch-count, and maximum
   line checks at plan/pipeline creation. Reject unsupported configurations
   explicitly or retain the validated global path; never silently fall back to a
   CPU transform. Do not assume 4096/64 KiB lines fit just because 2048 fits.
3. Re-run the existing tiled tests plus direct/fused bit comparison at the actual
   tile FFT sizes before considering unified scheduling changes. Measure the
   real per-tile graph afterward; this experiment gives no 27 MP or end-to-end
   speedup estimate.

The evidence supports testing fusion of axes/stages, not adopting the previously
measured twiddle table or introducing a real-FFT redesign.
