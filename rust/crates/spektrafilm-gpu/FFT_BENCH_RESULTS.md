# Isolated global-Stockham twiddle experiment

Historical twiddle-only result. The follow-up fused shared-workgroup experiment
and its measured parent integration candidate are in `FFT_ROW_BENCH_RESULTS.md`.

Profiling scaffolding only. No production module, pipeline graph, recipe, or existing
source file was changed, and no large-image/27 MP run was attempted.

## Prototype paths

- `examples/fft_bench.rs` — standalone example launcher.
- `src/reference/fft_bench.rs` — bounded direct ash/Naga Vulkan 1.1 host harness,
  CPU-only independent radix-2 correctness oracle, and timing/allocation reports.
- `src/reference/fft_bench.wgsl` — global Stockham kernels, with direct
  trigonometry or a GPU-built per-stage twiddle table selected by uniform control.
  The WGSL is not declared by `reference/mod.rs` or included in production.

Reproduce from `rust/`:

```sh
cargo build --release -p spektrafilm-gpu --example fft_bench
timeout 110s ./target/release/examples/fft_bench --warmups 4 --repetitions 24
```

Repetition and warmup flags are hard-capped. The six fixed layouts have axes no
larger than 2048 and planes no larger than 1,048,576 complex values. The device
was an NVIDIA GeForce RTX 3060, Vulkan 1.1, driver version 2435908032. Naga
compiled SPIR-V 1.3 (the binary header version was checked), and Vulkan pipeline
creation succeeded. As in `GpuContext`, buffers use HOST_VISIBLE | HOST_COHERENT
memory; the prototype does not introduce a device-local-memory advantage.

## What is compared

Both alternatives preserve `diffusion_tiled.wgsl`'s Stockham source side,
row/column addressing, `j`/`k` butterfly indexing, forward `-1` and inverse `+1`
twiddle signs, and unnormalised FFT stages. The measured pair finishes with the
same `1/(width*height)` normalization as the production inverse crop. The direct
path evaluates `cos/sin(sign * PI * j / half_span)` per butterfly.

For each axis length `n`, stage `s`, and `half = (n/2) >> s`, the table kernel
writes entries `j = 0..half-1` at `base + n - 2*half + j`. Four small GPU build
dispatches cover both axes and both signs. The table therefore has
`2*(width+height-2)` complex values and is reused across every steady-state pair.
No table values are computed or uploaded by the CPU. The CPU FFT is used only
afterward as an independent error oracle, never to generate measured output.

## Timing and memory methodology

- **Cold pair**: wall time for command reset/recording, a common device-buffer
  input-reset copy, all global forward and inverse FFT stage dispatches and
  barriers, normalization, queue submit, and fence wait in a fresh Vulkan
  workspace. It excludes context/pipeline creation, allocation/upload, oracle,
  and readback. It is not a claim about an OS/driver-wide cold cache.
- **Table setup**: separately timed recording, four GPU table dispatches, submit,
  and fence wait. `table cold incl. build` below adds this to the table's cold
  pair, so cold comparisons include table creation as well as its bytes.
- **Repeated**: four untimed warmups followed by 24 repetitions of the same full
  paired-transform command. Medians are below; table setup is excluded. The
  common input-reset copy, CPU command encoding, submit, and fence wait remain
  included. Readback and CPU checking are excluded.
- **Memory**: logical requested Vulkan buffer bytes and driver allocation sizes
  include input, two ping-pong planes, the uniform arena, and (for table mode)
  the complete forward/inverse two-axis table. Descriptor pools, pipelines, and
  total process/VRAM use are not included. Driver allocated bytes equalled
  requested bytes in this run.

## Results

Times are milliseconds. `delta` is table median/direct median - 1; positive means
the table was slower. Positive acceleration would require a ratio above one in
the output, not merely additional memory traffic.

| Layout | Global FFT dispatches/pair | Direct median | Table median | Delta | GPU table build | Direct cold pair | Table cold incl. build |
|---|---:|---:|---:|---:|---:|---:|---:|
| 512x256 | 34 | 11.686360 | 11.764360 | +0.6674% | 0.455785 | 11.995283 | 12.231995 |
| 256x512 | 34 | 11.729669 | 11.790635 | +0.5198% | 0.436296 | 12.085974 | 12.133595 |
| 1024x256 | 36 | 29.051286 | 29.179638 | +0.4418% | 0.448545 | 29.455691 | 29.788245 |
| 256x1024 | 36 | 29.059985 | 29.242224 | +0.6271% | 0.455586 | 29.417130 | 29.684634 |
| 2048x512 | 40 | 127.043044 | 127.240991 | +0.1558% | 0.448035 | 127.551190 | 127.829972 |
| 512x2048 | 40 | 132.209735 | 131.914006 | -0.2237% | 0.453976 | 132.593430 | 132.438048 |

The unweighted sum of the six per-layout medians was 340.780079 ms direct versus
341.131854 ms table (direct/table = 0.998969; table 0.1032% slower). This is a
summary of these six measured cases, not a throughput model. The largest case's
repeated min/max ranges were 126.717110..127.305096 ms direct and
127.115904..127.458328 ms table for 2048x512; orientation reversed at 512x2048,
showing that sub-percent direction alone is not a robust speedup claim.

| Layout | Direct buffers Requested/allocated (MiB) | Table buffers Requested/allocated (MiB) | Twiddle table bytes |
|---|---:|---:|---:|
| 512x256 / 256x512 | 3.0032 / 3.0032 | 3.0151 / 3.0151 | 12,256 |
| 1024x256 / 256x1024 | 6.0034 / 6.0034 | 6.0231 / 6.0231 | 20,448 |
| 2048x512 / 512x2048 | 24.0037 / 24.0037 | 24.0430 / 24.0430 | 40,928 |

The requested-buffer total also increases by 256 bytes in table mode for its
four additional aligned setup-parameter records. Thus table bytes themselves
are fully included rather than hidden in a common workspace.

## Correctness

All 12 variant/layout runs passed against the independent f64 CPU decimation-in-
time oracle and against normalized GPU roundtrip input:

- Worst forward component `max_abs`: **9.769557e-5** (limit 2e-4).
- Worst normalized roundtrip `max_abs`: **2.095476e-9**.
- Worst GPU-built twiddle versus f64 CPU check: **3.192549e-7**.
- Direct versus table forward component error: **exactly 0.0 for every layout**.

## Interpretation

On this device and bounded workload, a GPU-generated per-stage table is **not an
empirically supported acceleration**: five layouts were 0.16–0.67% slower and one
was 0.22% faster, while adding 12–40 KiB of table storage and approximately
0.44–0.46 ms one-time build wall time. The table is too small for these runs to
support a claim of cache thrashing, but replacing trigonometry with loads also
produced no useful steady-state win. Cold cache variation is larger than the
consistent sub-percent steady-state difference. There is no basis here for a
broad FFT rework or for extrapolating any result to 27 MP.

## Shared-workgroup row alternative (not implemented)

No shared-row speedup is claimed. A correct version would need real workgroup
barriers and capacity/invocation checks for twiddle plus two complex ping-pong
lines. It could conceptually replace each axis's logarithmic global-stage series
with one global dispatch per axis and direction, before correctness and occupancy
are established:

| Layouts | Existing global FFT dispatches/pair | Hypothetical row dispatches/pair | Dispatch reduction |
|---|---:|---:|---:|
| 512x256, 256x512 | 34 | 4 | 30 (88.24%) |
| 1024x256, 256x1024 | 36 | 4 | 32 (88.89%) |
| 2048x512, 512x2048 | 40 | 4 | 36 (90.00%) |

Those are dispatch-count facts only, not measured time or evidence that shared
memory is appropriate at large line lengths.

## Scoped checks

```sh
rustfmt --edition 2021 --check \
  crates/spektrafilm-gpu/examples/fft_bench.rs \
  crates/spektrafilm-gpu/src/reference/fft_bench.rs
cargo clippy -p spektrafilm-gpu --example fft_bench --no-deps -- -D warnings
```

Both passed. Runtime compilation, six direct cases, six table cases, all error
checks, and the bounded full timing sweep also passed.
