# Real-input B FFT diffusion optimization

Status: **accepted and enabled by default on supported geometries**. The supported
path performs packed R+G FFTs plus a real-input B FFT with a half-width complex
spectrum. It retains the complete B PSF, FP32 arithmetic and scientific reference
tolerances. `SPEKTRAFILM_DIFFUSION_REAL_B=0` restores packed R+G/ordinary complex B;
`SPEKTRAFILM_DIFFUSION_PACKED=0` selects the legacy Scalar R/G/B path.
Descriptor-limited devices retain Scalar GPU execution; a real-width-unsupported
plan retains packed R+G/B. Neither condition permits a CPU fallback.

## Algorithm

For a real row of length `N`, pack adjacent samples into `M=N/2` complex values:

```text
z[n] = B[2n] + i B[2n+1]
Z[k] = FFT_M(z)[k]
E[k] = (Z[k] + conj(Z[M-k])) / 2
O[k] = (Z[k] - conj(Z[M-k])) / (2i)
X[k] = E[k] + W_N^k O[k], k = 0..M
```

The forward expansion writes all `M+1` unique real-spectrum bins into the other
signal ping-pong plane. Complex forward columns then operate on `M+1` independent
columns; that line count is intentionally not a power of two and does not alter the FFT length
or number of butterflies.

After independent full-width B-PSF multiplication and inverse complex columns,
inverse packing reconstructs `Z[k]` from `X[k]` and `conj(X[M-k])`, rotates by
`conj(W_N^k)`, and writes the width-M packed plane. Ordinary inverse Stockham rows
then produce adjacent real B pixels.

The real-row inverse is length `N/2`, so its unnormalized roundtrip carries a
factor of `N/2` where the original full complex transform carries `N`. The real-B
crop therefore uses `2/(N*height)` rather than `1/(N*height)`. An independent
small direct DFT roundtrip and a constant-frame regression test verify this
normalization. An initial prototype omitted this factor and failed the direct
scientific differential before any production installation; it was corrected,
not accepted as a visual tolerance issue.

## Scheduling and resources

R+G uses the existing shared complex schedule. Real B adds forward expansion and
inverse packing dispatches, but its row length and column count are reduced. On
the measured 4096x2048 geometry this changes the real rows to 2048 and the complex
column count to 2049, allowing shared-memory row transforms rather than another
4096-wide complex row transform.

For a normal two-axis frame:

- Scalar uses 21 fused operations per tile.
- Packed R+G/B uses 14.
- Packed R+G/real-B uses 16, including the two explicit packing phases but less
  arithmetic/memory traffic.

Scalar graph capacity remains a conservative upper bound. The existing two
frame-local complex signal buffers and the bounded three-channel PSF allocation
are sufficient; the half-spectrum is a layout within those buffers, not an extra
allocation. Expansion and packing write the other ping-pong plane to prevent peer
bin races. No auxiliary CPU transform, intermediate image readback, precision
reduction, PSF truncation or new persistent cache representation was introduced.
The 144-byte uniform and six-binding layout sizes are unchanged, so persistent
pipeline-cache schema did not need a bump.

## Correctness

The direct and fused production-schedule tests cover every PSF family, distinct
channel PSFs, split borders, non-square transforms, shared/global-line axes,
constant input and cold/warm/fresh-cache determinism.

- Real-B versus scientific CPU diffusion: worst max absolute error **5.13e-7**,
  inside the existing `1e-5` tiled-diffusion gate.
- Real-B fused/global-line versus Scalar: worst **1.56e-7**.
- Constant-frame normalization check: worst **3.58e-8**.
- All 176 GPU library tests, 21 integration tests, 26 mobile tests, Python
  fixtures, Android host tests, Clippy, formatting and diff checks pass with real
  B enabled by default. Process-global allocation/cache tests use one thread.

## Matched Mali A/B

Three fresh app-process harnesses ran Packed A / Real-B / Packed B on the actual
2048x1536 frame and four 4096x2048 tiles. Every trace confirmed its requested
mode and PSF build/hit transition. Packed A/B retained the previous hashes;
real-B cold/warm outputs were deterministic and all seven images decoded
non-black.

| Warm mode | Simulation times (ms) | Median |
|---|---:|---:|
| Packed R+G/B | 3562, 3553 | 3557.5 |
| Packed R+G + real B | 3156, 3049 | **3102.5** |

The matched median saving is **455 ms (12.8%)**. A no-environment-override
production smoke then logged `packing=rg+b-real`, `psf=build` followed by
`psf=hit`, and reproduced the exact candidate hash twice.

## Installed production roll

The real-B default APK and matching native ARM64 library were installed and
verified. A guarded actual UI confirmation produced one 17-frame develop run.
All complete responses reported GPU with no error, all images decoded non-black,
and frame 1 matched the real-B harness output. Startup reported
`Shader prewarm: loaded blob, 314 ms`.

| Roll #58 metric | Scalar | Packed R+G/B | Packed R+G + real B |
|---|---:|---:|---:|
| Native request to final `roll.json` commit | 89.631 s | 73.288 s | **63.760 s** |
| Actual confirmation tap to final commit | — | — | **64.170 s** |
| Sum of 17 `developMs` values | 88.808 s | 72.529 s | **62.959 s** |
| Sum of `simulateMs` values | 76.828 s | 61.556 s | **51.174 s** |
| Mean frame development time | 5.224 s | 4.266 s | **3.703 s** |
| Median frame development time | 5.184 s | 4.153 s | **3.611 s** |

This saves another **9.528 s (13.00%)** over the already installed packed
production run, and **25.871 s (28.86%)** over the original Scalar production
run, using the same request-to-final-commit boundary.

Installed APK SHA-256:
`258bc8055a567085f385008733603a916ecadce5b943dd8ef322c4be02f9bda7`.
Installed native ARM64 SHA-256:
`54a355520af9ceb507f93982f9ef3bf4347bd17c79af3ee193f8b077bc810314`.

## Output deltas under the accepted tolerance contract

Real-B output changes FP32 operation ordering and is intentionally not described
as byte-identical to the previous packed or Scalar paths. The complete proof set
asserts scientific differentials, deterministic output, valid images and GPU
completion rather than metadata/hash equality.

Packed cold/warm comparison frame versus its predecessor: 43,167 changed pixels
(1.37%), mean absolute channel difference 0.01238 code values, maximum JPEG-domain
difference 9 code values. Real-B SHA-256:
`ad9ced059cd1b2a9878fa1915cc5182e32428e9b3e0d305b1a786090458412e5`.

Across all 17 installed production frames, 793,844 of 53,477,376 pixels changed
from the packed predecessor (1.48%). The mean of per-frame mean absolute channel
differences was 0.01427 code values; the worst per-sample JPEG-domain delta was
13 code values. Every per-frame difference and image statistic is available in
the evidence below.

## Evidence

- `/tmp/opencode/spektrafilm-pipeline-bench/real-b-prototype-device.json`
- `/tmp/opencode/spektrafilm-pipeline-bench/real-b-packed-a-device.log`
- `/tmp/opencode/spektrafilm-pipeline-bench/real-b-candidate-device.log`
- `/tmp/opencode/spektrafilm-pipeline-bench/real-b-packed-b-device.log`
- `/tmp/opencode/spektrafilm-pipeline-bench/real-b-production-default-device.log`
- `/tmp/opencode/spektrafilm-pipeline-bench/real-b-production-roll.json`
- `/tmp/opencode/spektrafilm-pipeline-bench/real-b-production-roll.log`
- `/tmp/opencode/spektrafilm-pipeline-bench/real-b-production-roll-final.json`

The earlier independent R+G result and adoption history remain in
[PACKED_DIFFUSION_BENCH_RESULTS.md](PACKED_DIFFUSION_BENCH_RESULTS.md).
