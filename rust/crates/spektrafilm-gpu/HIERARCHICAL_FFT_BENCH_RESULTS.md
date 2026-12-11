# Four-step long-axis FFT diffusion

Status: **enabled by default for supported 4096 and 8192 axes**. Other oversized
axes use the previous whole-line global-path. `SPEKTRAFILM_DIFFUSION_HIERARCHICAL=0`
selects that previous path for bitwise rollback/differentials; neither choice
permits CPU execution. This is a correctness-and-throughput improvement, not a
claim that full-resolution mobile latency is solved.

## Algorithm and scheduling

For `N1 = 64` and `N2 = N / 64`, each axis uses:

```text
A[n1,k2] = sum(n2) x[n1 + 64*n2] * W_N2^(n2*k2)
T[n1,k2] = A[n1,k2] * W_N^(n1*k2)
X[k2 + N2*k1] = sum(n1) T[n1,k2] * W_64^(n1*k1)
```

The first graph dispatch computes the independent length-N2 transforms and cross
twiddle. The second computes length-64 transforms and writes natural-order
output. Each 256-invocation workgroup holds 1024 complex values across eight or
sixteen independent shared sub-transforms; every lane performs two butterflies
per stage. Existing graph barriers provide the global phase dependency;
there is no additional frame submission, host image work, or intermediate
readback.

Phases use `s -> s^1 -> s`, including 8192 axes, so second-phase transposition
never aliases its input. Row workgroups batch adjacent transforms and column
workgroups batch eight or sixteen adjacent physical columns; both transpose only
shared-memory I/O lanes, avoiding the former scalar lane strides. Host dispatch
sizing includes a complete tail batch for odd real-B line counts. Real-B uses its actual transform length: an
8192 full-width real row is a 4096 packed row, and a real-B column may have
`N/2+1` physical lines without mistaking that stride for transform length.

Ordinary transformed PSFs write their cache only in the second phase. Compact
real-B setup instead finishes a hierarchical full-spectrum PSF in the opposite
signal plane before the existing compact-copy dispatch: its temporary cache
binding aliases `signal_a`, so direct transposed cache writes would race unread
phase-one inputs.

Long-axis arithmetic is not expected to match the old Stockham hash. Acceptance
uses the existing scientific diffusion limit `1e-5`, the public fixture limit
`2e-4`, and bit-identical independent hierarchical recordings/cold-warm output.
The global-line rollback was separately verified bit-identical to global stages.

## Correctness evidence

`hierarchical_long_axes_match_global_stages_within_diffusion_tolerance` covers
4096×256, 512×4096 and 8192×128 against the unchanged global-stage pipeline. With
the rollback environment set, the same cases are bit-identical.

Scalar, packed R+G and real-B differentials cover 512×256, 4096×256, 512×4096
and 8192×128. The 512×4096 case exercises hierarchical columns with 257 physical
real-B lines, a partial adjacent-column workgroup, and compact-PSF construction;
it initially exposed and now prevents the aliased-cache race described above.
The 8192×128 case exercises real-B's 8192-to-4096 row reduction. Every diffusion
family retains its independent CPU/scalar differential, and small-axis Stockham
output remains bit-identical.

The real 4096×3072 full-resolution negative now completes with radius 1522,
four 8192×8192 tiles, strong halation, strict GPU execution and the unchanged
3 GiB guard. No CPU fallback or reduced diffusion scale is used.

## Matched RTX 3060 results

The 2048×1536 heavy frame uses four 4096×4096 tiles and the same Vision3 50D /
2383 recipe in both variants. It includes halation 2.5, Pro-Mist 0.5 at default
spatial scale, grain, glare, calibrated output, and final JPEG creation.

| Stage | Previous global line | Selected four-step | Speedup |
|---|---:|---:|---:|
| Cold camera diffusion | 48.252 s | **8.571 s** | **5.63x** |
| Warm camera diffusion | 45.047 s | **5.587 s** | **8.06x** |
| Warm total simulation | 45.922 s | **6.471 s** | **7.10x** |

Halation is approximately 22–23 ms in both variants. Against the previous JPEG,
the four-step output's mean absolute code-value differences by RGB channel are
0.01336, 0.01270 and 0.01812; maximum channel deltas are 6, 6 and 9. This is an
operation-order difference, not a claim of JPEG hash parity.

### Full-resolution result and rejected layout variants

The original 4096×3072, radius-1522 request completed with these four-step
results:

| Four-step layout | Cold diffusion | Warm diffusion | Disposition |
|---|---:|---:|---|
| 64x64 / 64x128, simple global addressing | **72.287 s** | **47.432 s** | **Selected** |
| 128x64 orientation for 8192 | 65.736 s | 48.638 s | Not selected |
| Alternative contiguous/coalesced mapping | 59.476 s | 54.020 s | Rejected for warm throughput |

The full frame therefore remains too slow for a mobile-latency claim. Its main
value here is verified completion and a substantial heavy-frame improvement over
the slow global-by-stage implementation at 4096. A completed previous full-size
global-line execution is unavailable, so **no full-size speedup ratio is claimed**.

Historical pre-alias-fix full-frame SHA-256 (not a current correctness golden):
`91e7df92d8c152e0c245726fdef9bfce783361f780cc50d45ef0c8d30550eef7`.
The rejected addressing experiment produced the same hash, confirming that the
arithmetic remained unchanged; the 128x64 factorization has different operation
order and was not expected to share it.

## Evidence

- `/tmp/opencode/spektrafilm-fullres/profile-heavy-2048.log` — previous path.
- `/tmp/opencode/spektrafilm-fullres/profile-hierarchical-2048.log` — selected path.
- `/tmp/opencode/spektrafilm-fullres/full-camera-hierarchical-a.log` — selected full-size path.
- `/tmp/opencode/spektrafilm-fullres/full-camera-hierarchical-b.log` — 128x64 experiment.
- `/tmp/opencode/spektrafilm-fullres/full-camera-hierarchical-c.log` — addressing experiment.

No APK or native ARM64 artifact was installed as part of this experiment. Phone
throughput, descriptor-range acceptance, and memory pressure still require
separate on-device validation.

## Adjacent-column I/O and compact-PSF alias correction

A second independent review identified the former column-transpose memory layout
as the dominant remaining host cost. Timestamps attributed 87.1% of warm
full-frame diffusion to column phases. The updated workgroups cover two or four
adjacent columns and transpose only their I/O lanes, leaving butterfly arithmetic
unchanged. The host calculates a complete tail batch for each odd physical line
count.

Adding the 512×4096 packed/real-B differential also exposed a separate existing
race: compact real-B setup bound its temporary full-spectrum destination to the
same `signal_a` plane read by the hierarchical second phase. The boundary case
failed with `9.56e-2` maximum error before correction and the global-line
rollback passed. Completing that full spectrum in `signal_b` before the existing
compact copy reduced the selected-path error to `1.341104507e-7`; every scalar,
packed and real-B case now stays within `1e-5`. The corrected full-frame JPEG is
therefore not expected to match the historical hash above.

Matched fresh RTX 3060 runs retain radius 1522, four 8192×8192 tiles, packed R/G
plus real-B, strong halation, default diffusion scale and strict GPU execution:

| Stage | Previous column layout | Adjacent-column I/O, runs A / B | Speedup, A / B |
|---|---:|---:|---:|
| Cold camera diffusion | 73.277 s | **17.875 / 16.049 s** | **4.10x / 4.57x** |
| Warm camera diffusion | 47.828 s | **10.788 / 12.203 s** | **4.43x / 3.92x** |
| Warm total simulation | 52.002 s | **13.992 / 15.384 s** | **3.72x / 3.38x** |

Both optimized fresh processes produced valid non-black 4096×3072 strict-GPU
JPEGs with byte-identical output and SHA-256
`4cb4028e572a7a25f9abe039696c645320462f7039dfc709be900d48924df5a0`.
The entire Rust workspace suite, scoped Clippy, formatting and whitespace checks
pass. Raw evidence is under `/tmp/opencode/spektrafilm-fullres/`:

- `current-full-review.log` — immediately preceding full-frame baseline.
- `coalesced-columns-differential.log` — selected-path numerical acceptance.
- `coalesced-full-camera.log` and `coalesced-full-camera-b.log` — independent
  optimized cold/warm full-frame replications.
- `coalesced-workspace-tests.log` — complete workspace validation.

No CPU fallback, reduced PSF/scale/precision/resolution, additional frame
submission, or intermediate image readback was introduced.

## 1024-value workgroups

The immediate follow-up uses the existing compact array capacity in both shader
variants. Each hierarchical workgroup now processes 1024 complex values across
8/16 sub-transforms rather than 256 values across two/four. Its 256 lanes each
perform four I/O elements and two butterflies per stage, reducing hierarchical
workgroup and barrier counts by 4x and widening row/column global I/O. Host row
and column counts use the same bound, including complete real-B tails. Butterfly
formulas, twiddle expressions, phase ping-pong and compact-PSF lifetime handling
are unchanged.

Matched fresh-process full-frame results, aligned by replicate:

| Stage | 256 values, runs A / B | 1024 values, runs A / B | Speedup, A / B |
|---|---:|---:|---:|
| Cold camera diffusion | 17.875 / 16.049 s | **7.877 / 9.156 s** | **2.27x / 1.75x** |
| Warm camera diffusion | 10.788 / 12.203 s | **5.118 / 4.995 s** | **2.11x / 2.44x** |
| Warm total simulation | 13.992 / 15.384 s | **8.326 / 8.181 s** | **1.68x / 1.88x** |

Against the original 47.828-second pre-review warm diffusion result, these new
runs are 9.35x and 9.57x faster. Both remain strict-GPU, four-tile, radius-1522
4096×3072 executions. Their outputs are byte-identical to each other and to the
256-value optimized reference, retaining the corrected full-frame SHA-256
`4cb4028e572a7a25f9abe039696c645320462f7039dfc709be900d48924df5a0`.
The sub-10-second warm gate therefore passes on both fresh replicates.

Evidence:

- `1024-value-differentials.log` — scalar long-axis and packed/real-B checks.
- `1024-full-camera-a.log` and `1024-full-camera-b.log` — independent optimized
  cold/warm full-frame replications.
- `1024-workspace-tests.log` — complete workspace validation.

## Garnet device check and large-axis blocker

The current ARM64 harness and genuine heavy DNG were run on Garnet
(2312DRA50G) through `/data/local/tmp/spektrafilm-four-step`, without installing
an APK or touching a user roll. The pushed executable and DNG hashes matched the
host copies. The 2048×1536 heavy recipe used 4096×4096 tiles and selected Scalar
packing because of the device's descriptor-range limits. After 52.967 s of
recipe preparation, camera diffusion stopped advancing for approximately
13 minutes with no image or timing result; the temporary process was stopped.

A much smaller scalar long-axis differential then failed with Vulkan
`ERROR_DEVICE_LOST` after 62.76 s. Repeating that exact case with
`SPEKTRAFILM_DIFFUSION_HIERARCHICAL=0` also failed with `ERROR_DEVICE_LOST`
after 40.26 s. In both cases the separate global-stage reference completed and
the large-axis fused/whole-line candidate reset the queue before comparison.
This blocker therefore is not specific to the 1024-value workgroups: it also
affects the existing whole-line rollback on this Adreno device. Whether the
reset is a watchdog, an illegal access, or another driver failure remains
unproven. No Garnet speedup or heavy-frame latency is claimed.

A subsequent ordinary 256×192 no-effects strict-GPU develop completed
successfully, demonstrating that the device recovered and ordinary Vulkan work
remains functional. Its pulled JPEG is valid and non-black (18,242 bytes, RGB
means 57.584 / 52.001 / 45.332). This does not validate large-axis diffusion or
provide a matching numerical differential for it.

Evidence:

- `garnet-1024-stalled.log` — heavy-frame run stopped before a result.
- `garnet-hier-1024-small.log` — selected candidate's device loss.
- `garnet-hier-rollback-small.log` — whole-line rollback's device loss.
- `garnet-sanity-fast-256.log` and `garnet-sanity-fast-256.jpg` — subsequent
  ordinary strict-GPU develop acceptance.

The next device investigation should isolate a single 4096 row/column and use
Adreno reset diagnostics, rather than repeating the unattended heavy run. The
host's successful RTX results are not evidence of mobile acceptance.

## Xiaomi 15T Pro (Klimt) acceptance and matched rollback

Klimt was tested separately at `192.168.2.126:44985`, model 2506BPN68G, after the
Garnet investigation. No result was extrapolated from Garnet or the RTX host.
Only `/data/local/tmp/spektrafilm-four-step` was populated; host/device hashes
matched for the DNG, `libraw.so`, clean test binary and develop harness. No APK
was installed and no roll was modified.

The clean 8192-row differential passed in two fresh bounded processes in
**4.12 / 4.14 s**, including independent custom and production numerical checks.
`SPEKTRAFILM_DIFFUSION_HIERARCHICAL=0` then passed bit-identically in **3.93 s**.
This satisfied the small-case gate before any heavy development:

- `klimt-clean-8192-a.log` and `klimt-clean-8192-b.log` — default acceptance.
- `klimt-clean-8192-whole-line.log` — matched bit-identical rollback.

Two fresh 2048×1536 heavy processes then completed with the real DNG, four
4096×4096 tiles, radius 761, halation 2.5, Pro-Mist 0.5 at default spatial scale,
packed R/G plus real-B, and strict GPU execution. A separate fresh cold-only
process supplied an independent cold output for byte comparison.

| Stage | Default 1024-value runs A / B | Klimt whole-line rollback |
|---|---:|---:|
| Cold camera diffusion | 6.682 / 6.903 s | **50.429 s** |
| Warm camera diffusion | **4.580 / 4.595 s** | **37.812 s** |
| Warm total simulation | **5.869 / 5.890 s** | **39.369 s** |

The default mean warm diffusion is 4.587 s versus 37.812 s (8.24x); mean warm
simulation is 5.880 s versus 39.369 s (6.70x). These are direct Klimt timings,
not RTX or Garnet extrapolations. Every selected-path JSON reported `backend=gpu`
and `gpuError=null`, and every selected-path process exited successfully.

Both warm JPEGs and the independent cold JPEG are byte-identical, valid 2048×1536
non-black RGB images of 612,041 bytes, with SHA-256
`c93cd1bcd4366cfa112e4eab93dd3e1184d525b366eb5fe92a59d2480d4441ac`.
Their RGB means are 49.942 / 43.453 / 35.777. A current-host develop with the
identical recipe had means 49.945 / 43.458 / 35.782; mean absolute Klimt-versus-
current-host JPEG differences by RGB channel were 0.168 / 0.156 / 0.221, with
maximum channel deltas 11 / 7 / 13. No cross-device byte-identity claim is made.

The whole-line performance reference also completed and produced a non-black
JPEG, but its mean RGB values are 59.154 / 53.801 / 46.640 and its SHA-256 is
`656d7d5c53bc7bf958c579103d68f6aac6e05d290021953103024bebfee9a181`. The large
cross-variant pixel delta was investigated rather than hidden: the old host
`profile-heavy-2048.jpg` and `profile-hierarchical-2048.jpg` historical artifacts
have means 59.157 / 53.806 / 46.645 and 59.156 / 53.806 / 46.645 respectively,
closely matching Klimt's rollback, while Klimt's default closely matches the
current host. This is consistent with the separately retained compact-PSF
correctness/history change, not proof of a Mali-specific arithmetic fault.
Cross-variant JPEG hashes are therefore **not** treated as a numerical-equality
gate. The performance ratio uses actual execution time only; numerical acceptance
for the selected default path comes from the fresh default differentials,
current-host comparison, public regressions, and cold/warm reproducibility.

Evidence:

- `klimt-1024-heavy-2048.log` and `klimt-1024-heavy-2048-b.log` — independent
  cold/warm default trials.
- `klimt-1024-heavy-2048-cold.log` — separate cold reproducibility trial.
- `klimt-whole-line-heavy-2048.log` — matched whole-line performance reference.
- `host-1024-heavy-2048.log` — current-host numerical/performance reference.
- Corresponding pulled JPEGs under `/tmp/opencode/spektrafilm-fullres/`.

No Garnet heavy result or mobile root-cause claim is added by these successful
Klimt tests. The Adreno large-axis blocker remains open and device-specific.

## Garnet fresh-driver minimization and remaining blocker

A subsequent investigation began with an explicitly requested Garnet reboot and
waited for ADB plus `sys.boot_completed=1`. Android reassigned its Wi-Fi ADB
endpoint to `192.168.2.244:38097`; only that explicit serial was used afterward.
The fixture directory was retained rather than wiped. Host/remote SHA-256 values
matched for the DNG, `libraw.so`, and each repushed test binary. No APK, app roll,
or unrelated app data was touched, and Klimt was not contacted.

Pre-reboot timings are not treated as matched performance results. The important
new result is that the failure is **driver-state/run dependent even with a clean
uninstrumented test**, rather than a deterministic numerical error on every run.
A new focused test,
`hierarchical_8192_rows_match_global_stages_within_diffusion_tolerance`, uses
the established independent global-stage/custom/production differential without
any debug branches:

- Its first clean ARM64 execution passed in 47.26 s with a full 8112x48 image,
  8192x128 FFT, 198 global dispatches and 45 fused dispatches.
- The immediately repeated identical execution failed in 56.74 s: the integrated
  recording returned zero at component zero instead of `-0.057747126`.
- The same clean test with `SPEKTRAFILM_DIFFUSION_HIERARCHICAL=0` passed
  bit-for-bit in 49.20 s with 198 global and 36 whole-line dispatches.
- The clean binary's host/remote SHA-256 was
  `d168c510021e1ab1ae36c858ebdffb97cd305063defc08c5b15b10a5deea85c8`.
- Raw evidence: `garnet-clean-8192-exact.log`,
  `garnet-clean-8192-exact-repeat.log`, and
  `garnet-clean-8192-whole-line.log` under
  `/tmp/opencode/spektrafilm-fullres/`.

### What the temporary probes established

Single full-pipeline `8192x128` hierarchical row-phase dispatches completed.
Eighteen independent repetitions of phase zero also passed in 41.16 s, and nine
dependent phase-zero/phase-one pairs passed in 41.34 s. Repetition, workgroup
count, and the two-dispatch four-step dependency alone are therefore not enough
to reproduce the failure. The earlier isolated 4096-row/column checks likewise
do not establish mobile acceptance of a whole diffusion graph.

The failure sometimes appears as `ERROR_DEVICE_LOST` at a **later**
`vkQueueSubmit`, and sometimes as a successful fence with one or more RGB output
channels left at their initial zero values. Consequently, an individual green
fence or successful metadata result is not proof that all prior dispatches ran.

One temporary one-channel predecessor was bisected by executed operation count.
A prefix through inverse column (operations 0..14) allowed the following complete
large graph to write every output value. Adding the final crop made the following
submission fail; reducing only that crop to one pixel still caused a later queue
loss. Replacing crop by the same-shaped bypass/output write also failed. Retaining
every predecessor buffer owner until process exit did not fix it, and changing
`SPEKTRAFILM_GPU_DEVICE_LOCAL` did not fix it. This rules out a particular crop
extent and the tested buffer-lifetime/placement changes, but does not prove which
driver operation faults.

Corrected one-shot subtraction probes, distinct from the earlier invalid harness
which accidentally removed an entire suffix, narrowed the adverse sequence:

- Removing scalar multiply while retaining inverse column and crop allowed the
  next full graph to complete.
- Removing inverse column while retaining multiply and crop also allowed it.
- Removing input setup while retaining multiply, inverse column and crop still
  reproduced partially unwritten output.

These were temporary invalid-output arithmetic experiments for isolation only,
not candidate image-processing changes. They establish that the complete scalar
multiply -> inverse-column -> output-write sequence is involved. They do not prove
an illegal address, a shader race, or a time-limit/watchdog fault.

The compact 16 KiB pipeline also reproduced partial output loss, so the static
32 KiB workgroup declaration is not required for the failure. A scalar multiply
out-of-place ping-pong experiment still failed at the next queue submission, and
direct `psf_cache[index]` addressing still produced an unwritten channel. Both
experiments were reverted rather than retained as speculative changes. GPU
timestamp instrumentation itself failed to complete the large graph within the
120 s device bound, so it supplied no reliable execution duration and cannot
support a watchdog claim.

Relevant raw probes include:

- `garnet-fresh-full-rows8192x128-hier-p0.log`,
  `garnet-fresh-repeat18-full-rows8192x128-hier-p0.log`, and
  `garnet-fresh-repeat9-pairs-full-rows8192x128.log`;
- `garnet-fresh-prefix14-before-large.log`,
  `garnet-fresh-one-pixel-before-large.log`,
  `garnet-fresh-bypass-final-before-large.log`, and
  `garnet-fresh-retained-before-large.log`;
- `garnet-fresh-fixed-skip-multiply-before-large.log`,
  `garnet-fresh-fixed-skip-inverse-column-before-large.log`, and
  `garnet-fresh-fixed-skip-input-before-large.log`;
- `garnet-fresh-large-sequence-compact.log`,
  `garnet-fresh-out-of-place-one-channel-before-large.log`, and
  `garnet-fresh-direct-psf-one-channel-before-large.log`;
- `garnet-fresh-large-sequence-timestamps.log` and
  `garnet-clean-kernel-gpu-diagnostics.log`.

All temporary `[DEBUG-garnet-*]` instrumentation and split-submission /
allocation-lifetime harness changes were removed. The final source change is the
focused regression above plus this evidence; the unsuccessful arithmetic and
scheduler experiments are not present in the current implementation.

### Remaining evidence and acceptance gate

The mechanism is still unproven: no watchdog, out-of-bounds access, barrier race,
or numerical race is claimed. `dmesg` access is denied to the Android shell, so a
privileged Adreno/KGSL fault/reset report is still required, ideally alongside a
vendor GPU capture of the failing graph. A driver-level trace must correlate the
actual fault with the multiply/inverse/output sequence; another host differential
or shader review alone cannot prove it.

No new heavy-frame run, JPEG acceptance claim, Garnet speedup, or mobile latency
conclusion is made. Repeating the full heavy recipe is gated on a bounded small
repro passing reliably on the target phone. The complete Rust workspace,
scoped Clippy, formatting and whitespace checks pass on the host; these are host
checks, not mobile validation. Raw host logs are
`garnet-clean-host-workspace-tests.log`, `garnet-clean-host-clippy.log`,
`garnet-clean-host-format.log`, and `garnet-clean-git-diff-check.log`.
