# Spatial / stochastic resolution-independence baseline

Spec: [#51](https://github.com/Meta502/spektrafilm-app/issues/51) · Ticket: #52
Status: **frozen pre-change baseline** (append new evidence; do not rewrite).

This record freezes the engine state before the resolution-independence
arithmetic revision. It exists so a later red result can be distinguished from a
pre-existing one. It does not promote any provisional measurement into a new
mandatory target.

## Provenance

- Engine repository: `Meta502/spektrafilm`
- Baseline commit: `2bccb22` (`feat/exact-balanced-geometry`, the revision the
  app pins), plus the authorised pre-work commit `9ce441f` that refreshed three
  stale print-RGB snapshots and one stale lut-mode assertion.
- Integration branch: `integration/resolution-independence-51`
- Captured environment: CPython 3.13.11, numpy 2.5.5, scipy 1.18.1,
  colour-science 0.4.7, scikit-image 0.26.0, numba 0.68.1, OpenImageIO 3.1.20,
  pyfftw 0.15.1.
- Machine-readable evidence: `tests/baselines/spatial_resolution_baseline.json`,
  produced by `python -m tests.diagnostics.baseline --output …`.

## Diagnostic harness

`tests/diagnostics/` is test-only (no production tap or readback):

| Module | Purpose |
| --- | --- |
| `metrics.py` | PSF energy, radial/impulse/edge/sinusoidal response, MTF, per-axis isotropy, equal-area moments, lag covariance, native-detail energy, halo annulus, seam/border discontinuity. |
| `fields.py` | Analytic matched-scene fixtures, 35 mm virtual-pitch convention, aspect/orientation/odd/transposed geometry matrix, area resampling, provenance. |
| `analytic.py` | Analytic references and deliberate corruptions (shift, extra blur, energy loss, seam, anisotropy, covariance mismatch, border duplication). |
| `baseline.py` | Captures this record across pitches and operators. |

`tests/test_diagnostics.py` proves both directions: known-good analytic cases
pass, and every deliberate corruption is rejected by the matching metric
(19 tests).

`tests/test_lens_blur_spatial_contract.py` encodes the required lens-blur
contract as two **strict xfails** at this baseline (see below); ticket #53 flips
them to passing.

## Gate inventory at this baseline

| Gate | Result | Notes |
| --- | --- | --- |
| Python engine suite (non-GUI) | **PASS** — 659 passed, 1 skipped, 2 xfailed | The 2 xfails are the lens-blur contract above. GUI suite excluded only because `qtpy`/`napari` are not installed in this environment. |
| Rust core + CLI (`cargo test -p spektrafilm -p spektrafilm-cli`) | **PASS** | |
| Rust GPU (`cargo test -p spektrafilm-gpu`) | **PASS serially** (21 + 1 + 2) | The default parallel test binary **SIGSEGVs** on this host (RTX 3060 + llvmpipe); individual tests pass and the serial run is green. Treat the parallel crash as a driver-concurrency environment fact, not a code pass. |
| Physical device (Garnet / Adreno) | **NOT RUN** | Mobile crate lives in the app repo; a gate run needs the NDK mobile build and copied fixtures. |
| Physical device (Klimt / Mali) | **UNAVAILABLE** | No Klimt device attached. Physical acceptance for Klimt stays explicitly open. |
| Related bounded-region work (#42) | **NOT LANDED** | No #42 bounded-region/64 MiB work exists in the pinned engine or its branches; this revision is the actual integration baseline. |

## Measured pre-change behaviour

All lens-blur numbers use a **fixed physical** sigma of 30 µm; only the sampling
pitch changes.

| pitch (µm) | sigma (px) | edge 10–90 (µm) | MTF sigma (px) |
| --- | --- | --- | --- |
| 15.0 | 2.00 | 76.31 | 2.014 |
| 12.0 | 2.50 | 77.54 | 2.524 |
| 10.2 | 2.94 | 77.25 | 2.975 |
| **10.0** | **3.00** | **81.15** | **2.785** |
| 9.8 | 3.06 | 81.16 | 2.852 |
| 8.0 | 3.75 | 81.45 | 3.578 |

At the σ = 3 px boundary the physical edge width jumps from ~77.3 µm to
~81.2 µm (~5%) and the physical MTF sigma drops ~8%, even though the physical
sigma never changed. Cause: `fast_gaussian_filter`/`gaussian_filter_channel`
switch from a reflect-mode FIR kernel to a sample-replication IIR kernel at
σ ≥ 3. The three-pixel threshold is a pixel-domain implementation artifact, not
a photographic control.

Two further resolution-dependent behaviours are recorded for later tickets:

- **Grain equal-area moments** are already stable across pitch for this model
  (variance ≈ 0.0032 at 4 µm and 8 µm over an 8 µm aperture).
- **Microstructure** is a no-op at the shipped 30 nm default because
  `30 nm / pitch` is far below the 0.05 px activation gate (variance = 0). When
  activated with a 2 µm physical blur, its cross-channel covariance is ≈ 0,
  i.e. the current implementation draws an **independent** clumping field per
  channel instead of the specified single shared scalar field. Ticket #61 owns
  the fix.
- **Print glare** at the default 0.03 strength is a very small veil
  (variance ≈ 4e-8); its lag covariance grows with the pixel-valued blur
  (0.05 at 0.5 px, 0.80 at 4 px), confirming the blur is currently a pixel
  quantity rather than a canonical-reference quantity.

## Hardware / authorization limits

- Only a Garnet/Adreno device is attached; no Klimt/Mali. Missing hardware
  leaves the corresponding physical acceptance **open**, never green.
- No `4096`/`6144` full-frame admitted plan was executed on device; those are
  validation targets, not a new admission or latency promise.
- This baseline was captured on the local integration branch. No engine commit
  was pushed and the app pin/lockfile was not changed (separate authorization).

## Pause status

The only pre-existing reds were the three stale print-RGB snapshots and the
stale `mult_usm_amount` assertion; both were repaired in the authorised pre-work
commit as test-only drift corrections. No other baseline-red gate was found on
host. The GPU parallel-test SIGSEGV is recorded as an environment fact and does
not change arithmetic or thresholds.

## Post-change result (ticket #53)

Ticket #53 replaced the pixel-domain FIR/IIR dispatch with one continuous
response: an area-integrated separable Gaussian with reflect boundaries for
small sigma, and an FFT Gaussian with reflect padding for large sigma (both
approximate the same continuous physical Gaussian at a fixed 4.5-sigma support).
The scalar Rust Reference and the Balanced/GPU spatial filters now share the same
area-integrated taps. The old `sigma=3` switch is retained only as an internal
performance choice and no longer changes output.

Measured with the same fixed physical sigma of 30 µm:

| pitch (µm) | sigma (px) | edge 10–90 (µm) | MTF sigma (µm) |
| --- | --- | --- | --- |
| 15.0 | 2.00 | 77.58 | 30.57 |
| 12.0 | 2.50 | 78.07 | 30.52 |
| 10.2 | 2.94 | 77.83 | 30.53 |
| 10.0 | 3.00 | 77.53 | 30.39 |
| 9.8 | 3.06 | 77.57 | 30.40 |
| 8.0 | 3.75 | 77.26 | 30.48 |

Spread across the old boundary: **1.0% edge width** and **0.6% MTF sigma**
(previously ~5% and ~9%). The contract tests in
`tests/test_lens_blur_spatial_contract.py` are now plain passing tests; the
Balanced conformance test exercises small and large sigma against the Reference.

The same foundation propagates to the Halation fit/unified reference and to the
Print-glare small-blur kernel, which now all consume the shared area-integrated
taps. The two affected Python↔Rust parity fixtures (`diffusion_gray`,
`spatial_gray`) were regenerated deliberately for this intended arithmetic
revision; the non-spatial fixtures were numerically identical and left untouched.

The Microstructure per-channel-independence defect and the Print-glare
pixel-valued blur remain open for tickets #61 and #62 respectively.

## Post-change result (tickets #58 and #59)

Scanner lens-blur, scanner unsharp radius, and single-layer Grain post-blur are
now interpreted as **canonical-2048 reference pixels** and converted through the
effective physical pitch (`canonical_reference_pitch_um / pixel_size_um`). At the
2048 anchor the stored value is unchanged; at 3072 it scales by 1.5, so the
physical optical response is preserved. The unsharp gain and the Grain particle
model are unchanged. The Grain post-blur's hard `> 0.4 px` gate is removed: the
area-integrated Gaussian approaches identity continuously, so small stored
values are no longer silently dropped.

Host coverage added in `tests/test_optical_scale.py`,
`tests/test_scanner_canonical.py`, and `tests/test_grain_canonical.py` verifies
the 2048 anchor, 3072 scaling, physical scanner MTF/overshoot stability,
equal-area Grain moments, and the removal of the subpixel gate. The
`diffusion_gray` and `spatial_gray` parity fixtures were regenerated for the
scanner-unsharp arithmetic change; non-spatial fixtures were numerically
identical and left untouched. Rust and Balanced GPU conformance share the same
canonical scale helper and the lens/scanner differential test now exercises
meaningful post-scale sigmas on both sides of the old 3-px boundary.

## Post-change result (ticket #60)

Layered Grain post-blur uses the same canonical-2048 conversion as the
single-layer path. The dye-cloud sigma keeps the existing scientific
density/particle relationship (`blur * sqrt(od_particle)`) rather than being
simplified to micrometres divided by pitch; the resulting support is physically
constant across sampling densities. The Balanced planner already derived
`dye_sigmas` from that relationship, and the tiled Reference now uses the shared
`max_dye_cloud_sigma_px` helper instead of the named blur parameter for its
halo. Microstructure is intentionally untouched and remains distinguishable
(its physical-band revision is ticket #61).

## Partial progress (ticket #61, superseded)

> Superseded by the completed physical-band result below. This section is kept
> as dated progress evidence.

Python and the scalar Rust Reference now generate **one shared scalar** lognormal
Microstructure field applied identically to all three density channels
(cross-channel correlation 1), matching the GPU's existing shared field. The
hard 0.05 px amplitude and 0.4 px clumping-blur activation gates are removed in
Python, Rust core, the Balanced layout and the unified Reference; tiny native
amplitudes approach identity continuously and the field is no longer silently
disabled. A configured seed is honoured and repeats deterministically.

Still open before #61 can close: absolute-film-coordinate **physical-band**
synthesis (canonical low frequencies plus native detail bands) so the field
nests across resolution, crop and tile origin; lag-resolved covariance/spectrum
conformance; and crop/tile-invariance tests. The fields are still generated in
native pixel coordinates, so the nesting requirement is not yet met.





## Completed result (ticket #61)

Microstructure is now one shared scalar physical-band field in the Python
Reference, the scalar Rust Reference (full-frame and tiled), the unified GPU
Reference, and MobileBalanced. The field is generated in **absolute virtual-film
coordinates** from stable effect/band identities, so row width, flattened index,
tile origin, crop offset, and traversal order cannot shift it. Python and the
scalar Rust Reference accept an explicit crop/upscale origin, so a crop or tile
is bit-identical to the corresponding region of the complete frame. The unified
GPU Reference and MobileBalanced admit only uncropped native-size requests; their
full-frame coordinates are therefore the absolute film coordinates, and
Balanced's internal tiling uses the full-frame `absolute` pixel. No GPU request
silently accepts a crop.

### Physical-band model

The scientific target is the continuous white clumping noise convolved with the
stored Gaussian blur and integrated over the output pixel footprint. Two linear
value-noise bands at cell sizes `2 * s_band` and `4 * s_band` carry that
covariance; their point-variance weights (`1.76764`, `0.48236`) were fitted once
against the area-integrated Gaussian covariance. The fit RMS over lags to 8σ is
1.2%. For a resolved blur (`s >= pixel pitch`) `s_band` is the stored physical
blur, so the band lattices are identical at every sampling density and low
frequencies nest exactly. For a sub-pixel blur `s_band` includes the pixel
aperture variance, so the field approaches native detail continuously instead
of switching at the former 0.05 px / 0.4 px gates. The zero-blur limit is
band-limited detail with the area-integrated variance, not a mathematical white
process; it has no threshold or silent bypass.

`V_target` is the area-integrated variance of the filtered field (closed-form
box/Gaussian integral); the mean-one lognormal factor uses
`log1p(V_target)` as its log variance. At the shipped default (0.2 µm blur,
30 nm amplitude, 17 µm pitch) the factor standard deviation is 0.00174; the
previous native model gave 0.00177, so the calibrated 2048 look is preserved.

### Measurements (host)

The new `tests/test_microstructure_bands.py` covers crop/tile/width exactness,
seed identity, shared-channel correlation, continuous activation, odd/transposed
geometry, lag covariance, and common-physical-grid moments. Standard-deviation
ratios for the same physical framing sampled at 16 µm and 8 µm:

| structure (µm blur, nm amplitude) | `std(16 µm) / std(reduced 8 µm)` |
| --- | --- |
| 0.2, 30 (shipped sub-pixel) | 0.93 |
| 0.5, 3000 | 0.94 |
| 4, 3000 | 1.05 |
| 16, 3000 | 0.97 |
| 100, 3000 | 1.00 |

For a resolved 16 µm blur at 8 µm pitch the measured lag correlation along each
axis is 0.934 / 0.767 / 0.363 at 8 / 16 / 32 µm; the analytic area-integrated
response is 0.939 / 0.779 / 0.368; averaging 12 independent seeds keeps
those lags within 0.06. The low-band spectrum of a 16 µm field and the
2×-reduced 8 µm field agree within 20%. A resolved-blur field generated at 16 µm and
8 µm has low-frequency correlation 0.9999 after common-grid reduction.

The Rust scalar tests in `rust/crates/spektrafilm/src/model/microstructure.rs`
repeat the crop/width, seed, equal-area, and resolved-covariance checks. The GPU
Reference stochastic suite verifies that all three density channels receive the
same scalar values and that the resolved lag covariance matches the physical
response (0.94 measured vs 0.939 expected at 10 µm pitch). Balanced now uses the
same host band plan; its layered-grain differential test still matches Reference
means and variances, and the micro stage owns the clumping blur so no separate
full-frame micro filter or extra persistent plane remains.

Host gates: Python 706 passed / 1 skipped (non-GUI); Rust core+CLI pass;
Rust GPU 284 + 21 + 1 passed serially. The GPU test binary still SIGSEGVs under
default parallel execution on this host and is run with `--test-threads=1`.

Physical device/Klimt acceptance remains open under #64/#65: no Klimt/Mali
hardware is attached here, so this is host and available-Garnet evidence, not a
full physical parity pass. The legacy pre-unified `full.rs`/`micro.wgsl` effects backend now consumes the
same shared band plan as well; it is not the unified Reference or the app's
saved-frame path.

## Post-change result (ticket #54, first canonical diffusion path)

Camera (and enlarger) Diffusion above the canonical 2048 long edge now fits its
**long-range tail on the 2048-equivalent physical grid** while keeping an exact
5x5 native-pitch residual. At and below 2048 the previously accepted native fit
is retained verbatim, so established 2048 arithmetic and gates are unchanged.

### Boundedness

- The fitted tail radius is the 2048-equivalent radius: about 761 px at
  `2048x1536` and 683-762 px at `3072x2304`, `4096x3072` and `6144x4096` (the
  same small-image cap applied by `diffusion_filter_halo_px` limits the largest
  frames). It no longer grows with the native output radius, which reached
  1142/1521/2282 px before the small-image cap.
- Level decimations scale with `long_edge / 2048` (4/16/64/256 become
  6/24/96/384 at 3072, 8/32/128/512 at 4096, 12/48/192/768 at 6144), so level
  grids stay canonical-sized (512/128/32/8) and every level kernel radius stays
  within the fixed 16-tap envelope.
- The 5x5 residual is the exact native core and the level weights plus residual
  normalize to one per channel (within 1e-6). Each level's source/destination
  pair remains transient scratch; no persistent full-resolution pyramid is
  added.

### Host evidence

Rust unit tests in `execution/balanced/diffusion.rs`:

- `canonical_fit_admits_strong_3072_pro_mist_and_stays_bounded` proves the
  3072 Pro-Mist native radius exceeds 1024 px while the canonical fit is
  admitted, that 4096/6144 stay bounded, that all level radii <= 16 and level
  grids <= 2048, and that the residual is exactly 25 native taps.
- `canonical_residual_is_the_exact_native_core` compares the residual shape to
  the native-pitch scalar sampler.

GPU stage tests in `execution/balanced/vulkan.rs`:

- `canonical_diffusion_matches_native_2048_on_a_common_grid` runs camera
  Pro-Mist at `2048x1536` (native) and `4096x3072` (canonical, 2x2 area-reduced
  to the common grid). Mean absolute channel delta **0.000135** and maximum
  **0.015732** on linear exposure.
- `canonical_diffusion_preserves_a_flat_field_channel_energy` confirms a flat
  `3072x2048` field is unchanged within 2e-5 per channel.

Planner tests in `execution/balanced/mod.rs`:

- `full_spatial_3072_is_admitted_by_the_canonical_diffusion_fit` shows the
  heavy combined spatial recipe still rejects under the fixed 256 MiB budget
  with an explicit resource message (not the old fitted-radius envelope), and
  is admitted by a 512 MiB device budget with camera/enlarger diffusion and
  halation present.

Gate status on this host: Python 706 passed / 1 skipped, Rust core+CLI pass,
GPU serial suite green (287 lib tests plus the 21/1/2 integration groups). No
physical device was run at that stage; later validation-only Garnet runs are
appended below.

### Open / not claimed

- A full-effects `3072x2048` end-to-end render exceeded this desktop's 10 s
  `BALANCED_WAIT_TIMEOUT` execution guard. That is an honest desktop-host
  observation, not mobile acceptance, and not a diffusion-operator failure; the
  operator-level tests above run at 3072 and 4096.
- 4096/6144 complete-plan admission, exhaustive aspect/odd/transposed geometry,
  and the combined-Recipe matrix remain ticket #63. Every Diffusion family and
  the enlarger placement remain ticket #55. Physical Garnet/Klimt gates remain
  #64/#65.

### #54 completion increment: frozen budgets, geometry, controls, admission

The canonical operator now has frozen common-grid budgets and a broader
camera Pro-Mist matrix. `execution/balanced/vulkan.rs` defines:

- `CANONICAL_MEAN_BUDGET = 0.005`, `CANONICAL_MAX_BUDGET = 0.05`
- `CANONICAL_LARGE_MEAN_BUDGET = 0.01`, `CANONICAL_LARGE_MAX_BUDGET = 0.08`

These are canonical-vs-native consistency bounds for linear exposure, not a new
claim of scientific identity. Measured values are well inside them.

Geometry matrix (`1536`-class native vs `3072`-class canonical, exact 2x2 area
reduction to the common grid, `pro_mist` strength 1.0):

| framing | mean abs | max abs | outer-ring mean |
| --- | --- | --- | --- |
| 3:2 | 0.000162 | 0.019858 | 0.000009 |
| 1:1 | 0.000123 | 0.014366 | 0.000001 |
| 3:1 | 0.000290 | 0.032237 | 0.000084 |
| 2.39:1 | 0.000235 | 0.027593 | 0.000015 |
| 2:3 transposed | 0.000162 | 0.019858 | 0.000009 |
| odd 3:2 | 0.000162 | 0.019490 | 0.000006 |

Exact output lengths, finite values, and the outer-ring check (a seam or black
border would move the background) pass in every case. The existing default
(2048 vs 4096) and maximum-radius (2048² vs 4096²) comparisons remain
0.000135/0.015732 and 0.000164/0.010273 respectively.

Impulse checks (`1536x768` native vs `3072x1536` canonical, 2x2 reduced):

- Per-channel total energy agrees within 0.1% between the native and canonical
  common grid.
- Radial second moments agree within 5% (isotropy).
- Increasing `halo_warmth` raises the canonical R/B halo ratio, matching the
  native direction.
- Strength 0.25 and 2.0 preserve total energy, while the deflected fraction
  outside the exact 5x5 core increases with strength.
- A flat `3072x2048` field is unchanged within 2e-5 per channel.

Fit identity and cache behavior (`execution/balanced/spatial.rs`):

- A -> B -> A cache eviction produces bit-identical canonical coefficients for
  the same request. A changed geometry (`2.0` vs `1.5` canonical scale) and a
  changed `halo_warmth` produce different fits, so the complete identity covers
  Recipe and physical/canonical scale.

Plan admission for a diffusion-only complete plan (camera `pro_mist` 1.0,
grain/DIR/glare/halation off):

- `4096x3072`: admitted at **567,284,224 bytes** under the 1 GiB adaptive
  ceiling.
- `6144x4096`: rejected at **1,107,998,464 bytes** by the 1 GiB ceiling. The
  rejection is a resource-ledger rejection, not the fitted-radius envelope.
  This matches the parent contract that 4096/6144 are validation targets only
  where the complete plan fits.

Remaining #54 items after this increment: a formal MTF/edge matrix beyond the
impulse second moments, a device run of the existing 2048 256 MiB / latency
gates, and the full 256 MiB/2048 production envelope at the canonical anchor.

### #54 physical Garnet evidence (validation-only)

Two saved-frame runs on Garnet / Adreno 710 (API 36, arm64) used an ARM64
`spektrafilm-mobile` `develop` built with a temporary Cargo `[patch]` to the
local engine working tree. The app pin/lock was not changed and nothing was
pushed; the comparison artifact is host MobileBalanced, so these are
cross-device arithmetic differentials, not scientific-Reference acceptance.

| case | geometry | cold | warm median / p95 | peak working set | delta vs host Balanced |
| --- | --- | --- | --- | --- | --- |
| maximum canonical radius | `3072x3072`, `pro_mist` strength 2.0, scale 2.0 | 5843 ms | 4941.5 / 4999 ms | 646,985,216 B | mean 0.00017, p99 0, max 3 |
| native 2048 anchor | `2048x1365`, `pro_mist` strength 1.0 | 2229 ms | 1594 / 1598 ms | 223,706,752 B | mean 0.00024, p99 0, max 4 |

Both runs executed `expose -> camera_diffusion -> develop -> print -> scan ->
transform -> output`, reported the Adreno 710 adapter, produced non-black
output at the exact requested dimensions, and were byte-identical cold/warm.
The 2048 run satisfies the production 256 MiB execution bound and the 4 s warm
JPEG target. The 3072 run used the 1 GiB adaptive ceiling and is not a pass of
the 2048 production envelope.

The maximum-radius case used a native PSF radius of 1535 px and a canonical
fit radius of 1024 px (the fitted envelope maximum); level factors
6/24/96/384, every kernel radius 4, and finite-support scratch 6.71 MiB. The
device's unified Reference cannot run that FFT geometry, and the same
wide-Pro-Mist Reference discrepancy appears at 2048 on the native path, so the
host MobileBalanced artifact was used deliberately as the differential.

Evidence: `out/garnet-gate-54/` (3072 maximum-radius case) and
`out/garnet-gate-54/2048-native/` (256 MiB / 4 s case), including verdict,
report, provenance, device log and cold/warm artifacts.

### #54 edge-response check

A narrow vertical step driven through the camera-diffusion stage at
`1536x768` (native) and `3072x1536` (canonical, 2x2 reduced) gives a 10-90
edge width of **20.836 px** native versus **21.446 px** canonical (relative
difference **2.93%**), inside the 5% frozen check. The canonical edge response
is monotonic, so the reflected reconstruction does not introduce ringing. This
is the physical-MTF proxy for the camera Pro-Mist tracer; a full radial MTF
sweep remains in the broader #63 matrix.

## Post-change result (ticket #55): every family, both placements

The canonical-2048 long-range fit is family- and placement-agnostic: it consumes
the shared scalar PSF sampler for `glimmerglass`, `black_pro_mist`, `pro_mist`
and `cinebloom`, with the same custom warmth/size/intensity controls at the
camera and enlarger. No family keeps or regains a native-radius-quadratic fit.

### Family / placement common-grid matrix

1536-class native vs 3072-class canonical, exact 2x2 area reduction,
`strength 0.5`, diffusion-only fixture:

| family | camera mean / max | enlarger mean / max |
| --- | --- | --- |
| glimmerglass | 0.000093 / 0.041422 | 0.000093 / 0.041422 |
| black_pro_mist | 0.000073 / 0.033645 | 0.000073 / 0.033645 |
| pro_mist | 0.000188 / 0.032684 | 0.000188 / 0.032684 |
| cinebloom | 0.000219 / 0.027925 | 0.000219 / 0.027925 |
| custom controls | 0.000252 / 0.020779 (pro_mist) | 0.000558 / 0.034745 (cinebloom) |

The frozen `0.005 / 0.05` bounds hold for every family and custom control. The
enlarger values equal the camera values for the same family, as expected for
one shared operator.

### Reference agreement and the tiled radius fix

`glimmerglass` matches the unified Reference exactly (0 code values) and
`black_pro_mist` within mean 0.0044 / max 1 at 257x193. `pro_mist` and
`cinebloom` remain under the recorded wide-Pro-Mist hierarchical-FFT Reference
investigation; their evidence is the native/common-grid matrix, the device
differential, and the exact residual rather than the unreliable Reference.

The full-frame/tiled test exposed a real defect: the tiled simulator recomputed
the diffusion radius from the expanded tile, so an edge tile could shrink the
PSF (up to ~1e-6 at f64 on the 96x64 fixture). Tiled execution now passes the
complete-frame camera/enlarger radius through the simulator and uses
`apply_diffusion_filter_um_with_radius`; the physical support is no longer
tile-derived. Full-frame vs tiled f64 now agrees to **~6e-15** for all four
families at both camera and enlarger placements. Image reflection and physical
PSF truncation therefore remain separate contracts.

### Combined placements and positive scanning

- A negative plan with both placements runs `camera_diffusion` before
  `print_expose`, then `enlarger_diffusion`, then `print_develop`, with the
  camera stage in `FilmExposure` and the enlarger stage in `PrintExposure`.
  Both stages declare positive finite-support scratch and no frame plane.
- A full `1536x1024` vs `3072x2048` combined camera+enlarger development
  (`black_pro_mist`, grain/DIR/glare/halation off) agrees on the common grid at
  **mean 0.0146 / max 4 code values**. Both camera-only and enlarger-only runs
  change the image, so neither placement is a no-op or a double application.
  Frozen combined budget: mean < 0.5, max <= 16 code values.
- A positive stock with the enlarger filter active plans no
  `enlarger_diffusion`, `print`, `print_expose` or `print_develop` stage;
  camera diffusion still precedes development.

### Resource certification

A diffusion-only complete plan at `4096x3072` is admitted at **567,284,224
bytes** for every family under the 1 GiB adaptive ceiling. `6144x4096` with the
widest family needs **1,107,998,464 bytes** and is rejected by the resource
ledger, not the fitted-radius envelope. All families keep the canonical fitted
radius <= 1024, level radii <= 16 and level grids <= 2048.

Legacy Recipe documents are unchanged: no schema, value, or automatic
redevelopment change is introduced.

### #55 review follow-up: support accounting, scalar parity, positive/ enlarger pipelines

**Support/error accounting (the documented small-image cap is the scientific
target contract).** The fit partitions and normalizes the complete target
within the scalar Reference's small-image cap; the retained fraction relative
to the uncapped 8-lambda support is now measured rather than assumed:

| family | 1536x512 (3:1) retained | 3072x1024 retained |
| --- | --- | --- |
| glimmerglass | 100% | 100% |
| black_pro_mist | 99.997% | 99.996% |
| pro_mist | 99.80% | 99.73% |
| cinebloom | 97.86% | 97.61% |

The canonical fit's physical support covers the native fit's support within one
canonical pixel for every case, so the common-grid matrix never compares two
different targets. Removing the frame cap itself would be a different
Reference-support revision and is not silently introduced here.

**Scalar scientific operator parity for every family.** The camera stage on a
257x259 impulse matches `apply_diffusion_filter_um` to mean absolute error:
glimmerglass `3.95e-9`, black_pro_mist `5.46e-8`, pro_mist `1.39e-7`,
cinebloom `3.30e-7`, with per-channel energy within 0.5%. The chain is scalar
Reference -> native Balanced -> canonical Balanced -> tiled Balanced.

**Enlarger and positive-stock full pipelines.**
- Enlarger-only `black_pro_mist` full development, `1536x1024` vs
  `3072x2048`, agrees at mean **0.0161** / max **5** code values.
- Positive Ektachrome with camera `pro_mist` and an active enlarger
  `cinebloom` filter runs the complete scan path, plans no
  `enlarger_diffusion`/`print` stage, and agrees at mean **0.0225** / max **4**
  code values. Positive-scan tiling also no longer charges the unused enlarger
  radius in `auto_halo`.

**Aspect matrix for every family.** `pro_mist`-equivalent 3:2 and transposed
2:3 cases at strength 1.0:

| family | 3:2 mean / max | 2:3 transposed mean / max |
| --- | --- | --- |
| glimmerglass | 0.000069 / 0.026701 | 0.000069 / 0.026701 |
| black_pro_mist | 0.000053 / 0.018860 | 0.000053 / 0.018860 |
| pro_mist | 0.000162 / 0.019858 | 0.000162 / 0.019858 |
| cinebloom | 0.000197 / 0.013390 | 0.000197 / 0.013390 |

**Other review fixes.**
- Tiled/full-frame diffusion now asserts `<= 1e-12`; measured residual is
  `~6e-15` (FFT summation order, scheduling-only change).
- The full-frame radius override on `Simulator`/`SimulationPipeline` is
  `pub(crate)`: it is an internal tiled-execution fact, not a new public recipe
  knob.
- The enlarger fit participates in the same cache identity/eviction test as the
  camera fit, including geometry and warmth changes.
- The tiled scalar Reference rebuilds the PSF per tile; it is a validation
  oracle, not the production MobileBalanced path, whose fitted coefficients are
  request-scoped and bounded by the canonical envelope.

## Partial progress (ticket #56): canonical halation fit layer

The fitted halation layer now accepts an explicit pitch and a bounded native
residual:

- `HalationFit::new_with_pitch(parameters, pixel_size, limit, truncate)` builds
  the exact separable scatter/bounce components at any pitch. `truncate`
  cuts a kernel whose 4.5-sigma support exceeds `limit` and renormalizes its
  mass; without truncation the request is rejected.
- At `6144x4096` with `halation_spatial_scale = 2.0`, the native fit rejects
  because the bounce support exceeds 128 pixels. The canonical-2048 equivalent
  fit (factor 3) is admitted with radius <=128, and the 16-pixel native
  residual is admitted and preserves the normalized flat response.
- Fixed a latent zero-sigma channel defect: the old padded kernel produced a
  **constant** kernel for a zero-sigma channel instead of a delta. Tests now
  cover zero-sigma scatter and disabled bounce channels.

Superseded by the canonical execution result below.

### #56 canonical halation execution

Above the canonical 2048 long edge the halation stage now runs the complete
scatter/bounce sequence on a capped canonical grid and adds a bounded native
high-pass residual:

1. Area-minify the native exposure by the fractional `long_edge / 2048`
   scale, so the canonical long edge is the exact 2048-equivalent grid (not a
   coarser integer-factor grid).
2. Run the existing separable scatter/bounce pass order on the canonical
   buffers with the canonical-pitch fit.
3. Upsample the minified input as the low-pass reference and compute
   `highpass = input - lowpass` at native resolution.
4. Run the 16-pixel truncated native residual fit on the high-pass. The
   residual keeps its true truncated mass; it is not renormalized into a
   unit-mass box.
5. Upsample the canonical halation result and add the native detail residual.

The upload buffer is reused as the high-pass/residual source, so no third
full-frame canvas is added. Canonical source/scratch/result and the combined
tap table are charged to `finite_support_scratch`; the certificate now sums
retained explicit scratch across stages instead of taking the maximum.

Measured host evidence:

- `1536x1024` native vs `3072x2048` canonical halation-only development:
  common-grid mean **0.0018** / max **2** code values; repeated same-request
  output is byte-identical.
- Bounce-only (`scatter_amount = 0`) canonical vs native: mean **0.0020** /
  max **3**.
- Bright highlight impulse (value 6.0 spot) canonical vs native: mean
  **0.0007** / max **1**.
- Geometry matrix, native vs 2x canonical: 1:1 mean **0.0014** / max **2**;
  2:3 portrait **0.0018** / **2**; 3:1 panorama **0.0041** / **4**; odd 3:2
  **0.0018** / **2**, with exact dimensions.
- `4608x3072` with `halation_spatial_scale = 2.0`: the native 4.5-sigma support
  exceeds 128 px, but the canonical path executes at the exact requested
  geometry with the `halation` stage present and non-black output.
- Combined canonical camera diffusion + halation + enlarger diffusion executes
  at `3072x2304` with all three stages.
- Positive Ektachrome with active halation executes the complete scan path with
  no print/enlarger stage.
- `4608x3072` strong-halation plan is admitted under the 1 GiB adaptive
  ceiling; `6144x4096` either admits or rejects on the resource ledger, never
  on the obsolete native tap cap.

Not yet claimed: physical Garnet/Klimt gates for canonical halation, the
exhaustive odd/transposed/crop/border matrix, and the full bounce-by-bounce
MTF diagnostic. The scalar/Reference bounce order, renormalization and
disabled-branch behavior remain covered by the existing halation tests, which
the canonical path reuses.

Canonical halation is a versioned validated approximation: the complete
retained scatter/bounce target is fitted on the canonical grid without
truncation (rejecting if its 4.5-sigma support exceeds 128 px). The 16-pixel
native residual is a bounded high-pass detail correction, not a replacement for
the target. The combined error is the measured common-grid bound, and the
stage contract reports the native-equivalent support
(`residual + canonical_radius * factor`) rather than only the residual radius.
The resource certificate now sums retained explicit scratch (diffusion levels
plus canonical halation buffers) and adds any transient expanded-tile halo
workspace. The `maxStorageBufferRange` check uses the largest single allocation
(canvas or generic halo workspace), not the summed scratch, so combined
diffusion+halation plans are not spuriously rejected. The internal fit-cache
revision is now `2`, recording the zero-sigma channel correction and the
canonical halation arithmetic.

## Scope decision: DIR couplers and Print glare stay pre-canonical

Owner direction (2026-12-14): tickets #57 (DIR across sampling densities) and
#62 (Print glare physical stochastic bands) are deferred. Both operators keep
their current pre-canonical implementation for the #63/#64 integration work:

- **DIR couplers** keep the existing native pixel-domain Gaussian and
  exponential-tail plan (`dir_correction`, `dir_gaussian`, `dir_tail`,
  `develop_final`). They remain enabled and ordered in combined Recipes, but no
  resolution-independence claim is made for them in this revision.
- **Print glare** keeps its existing pixel-valued blur/veil path. It remains the
  dedicated negative-only linear-XYZ stage between scan and transform, and stays
  absent on positive direct-scan stocks. No physical-band or canonical claim is
  made for it in this revision.

The #63 matrix therefore treats these two stages as retained, ordered,
geometry-safe operators rather than as revised physical operators. Their
cross-density common-grid comparison is out of scope until #57/#62 land; the
#63 evidence must say so explicitly instead of presenting the whole combined
Recipe as resolution-independent. #64 physical coverage may include them only
with that same qualification.

### Deferred-operator filter regression at 4096 (DIR)

Ticket #53 unified every shared spatial filter on the continuous 4.5-sigma
area-integrated FIR. That sweep also changed the **deferred** DIR operator even
though #57 is out of scope, and removed its recursive large-sigma branch. At a
4096-long-edge frame the DIR 200 um tail is about 23.4 px, so the 4.5-sigma FIR
needs a ~105 px radius: two full-frame passes with two `reflect_index` calls per
tap. The DIR stage alone then crosses the engine's 10 s finite wait bound.

Measured on Garnet / Adreno 710, 4096x2730, Vision3 250D / 2383, all other
effects off, mobileBalanced revision 1:

| build / case | cold | warm |
| --- | --- | --- |
| `2bccb22` (master) DIR only | 10070 ms | 9327 ms |
| branch before fix, DIR only | **> 10 s fence, epoch abandoned** | — |
| branch after fix, DIR only | 9902 ms | 9214.5 ms |

The fix restores the pre-#53 selection for the deferred operators only:

- DIR Gaussian/tail: point-sampled FIR below 3 px, YVV recursive at and above
  3 px, in Balanced, the unified Reference, and the scalar coupler model.
- Print glare keeps its existing `blur < 3 -> no separate blur` gate.

Balanced DIR vs unified Reference after the change: mean **3e-5**, max **1**
code value; the reference DIR harness dispatches the same legacy path. Revised
camera-lens, scanner and Grain filters remain on the continuous area-integrated
FIR; only the deferred DIR/Print-glare path is exempt. Python scientific DIR
keeps its existing large-sigma FFT approximation, which is efficient and
continuous; it is not the mobile execution path. This is an explicit deferral
exception, not a resolution-independence claim for DIR.

Pure camera diffusion 0.5 (`black_pro_mist`) at 4096x2730 remains under the
bound: master 6661 ms cold / 5873 ms warm; this branch 7162 ms cold / 6184 ms
warm (canonical fit, about 5% slower than the native fit). The complete default
Vision3 recipe at 4096x2730 still crosses the 10 s fence on **both** master and
this branch, so that wider cost is pre-existing and is not attributed to the
canonical diffusion/halation work.

## #63 complete-Recipe integration matrix (host/available GPU)

The integration suite drives one complete negative Recipe through the real
saved-frame path and checks combined order, geometry, coverage and determinism
rather than isolated stages. It keeps every operator enabled:

`expose, camera_diffusion, camera_lens_blur, halation, develop,
dir_correction, dir_gaussian, dir_tail, develop_final, grain, grain_blur,
print_expose, enlarger_diffusion, print_develop, scan, print_glare, transform,
scanner_lens_blur, scanner_unsharp, output`

(20 stages; the positive direct-scan path drops the four print stages and
Print glare for 16 stages.)

Coverage at exact requested geometry: 1:1 2048, 4:3 2048, 3:2 3072,
16:9 2048, 2.39:1 2445, 3:1 3072, 4:3 portrait, 16:9 portrait, 2.39:1 tall,
odd 2049x1366, odd 3073x2049, 4:1 4096 and 12:1 6144x512. A cropped sub-window
keeps its exact geometry/coverage, and a 90-degree transposed scene is identical
to the transposed output (mean 0.0000, max 1 code value). Mirror symmetry is
exact to 1 code value; a flat spatial-only field stays flat (interior std < 1)
with border means within 2 code values.

Measured complete-recipe evidence on the available host GPU (RTX 3060,
llvmpipe not counted):

- Revised operators combined (camera lens, camera diffusion, halation,
  enlarger diffusion, scanner lens/unsharp; DIR, Grain and Print glare off):
  native 1536x1152 vs 3072x2304 canonical, common-grid mean **0.0377**, max
  **6** code values; channel energy relative delta **2e-4 / 0 / 1e-4**.
- Layered Grain + Microstructure over equal physical areas, 512 vs 2048 long
  edge, 4x4 block averages: channel means 109.0/108.9, 93.5/93.5, 84.8/84.9;
  variances 3.16/3.02, 1.57/1.47, 4.09/3.99.
- Same request/seed repeats byte-identically at 2048x1536 and 3073x2049;
  changing the seed changes the output; interleaving another Recipe and
  geometry does not change a repeated request.
- Largest single `max_storage_buffer_range` allocation is checked against the
  canvas (or generic halo workspace), not summed scratch: a 3072x2048 complete
  plan whose summed retained scratch exceeds the 128 MiB single-buffer limit is
  still admitted, and strong camera diffusion 1.0 plus halation scale 2.0 at
  3072 uses canonical fits under the 1 GiB ceiling.

Planner certificate totals for the complete negative Recipe (2 GiB working-set
check, 512-pixel tiles): 1:1 2048 = 265,162,240 B; 4:3 = 204,119,488 B;
3:2 3072 = 476,751,744 B; 16:9 = 158,336,400 B; 2.39:1 = 227,187,360 B;
3:1 = 248,920,768 B; odd 2049 = 284,638,141 B; odd 3073 = 477,143,468 B;
4:1 4096 = 292,869,888 B; 12:1 6144 = 207,815,360 B.

Scope caveats, stated explicitly:

- DIR and Print glare remain the deferred pre-canonical operators (#57/#62).
  They are validated here only for presence, order, exact geometry, coverage
  and determinism. Their cross-density physical comparison is out of scope.
- These are host/available-GPU checks. Pairwise physical-device coverage and
  the 10 s / 4 s / 8 s gates belong to #64; missing Klimt hardware leaves that
  acceptance open.
- The canonical long-range diffusion/halation path is a MobileBalanced
  arithmetic revision compared against the established Rust Reference and the
  common-grid/impulse/edge/energy checks. A dedicated Python scientific
  canonical implementation is **not** part of this revision, so #63 is not
  claiming Python-Reference-level validation for the canonical operators.
