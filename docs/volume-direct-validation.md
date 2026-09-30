# Volume direct sampling validation

This page records correctness evidence for the optional distance/equiangular
direct-light sampler. The estimator and benchmark protocol are described in
[volume-direct-sampling.md](volume-direct-sampling.md). Results below are a
September 30–October 1, 2026 snapshot of the implementation in Sowilo
`d760d092942fd20f43be0f4586db476fbe0b57b8` and the connection-count follow-up
`131695f6575637cf1b3af29b7486291753df0551`, based on
`6f64305c1f54bfe70508d3d04a84075b1b6a2078`, with Runes
`ef1909d4d1d6c73a13b84f9dd4d9d2813ffc1ef1`.

## Recorded status

| Check | Status | Evidence |
|---|---|---|
| Release existing regression selection | 74 passed, 0 failed | `out/volume-direct-validation-2026-09-30/release-regression.log` |
| Release feature checks with native validation configured | 8 passed, 0 failed | `out/volume-direct-validation-2026-09-30/release-native-validation.log` |
| Debug native validation selection | 14 passed, 0 failed | `out/volume-direct-validation-2026-09-30/debug-native-validation.log` |
| Release four-AOV URM replay follow-up | Passed, 18.9157 s | `out/volume-direct-validation-2026-09-30/aov-replay-followups.json` records observed completion. |
| Debug four-AOV URM replay follow-up | Passed, 48.4727 s | Same observation record; not an archived stdout log. |
| Debug interpreter selection | 10 passed, 0 failed | `out/volume-direct-validation-2026-09-30/debug-interpreter-validation.log` |
| Release feature checks after baseline connection instrumentation | 8 passed, 0 failed; 180.05 s | `out/volume-direct-validation-2026-09-30/release-post-counter-validation.log` |
| Debug replay after baseline connection instrumentation | Passed, 87.8626 s | `out/volume-direct-validation-2026-09-30/debug-post-counter-replay.log`; both modes. |
| Initial GPU-time benchmark and sample-tail probes | Complete; 6/7 mean time budgets matched | `out/volume-direct-benchmark-2026-09-30-vulkan/summary.md`; raw results are retained. |
| Confirmatory GPU-time benchmark | Complete; 4/7 main comparisons time-matched, the other 3 matched in independent supplements | `out/volume-direct-benchmark-2026-09-30-vulkan-confirmatory/summary.md` and `time-supplement/summary.md` |
| Environment accumulation diagnostic | 16 runs passed integrity/numerical checks; same-spp paired means within 1 SE | `out/volume-direct-benchmark-2026-09-30-vulkan-confirmatory/environment-precision-diagnostic/analysis.md` |
| Metal | Not run in this task; waived by the user | No Metal correctness or performance conclusion is claimed. |

The eight feature checks are traversal, direct sampling and direct numerical
tests on both interpreter and Vulkan, options validation, and the Vulkan CLI
contract. The Vulkan direct test includes all native cases below. The earlier
`release-feature-first.log` retains an exploratory equiangular-CDF failure;
the later eight-check run supersedes that result, including the numerical test.
The Debug native selection additionally covers the existing volume data,
transport, functional sampling, volume lighting, area-light, AOV, path-tracer,
alpha-visibility, sampling and volume CLI suites. The separate four-AOV
follow-ups were run after adding the stronger replay assertions; their timings
describe complete correctness-test execution, not rendering performance.

The task-local Khronos Validation layer is recorded in
`out/volume-direct-validation-2026-09-30/layer-provenance.json`. Its probe records
successful layer enumeration and `vkCreateInstance` in `layer-probe.json`.
The Release feature and Debug native logs contain no `VUID` or `Validation Error`
diagnostics.
Layer setup and provenance are separate evidence from estimator correctness.

## Correctness coverage

| Contract | Independent check |
|---|---|
| Distance-only, equiangular-only and their MIS mixture | FP64 single-scattering point/spot integrals, including analytic camera and shadow attenuation. Each technique is checked separately. |
| RGB collision continuation and segment emission | Analytic scatter/escape/source means and a separately seeded legacy-collision comparison. |
| Overlapping heterogeneous media | Linear NanoVDB density plus homogeneous overlap, different phase asymmetries, and independently integrated RGB coefficients. |
| Zero channels and source-only overlap | Zero extinction/scattering channels, independent emission with `density_scale=0`, and absorbing overlap. |
| Direct contribution independent of continuation location | Samples before and after a real continuation event, and direct samples on escaping continuations. |
| Degenerate equiangular proposals | Collinear anchors fall back to distance; disabling direct sampling preserves continuation/source results for the same seed. |
| Physical segment partition | Whole-segment and split-segment integrals agree in expectation against a partitioned FP64 reference. |
| Area NEE and phase-hit emission | Independent FP64 cubature over camera distance and rectangle area. Depth zero contributes no scattering direct light. |
| Spatial source PMF and null interfaces | Two rectangles on opposite sides of the ray, four triangle source IDs, and Uniform/Power/BVH samplers, each with and without a transparent interface. BVH PMF variation along the ray is explicitly checked. |
| Allowed connection estimators | Native homogeneous area-light means for `dt`, `rt`, `rdt`, `rrt`, `ps-single`, `ps-truncated`, `ps-recursive`, `ps-cmf`, `ps-cmf-majorant` and `urm`. |
| Batch/RNG/statistics isolation | Whole 32-spp versus 11+21-spp batches have exactly equal film and all four AOVs (`shadow`, `ng`, `ns`, `ns-raw`); enabling counters changes neither film nor AOVs. Nonzero Ng verifies visible geometry is exercised. URM scratch growth discards candidate output and all six candidate counters. |
| Traversal ownership | Independent forward/backward/reset cursor caches over shared ray geometry, including grid/control/source overlap and physical support clipping. |
| FP32 numerical boundaries | Far anchors, thin and transformed intervals, inverse-CDF checks, scaled signed RGB carriers, zero null probability, dilute coefficients, and invalid input reporting. |
| Configuration and metadata | Opt-in default, CLI/C++ rejection of functional continuation or biased connection estimators, invalid enums, repeated-option resolution, and JSON mode metadata. |

Statistical energy tests use seven estimated standard errors plus an absolute
floating-point allowance. This is a finite-sample regression criterion, not a
proof of unbiasedness or a tail bound. Native multi-source and connection-method
checks use at least 8 by 8 pixels and 512 samples per pixel. The allowed-method
matrix uses homogeneous controls to isolate integration compatibility; it does
not establish heterogeneous variance or numerical conditioning for every method.

URM counters are checked before the first poll, while only a candidate attempt
can have executed, and after completion against split batches. A later poll may
enqueue a valid commit before publishing the host sample count; synchronous
counter downloads are not required to retain the previous values during that
publication stage.

The initial benchmark used all seven documented scenes, a 500 ms target sampling
GPU budget per configuration, three measurement seeds, two independent
65,536-spp collision references, and separate sample-tail probes. Its reference
noise and small seed count limit performance-factor conclusions. The first area
comparison missed the time-match gate; an independent seven-seed recalibration
matched mean times within 5% and observed an MIS/collision MSE ratio of 1.455.
The complete original and supplemental results remain in
`out/volume-direct-benchmark-2026-09-30-vulkan`, together with the independent
`statistical-review` artifacts. The initial collision binary did not count finite
NEE connections, so its zero counters cannot be used to estimate connection
increments.

The confirmatory protocol fixes seven fresh measurement seeds per case and four
independent 65,536-spp MIS reference blocks averaged in CPU FP64. It uses the
connection-counter follow-up binary and copies the original VDB asset. MIS
references improve stochastic precision but share the new algorithm; comparison
against the original collision references and independent analytic/native
transport checks remains necessary.

## Measured cost and error

The final comparison uses Vulkan on an NVIDIA GeForce RTX 4060 Laptop GPU,
driver 616.64, with the same frozen Release binary for both modes. Resolution is
32 by 32, path depth is 4, connection transmittance is RRT, light selection is
Power, the pixel filter is box, and per-path film clamping is disabled. Volume
counters and numerical checks are enabled; native validation is disabled for
timing. GPU timestamps sum sampling submissions, excluding scene loading,
recording/compilation and export. These costs and GPU telemetry remain in every
run's record. Power, thermals and background graphics applications were not
isolated; the main run exhibited substantial timing drift.

The main measurement seeds are `320003,320009,320027,320039,320041,320057,320063`;
the four MIS reference seeds are `620003,620011,620021,620027`, each at 65,536 spp.
All three cases that failed the main timing gate were rerun using only measured
time to select spp: two fixed pilots per mode, followed by seven new seeds
`420001,420013,420019,420027,420033,420039,420051`. Their reference blocks are reused.
No image error determined which cases to supplement or how many samples to use.
The complete main run has 203 renders and the supplement has 54; binary, input,
EXR hashes, requested spp and numerical status passed independent integrity
checks. Passing integrity checks does not establish statistical correctness.

| Scene | Dataset | Collision / MIS GPU ms | MIS / collision raw MSE | Extra finite NEE per camera sample |
|---|---|---:|---:|---:|
| Near point light | Main | 425.8 / 485.1 | 0.00590 | 0.47354 |
| Spot light | Time supplement | 470.6 / 497.5 | 0.477 | 0.11773 |
| Triangle area light | Time supplement | 493.1 / 516.8 | 1.163 | 0.47338 |
| Heterogeneous VDB | Main | 502.4 / 499.8 | 0.0103 | 0.18172 |
| RGB overlap | Time supplement | 504.3 / 501.0 | 0.148 | 0.44696 |
| Environment control | Main | 467.9 / 497.3 | 1.277 | 0 |
| Dense control | Main | 495.6 / 522.0 | 2.518 | 0.23555 |

The predefined matching gate requires each mean within 15% of the 500 ms target
and their ratio within 15% of one. All table rows pass that gate; point has a
13.9% mean-time difference and spot 5.7%, so these are approximate matched
budgets, not identical times. Each raw summary retains spp, per-seed times/MSE,
conditional seed standard errors, signed RGB differences, all six counters,
their per-camera-sample normalization and MSE times GPU cost. Unmatched main
measurements and both reference ensembles are retained unchanged.

Point and VDB favor MIS in all seven main measurement seeds, but collision's
heavy tails dominate aggregate ratios: point baseline MSE ranges from 0.00339
to 0.9097 and its standard error is about 86% of its mean. The table therefore
does not support precise reciprocal speedup factors. Spot varies between
rounds. Area, environment and dense controls show that the new mode can increase
error at a comparable budget; collision remains the default.

Reference-noise fractions for MIS in the selected table rows are below 10%;
environment collision is about 12%. Noise is estimated across only four blocks,
with three degrees of freedom, and is not subtracted from MSE. MIS references
share algorithmic error with the candidate. Independent collision-reference
ensemble differences and their uncertain noise estimates are recorded in
`out/volume-direct-reference-comparison-2026-09-30/summary.md`.

Both rounds retain 43,008 independent 1-spp tail samples each, with no observed
nonfinite values. Three probes per mode/case give 3,072 samples; p99.9 rests on
only about three upper-tail observations. For example, the first spot probe's
maximum increased from 12.81 to 66.91, while the confirmation VDB maximum fell
from 45.77 to 7.28. These finite samples do not establish a tail bound or
universal tail improvement.

The independent statistical review is in each benchmark directory's
`statistical-review`. Its reference-free environment blue-channel paired mean
difference is `-4.2099e-5 +/- 6.5748e-6` (about 6.4 seed standard errors), so it
cannot be attributed to reference noise. A fixed 16-run follow-up uses seven
fresh paired seeds at 4096 spp, plus one 28,672-spp film per mode. At equal spp,
the RGB paired mean differences are `(-8.92e-6,-1.071e-5,-1.428e-5)` with SE
`(9.16e-6,1.100e-5,1.466e-5)`: about -0.974 SE in every channel.

The scene has grey coefficients and a uniform RGB environment `(0.25,0.3,0.4)`,
so dividing each channel mean by that environment value isolates a common
transport expectation. At the same sample count both modes have essentially
the same normalized color residual. Seven independently reset short films,
averaged in CPU FP64, reduce the G-minus-R residual by about 35 times and the
B-minus-R residual by about 2.73 times compared with one long film of the same
total sample count. Prior 1-spp residuals are about `1e-8`; both algorithms'
65,536-spp reference blocks have the same much larger color residual.
About 96.9% of the original blue discrepancy is the color remainder after
removing transport proportional to R. Together these controls support the
existing FP32 per-sample film accumulation as the sample-count-dependent cause.
The original discrepancy and follow-up evidence remain available.

Long and short films use different random paths, so this is not a strict
same-sample arithmetic comparison. The finite-sample check does not prove
mathematical unbiasedness or rule out spatial errors. CPU FP64 averaging cannot
undo error already inside an FP32 film. The saved MSE includes accumulation
error; reference-noise estimates exclude its systematic part. Film precision
was not changed in this task, preserving existing batching and AOV contracts.

## Reproduction

Use the existing configured Release and Debug build directories with matching
dependency ABIs, following [validation.md](validation.md#repeating-checks).
Keep correctness runs separate from benchmarks and other GPU work. A six-job
build exhausted the available memory during this task; the serial retry
completed. The commands below use two jobs rather than repeating that setting.

```powershell
$env:PYTHONUTF8 = '1'
$env:RUNES_VULKAN_VALIDATION = '1'
$env:VK_LAYER_VALIDATE_SYNC = '1'
# If using this task's recorded local layer instead of an installed layer:
$env:VK_LAYER_PATH = Join-Path (Get-Location) 'out/volume-direct-validation-2026-09-30/layers'

cmake --build build-release --parallel 2
ctest --test-dir build-release --output-on-failure
cmake --build build-debug --parallel 2
ctest --test-dir build-debug --output-on-failure
```

For the focused feature selection:

```powershell
ctest --test-dir build-release --output-on-failure -R '^sowilo\.(volume_(traversal|direct|direct_numeric)\.(interpreter|vulkan)|options|cli\.contract\.vulkan)$'
```

Native subcases can be inspected separately without rerunning unrelated checks:

```powershell
build-release/sowilo_volume_direct_tests.exe vulkan native-area 32768
build-release/sowilo_volume_direct_tests.exe vulkan native-interface 32768
build-release/sowilo_volume_direct_tests.exe vulkan native-multisource 32768
build-release/sowilo_volume_direct_tests.exe vulkan native-methods 32768
build-release/sowilo_volume_direct_tests.exe vulkan native-source 32768
build-release/sowilo_volume_direct_tests.exe vulkan native-replay 32768
```

Reproduce the confirmatory protocol in a fresh output directory:

```powershell
python tools/benchmark_volume_direct.py `
  --renderer build-release/sowilo.exe --reader build-release/sowilo_exr_read.exe `
  --density out/volume-direct-benchmark-2026-09-30-vulkan/scenes/density.vdb `
  --output out/volume-direct-benchmark-reproduction --backend vulkan `
  --target-gpu-ms 500 --reference-spp 65536 `
  --reference-mode distance-equiangular-mis `
  --seeds 320003 320009 320027 320039 320041 320057 320063 `
  --reference-seeds 620003 620011 620021 620027 `
  --tail-seeds 330101 330113 330127
```

The separate timing supplement and precision diagnostic retain their fixed
protocols and runnable scripts beside their output. Their original directories
and hashes identify the recorded runs; use a fresh directory for a new run.
Benchmark reports retain measured GPU times, reference-seed discrepancy,
counters, finite-sample tails and unmatched time budgets before stating an
improvement.
