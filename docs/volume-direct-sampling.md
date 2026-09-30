# Volume direct sampling

The default remains collision continuation, collision-point next-event
estimation and residual ratio tracking (RRT) for connections. Enable the optional
distance/equiangular direct-light sampler with:

```powershell
build-release/sowilo.exe scene.json --volume-sampling collision `
  --volume-direct-sampling distance-equiangular-mis --transmittance rrt
```

`--volume-direct-sampling collision` selects the default. The direct sampler is
recorded as `volume_direct_sampling` in render JSON metadata. This is a separate
setting from the continuation sampler and connection transmittance estimator.
The default path does not draw random values for the new direct sampler.

## Estimator and support

Finite light selection happens once at the beginning of a straight medium
segment. The light layer retains the selected source probability and samples a
triangle endpoint or reads a point/spot position. It evaluates facing, spot
falloff, emission and the area-to-solid-angle Jacobian at the eventual scattering
point. The source probability is evaluated at the segment reference position;
it is not reselected at a later receiver. Environment and directional selections
keep their probability mass and use the existing collision-point connection
path. Volume-emitter direction sampling also retains its existing estimator.

For supported finite endpoints, the new sampler chooses distance or equiangular
sampling with equal probability and combines them with power-heuristic MIS in
their common null-event path space. Both techniques use the same candidate
process and interval rates. The equiangular branch carries forced-null transport;
the distance branch follows weighted scatter/null decisions. Their reduced
likelihoods include the null-decision probabilities where applicable. The common
candidate-process factors cancel in the MIS ratio. These reduced likelihoods
are not marginal scattering-distance PDFs and are not transmittance estimates.

The implementation tracks null likelihoods in logarithmic form and scales the
RGB forced-null carrier. It returns separate continuation and direct-light
results: a direct contribution may be sampled beyond the continuation's first
scattering point. Such a contribution does not move the continuation vertex.
The continuation's scatter/escape contribution and segment source estimate keep
their own meanings. No arbitrary maximum number of null events is introduced.
Numerical failure reporting and extinction-bound validation remain active.

Bounded homogeneous and VDB media, additive RGB overlaps, and finite point,
spot and triangle area sources are supported. Equiangular sampling uses the
scattering-support interval in world-distance units; zero-scattering gaps may
produce zero contributions. A collinear light or another unsupported
equiangular proposal falls back to distance sampling. Endpoint visibility and
medium attenuation still use the straight-connection path, including null
interfaces and opaque blockers. Emissive volume connections remain whole-ray
source integrals; finite light shadows retain their finite endpoint.

The continuation and direct-distance partitions are separate from the existing
phase/light directional MIS. The light probability used for area-emitter hits
must use the same segment selection reference as the finite direct technique.
The functional continuation sampler is not changed by this feature.

On a shared candidate prefix, let `R` be incident RGB throughput multiplied by
each forced-null factor `(M - sigma_t) / M`, and let `P_n` be the product of
the weighted-collision null-selection probabilities. After canceling the common
Poisson factors, the two densities compared by the power heuristic are
`d_D = P_n * M * p_s` and `d_E = q_E`. Technique probabilities are included in
the heuristic. The distance contribution is `beta_scatter * w_D / alpha_D`;
the equiangular contribution is `R * sigma_s * w_E / (q_E * alpha_E)`.
Independent shadow tracking never substitutes for this shared prefix.

This construction follows the path-space reasoning in
[Miller, Georgiev and Jarosz (2019)](https://cs.dartmouth.edu/~wjarosz/publications/miller19null.html),
with the fixed [Cycles implementation](https://github.com/blender/blender/blob/3a4ce16ca3b7cab98b5ab2be21a77c162fad28bf/intern/cycles/kernel/integrator/shade_volume.h#L1557)
as its engineering reference. Sowilo retains its RGB weighted-collision rule and
source-aware candidate rates; it does not copy Cycles' spectral estimator.

Random words for technique choice/equiangular inversion, candidate distances,
scatter/null decisions and finite-light shadow/cutout connections use explicit
separate streams. Pixel/sample/bounce addressing is independent of batch size,
statistics and preview scheduling. The endpoint uses the existing light-selection
and area-coordinate dimensions. The disabled mode consumes no extra random words.

## Configuration constraints

Both CLI parsing and integrator construction validate the combination. The new
mode requires `--volume-sampling collision`; combining it with `functional` is
an error. It rejects the deliberately biased connection estimators
`rm-midpoint`, `rm-jittered` and `urm-biased`.

The allowed connection estimators are `rrt`, `rdt`, `rt`, `dt`, `ps-single`,
`ps-truncated`, `ps-recursive`, `ps-cmf`, `ps-cmf-majorant` and `urm`. Their existing
control and series settings still apply. Acceptance is a compatibility contract,
not a claim that they have equal variance, cost or numerical conditioning.
RRT remains the baseline for evaluation. Existing combinations remain available
with direct sampling set to `collision`.

For estimator validation, leave `film.max_component` unset: a finite per-sample
clamp changes the estimator's expectation. A finite path-depth setting defines
the path-length target for both candidate and reference; it does not represent
an infinite-depth solution.

## Reproducible GPU-time benchmark

`tools/benchmark_volume_direct.py` generates synthetic inputs in the ignored
`out/` tree and compares these two configurations using the same binary:

| Variant | Continuation | Direct distance | Connection transmittance |
|---|---|---|---|
| Baseline | collision | collision | RRT |
| Candidate | collision | distance/equiangular MIS | RRT |

The canonical suite includes a near point light, a spot light, a small quad
composed of two triangle emitters, a heterogeneous VDB cloud, three overlapping
RGB homogeneous regions, an environment control and a dense-media control.
All scenes use linear RGB, a box filter and no sample clamp. The default image
size is 32 × 32, with path depth 4. The small area emitter is above the image crop
so direct emitter pixels do not dominate its image error.

The VDB fixture can be generated by the existing `sowilo_volume_fixture` tool.
Alternatively, pass `--density path/to/density.vdb`; the default fallback is
`out/volume-example/density.vdb`. The script copies the VDB into its output tree
and records its hash. No tracked scene asset is created or overwritten.

```powershell
python tools/benchmark_volume_direct.py `
  --renderer build-release/sowilo.exe `
  --reader build-release/sowilo_exr_read.exe `
  --fixture build-release/sowilo_volume_fixture.exe `
  --output out/volume-direct-benchmark `
  --backend vulkan --target-gpu-ms 500
```

Use `--backend metal` with a Metal build. `--prepare-only` writes scenes and
configuration without invoking the renderer; a supplied fixture executable may
still run to generate the VDB. Run the same command without `--prepare-only` to
start rendering. An interrupted experiment can be resumed with its original
arguments. A changed configuration, executable, copied runtime library or input
requires a new output directory. Preparation and benchmarking never build the
renderer. Run after builds and correctness tests finish, on an otherwise idle
GPU, and keep the binary unchanged for the whole experiment.

Each variant gets its own pilot, initially 16 spp, with at most three pilot
renders to calibrate integer spp against a 500 ms sampling-GPU budget. Calibration
uses measured timestamp sums, not coefficient-query counts or image quality.
Pilot seeds are separate from measured and reference seeds. The measured seeds
are `7`, `19`, and `43`; variant order rotates between seeds. By default,
per-case references use collision + RRT with seeds `190739` and `590839`, each
at 4096 spp. `--reference-mode` accepts `collision` (the default) or
`distance-equiangular-mis`; `--reference-seeds` accepts any number of distinct
seeds, at least two. Every reference block is decoded and averaged on the CPU
in FP64. `--reference-spp`, `--target-gpu-ms`, `--size`, `--depth`, `--seeds` and
`--cases` allow explicit changes; every argument is recorded.

For example, four independent 65536-spp reference blocks keep each GPU film
accumulation separate before their CPU FP64 average, avoiding a single
262144-spp FP32 accumulation. This limits the length of each accumulation; it
does not eliminate its floating-point error. A MIS reference can reduce noise,
but shares the candidate's algorithm and could hide a shared implementation
error. Retain collision cross-references and analytic transport tests when
using it; keep separate experiments and their original results available.
The recorded validation also found sample-count-dependent color error in
Sowilo's existing long FP32 film accumulation, shared by both modes. Block-noise
estimates exclude this systematic error; CPU FP64 averaging cannot undo it.
See [the precision controls](volume-direct-validation.md#measured-cost-and-error)
before interpreting small cross-method mean differences or reference accuracy.

Independent tail probes render each case and mode at 1 spp using seeds `230101`,
`230113` and `230123`. `--tail-seeds` can override this list. The script requires
the measured, reference, tail and pilot seed sets to be disjoint. With the
canonical box filter, each probe pixel is one camera sample. It pools the raw
linear HDR pixels and reports the absolute RGB maximum component's mean, p95,
p99, p99.9 and maximum, including zero-valued samples. It records total/finite
sample counts and nonfinite sample/component counts. Numerical validation and
EXR decoding reject failed or nonfinite renders; these are not silently sanitized.
At the default resolution and three seeds, each mode/case has 3072 tail samples.
This small finite probe cannot establish an extreme-tail bound or rule out rare
large contributions. It describes individual camera samples, not the tail of
converged pixel means. All 42 default probe images, commands, metadata, counters
and timings are retained separately from the equal-time MSE measurements.

GPU cost sums all sampling submission timestamps. It excludes loading, kernel
recording/compilation and file export; wall time and full timing metadata retain
those costs. Both variants enable volume counters and numerical checks and
disable native validation. These counters can affect performance, so results
describe this instrumented configuration. Per-run GPU snapshots record available
device, driver, clock, power and temperature data. Thermal/power conditions and
driver caches are not controlled.

`direct_tracking_events` counts weighted-collision distance candidates, including
the new sampler's hypothetical null tail. It is available for both variants;
independent shadow-transmittance events are excluded. `direct_attempts` counts
only attempts in the new finite-endpoint path. `direct_connections` counts
actual finite-light NEE connection calls at volume receivers in both modes,
including connections later found blocked. It excludes surface receivers,
infinite lights and MNEE. The report also gives the candidate-minus-baseline
connection-count increment per camera sample. Coefficient queries include
phase and shadow work, so all counters should be read together.

The script records actual measured GPU time and only labels a comparison
time-matched when both means are within 15% of the requested budget and their
ratio is within 15% of one. Integer spp, short kernels and execution drift can
prevent a match. The raw times and MSE × GPU-time product remain available when
this check fails; an unmatched result must not be presented as an equal-time
speedup. Failed or noisy outcomes are retained rather than selectively omitted.

`summary.json` and `summary.md` contain raw-linear-RGB MSE, seed standard error,
signed mean RGB difference, actual GPU time, calibrated spp, coefficient queries
and MSE × GPU-time. `records.json` and each run's `record.json` retain raw argv,
metadata, counters, EXR hashes and timing; `request.json` exists even if rendering
fails. `provenance.json`, source ZIP archives, Git diffs, input hashes and the
copied CMake cache identify the experiment's exact source and binary state.

For `N` independent reference blocks, the reference-noise estimate is the
pixel/channel mean of the sample variance across blocks (`ddof=1`), divided by
`N`. With two blocks A and B this equals the mean of `((A - B) / 2)^2`. It
estimates variance in the reference average under independent finite-variance
assumptions; it is not a known realized error floor. Candidate MSE includes
reference noise, which the script does not silently subtract or clamp.

The reported MSE seed standard error is conditional on the same fixed reference
and excludes uncertainty shared through that reference. Few measured seeds and
reference blocks provide limited uncertainty estimates. In particular, ideal
point/spot lights embedded in scattering support are stress tests with an
inverse-square singularity and potentially extreme tails. A finite set of seed
standard errors cannot support a precise performance-factor confidence claim.
Observed per-seed outcomes and ranges must accompany aggregate improvements.

Calibration may choose more than the default 4096 spp; the script does not
require each reference block's sample count to exceed it. Instead it flags that
situation and reports reference-noise/MSE fractions. A diagnostic warning also
appears when estimated reference noise reaches 10% of a measured MSE. That
threshold is not a statistical failure criterion. These image benchmarks measure
error and cost; they do not prove unbiasedness. Analytic transport/moment tests
and the estimator's probability argument provide separate correctness evidence.
An environment control or dense medium may show little benefit or favor
collision sampling.

No benchmark outcome is assumed by this document. Inspect a completed run's
summary and provenance before reporting a numerical improvement.
