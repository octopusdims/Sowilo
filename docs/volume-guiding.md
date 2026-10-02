# Volume sampling strategies and lighting cache

The default is collision continuation, collision direct sampling, RRT and the
physical phase proposal. The lighting cache is an **experimental proposal**;
its implementation and PDF checks do not establish an efficiency improvement.

## Direct sampling

Explicit `collision` and `distance-equiangular-mis` requests retain their modes.
`auto` remains accepted for compatibility and currently resolves to collision,
with reason `auto-no-validated-policy`. Its existing MIS-safe input restrictions
remain. The previous optical-depth / light-count heuristic has been withdrawn:
it selected MIS for an exterior spotlight where the measured MSE times GPU time
increased by 29%. No new threshold was fitted to that benchmark.

Metadata records requested/effective modes and the reason. Auto reports null
for the unevaluated optical-depth bound. A future automatic policy needs a
cost/variance model and independent validation before enabling another mode.

## Why the previous angular proposal failed

The old cache mixed 50% unoccluded lighting directions with 50% physical phase.
In a uniform environment its lighting proposal is uniform on the sphere. For a
forward HG phase this breaks the cancellation between phase and its sampling
PDF, adding weight variance at every bounce even though lighting is constant.

For HG g=0.81, an independent FP64 angular integral with constant radiance,
uniform-light NEE, and power MIS gives variance 0.12662546 with the physical
phase and 0.64777750 with the old mixture: **5.1157 times**. The old native flat
environment experiment had **5.2852 times MSE times SPP**, while GPU time per
SPP grew only 1.0561 times. These are different models, but both identify
proposal variance as the principal loss, rather than table lookup cost alone.
The dense-area experiment also regressed; a light-power proxy omits attenuation,
visibility and the multiply scattered radiance that continuation actually sees.

Point, spot and ideal directional lights are delta distributions. They are
sampled by NEE and cannot be hit by a solid-angle continuation sample. Spreading
their direct power into a continuous angular cache does not improve the current
NEE contribution. The revised angular proxy therefore excludes these lights.

## Phase-conditioned affine proposal

The cache has 8 by 8 by 8 spatial cells. Four header rows plus one float4 per
cell use **8,256 bytes**, instead of 1,048,640. The row stores a slope b and an
independent positive scalar fluence. Its angular illumination approximation is
L(w) = 1 + b dot w, with |b| <= 0.95. Environment and finite area illumination
supply the angular moments. This low-order, unoccluded proxy is not learned
incident radiance and does not model shadows, extinction or multiple scattering.

Let p be the **complete scalar physical phase proposal**, including all RGB
region selection masses and both HG lobes. Its first moment is g_bar times the
incoming direction, where g_bar uses exactly the masses of p. Define:

- M = 1 + |b|.
- Z = 1 + g_bar * b dot incoming.
- Draw w from p and accept it with probability L(w)/M.
- On rejection, draw an independent replacement from p, once.

The implemented, bounded-cost proposal is therefore

`q(w) = p(w) * [1 + (L(w) - Z) / M]`.

It integrates to one; q/p is at least 1/39. The rejection fallback is part of
the PDF, rather than an unreported sampling change. Physical RGB values stay
unchanged, and continuation, NEE and emitter MIS use the same full q.

A zero slope recovers the original phase exactly. A wholly uniform or delta-only
cache disables angular guiding while recording the kernel, retaining the original
phase draws and avoiding angular lookup/rejection work. The guide's acceptance
and replacement draws use an independent stream keyed by render seed, pixel,
absolute sample index and bounce. They do not consume path or tracking draws.
Physical support still uses RayPoint coordinates; the cache's approximate world
position cannot change region activation or material coefficients.

Functional resampling can independently read positive normalized fluence, with
minimum 1e-4, and the existing positive fallback outside the cache. This changes
only the distance proposal. Pure shadow extinction and independent source
proposals do not query angular guidance.

## Measuring efficiency

`tools/benchmark_volume_guiding.py` retains separate timing calibration,
measurement and reference seeds. A calibrated SPP must have an actual passing
timing pilot or verification; a last untested forecast cannot complete
calibration. Mean and every paired-seed timing must pass the configured 15%
absolute and relative gates before an equal-time comparison is admitted.
Compilation, preparation and upload costs are recorded separately.
`--variants` can restrict a predeclared comparison while retaining the
`collision-phase` baseline; selected modes are recorded in the configuration
and provenance. The default still includes every supported comparison mode.

The original `offset-point` and `heterogeneous-colored-lights` cases put a point light inside
nonzero scattering support. For collision NEE the contribution scales as 1/r^2
near the light, while the local volume measure scales as r^2 dr. The continuous
second moment therefore contains the divergent integral of dr/r^2. FP32 and a
finite PRNG discretize an actual run; they do not justify finite-variance normal
confidence estimates for the underlying estimator. See [Georgiev et al., Joint
Importance Sampling of Low-Order Volumetric Scattering (2013)](https://cs.dartmouth.edu/~wjarosz/publications/georgiev13joint.pdf).

Those cases are retained as **stress cases**, with raw samples/errors and timing;
they are excluded from efficiency and standard-error conclusions. The new
`exterior-point` case separates the light from the medium by 0.42 world metres.
Its reference is still an independent high-SPP Monte Carlo image, averaged on
the CPU in FP64, not an analytic pixel integral. Reference uncertainty is retained
and never subtracted from raw error. Seven samples or four reference blocks do
not, by themselves, prove that the reference is accurate.

The old 500 ms matrix failed all 28 alternative timing comparisons. The old 2 s
matrix admitted 27 of 28 alternatives by timing, but showed severe cache losses
on bounded flat/dense scenes and unreliable internal-point reference statistics.
Neither matrix demonstrated completion of the efficiency stage. Their original
artifacts remain under `out/volume-guiding-native-2026-10-01` and
`out/volume-guiding-native-steady-2026-10-02`; the original report remains in the
preserved pre-rework Git history. They are not results for this revised proposal.

## Validation scope

Only Vulkan native execution is in scope for this rework; Interpreter and Metal
are unverified. The current host does not provide the Khronos validation layer,
so validation-layer and synchronization-validation coverage are unavailable.
The focused checks cover affine bounds, physical RGB and full mixture PDFs,
accept/reject sampling, uniform-light bypass, MNEE, batch/statistics/AOV isolation
and URM replay. Passing them establishes the tested contracts, not a speedup.

New performance claims require measurements of the revised binary on independent
scenes with bounded, trustworthy references and comparable GPU time. The static
low-order proxy can still lose when it poorly approximates incident radiance.

## Rework verification, 2026-10-02

The source revision is `036480152ad1a97872fc68e7b78b1a936ec6b49c`, with Runes
`ef1909d4d1d6c73a13b84f9dd4d9d2813ffc1ef1`. The Release renderer SHA256 is
`621b4113f634eb04e4a4ad2999e6c45892f38391d4da0f062429eab46741ad67`.
Clang 22.1.8 built with two jobs; native checks ran sequentially on an NVIDIA
GeForce RTX 4060 Laptop GPU. Source and submodule metadata were clean when the
benchmark binary was built.

The focused CTest selection passed 12/12: five CPU checks and seven Vulkan
checks (direction guide, guided phase, collision/RRT replay, direct-MIS/RRT
replay, functional/URM replay, MNEE and CLI). The CLI check completed 18 renders
and 11 exact comparisons, including preview/headless, statistics and AOV
isolation. The benchmark utility was then extended to select comparison modes;
its complete 32-test CPU suite passed separately. This is selected coverage,
not the full registered suite.

The guided-phase test checks the full RGB/dual-HG mixture, normalization,
moments, forced acceptance/replacement, independent random draws, invalid
RayPoint propagation and complete overflow moments. Its active kernel recorded
22,394 IR nodes. For flat angular data, both physical and wrapped kernels
recorded exactly 6,370 nodes and four resources, and produced identical output
bits. Aggregate-only validation passed separately before the guiding revision;
see [the aggregate record](volume-aggregate-validation.md).

## Measured regression controls

The two previously regressing controls were selected before this run. They
diagnose the repair; they are not unseen scenes establishing general benefit.
Each used 32 by 32 pixels, depth four, collision continuation, RRT, an independent
sampler, power light sampling, and a 2,000 ms sampling-GPU target. Only
`collision-phase` and `collision-lighting-cache` were selected. Four independent
65,536-SPP baseline blocks supplied each FP64-averaged Monte Carlo reference.
Seven measurement seeds and separate calibration seeds were used. There were
48 renders: 12 actual pilots, eight reference blocks and 28 measurements.

Both modes in both scenes passed calibration and all fourteen paired-seed
comparisons passed the unchanged 15% absolute/relative timing gates. Overall
benchmark wall time was 662.69 seconds. The user closed the game before timing;
desktop/video background activity remained (31-39% reported GPU utilization
at low pre-run clocks), and per-render GPU snapshots were retained. These are
paired measurements under that host load, not isolated-device throughput.

| Control | Phase / cache SPP | Mean phase / cache GPU ms | Cache / phase MSE | Cache / phase mean MSE times GPU |
| --- | ---: | ---: | ---: | ---: |
| Flat environment | 13,994 / 13,914 | 1,874.36 / 1,877.11 | 1.00444 | 1.00607 |
| Dense area light | 10,467 / 10,112 | 1,932.36 / 1,920.24 | 1.04194 | 1.03608 |

The old two-second run's corresponding cost-product ratios were 5.58237 and
3.02649. The large regressions are removed on these controls, but the revised
cache does not beat the physical phase here: the dense control's mean cost
product is still 3.61% higher. Reference block dispersion estimates account for
about 5.0% and 3.6-3.8% of measured MSE, respectively; they are neither exact
reference-error bounds nor a correction subtracted from MSE. No significance
or general speedup claim follows from these two controls.

Cache upload was 8,256 bytes in both scenes; angular guidance was bypassed for
the flat environment and active for the dense area light. Mean kernel compile
CPU times (phase/cache) were 5,925/6,033 ms and 13,058/13,136 ms, separately from
GPU sampling time. Mean cache preparation was approximately 0.20/0.21 ms.
These costs and the aggregate cursor's private-storage tradeoff remain relevant
even when a sampling PDF is correct.

Artifacts are in `out/volume-rework-focused-2026-10-02` in the rework checkout:
configuration, source provenance, scene hashes, calibration, records, EXRs and
summary. The summary SHA256 is
`da06f5596824b856508c56bb709d2eea7ded27018da8ede15c85673585308a0c`.
CTest/JUnit, failed controls and build records are retained under
`out/volume-rework-2026-10-02` in the original source checkout.

The default remains physical phase with collision direct sampling. Auto remains
the documented collision fallback, and the lighting cache remains experimental.
The efficiency stage is not marked complete by this rework.

For the implementation-level comparison with pinned Cycles 5.0 and main
revisions, including learned-radiance guiding, phase closures and spatial-bound
guarantees, see [the Cycles comparison](volume-cycles-comparison.md).
