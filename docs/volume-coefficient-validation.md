# Spatial extinction and dual HG validation

This records roadmap Stage 2 on October 1, 2026: independent spatial RGB
extinction, dual HG phase fields, and bounds/control preparation for the composed
material. The tested working candidate is based on Sowilo
`6638dfd81b8b7a71728df791e56d5f19b061e69c`, with unchanged Runes
`ef1909d4d1d6c73a13b84f9dd4d9d2813ffc1ef1`. Clang 22.1.8/Ninja builds use
`cmake --build BUILD --parallel 1`. Native execution uses Vulkan on an NVIDIA
GeForce RTX 4060 Laptop GPU, with `RUNES_VULKAN_VALIDATION=1` and
`VK_LAYER_VALIDATE_SYNC=1`.

This checkpoint retains the captured region/resource architecture. Stage 3
arena, aggregate/BVH and runtime active-set code is outside this validation.
Interpreter and Metal were not executed and remain unverified.

## Recorded checks

| Check | Observed result | Evidence |
|---|---|---|
| Release complete serial build, including independent volume headers | Passed | `out/volume-coefficient-validation-2026-10-01/release-build-final.log` |
| Release CPU/Vulkan regression selection | 59 passed, 0 failed; 1207.02 s | `out/volume-coefficient-validation-2026-10-01/release-tests.log` |
| Release spatial extinction native contract | Passed; 21.92 s | `sowilo.volume_extinction.vulkan` |
| Release dual HG native contract | Passed; 1.94 s | `sowilo.volume_phase.vulkan` |
| Release coefficient CLI, including requested preview | Passed; 201.15 s | `sowilo.volume_coefficient_cli.vulkan`; retained `release-costs.json` |
| Debug complete serial build, including independent volume headers | Passed | `out/volume-coefficient-validation-2026-10-01/debug-build.log` |
| Debug CPU/Vulkan regression selection | 59 passed, 0 failed; 2595.42 s | `out/volume-coefficient-validation-2026-10-01/debug-tests.log` |
| Debug coefficient CLI, including requested preview | Passed; 400.70 s | `sowilo.volume_coefficient_cli.vulkan`; retained `debug-costs.json` |

The regression selection is `ctest --test-dir BUILD -E interpreter
--output-on-failure`; Metal is disabled in the configured directories. It also
includes scene parsing, field/material import and evaluation, existing transport,
traversal, direct and functional estimators, volume lighting, Film response,
batching, AOVs, mega-path, headless CLI and preview contracts. Historical results
from other candidates are not included in the 59 checks.

The earlier `release-build.log` and `release-build-repair.log` retain failed
build attempts and diagnostics. The subsequent final build and complete test
selection are the evidence for the candidate reported here.

## Feature and numerical evidence

`volume_extinction_tests` evaluates an independent RGB extinction field both
without a density grid and multiplied by a density grid. Its scalar input has
signed values and a nonzero background; a displaced field verifies background
evaluation without changing physical region support. The fixture includes a
zero extinction channel, RGB overlap, repeated assets, continuous and
discontinuous trilinear controls, and scale/shear of the region. Physical
coefficients retain their units under placement; the paper control uses the
world-space affine body diagonal. Queried extinction and signed polynomial
residuals must remain within their composed conservative bounds.

The extinction test compares shadow estimates against independent FP64 optical
depths using DT, RT, residual DT/RRT, the existing power-series variants and URM.
Collision, distance/equiangular direct MIS and functional continuation/source
estimates are checked against FP64 references, including a source in the zero
extinction channel. The native statistical checks use 16,384 samples, with
seven estimated standard errors plus a small absolute floating-point allowance;
the source reference uses 32,768 midpoint integration steps. A separate 4,096
sample URM test observes scratch growth and requires replayed/ample-capacity and
statistics-on/off outputs to match byte for byte.

A source-support regression combines normal FP32 density `1e-30`, absorption
coefficient `1e-30` and source coefficient `1e30`. Physical extinction underflows,
but the emitted coefficient remains approximately one. Both source estimators
retain this contribution; the source-only proposal does not inflate the pure
shadow rate. Invalid scalar/negative RGB extinction and an overflowing scaled
density intermediate are rejected explicitly.

`volume_phase_tests` checks spatial `g1`, `g2` and lobe weight, endpoint weights
zero/one, asset sharing, RGB overlap with single HG, component selection,
sample/PDF agreement, angular normalization and mean cosine. Its overlap test
uses 32,768 samples. Evaluation and the scalar proposal PDF include every lobe
of every participating region. A deterministic FP64 comparison uses scattering
coefficients `1e-30` and `1e30`, weight `1e-20`, and
`g = nextafter(1, 0)` to expose premature lobe underflow or finite angular-mixture
overflow; a zero RGB channel remains zero. Invalid descriptors are rejected even
when a medium has no scattering support.

Scene tests cover named extinction/phase field references, legacy syntax,
parameter types/ranges and the conflict between explicit `phase` and
`anisotropy`. Existing material/source regressions cover local absorption
`sigma_t * (1 - albedo)`, near-white albedo, thermal emission, independent emission
and density-scaled tiny-coefficient support. The field suite retains its official
NanoVDB comparisons and independent-transform/range validation from
[Stage 1](volume-material-validation.md).

FP32 coefficient arithmetic and backend subnormal handling remain practical
limits. These tests establish the listed finite cases, not correctness for every
finite input magnitude or an arbitrary overlapping coefficient sum. Scaled
density and composed extinction must fit the accepted FP32 headroom. Numerical
status reports non-finite values, bound violations, invalid proposals and failed
weights; failed bounds are not hidden by clamping contributions. Compensated
[Film accumulation](film-precision-validation.md) is part of the tested baseline.

## Native application checks

`volume_coefficient_cli_tests.py` renders
[spatial-extinction.json](../scenes/volumes/spatial-extinction.json), a bounded
density-one medium with independent RGB extinction and HG, and
[dual-hg-smoke.json](../scenes/volumes/dual-hg-smoke.json), a density grid with
spatial RGB extinction and dual HG. Every render is 24 by 24 pixels, 4 SPP,
depth 3, seed 128, with numerical validation and unclamped linear EXR output.

For each scene, collision + RRT, functional + RRT, collision + distance/equiangular
MIS + RRT and functional + URM run in plain headless, statistics/AOV headless
and preview configurations. Statistics/AOVs preserve exact beauty EXR bytes;
preview preserves beauty and requested shadow/normal EXRs and published transport
counters. Requested, submitted and completed sample counts are checked along
with zero failed pixels and uncancelled completion. URM evidence includes actual
EXR outputs and published counters; CLI metadata does not expose scratch retry
counts. The native scratch-replay test above supplies that separate evidence.

A second region reuses the same material assets with translation `[12,0,0]` and
scale `[1.4,0.8,1.1]`. Immutable asset uploads must match the single-region case.
Placement-derived bounds and controls are allowed to grow.

## Upload accounting

The following exact byte counts come from the Release CLI metadata. They account
for the listed volume buffers, not total scene VRAM or driver allocations.

| Scene | Regions | Density asset | Attribute assets | Majorant/composed bounds | Residual/control | Emitter |
|---|---:|---:|---:|---:|---:|---:|
| Spatial extinction | 1 | 0 | 1,485,952 | 0 | 0 | 0 |
| Spatial extinction, displaced/scaled copy | 2 | 0 | 1,485,952 | 0 | 0 | 0 |
| Dual HG smoke | 1 | 1,704,640 | 2,971,904 | 198,720 | 49,680 | 0 |
| Dual HG smoke, displaced/scaled copy | 2 | 1,704,640 | 2,971,904 | 347,760 | 99,360 | 0 |

Dual HG smoke retains 4,676,544 immutable asset bytes in both cases. Its derived
bounds/control buffers grow from 248,400 to 447,120 bytes, so the accounted
volume upload grows from 4,924,944 to 5,123,664 bytes. The second region does not
duplicate its density or attribute grids. No-density spatial extinction requires
no density hierarchy; its global conservative field bounds/control are captured
in region data rather than separate grid buffers.

## Diagnostic timing snapshot

These are single low-SPP correctness renders. GPU time sums sampling-submission
timestamps; kernel compilation and volume upload are CPU wall measurements.
Process wall time also includes preparation, loading, export and other work.
Nested startup operations overlap their parent stages and GPU work and must not
be summed to reconstruct process wall time. Shader/cache conditions were not
controlled for a benchmark. These observations establish neither speedup nor an
equal-GPU-time variance or quality ranking.

All rows below are plain headless Release runs without statistics/AOVs, except
that the last row for each scene has two regions. All use 4 SPP.

| Scene / configuration | Sampling GPU ms | Kernel compile CPU ms | Volume upload CPU ms | Process wall ms |
|---|---:|---:|---:|---:|
| Spatial extinction / collision + RRT | 0.970 | 2281.519 | 1.753 | 2859 |
| Spatial extinction / functional + RRT | 3.970 | 2521.099 | 1.667 | 3094 |
| Spatial extinction / direct MIS + RRT | 8.063 | 3910.397 | 1.934 | 4500 |
| Spatial extinction / functional + URM | 40.237 | 11269.141 | 1.877 | 12032 |
| Spatial extinction / two shared regions, collision + RRT | 6.717 | 3569.665 | 1.709 | 4219 |
| Dual HG smoke / collision + RRT | 9.890 | 3068.925 | 10.268 | 3688 |
| Dual HG smoke / functional + RRT | 24.902 | 3691.111 | 10.308 | 4344 |
| Dual HG smoke / direct MIS + RRT | 17.274 | 5189.744 | 9.953 | 5859 |
| Dual HG smoke / functional + URM | 435.563 | 21008.432 | 7.894 | 22203 |
| Dual HG smoke / two shared regions, collision + RRT | 17.675 | 5253.170 | 7.486 | 5890 |

For the baseline collision rows, scene upload/build, render-resource preparation
and kernel recording took respectively 9.880/10.595/22.361 ms for spatial
extinction and 11.120/16.928/29.674 ms for dual HG smoke. The retained JSON contains
all 26 runs, their nested startup measurements, counters and hashes, including
statistics/AOV and preview variants. No high-SPP efficiency claim or wavefront
decision is drawn from these data.

## Retained provenance

The exact `coefficient_costs=` JSON payload from
`build-release/Testing/Temporary/LastTest.log` is retained at
`out/volume-coefficient-validation-2026-10-01/release-costs.json`. The `out/`
directory is ignored by Git. The record includes source-scene, prepared-scene,
binary, generated-asset, metadata and exported EXR SHA-256 hashes. Its original
temporary paths are provenance labels; their files are not assumed to survive
the CTest fixture cleanup.

The corresponding Debug payload is retained at
`out/volume-coefficient-validation-2026-10-01/debug-costs.json`. The tested
Debug `sowilo.exe` SHA-256 is
`3c585f5ceaf7c70177f9d557533594ca77fcd11453f36365a7aff808e484a4da`.
The explicit 21-path candidate SHA-256 manifest is retained beside these logs.

The tested Release `sowilo.exe` SHA-256 is
`974efd96d930fc4a2ce91121e94c4515446e85ad32a8293bc3b0232998dee5b7`;
the fixture executable is
`72497ae988cac8575aa2e464d1d82517885e938d274f214d8a1ae8ad30c232c2`.
The source-scene hashes are
`88906bf6f1af636df741f4f16e2d61af747c5d7420312fb46c52f554255847c8`
for spatial extinction and
`7a9a936f0ad8033338cd30f7c2e7f146d0870148ca18717992becfde31019813`
for dual HG smoke. Scene syntax and preparation are documented in
[volumes.md](volumes.md).
