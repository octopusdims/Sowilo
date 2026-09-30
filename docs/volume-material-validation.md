# Spatial volume material validation

This records the first-stage field/material implementation on October 1, 2026.
The tested working candidate is based on Sowilo
`dc3c7158ced88ce5250f8bdba2d12d4990d7507a`, with unchanged Runes
`ef1909d4d1d6c73a13b84f9dd4d9d2813ffc1ef1`. Builds use Clang 22.1.8, Ninja,
OpenVDB 12.0.1 and Vulkan on an NVIDIA GeForce RTX 4060 Laptop GPU.

The user requested serial compilation and Vulkan-only backend verification.
Both configurations use `cmake --build BUILD --parallel 1`. Native execution
enables `RUNES_VULKAN_VALIDATION=1`, `VK_LAYER_VALIDATE_SYNC=1`, and the task-local
Khronos layer under `out/volume-direct-validation-2026-09-30/layers`.
Interpreter and Metal execution are outside this task's requested verification
scope and are unverified by this change.

## Recorded checks

| Check | Result | Evidence |
|---|---|---|
| Release complete build and independent volume headers | Passed | Serial full build |
| Release CPU/Vulkan regression selection | 56 passed, 0 failed; 1015.10 s | `out/volume-material-validation-2026-10-01/release.log` |
| Release detailed test output | Passed | `out/volume-material-validation-2026-10-01/release-details.log` |
| Debug complete build and independent volume headers | Passed | Serial full build |
| Debug CPU/Vulkan regression selection | 56 passed, 0 failed; 2248.21 s | `out/volume-material-validation-2026-10-01/debug.log` |
| Debug detailed test output | Passed | `out/volume-material-validation-2026-10-01/debug-details.log` |
| Both supplied spatial smoke scenes | Parsed successfully | Generated density and attribute VDBs under `out/volume-example` |
| Both example Vulkan renders | 64 SPP completed, zero failed pixels | PNG/JSON/log files under `out/volume-material-validation-2026-10-01/examples` |

The selection is `ctest --test-dir BUILD -E interpreter --output-on-failure`;
Metal is disabled in both configured build directories. This includes the
existing transport, traversal, direct sampling, functional, volume lighting,
AOV, mega-path, manifold, CLI, preview and CPU scene/data contracts. Historical
results from other revisions are not counted here.

## Feature evidence

`volume_field_tests` compares signed scalar reads and trilinear interpolation
with the official NanoVDB accessor, including inactive tiles, nonzero background,
negative coordinates, independent placement, VDB/NVDB import, and shared upload.
It checks remap/RGB/ramp ranges, endpoint holding, graph limits, cycles,
incorrect types and fabricated range metadata. A large original translation with
1/1024 voxel spacing and an independent 1/4096 field offset checks that the
complete transform chain preserves the expected quarter-voxel displacement.

`volume_material_tests` checks a constant-extinction slab with linear RGB albedo
against independent FP64 numerical integration. It covers collision,
distance/equiangular/MIS, functional RRT/RT/DT, estimator guidance and URM with an
independent source grid. Shadow attenuation stays analytic and independent of
albedo. Whole/split samples and statistics toggles retain identical bytes.
The native tests use 32,768 samples; statistical expectations allow seven
estimated standard errors plus a small floating-point allowance.

Phase checks verify RGB overlap weights, the full scalar mixture PDF,
normalization and mean cosine. A ray-local event in a thin region at a large
world position preserves phase support. Thermal checks cover black/white
albedo, independent emission, zero extinction channels, and near-white absorption
against `sigma_t * (1 - albedo)` rather than subtracting rounded coefficients.
Density-scaled tiny-coefficient tests verify that premature per-unit underflow
cannot remove scattering or thermal source support.

`volume_light_tests` additionally checks that a thermal-only homogeneous
boundary material has a finite emitter proposal covering its transformed mesh;
white albedo suppresses that thermal proposal. Scene tests verify old coefficient
bits, new typed references, original transforms, and shared file/grid identities
across density, emission, temperature and ordinary attributes.

`volume_material_cli_tests.py` renders the supplied spatial smoke through the
native application. It checks collision, functional, direct MIS, heterogeneous
URM publication, statistics/AOV/preview beauty-byte equality, and two regions
sharing the same material assets. CLI metadata does not expose URM retry counts;
the existing native transport test independently observes scratch growth.

The retained examples use 256 by 256 pixels, depth 8, seed 128 and collision +
RRT. `spatial-smoke.png` shows the RGB ramp within the density; the second image,
`anisotropy-smoke.png`, uses constant albedo and a spatial HG field. Their JSON
records retain numerical status and native timing. These images illustrate the
material features and are not a sampling-efficiency comparison.

## Cost snapshot

The Release CLI record is retained at
`out/volume-material-validation-2026-10-01/release-costs.json`; the corresponding
Debug record is `out/volume-material-validation-2026-10-01/debug-costs.json`.
These are single 24 by 24 correctness renders at depth 3, with numerical and
native validation enabled. GPU timestamps sum sampling submissions; kernel compilation is a CPU
wall measurement. These small runs do not establish a speedup, variance ranking
or an equal-quality comparison.

| Configuration | SPP | Sampling GPU ms | Kernel compile CPU ms |
|---|---:|---:|---:|
| Collision + RRT | 4 | 6.161 | 2611.942 |
| Functional + RRT | 4 | 17.138 | 3121.796 |
| Collision + direct MIS + RRT | 4 | 8.416 | 5052.302 |
| Functional + URM | 4 | 240.908 | 15767.467 |
| Two shared regions, collision + RRT | 1 | 1.653 | 4608.891 |

Every row uploads 1,704,640 density bytes, 2,971,904 attribute bytes, 49,680
majorant bytes and 49,680 control bytes. The second region adds no duplicated
asset buffers. Constant material tests allocate zero attribute bytes. Full
coefficient evaluation shares one albedo lookup between scattering, absorption
and thermal emission; extinction-only queries read neither albedo nor HG.

The first stage retains captured GPU region resources and the existing density
control model. Named material declarations contain extinction, albedo and HG;
emission/temperature retain the existing per-medium scene syntax and use the
unified coefficient evaluation. Dual-lobe phase, independent spatial extinction,
aggregate volumes, guiding and Film accumulation changes remain subsequent work.
The scene syntax and reproducible examples are in [volumes.md](volumes.md).
