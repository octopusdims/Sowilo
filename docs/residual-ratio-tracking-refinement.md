# Functional sampling refinement

This extends [functional scattering](residual-ratio-tracking-scattering.md).
The authors' numerical distance PDF is unpublished.

## Weight diagnosis

For constant extinction `mu`, control `c`, positive residual `d=mu-c`, and
Poisson rate `lambda>d`, a realized guide over distance `D` is
`G=exp(-c*D)*(1-d/lambda)^N`, where `N~Poisson(lambda*D)`.
The Poisson generating function gives

```
E[G^2] = T^2 * exp(D*d^2/lambda)
E[1/G] = (1/T) * exp(D*d^2/(lambda-d))
```

Thus dividing an independent RT/DT estimate by a small stochastic guide can
have very large second moments even when the guide is unbiased. RRT reuses
the guide, but the sampled scattering-plus-escape normalization is itself
random. Repeated bounces compound that variation. This is a concrete mechanism,
not a proof that every observed outlier has this single cause.

`--volume-guide-rate N` multiplies the valid guide Poisson rate;
`--volume-quadrature N` draws N nodes per functional piece. Both default to 1.
No weight clipping, event cap, alternate PDF, or rejected outlier is used.
The selected scattering denominator includes `N*b*p`, where b is the node's
within-piece density and p its resampling probability. These are joint
quadrature/resampling weights, not a marginal distance PDF for distance MIS.

For a single gray conservative medium, collision sampling has exactly unit
scattering/escape throughput. A randomly estimated functional normalization
adds variance to this particular distance problem. Thus an improvement over
independent RT/DT with the common functional PDF need not improve on the
existing collision sampler. The paper's reported 2.3x comparison also holds
the in-scattering PDF fixed; it is not a universal claim against collision
sampling.

## Trilinear control implementation

Figure 13 of [Novak et al.](https://cs.dartmouth.edu/~wjarosz/publications/novak14residual.html)
compares constant, continuous trilinear, and discontinuous trilinear controls.
The paper describes the polynomial integration and shared-corner continuity,
but does not specify a reproducible corner-fitting procedure. Our choices are:

* `--volume-control constant`: the existing per-cell paper heuristic.
* `--volume-control trilinear-continuous`: sample density at shared cell corners.
  Adaptive cells merge only when their entire interpolation stencil is constant.
* `--volume-control trilinear-discontinuous`: independently fit each cell with a
  tensor-product, three-point Gauss approximation to its L2 projection. Restrict
  the fitted corner coefficients to the physical density range; this constrains
  the approximation, never the Monte Carlo contributions.

`--volume-control-resolution N` selects a power-of-two super-grid resolution
from 1 to 128; omission retains automatic resolution. Control values are shared
per density asset, then scaled per medium/channel at runtime. Constant-control
buffers are retained for minimum/average diagnostic modes. Startup metadata
reports the actual control and majorant storage and preparation duration.

Along a ray the trilinear field is cubic. Its optical depth is an exactly
integrated quartic, evaluated in local normalized coordinates. Analytic
attenuation remains interleaved with signed residual factors. The bound of
`density-control` is prepared at every integer stencil corner covering the
super-cell, including control extrapolation at fractional faces. The difference
is multi-affine within each source voxel, so these extrema enclose the residual
throughout the cell. Outward rounding includes a float-evaluation margin;
runtime violations are reported rather than repaired.

The functional sampler retains the full exponential-of-quartic transmittance.
Its within-piece proposal is an exponential with the same endpoint optical
depth; candidate weights use the actual polynomial transmittance. This proposal
does not replace the transport integrand. Homogeneous-source integrals under a
varying control use an independent unbiased quadrature node because the
exponential of a quartic has no elementary antiderivative. Constant-control
homogeneous-source integration remains analytic. This is Section 5.2 functional
sampling, not the control-only free-flight inversion proposed in Section 7.

`tools/benchmark_control_grid.py` scans all three controls with eight independent
seeds, separately calibrated query budgets, and an exact FP64 NanoVDB reference
for fixed orthographic rays. `tools/plot_control_grid.py` produces the control /
residual decomposition and relative MSE-times-query curves. Source data is the
available smoke plume, not the authors' unpublished production scene.

## Reproduce

Run commands from the repository root. Install the dependencies and initialize
the submodules described in the README first. These examples use separate
single-configuration Ninja build directories: configure `build-release` with
`-DCMAKE_BUILD_TYPE=Release` and `build-debug` with `-DCMAKE_BUILD_TYPE=Debug`.
For the Vulkan commands, explicitly configure `-DSOWILO_ENABLE_VULKAN=ON`;
Linux does not enable this backend by default. For Visual Studio generators,
use the configuration subdirectory for executables and pass `--config Release`
to the build and `-C Release` to CTest (or `Debug` for the debug configuration).

Use a Release build with the chosen native backend and
`Sowilo-scene` at `../Sowilo-scene`. Run the scattering reproduction
first to create the independent reference and query budget under
`out/measurements/rrt-scattering/new`.

Windows PowerShell:

```powershell
$env:PYTHONUTF8 = '1'
python tools/benchmark_control_grid.py ../Sowilo-scene/scenes/smoke-plume/volumes/density.vdb out/rrt-new-controls --scene-root ../Sowilo-scene --renderer build-release/sowilo.exe --queries build-release/sowilo_transmittance_queries.exe
python tools/plot_control_grid.py out/rrt-new-controls --reader build-release/sowilo_exr_read.exe
python tools/benchmark_functional_sampling.py --output out/rrt-new-scattering --reference out/measurements/rrt-scattering/new --variants tools/rrt_refinement_variants.json --reference-spp 16384 --cases teapot-cloud teapot-rgb bunny-cloud smoke-volume --seeds 101 211 307 401 503 601 701 809 --scene-root ../Sowilo-scene --renderer build-release/sowilo.exe --reader build-release/sowilo_exr_read.exe
python tools/benchmark_functional_sampling.py --output out/rrt-new-combined --reference out/rrt-new-scattering --budget-reference out/measurements/rrt-scattering/new --variants tools/rrt_combined_variants.json --cases teapot-cloud teapot-rgb bunny-cloud smoke-volume --seeds 101 211 307 401 503 601 701 809 --scene-root ../Sowilo-scene --renderer build-release/sowilo.exe --reader build-release/sowilo_exr_read.exe
python tools/plot_functional_sampling.py out/rrt-new-scattering --refinement out/rrt-new-combined --reader build-release/sowilo_exr_read.exe
```

Linux Bash (Vulkan):

```bash
export PYTHONUTF8=1
python3 tools/benchmark_control_grid.py ../Sowilo-scene/scenes/smoke-plume/volumes/density.vdb out/rrt-new-controls --renderer build-release/sowilo --queries build-release/sowilo_transmittance_queries --scene-root ../Sowilo-scene
python3 tools/plot_control_grid.py out/rrt-new-controls --reader build-release/sowilo_exr_read
python3 tools/benchmark_functional_sampling.py --output out/rrt-new-scattering --reference out/measurements/rrt-scattering/new --variants tools/rrt_refinement_variants.json --reference-spp 16384 --cases teapot-cloud teapot-rgb bunny-cloud smoke-volume --seeds 101 211 307 401 503 601 701 809 --renderer build-release/sowilo --reader build-release/sowilo_exr_read --scene-root ../Sowilo-scene
python3 tools/benchmark_functional_sampling.py --output out/rrt-new-combined --reference out/rrt-new-scattering --budget-reference out/measurements/rrt-scattering/new --variants tools/rrt_combined_variants.json --cases teapot-cloud teapot-rgb bunny-cloud smoke-volume --seeds 101 211 307 401 503 601 701 809 --renderer build-release/sowilo --reader build-release/sowilo_exr_read --scene-root ../Sowilo-scene
python3 tools/plot_functional_sampling.py out/rrt-new-scattering --refinement out/rrt-new-combined --reader build-release/sowilo_exr_read
```

macOS Bash/zsh (Metal), after the Release build in
[validation](validation.md#repeating-checks) and the Metal scattering workflow:

```sh
export PYTHONUTF8=1
cmake --build build-metal-release --parallel 4 --target sowilo sowilo_transmittance_queries sowilo_exr_read
python3 tools/benchmark_control_grid.py ../Sowilo-scene/scenes/smoke-plume/volumes/density.vdb out/metal-controls --backend metal --scene-root ../Sowilo-scene --renderer build-metal-release/sowilo --queries build-metal-release/sowilo_transmittance_queries
python3 tools/plot_control_grid.py out/metal-controls --reader build-metal-release/sowilo_exr_read
python3 tools/benchmark_functional_sampling.py --backend metal --output out/metal-refinement --reference out/measurements/metal-scattering --variants tools/rrt_refinement_variants.json --reference-spp 16384 --cases teapot-cloud teapot-rgb bunny-cloud smoke-volume --renderer build-metal-release/sowilo --reader build-metal-release/sowilo_exr_read --scene-root ../Sowilo-scene
python3 tools/benchmark_functional_sampling.py --backend metal --output out/metal-combined --reference out/metal-refinement --budget-reference out/measurements/metal-scattering --variants tools/rrt_combined_variants.json --cases teapot-cloud teapot-rgb bunny-cloud smoke-volume --renderer build-metal-release/sowilo --reader build-metal-release/sowilo_exr_read --scene-root ../Sowilo-scene
python3 tools/plot_functional_sampling.py out/metal-refinement --refinement out/metal-combined --reader build-metal-release/sowilo_exr_read
```

Use new output directories. On Windows set `PYTHONUTF8=1`; plotting requires
NumPy and Matplotlib. Both runners accept `--backend vulkan|metal` (default
Vulkan). Add `--validate` for separate correctness runs with native validation;
do not use their timings as performance measurements. Grid inputs must be
downloaded VDB/NanoVDB data, not Git LFS pointer files.

Executable and scene locations are explicit CLI inputs: pass `--renderer`,
`--queries` or `--reader`, and `--scene-root` where applicable. The paths above
are example layouts; the scripts do not assume a build directory or sibling checkout.
