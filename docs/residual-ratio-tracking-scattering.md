# Functional transmittance and scattering

This document describes Section 5.2 of [Novák, Selle and Jarosz (2014)](https://cs.dartmouth.edu/~wjarosz/publications/novak14residual.html).
The primary source is page 9, including the requirement that the rendered
DT/RT/RRT comparisons use the same in-scattering PDFs.

The functional path is available as an explicit experiment. This implementation
does **not** establish the paper's multiple-scattering efficiency: it exhibits
large-weight noise, and the existing collision sampler remains the default.
The numerical distance proposal and fluence approximation below are our choices;
the paper does not provide enough detail to reproduce those parts exactly.

## Implementation

`volume/transmittance_function.hpp` represents a realized tracking as pieces
`T_hat(t) = prefix * exp(-extinction * (t - begin))`, with jumps at stochastic
events. Local controls are those from Section 5.1; homogeneous extinction is
integrated analytically. An arbitrary prefix and the terminal value reproduce
the corresponding non-roulette tracker with the same seed. Vacuum segments
do not consume candidate-event random numbers.

`volume/functional_sampling.hpp` streams these pieces. On each piece with
scattering support, it draws one quadrature node from the analytically
integrated RGB exponential mixture. It evaluates actual scattering at that
world point, and resamples the nodes with weights proportional to transmittance,
scattering and estimated fluence. Memory does not grow with event count. This
is an unbiased stochastic numerical integration choice, not a reconstruction
of the authors' unpublished numerical-PDF implementation or the control-only
free-flight inversion proposed as future work in Section 7.

For a ray ending at `L`, let `C` be its normalized guide color, and `b_i` the
within-piece exponential sampling density. Draw `s_i ~ b_i` and compute

```
w_i = sum_RGB(C * T_guide(s_i) * sigma_s(s_i)) * fluence_proxy(s_i) / b_i(s_i)
w_escape = sum_RGB(C * T_guide(L))
Z = sum_i(w_i) + w_escape
p_i = w_i / Z
p_escape = w_escape / Z
```

Resampling node `i` applies `T_actual(s_i) * sigma_s(s_i) / (b_i(s_i) * p_i)`
to incoming throughput. Escape applies `T_actual(L) / p_escape`. The first
expectation over categorical selection cancels `p_i`; the expectation over
quadrature nodes cancels `b_i` and recovers the integral on every piece. RRT
then averages its reused function to physical transmittance; RT/DT estimate
transmittance independently at the selected node. `distance_denominator` (now
named `joint_distance_denominator`) stores
the joint quadrature/resampling denominator, **not** the marginal distance PDF.
No distance MIS uses that denominator. Directional MIS is unchanged.

Within-piece sampling cancels the common positive magnitude of `C * prefix`
before computing `b_i`. This leaves the normalized density unchanged while
avoiding underflow of its unnormalized point weight. Quadrature contributions
still use the actual transmittance; source reservoirs retain their absolute mass.

All modes use the same RRT guide, quadrature/proposal seeds and spectral guide
state. The guide color follows the common RRT realization and surface/phase
weights, independently of actual estimator-dependent throughput. Scalar path
PDFs and roulette compensation cancel in its normalization. Thus the proposal
remains common on identical path histories even when actual RGB weights differ.
Guide construction and quadrature-node coefficient queries are included in
every mode's cost. Independent RT/DT evaluation stops at the selected distance
when no emission needs integration beyond it.

Fluence uses constant environment illumination plus up to eight unoccluded
area-light clusters, with an inverse-square estimate outside each cluster's
radius. With no external lights, unit fluence is used. This is an explicit
sampling approximation: the paper does not publish its fluence reconstruction.
Local density means remain stencil averages for control construction, but
**actual** scattering is used in quadrature weights. Strict residual bounds
keep guide factors positive; there is no fallback PDF or weight clamping.

Emission is the **full segment** source integral, evaluated independently of
the chosen scattering distance. Homogeneous sources use exact integrals within
each realized piece; heterogeneous sources use a second reservoir proposal and
reuse the same transmittance function. Emission is multiplied by the incoming
throughput, before distance reweighting. Source-only grids, independent emission
fields and temperature emission retain their existing support. Volume-light
NEE uses the same functional source integration and existing directional MIS.
Null boundaries preserve medium and MIS semantics.

`--volume-sampling collision` remains the default because the functional path
has higher variance on some multiple-scattering scenes. Enable the experiment
with `--volume-sampling functional`. Collision sampling also provides the
independent reference renders. `--transmittance dt|rt|rrt` controls functional-path and shadow
transmittance. The full functional representation uses no transmittance
roulette; the existing compensated shadow roulette remains enabled.

## Measurement method

`--volume-statistics` counts combined RGB coefficient queries across guide
construction, actual transmittance, scattering, phase construction and shadow
connections. Emission queries and cell intervals are recorded separately.
A query can read several overlapping grids. Cell metadata, preprocessing,
geometry traversal and light sampling are excluded. GPU sampling timestamps
provide a separate implementation-dependent cost measure; neither metric is
a count of raw voxel reads. Per-pixel counters are 32-bit, reduced to 64-bit
totals on the host.

Validate RGB homogeneous media, linear heterogeneous density and
source-only media against analytic integrals. Check scattering, escape
and emission means, arbitrary transmittance prefixes, and shared
DT/RT/RRT proposal state. Instrumenting coefficient queries should
leave rendered EXR bytes unchanged.

Scattering weights and phase selection must query the same world point,
including under large translations. A positive scattering weight must
always have a valid phase distribution. The translated-grid regression
checks this contract on the interpreter and native Vulkan path.

## Reproduce

Run commands from the repository root. Install the dependencies and initialize
the submodules described in the README first. These examples use separate
single-configuration Ninja build directories: configure `build-release` with
`-DCMAKE_BUILD_TYPE=Release` and `build-debug` with `-DCMAKE_BUILD_TYPE=Debug`.
For the Vulkan commands, explicitly configure `-DSOWILO_ENABLE_VULKAN=ON`;
Linux does not enable this backend by default. For Visual Studio generators,
use the configuration subdirectory for executables and pass `--config Release`
to the build and `-C Release` to CTest (or `Debug` for the debug configuration).

Use a Release build with the chosen native backend and the `Sowilo-scene`
repository at `../Sowilo-scene`, including its Git LFS assets. The runner
defaults to Vulkan; pass `--backend metal` for every phase on macOS.

Windows PowerShell:

```powershell
$env:PYTHONUTF8 = '1'
cmake --build build-release --parallel 4
python tools/benchmark_scattering.py prepare --renderer build-release/sowilo.exe --scene-root ../Sowilo-scene --output out/measurements/rrt-scattering/new
python tools/benchmark_scattering.py validate --renderer build-release/sowilo.exe --scene-root ../Sowilo-scene --output out/measurements/rrt-scattering/new
python tools/benchmark_scattering.py pilot --renderer build-release/sowilo.exe --scene-root ../Sowilo-scene --output out/measurements/rrt-scattering/new
python tools/benchmark_scattering.py reference --renderer build-release/sowilo.exe --scene-root ../Sowilo-scene --output out/measurements/rrt-scattering/new --reference-spp 4096
python tools/benchmark_scattering.py measure --renderer build-release/sowilo.exe --scene-root ../Sowilo-scene --output out/measurements/rrt-scattering/new --target-spp 128
python tools/benchmark_scattering.py baseline --renderer build-release/sowilo.exe --scene-root ../Sowilo-scene --output out/measurements/rrt-scattering/new --target-spp 128
python tools/analyze_scattering.py out/measurements/rrt-scattering/new --reader build-release/sowilo_exr_read.exe
```

Linux Bash (Vulkan):

```bash
export PYTHONUTF8=1
cmake --build build-release --parallel 4
python3 tools/benchmark_scattering.py prepare --renderer build-release/sowilo --scene-root ../Sowilo-scene --output out/measurements/rrt-scattering/new
python3 tools/benchmark_scattering.py validate --renderer build-release/sowilo --scene-root ../Sowilo-scene --output out/measurements/rrt-scattering/new
python3 tools/benchmark_scattering.py pilot --renderer build-release/sowilo --scene-root ../Sowilo-scene --output out/measurements/rrt-scattering/new
python3 tools/benchmark_scattering.py reference --renderer build-release/sowilo --scene-root ../Sowilo-scene --output out/measurements/rrt-scattering/new --reference-spp 4096
python3 tools/benchmark_scattering.py measure --renderer build-release/sowilo --scene-root ../Sowilo-scene --output out/measurements/rrt-scattering/new --target-spp 128
python3 tools/benchmark_scattering.py baseline --renderer build-release/sowilo --scene-root ../Sowilo-scene --output out/measurements/rrt-scattering/new --target-spp 128
python3 tools/analyze_scattering.py out/measurements/rrt-scattering/new --reader build-release/sowilo_exr_read
```

On Windows, set `PYTHONUTF8=1` for the source-archive Git output. Vulkan validation
requires discoverable Vulkan SDK layers. Measurement removes native
validation variables, uses GPU sampling timestamps (excluding setup/export),
and retains numerical/bound checking. Analysis needs NumPy and Matplotlib.
Source archives, revisions, binary/DLL hashes, input hashes, exact commands,
render logs, per-submission timings and linear EXRs are retained in the output.

macOS Bash/zsh (Metal), after the Release build in
[validation](validation.md#repeating-checks):

```sh
export PYTHONUTF8=1
(
set -e
cmake --build build-metal-release --parallel 4
for phase in prepare validate pilot reference measure baseline; do
  python3 tools/benchmark_scattering.py "$phase" --backend metal \
    --renderer build-metal-release/sowilo --scene-root ../Sowilo-scene \
    --output out/measurements/metal-scattering
done
python3 tools/analyze_scattering.py out/measurements/metal-scattering --reader build-metal-release/sowilo_exr_read
)
```

The `validate` phase enables Metal API/shader validation and aborts on shader
faults. The other phases disable native validation for measurement; their
records identify Metal and retain numerical checking. Analyze only after all
phases succeed. Keep references and query budgets for the refinement workflow.
