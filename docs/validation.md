# Validation and current limits

Sowilo implements RGB FP32 surface and volume path tracing through Runes Vulkan and Metal
ray queries: static/translating triangle instances, perspective/thin-lens, orthographic
and panorama cameras, reconstruction filters, matte, coated plastic,
smooth/rough conductor, smooth/rough dielectric, scattering coated diffuse/conductor,
Lambertian diffuse transmission,
typed texture graphs, filtered checkers, mipmapped image textures, stochastic alpha cutouts,
normal and bump mapping,
anisotropic plastic/conductor/dielectric, thin glass, material mixtures, point/spot/directional
lights, area emitters and HDR environments, and PPM/PFM/EXR/PNG output.
Progressive window preview uses Runes Window with Metal on macOS and Vulkan on
Windows/Linux. GPU resources, builds, dispatch and presentation belong to Runes.
Volume contracts, dependency configuration and native reader/transport tests
are described in [volumes.md](volumes.md).

## Repeating checks

The default CTest registry runs the everyday contracts. Volume coverage includes
data/upload validation, material and phase fast paths, table/arena queries,
tracking bounds, URM scratch replay, and native batch publication and rendering.
The selected interpreter/native volume contracts have a 60-second Release budget
(120 seconds in Debug).
Native tests share a CTest resource lock so `-j` cannot overlap GPU compilation
and rendering. Interpreter/host tests can still run concurrently.

The exhaustive volume matrix is opt-in. It retains the original sample counts,
assertions, tolerances and deadlines, including interpreter convergence checks,
all native estimator/guide variants and CLI preview/statistics/AOV comparisons.
These tests can take hours: tiny renders still compile large specialized shaders;
reducing image size or SPP does not reduce that compilation cost.

The guiding replay test is an integration contract, not a statistical proof that
an estimator is unbiased. It compares 32 samples against 11+21, checks Film/AOV
bits and committed counters, and forces URM scratch growth and replay. It also
checks that pending batches cannot expose Film/AOV data and that instrumentation
does not change the number of replay stages. Its four URM integrator instances
require three shader variants: whole and split share one pipeline; disabling
statistics and/or AOVs exercises two different specializations. Construction logs
report cache hits and native compilation time when available. These variants
cannot be removed without losing the corresponding instrumentation contracts.

```sh
cmake -S . -B build-release -DSOWILO_TEST_EXTENDED=ON
ctest --test-dir build-release -L volume --output-on-failure -j 1
# Or select one exact contract from the exhaustive registry:
ctest --test-dir build-release -R '^sowilo.volume_guiding_replay_functional.vulkan$' --output-on-failure
# Restore the everyday registry; no rebuild is needed to change registration.
cmake -S . -B build-release -DSOWILO_TEST_EXTENDED=OFF
```

Set the same option in Debug or Metal build directories when full acceptance is
needed. Report which registry was used; passing the everyday contracts is not a
claim that the exhaustive matrix passed. `ctest -N -L volume` lists the currently
registered volume tests. The option changes test registration only, not production
targets, shaders or test executable defaults.

Numerical diagnostics default to Debug, following Runes' `NDEBUG` convention.
Use `-DSOWILO_ENABLE_NUMERICAL_CHECKS=ON` when validating diagnostics in an
optimized build. Also run the normal transport/film regressions with the option
`OFF`: they must retain the same valid-input results without diagnostic shader
branches, status-buffer allocations or host readbacks. Invalid-input diagnostic
assertions run only when checks are compiled in. The CLI records
`numerics.enabled`; a zero count with checks disabled is not validation evidence.
Checks-enabled builds always reject numerical failures at checkpoints and exports.
The former runtime validation flag has been removed.

For the investigated intermittent native-test stall and its mitigation, see
[Vulkan submission retirement](vulkan-retirement.md).

Run commands from the repository root. Install the dependencies and initialize
the submodules described in the README first. These examples use separate
single-configuration Ninja build directories: configure `build-release` with
`-DCMAKE_BUILD_TYPE=Release` and `build-debug` with `-DCMAKE_BUILD_TYPE=Debug`.
For the Vulkan commands, explicitly configure `-DSOWILO_ENABLE_VULKAN=ON`;
Linux does not enable this backend by default. For Visual Studio generators,
use the configuration subdirectory for executables and pass `--config Release`
to the build and `-C Release` to CTest (or `Debug` for the debug configuration).

Build Debug and Release with matching dependency ABIs. For Vulkan correctness
tests enable the available Khronos Validation layer and synchronization
Validation; any diagnostic or skipped required native test must be reported.

Windows PowerShell:

```powershell
$env:PYTHONUTF8 = '1'
$env:RUNES_VULKAN_VALIDATION = '1'
$env:VK_LAYER_VALIDATE_SYNC = '1'
cmake --build build-release --parallel 6
ctest --test-dir build-release --output-on-failure
cmake --build build-debug --parallel 6
ctest --test-dir build-debug --output-on-failure
python -B tests/exr_comparison_tests.py
```

Linux Bash (Vulkan):

```bash
export PYTHONUTF8=1
export RUNES_VULKAN_VALIDATION=1
export VK_LAYER_VALIDATE_SYNC=1
cmake --build build-release --parallel 6
ctest --test-dir build-release --output-on-failure
cmake --build build-debug --parallel 6
ctest --test-dir build-debug --output-on-failure
python3 -B tests/exr_comparison_tests.py
```

Configure `VK_LAYER_PATH` for the installed SDK if needed. On macOS, repeat the
shared native suites with Metal API and GPU validation enabled:

```bash
cmake -S . -B build-metal-debug -DCMAKE_BUILD_TYPE=Debug \
  -DSOWILO_ENABLE_METAL=ON -DSOWILO_ENABLE_VULKAN=OFF \
  -DSOWILO_BUILD_PREVIEW=ON -DSOWILO_FETCH_DEPENDENCIES=ON
cmake --build build-metal-debug --parallel 6
MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1 \
  MTL_SHADER_VALIDATION_ENABLE_ERROR_REPORTING=1 \
  MTL_SHADER_VALIDATION_REPORT_TO_STDERR=1 \
  MTL_SHADER_VALIDATION_ABORT_ON_FAULT=1 \
  ctest --test-dir build-metal-debug --output-on-failure
cmake -S . -B build-metal-release -DCMAKE_BUILD_TYPE=Release \
  -DSOWILO_ENABLE_METAL=ON -DSOWILO_ENABLE_VULKAN=OFF \
  -DSOWILO_BUILD_PREVIEW=ON -DSOWILO_FETCH_DEPENDENCIES=ON
cmake --build build-metal-release --parallel 6
MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1 \
  MTL_SHADER_VALIDATION_ENABLE_ERROR_REPORTING=1 \
  MTL_SHADER_VALIDATION_REPORT_TO_STDERR=1 \
  MTL_SHADER_VALIDATION_ABORT_ON_FAULT=1 \
  ctest --test-dir build-metal-release --output-on-failure
python3 -B tests/exr_comparison_tests.py
```

Shader diagnostics are explicitly routed to stderr and abort the process on a
fault so CTest captures them and fails the run; see [Apple’s Shader Validation
settings](https://developer.apple.com/documentation/xcode/validating-your-apps-metal-shader-usage).

These commands define the verification procedure; record actual outcomes for
each revision and device. Treat Metal validation diagnostics and skipped required
native tests as failures to verify, not as passing coverage. The shared AOV and
mega-path suites exercise native intersections, ray origins and transport.
The preview suite presents three actual frames, resizes the display twice and
closes it. Runes window checks additionally exercise backing-pixel sizes, minimizing
and restoring, Escape, native close, Quit and shared multi-window lifetime.
CLI preview runs must match the headless image bytes. Native window checks require a logged-in desktop session;
use a separate preview-disabled build for headless environments.

Also build without Vulkan, Metal and preview, and run the CPU CLI/options and
preview-stub checks.
Keep test logs and generated AOVs, PNGs, EXRs and render metadata under ignored
`out/`. Record the tested Sowilo and Runes commits and configurations
with each result.

## Covered contracts

### Manifold caustic connections

`sowilo_manifold_tests` checks refractive directions, Fresnel transmission and
the solid-angle/area Jacobian against independent parallel-slab and nested-IOR
solutions. Critical-angle cases compare subcritical transmission with total
internal reflection rejection. Planar conductor tests compare reflected
directions, RGB Fresnel and the Jacobian with a virtual-light construction.
Curved shading-normal derivatives are compared with central differences at two
step sizes. `sowilo_manifold_roots_tests` checks distinct solutions, duplicate-seed
multiplicity, `N / k` weighting and instance/event-chain ownership.
An independent FP64 triangle/Snell solver finds three curved-glass paths;
actual PT replay checks covered roots and preserves uncovered roots with the
same instance/event chain. Opposite Jacobian orientations remain distinct.
Its mixed glass/mirror chain uses an unfolded Snell reference and an absorbing
medium behind the mirror to check that reflection keeps the incident medium.
Native renders check area-light energy, index-matched PT/MNEE
agreement without duplicate emission, final-segment occlusion and absorption
inside glass. A fixed fog receiver checks anisotropic phase evaluation and
transmittance along the bent connection against independent area quadrature.
These checks cover the [documented MNEE subset](manifold-next-event-estimation.md),
not global coverage of all specular paths.
Curved-caster image comparisons additionally exercise FP32 convergence near
folds, where ray-origin offsets and root identity can affect agreement despite
passing planar direction and Jacobian checks.

### Shared geometry and instance lighting

The shared geometry suite uploads 65,537 instances of a 65,536-triangle mesh,
exceeding uint32 addressing if expanded, on both interpreter and native compute.
It checks bounded vertex/index storage, shared diagnostic masks, world-space
hit interpolation and emitter-only light tables. The native AOV and area suites
independently compare transformed and mirrored instances against FP64 geometry,
including weighted normals, tangent frames, area PDFs and ray-offset visibility.
Malformed geometry and transforms must fail before native builds.
Source-orientation cases cover mirrored nonuniform transforms, reversal,
weighted/absent/zero normals, missing UVs, and agreement between sampled and
hit emitter normals. Tangent-plane UV gradients must not flip with normals.

PLY tests exercise indexed binary geometry, source normal weights, missing
attributes, reordered float64 properties, CRLF headers and native scene options.
Explicit degenerate removal must preserve nonzero slivers and cancellation
cases. Truncated payloads, invalid indices, non-finite attributes, unsupported
schemas and oversized declarations/headers are rejected before use.

### Layered scattering

Layer tests compare smooth interfaces with an analytic finite reflection series,
and index-matched zero-depth metals with the bare conductor. HG sampling checks
normalization and mean cosine near isotropy and the anisotropy limits. Single
scattering is compared with an analytic slab integral; multiple scattering is
checked for reciprocity and furnace energy within Monte Carlo error. Native
paths cover a smooth coating's discrete MIS event, and material tests check
relative metal IOR, reflectance textures and independent interface roughnesses.

### Diffuse transmission

Diffuse-transmission checks compare reflection, transmission and adjoint
shading corrections with FP64 references, including branch PDFs, event flags,
black and single-lobe limits. Typed transmittance graphs are evaluated before
independent scaling/clamping. Native paths verify both sides of a leaf under
a constant environment through the same light/BSDF MIS estimator.

### Alpha coverage and image footprints

The native alpha visibility suite checks material/instance overrides, coverage
statistics, independent primary/shadow decisions, stacks of transparent layers,
nearby opaque surfaces and ray segment endpoints. Coverage footprints must agree
for normalized rays and unnormalized shadow segments. Material tests on the
interpreter and native backends cover odd mip dimensions, full chains through
1x1, trilinear blending and positive, negative and zero UV scales. Scene tests
check alpha references and types and PNG/EXR decoding. Cutout emitters are checked
for single coverage on accepted hits, material/instance overrides, matching
sampled/traced UV footprints, and filtered NEE/BSDF MIS energy.

### LTE Orb material support and specular regressions

Regressions check geometric-side IOR selection when interpolated shading
normals disagree with a boundary, and preservation of ray footprints
across delta events. Native paths cover mirror-to-light and
mirror-to-environment MIS, reciprocal glass entry/exit weights with
Russian roulette, and a resolved checker behind an index-matched
transparent plane.

Rough conductors are checked against independent FP64 complex Fresnel values,
integrated directional reflectance, and accepted/null VNDF probability mass.
Rough dielectrics additionally check transmission Jacobians, inside/outside
IOR selection, transport-mode weights and tilted shading normals against FP64
values. Solid-angle integration is compared with sampled energy and accepted
probability, including the null mass from rejected microfacet directions.
The absorbing coated-diffuse subset is checked against the index-matched
analytic limit, a smooth-interface geometric series, and statistical reciprocity
and energy bounds. Its five substrate visits truncate the layer's internal
reflection tail; passing these tests does not establish infinite-depth or
PBRT spectral equivalence.

Texture graph tests cover spatial products, forward/shared references, scalar
encoding and channels, independent UV transforms over shared image storage,
byte-exact PNG base levels, segmented atlas boundaries and filtering error
against a floating-point reference,
and rejection of cycles, incompatible types, root ranges and programs above
64 reachable nodes. Weighted normal tests compare native AOVs against a CPU
reference under mirrored and nonuniform transforms, including zero-normal
fallback. Ordinary OBJ normal handling remains separately tested.
Surface mapping tests exercise tangent orientation under mirrored/nonuniform
geometry, affine height gradients, normal curvature, zero-vector maps and
degenerate UVs. A native path-rendered AOV verifies that shading uses the mapped
normal while retaining the geometric and original source normals.

### Architecture migration baseline

Capture the fixed Cornell Box and Shaderball cases before changing the runtime
boundary, then compare a rebuilt candidate on the same backend:

```bash
python3 -B tools/render_baseline.py build-release/sowilo --backend metal \
  --preview --output out/architecture-baseline
python3 -B tools/render_baseline.py build-release/sowilo --backend metal \
  --preview --output out/architecture-candidate \
  --compare out/architecture-baseline/manifest.json
```

Use `--backend vulkan` on Windows/Linux and the validation environment above.
Omit `--preview` in both commands when testing a headless configuration. Each
capture requires a new directory and retains logs and a failure manifest if a
render fails. The manifest records source and executable provenance, compiler
and CMake configuration, scene-directory hashes, exact commands, render metadata
and timings. PFM and PNG beauty/AOV hashes must agree across progress and optional
preview variants. Candidate comparisons require the same settings, case set,
scene inputs and image bytes; timing and version changes are recorded separately.
This is a compatibility check, not a statistical performance benchmark or an
independent-renderer reference.

### Emissive-volume light sampling

`sowilo_volume_light_tests` checks directional PDFs against independent
FP64 world-space box intersections, PDF normalization and sampled
moments across overlapping emitters, split planes, empty cells,
oblique rays and transformed or extremely scaled volumes. Compare
light-only and MIS illumination with independent volume cubature
for small and broad emitters and both surface and phase receivers;
PDF reciprocity alone cannot detect missing or double-counted light.
Check heterogeneous fixed-direction emission and transformed or
temperature fields against analytic integrals. Native regressions
cover environment coexistence, null interfaces, glass blocking,
discrete transmission, separate fog and exact batching. Compare
headless, AOV and preview EXRs byte for byte.

### Rendering and application contracts

- Scene syntax, duplicate keys, IDs, references, unsupported features, units,
  invertible transforms, huge numbers, missing assets, OBJ/PFM attributes and
  diagnostics; independent OBJ repair tests preserve nondegenerate geometry.
- AOV hits, positions, normals and UVs against independent CPU intersections;
  robust ray origins, grazing directions, transforms and nearby blockers.
- PCG CPU/GPU agreement; matte and Plastic sample/evaluate/PDF agreement and
  energy checks; roughness 0.001; checker footprints; environment and area PDFs.
- NEE/MIS, terminal emission depth, analytic Lambert transport, finite arithmetic
  and failure state; identical accumulation across batches and threadgroup shapes.
- Linear EXR and matching PNG/preview transforms, UTF-8 metadata, explicit and
  default output paths, preview resize/close and completed-batch cancellation.

The EXR comparator uses independent CPU statistics and explicit frozen criteria.
Keep reference/candidate images and criteria outside tracked source, record
hashes and sampling settings, and preserve failed acceptance outcomes. A later
diagnostic does not retroactively turn an earlier failure into a pass.

Automatic scheduling is covered by `sowilo.render_session` using a fake clock
and controlled completion profiles: first sample, EWMA counts, caps and tails,
progress independence, preview throttling and final frame, missing drawables,
event polling during GPU work, cancellation and failure. Native integrator
checks reject stale views, pending reads and duplicate submissions, compare
sequential sums/AOVs across groupings, and reject rendering after a diagnostic
checkpoint reports numeric failure.
CLI checks cover JSON v2, removed-option diagnostics and cancellation output
against an equivalent uninterrupted render, without assuming a fixed group size.

With numerical checks enabled, failures are recorded per pixel on the GPU without a readback during
sampling. Checkpoints and exports reject output with a failing pixel location. Normal
rendering stops a failed path while preserving earlier contributions.
A failed light PDF terminates the path before its MIS weight can
affect emission; discrete BSDF events have no competing light PDF. A single
Film boundary check rejects non-finite contributions and accumulation overflow.
Diagnostics latch failures without changing sample execution. Every attempted
sample counts toward SPP, preserving normalization and sample indices across
batch boundaries. Regression tests inject an overflowing PDF into a reachable
emitter to exercise failed MIS and verify that failure status survives batch
boundaries. Compare diagnostics-enabled and disabled output for finite workloads. CLI tests
verify that checks-enabled builds reject numerical failures before writing images.

## Remaining limits

Metal uses the shared renderer and Runes math, acceleration resources and ray
queries and Runes window presentation. Linux Vulkan execution is unverified.
Interpreter ray tracing reports unsupported. Backend verification requires
recorded native runs; enabling a build option is not
evidence of a passing backend.
Complete representative-scene agreement with an independent renderer remains
an open acceptance item; unit checks and a rendered image alone do not establish
that agreement. Rotation/deformation motion blur, animated media, curves, wavefront scheduling,
denoising and neural rendering remain outside this version.

See [measurement protocol](#measurement-methods) for performance scopes and
[ray origins](ray-spawning.md) for geometric error bounds. Scene and asset
licenses remain attached to their inputs. Publish required Runes revisions
before publishing Sowilo commits that reference them.

## Renderer extension checks

The camera suite also checks orthographic ray origins/footprints, panorama
longitude/latitude directions, and reconstruction-filter normalization, symmetry,
moments and signed Mitchell lobes. Material tests compare anisotropic GGX density
and thin-sheet reflection probabilities to independent numeric expectations and
reject cyclic mixtures. Native path tests check delta-light Lambertian illumination,
material-mixture means, translating-emitter shutter coverage, frozen shutter times,
equivalent camera motion and exact accumulation across motion batches.
These checks do not establish rotating/deforming geometry or moving-volume support.

## Measurement methods

Measure a Release executable and record both Sowilo and Runes Git
revisions, dirty flags, binary and input hashes, command line, device, driver,
toolchain, power conditions and process environment for each run. Store raw
records, logs and generated images under ignored `out/measurements/`.
For deliberately uncommitted experiments, archive the complete source of both
repositories (including new files), per-file hashes and diffs before measuring.
Record the dirty revisions as such; a base commit alone does not identify the
candidate. Do not commit merely to obtain a measurement identifier.

Disable native validation in measurement processes. For Vulkan, unset
`RUNES_VULKAN_VALIDATION` and `VK_LAYER_VALIDATE_SYNC`: setting the former to `0`
still enables validation because the CLI checks presence. For Metal, unset
`MTL_DEBUG_LAYER` and `MTL_SHADER_VALIDATION`. Keep validation enabled for separate
correctness runs. Do not change global driver settings, lock clocks, clear driver
caches, or reuse correctness-test timings as benchmarks. Run one GPU workload
at a time and record interruptions or unavailable fields.

Choose representative scenes and fix their resolution, depth, sampler, seeds and
sample budget before comparing implementations. Define a warmup interval and
exclude submissions crossing its boundary. Retain every raw submission, repeat
fresh processes and alternate implementation order. Keep preview disabled for
headless measurements. Fresh processes do not imply cold driver caches; record
thermal, power and cache conditions with the experiment in `archive/`.

### Timing scopes

Report scene loading, scene upload/build, AS factory CPU time, kernel compile
CPU time, first completed submission latency, submission CPU/GPU time and image output
separately. AS factory time is already included in scene upload/build. GPU
timestamps cover the whole batch submission, including uniform transfers,
rather than an isolated path kernel. Checks-enabled rendering records numerical status during sampling and reads it once
before output to reject failed pixels. Numerical validation
rejects a failed checkpoint or export. Sampling does not read status after
each batch; account for the readback outside GPU sampling time.
Do not add nested
timings together. Report each process's median, mean and p10/p90 alongside the
raw series before aggregating repetitions. No speedup target is assumed.

### Startup and resource contracts

Render JSON includes `timing.startup` even without `--time`, and the run log
retains the same aggregates on failure. `cpu_operation_ms` separates JSON reads
and parsing, instance conversion, PLY loading, PNG decoding, pixel packing and
range statistics, texture graph preparation, mip filtering/encoding and texture
upload recording, submission and waiting. Geometry validation, instance/attribute
preparation and transfer recording/submission/waiting are also separate. Repeated operations are
accumulated; these are nested wall-clock intervals, not CPU utilization or
disjoint stages. Do not sum them, or GPU submission durations, into startup time.
Use `first_completed_submission_cpu_ms` and the enclosing stages for comparisons.
Missing GPU entries mean unavailable, not zero duration.

The `counts` object records decoded assets/pixels, immutable statistics reuse,
mutable image scans, texture and geometry transfer bytes/submissions, texture copy
commands, completion checks and blocking waits. Texture transfers include packed
and float atlases, metadata and the sRGB table. A wait is counted as blocking when
the completion is not ready at the call; its CPU duration includes error checking.
Submission CPU time includes the backend's staging allocation/copy and encoding.
GPU timestamps cover whole transfer submissions, not CPU mip work or AS builds.

Texture uploads default to 32 MiB per batch, at most two batch slots,
256 MiB of tracked transient data and at most 256 copy commands per batch.
Consecutive packed intervals in one bank coalesce, including mip boundaries.
Only a full budget or the final resource handoff requires a blocking join; all
completion errors are checked. Command data and native staging each consume one
payload copy. Coalescing storage is released before submission and its temporary
overlap with command data is accounted for while recording.
A recording batch occupies a slot. Two CPU preparation tasks stream mip rows
into owned chunks of at most 1 MiB; the queue retains at most 4 MiB of generated
data, including the chunk being consumed. Packed base levels reference the
unchanged scene storage directly. Atlas offsets are fixed before either task
starts. Small mip chunks may arrive in a different order, but their addresses
and contents cannot change.

`texture_upload_payload_peak_bytes` is the payload retained in submitted batches;
`texture_upload_transient_peak_bytes` also counts both copies and the recording
buffer. `texture_mip_working_peak_bytes` counts admitted row caches and the exact
allocated-element capacity of their output chunks. There are at most three
unquantized float rows per mip, including the base; no full float mip chain or
CPU float atlas is allocated. `texture_preparation_queue_peak_bytes` counts
owned queued and consumer-held chunk capacity. `texture_preparation_tasks_peak`
reports admitted concurrent tasks.
`texture_preparation_reservation_peak_bytes` reserves producer workspace, queue
capacity, actual metadata vector capacities and a fixed 2 MiB allowance for
control objects, quantizer tables and alignment. `texture_preparation_peak_bytes`
adds transfer copies to that reservation; it is a conservative upper bound,
not a sampled process-memory peak. The 256 MiB limit never grows to fit an
image. Task admission and queue backpressure bound memory; an unrepresentable
minimum row workspace fails before GPU allocation. A further two-copy batch
reservation covers Vulkan's completion worker releasing command/staging storage
just after signaling completion (`texture_upload_retirement_reserve_bytes`).
Original scene assets, GPU destination atlases and allocator caches are
outside this transient-data budget; record process RSS/private commit separately.

`texture_linear_unpack`, `mip_filter` and `mip_encode` accumulate worker-local
intervals at row/chunk boundaries, merging once per image. Queue/admission waits
are separate. These operation sums overlap across workers and with GPU transfers;
compare enclosing resource preparation and first-sample wall time instead.
The byte quantizer locates exact float32 transitions of the retained reference
`encode_byte`, then uses a coarse bit-pattern lookup and threshold comparisons.
Run `sowilo_texture_encoding_tests --exhaustive` in the measurement toolchain;
every nonzero-output float32 input in [0,1] must match, as must boundary neighbors.
`sowilo.mip_rows` compares every float bit and byte with the full-chain reference.
The old full-chain implementation lives in `tests/mip_reference.hpp` only.
Use `sowilo_texture_encoding_tests --benchmark` for the optional throughput
microbenchmark; ordinary CTest runs only the deterministic correctness checks.

The path integrator requests its initial 8x8x1 workgroup during compilation.
`compile_kernel`/`compile_ms` therefore include the actual first native variant;
the first sampling submission no longer needs to create its own variant, and
compilation does not create an unused 1x1x1 variant.

File-loaded `ImageTexture` pixels live in a shared immutable `ImageAsset` with
statistics computed while packing/validating. Use `pixel()`, `coverage()`,
`packed_pixels()`, `float_pixels()` and `alpha_pixels()` to inspect them.
Programmatic scenes may still fill the mutable image/alpha/RGBA8 vectors; these
are validated at each preparation entry point. Mixed immutable/mutable storage
is rejected. Changing graph values, encoding, alpha flags or dimensions cannot
silently reuse a stale validation result.

### Scheduling and interaction checks

Compare preview and progress enabled/disabled with identical image settings.
Record actual submissions and keep final images for strict comparison. Interpret
each executable's timing schema and scheduling options according to its version.

Use a separate bounded interaction matrix to record first presentation,
presentation intervals, cancellation signal-to-exit time (including drain and
saving), and peak process memory. First completed submission latency is not
first drawable latency. When an older executable has no presentation timestamps,
mark actual display timing unavailable; its batch log timestamps are only
presentation-attempt bounds. Do not label these bounds as measured screen updates.
Run headless measurements separately from native validation, builds and
interaction tests. Record uncontrolled thermal/power conditions and interruptions;
do not infer speedups from functional tests or from one short run.

Report time outside backend completion separately from GPU time: it includes
CPU validation and completion waiting and does not isolate polling overhead.

### Volume measurement tools

`tools/benchmark_transmittance.py` compares DT, RT and RRT using the sibling
`Sowilo-scene` repository. Keep the hierarchy, integrator, light sampler and
scene settings fixed. Remove the Film sample clamp, retain all linear RGB pixels
and use independent references. A separate pilot estimates a common cost budget;
report measured GPU sampling time as well as the requested budget. Variance times
GPU sampling seconds excludes loading, building, compilation and output. Report
those separately, preserve reference disagreement and account for heavy tails.

Run `validate`, `pilot`, `reference`, then `measure` with the same `--renderer`,
`--scene-root` and a new `--output` directory; `validate` prepares the inputs.
Use `tools/analyze_transmittance.py` on that directory with `--reader` pointing
to the matching `sowilo_exr_read`. Analysis requires NumPy and Matplotlib.

### Isolated absorption checks

Use fixed orthographic rays through volume grids with geometry, scattering,
emission and lighting removed. Compare DT, RT and RRT with the same hierarchy
and rays. The independent CPU reference reads upstream NanoVDB voxels and
integrates trilinear density in FP64 along grid-Z rays; cross-check world-space
rays against GPU midpoint integration. Calibrate query budgets in a separate
pilot, then measure actual combined-RGB extinction queries. Report
`mean_over_seeds(MSE_linear_RGB * actual_queries)` over unclipped full images;
this measures query efficiency, not wall time. Keep pilot and measurement seeds
independent and note when successive budgets reuse sample prefixes. Keep
numerical and bound checks enabled and run correctness validation separately.

Build `sowilo_transmittance_queries` and `sowilo_exr_read` in Release. Run
`tools/benchmark_transmittance_queries.py` with `--executable`, `--scene-root`
and a new `--output` directory; add `--validate` for correctness runs and use
a separate output directory for measurements. Analyze it with
`tools/analyze_transmittance_queries.py DIRECTORY --reader READER`.

The volume benchmark scripts accept `--backend vulkan|metal` and default to
Vulkan for existing workflows. Runes compiles the same renderer/query kernels
for the selected backend; the Python runners select the device and validation
environment. Use one backend and binary throughout a multi-phase output directory.
Validation enables Vulkan SDK layers or Metal API/shader checks; Metal shader
faults report to stderr and abort. Measurements clear both backends' validation
variables. NVIDIA telemetry is optional and is not collected on Metal.

Initialize the private `Sowilo-scene` repository and fetch its LFS assets first;
a small LFS pointer file is not a usable VDB/NanoVDB grid. Run with `python` in
Windows PowerShell or `python3` in Linux/macOS shells. Windows Ninja Release
executables have an `.exe` suffix. Set `$env:PYTHONUTF8 = '1'` in PowerShell or
`export PYTHONUTF8=1` in Bash/zsh. NumPy and Matplotlib are needed for analysis.

macOS Bash/zsh (Metal), after the Release build above; commands run at the
repository root and assume the scene repository is at `../Sowilo-scene`:

```sh
cmake --build build-metal-release --parallel 6 --target sowilo sowilo_transmittance_queries sowilo_exr_read
python3 tools/benchmark_transmittance.py validate --backend metal --renderer build-metal-release/sowilo --scene-root ../Sowilo-scene --output out/measurements/metal-transmittance
python3 tools/benchmark_transmittance_queries.py --backend metal --validate --executable build-metal-release/sowilo_transmittance_queries --scene-root ../Sowilo-scene --output out/measurements/metal-absorption-check --size 32
```

Continue transmittance with `pilot`, `reference`, then `measure`, passing the
same backend, renderer, scene root and output. For absorption measurements,
omit `--validate` and choose another new output directory. The small absorption
image above is a correctness check, not a converged performance comparison.
See the [scattering workflow](residual-ratio-tracking-scattering.md#reproduce)
and [control/functional workflow](residual-ratio-tracking-refinement.md#reproduce)
for the other Metal commands.
