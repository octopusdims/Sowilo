# Validation and current limits

Sowilo implements RGB FP32 surface path tracing through Runes Vulkan and Metal
ray queries: static triangle instances, pinhole/thin-lens cameras, matte, coated plastic,
smooth/rough conductor, smooth/rough dielectric, scattering coated diffuse/conductor,
Lambertian diffuse transmission,
typed texture graphs, filtered checkers, mipmapped image textures, stochastic alpha cutouts,
normal and bump mapping,
area emitters and HDR environments, and PPM/PFM/EXR/PNG output.
Progressive window preview uses Runes Window with Metal on macOS and Vulkan on
Windows/Linux. GPU resources, builds, dispatch and presentation belong to Runes.

## Repeating checks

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
`out/`. Record the actually tested Sowilo and Runes commits and configurations;
this document does not transfer historical pass counts onto rewritten commits.

## Covered contracts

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
sequential sums/AOVs across groupings, and reject rendering after numeric failure.
CLI checks cover JSON v2, removed-option diagnostics and cancellation output
against an equivalent uninterrupted render, without assuming a fixed group size.

## Remaining limits

Metal uses the shared renderer and Runes math, acceleration resources and ray
queries and Runes window presentation. Linux Vulkan execution is unverified.
Interpreter ray tracing reports unsupported. Backend verification requires
recorded native runs; enabling a build option is not
evidence of a passing backend.
Complete representative-scene agreement with an independent renderer remains
an open acceptance item; unit checks and a rendered image alone do not establish
that agreement. Media, motion blur, curves, wavefront scheduling,
denoising and neural rendering remain outside this version.

See [measurement protocol](#measurement-methods) for performance scopes and
[ray origins](ray-spawning.md) for geometric error bounds. Scene and asset
licenses remain attached to their inputs. Publish required Runes revisions
before publishing Sowilo commits that reference them.

## Measurement methods

Measure a committed Release executable and record both Sowilo and Runes Git
revisions, dirty flags, binary and input hashes, command line, device, driver,
toolchain, power conditions and process environment for each run. Store raw
records, logs and generated images under ignored `out/measurements/`.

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
timestamps cover the whole batch submission, including uniform transfers and
finite-status readback, rather than an isolated path kernel. Do not add nested
timings together. Report each process's median, mean and p10/p90 alongside the
raw series before aggregating repetitions. No speedup target is assumed.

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
