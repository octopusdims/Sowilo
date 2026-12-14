# Validation and current limits

Sowilo implements RGB FP32 surface and volume path tracing through Runes CPU,
Vulkan and Metal backends: static/translating triangle instances, perspective/thin-lens, orthographic
and panorama cameras, reconstruction filters, matte, coated plastic,
smooth/rough conductor, smooth/rough dielectric, scattering coated diffuse/conductor,
Lambertian diffuse transmission,
typed texture graphs, filtered checkers, mipmapped image textures, stochastic alpha cutouts,
normal and bump mapping,
anisotropic plastic/conductor/dielectric, thin glass, material mixtures, point/spot/directional
lights, area emitters and HDR environments, and PPM/PFM/EXR/PNG output.
Progressive window preview uses Runes Window with Metal on macOS and Vulkan or
CPU software presentation on Windows/Linux. Device resources, builds, dispatch
and presentation belong to Runes.
Volume contracts, dependency configuration and native reader/transport tests
are described in [volumes.md](volumes.md).
The opt-in spectral mode covers surfaces, homogeneous media, density grids,
spatial material fields, independent emission and temperature fields. It uses the existing Film
and output pipeline. See [spectral scene inputs](scenes.md#spectral-surfaces-and-lights)
for supported parameter types and media.

## Repeating checks

The default CTest registry runs the everyday contracts. Volume coverage includes
data/upload validation, material and phase fast paths, table/arena queries,
tracking bounds, and native batch publication and rendering.
The selected interpreter/native volume contracts have a 60-second Release budget
(120 seconds in Debug).
Vulkan/Metal tests share a CTest resource lock so `-j` cannot overlap GPU
compilation and rendering. Tests that create native windows carry the `window`
label and are excluded from `host`, including CPU preview and CLI preview checks.
Run `ctest -L window` in a desktop session. With preview disabled, the preview
stub remains a host test. Interpreter/host tests can still run concurrently.

Spectral density interpreter coverage separates boundary/collision contracts
(`sowilo.spectral_grid_density.interpreter`) from twelve estimator/wavelength
statistics cases (`sowilo.spectral_grid_density_{dt,rt,rrt}_{0,1,2,3}.interpreter`).
Each statistics case retains 1024 samples in each ray direction, the original
seeds, and the mean/variance assertions. Select the complete set with
`ctest -R 'sowilo\.spectral_grid_density.*\.interpreter'`.
The `sowilo_spectral_grid_tests interpreter density` command still runs all
density checks together; native backends retain that combined test.

The exhaustive volume matrix is opt-in. It retains the original sample counts,
assertions, tolerances and deadlines, including interpreter convergence checks,
all supported native estimators and CLI preview/statistics/AOV comparisons.
These tests can take hours: tiny renders still compile large specialized shaders;
reducing image size or SPP does not reduce that compilation cost.

```sh
cmake -S . -B build-release -DSOWILO_TEST_EXTENDED=ON
ctest --test-dir build-release -L volume --output-on-failure -j 1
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
For the Vulkan commands, explicitly configure `-DSOWILO_ENABLE_VULKAN=ON`
to keep the intended backend independent of an existing cache. For Visual Studio generators,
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
- PCG host/device agreement; matte and Plastic sample/evaluate/PDF agreement and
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
event polling during backend work, cancellation and failure. Native integrator
checks reject stale views, pending reads and duplicate submissions, compare
sequential sums/AOVs across groupings, and reject rendering after a diagnostic
checkpoint reports numeric failure.
CLI checks cover the `sowilo.render` JSON fields, removed-option diagnostics and cancellation output
against an equivalent uninterrupted render, without assuming a fixed group size.

Run `sowilo_renderer_execution_tests` for the Interpreter contracts around
[output replacement](sampling-and-film.md#replacing-path-outputs). Check
that a rejected bind preserves both sets, a successful bind resets the sample
count and a later batch invalidates only views of the active buffers.
Run `sowilo_mega_path_tests <backend> reuse` on a native backend to compare
scene A, scene B and scene A again, including camera, geometry, material,
light and resolution changes. The independent reference uses another block
size to require a separate compilation. The same test replaces the outputs
of one renderer and compares the retired beauty and normal AOV with their
original values after rendering into a smaller grid.

With numerical checks enabled, failures are recorded per pixel on the device without a readback during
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

`tools/check_render_parity.py BINARY CASES OUTPUT --backend cpu|vulkan|metal`
captures fixed-seed PFM beauty and all four AOVs. `CASES` is a JSON array of
objects with a unique `name`, a `scene` path, optional CLI `arguments`, and
optional asset `dependencies`. Capture the same cases with the candidate
binary and `--reference ORIGINAL_OUTPUT/manifest.json` to require identical
input hashes, arguments, device identity and image bytes. Output directories
must be new; keep completed captures outside tracked documentation.

Measure a Release executable and record both Sowilo and Runes Git
revisions, dirty flags, binary and input hashes, command line, device, driver,
toolchain, power conditions and process environment for each run. Store raw
records, logs and generated images in `archive/`. Use `out/` for temporary
build and run files, then collect completed results in the archive. Keep
generated reports out of `docs/`; its Markdown files describe lasting
contracts, usage and limitations.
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
timestamps cover the whole batch submission. The path kernel takes its
sample range by value. Checks-enabled rendering records numerical status during sampling and reads it once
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
capacity, metadata vector capacities plus their immutable publication copies, and a fixed 2 MiB allowance for
control objects, quantizer tables and alignment. `texture_preparation_peak_bytes`
adds transfer copies to that reservation; it is a conservative upper bound,
not a sampled process-memory peak. The 256 MiB limit never grows to fit an
image. Task admission and queue backpressure bound memory; an unrepresentable
minimum row workspace fails before device allocation. A further two-copy batch
reservation covers Vulkan's completion worker releasing command/staging storage
just after signaling completion (`texture_upload_retirement_reserve_bytes`).
Original scene assets, device destination atlases and allocator caches are
outside this transient-data budget; record process RSS/private commit separately.
`texture_metadata_publication_reserve_bytes` includes all retained semantic
words and five copies of the largest metadata table: canonical upload storage,
current command data/staging and one retiring command/staging pair. Metadata is
published one table at a time; large pixel atlases retain bounded streaming uploads.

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

`sowilo.compiler_reuse` records real camera, environment eval/PDF, BSDF
sample/evaluate, light-BVH and mip color/alpha expressions with IR optimization
disabled and enabled. It checks strict output bits and reports prepared node
counts, buffer-read counts and reuse diagnostics. These establish compiler
behavior on production helpers; they are not native runtime speedup measurements.
Small image metadata tables are immutable compiler inputs. Large texel banks
retain bounded streaming uploads and read-only shader bindings; reuse of their
reads requires an unchanged memory epoch, without treating pixel contents as
specialization facts.

`sowilo.material_candidates` checks 1000 and 6000 same-kind materials with zero
and default immutable-content budgets, with optimization disabled and enabled.
It requires a constant recorded implementation count and strict output bits
against independent inline evaluation/sampling formulas. A zero numeric budget
must not grow prepared code with the material instance count. This is a
deterministic compiler contract, without a performance timing claim.

Runes `immutable_buffer` tests require zero retained content-fact bytes for a
4 MiB buffer and for explicitly opaque buffers, while retaining the 64 KiB
boundary case. They check read bits, write rejection and opaque-content cache
reuse. Volume arena tests require opaque payloads even for small fixtures.
These assertions bound the extra fact mirror; they do not measure process RSS,
device allocation or transfer staging peaks.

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

## Math and batch measurements

Enable `SOWILO_BUILD_BENCHMARKS=ON` to build `sowilo_batch_benchmark`. It compares
download-and-host Film statistics against the explicit device statistics path,
and three host geometry projection passes against one multi-output host map.
The default is 2,097,152 pixels/vertices. Both workloads warm up and measure
seven alternating pairs in each of two rounds, verify every result, and emit
JSON with throughput, preparation time, peak working set and intermediate bytes.
The Film comparison fixes `abs(candidate-reference) <= 1e-6 + 1e-5*abs(reference)`;
geometry components/flags must match exactly. Geometry timings exclude upload,
validation and BVH construction and must not be reported as render speedups.

Run `sowilo_batch_benchmark cpu 2097152` with four fixed CPU workers and caching
disabled. To measure hot object caching, pass a fresh benchmark-only directory
as the third argument, run once to populate it, then repeat with that directory.
Run `sowilo_batch_benchmark vulkan 2097152` under a declared driver-warm policy.
The optional Runes `runes-algorithms-benchmark` similarly compares two separate
vector projections with a single multi-output map, defaulting to 4,194,304 values.

`tools/benchmark_render_pair.py` retains strict image comparison by default and
also supports `--image-comparison bounded` with the same fixed error bound. It
records each IR node count even when counts differ, requires unchanged numerical
flags and scene/resource counts, and flags >5% render or >10% backend compilation,
total kernel compilation and first-completed-frame regressions. Run its seven
pairs twice on fixed Cornell, Shaderball, mixed-plastic and volume cases. CPU
runs use fresh processes with object caching disabled; Vulkan groups warm the
opaque driver cache without claiming it was cleared. CPU object-cache behavior
is validated separately by Runes and the library benchmarks above.

The paired renderer defaults to 128x96 and 64 samples per pixel. Use explicit
`--size WIDTH HEIGHT --spp COUNT` to fix a longer workload when GPU clock ramping
or submission overhead dominates short captures. Choose it using baseline-only
calibration before measuring the candidate, then keep it unchanged for both
binaries and both rounds. Retain the calibration and any earlier failed trials;
changing the workload does not change the 5%/10% regression limits. On Windows,
`--cpu-affinity MASK --cpu-priority above-normal` can fix logical processors and
reduce scheduling interference for CPU comparisons. Both binaries inherit the
same mask before startup, and both receive the declared process priority. These
options affect only benchmark processes, are recorded in the report, and leave
the default policy unchanged. Select them with baseline-only calibration as well.
GPU timestamp
totals in each image record help distinguish device execution from submission
and completion overhead.
