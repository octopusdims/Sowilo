# Validation and current limits

Sowilo implements RGB FP32 surface path tracing through Runes Vulkan hardware
queries: static triangle instances, a pinhole camera, matte and coated Plastic,
filtered checkers, area emitters and HDR environments, EXR/PNG and progressive
preview. GPU resources, builds, dispatch and presentation belong to Runes.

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

Configure `VK_LAYER_PATH` for the installed SDK if needed. Also build without
Vulkan, Metal and preview, and run the CPU CLI/options and preview-stub checks.
Keep test logs and generated AOVs, PNGs, EXRs and render metadata under ignored
`out/`. Record the actually tested Sowilo and Runes commits and configurations;
this document does not transfer historical pass counts onto rewritten commits.

## Covered contracts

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

## Remaining limits

Metal rendering math, acceleration resources, queries and native preview remain
unimplemented and unvalidated. Linux Vulkan execution is unverified. Neither
counts as a passing backend. Interpreter ray tracing reports unsupported.
Complete representative-scene agreement with an independent renderer remains
an open acceptance item; unit checks and a rendered image alone do not establish
that agreement. Glass, media, motion blur, curves, wavefront scheduling,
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

Disable Vulkan API and synchronization Validation in measurement processes.
Unset `RUNES_VULKAN_VALIDATION`: setting it to `0` still enables Validation
because the CLI checks presence. Do not change global driver settings, lock
clocks, clear driver caches, or reuse correctness-test timings as benchmarks.
Run one GPU workload at a time and record interruptions or unavailable fields.

Choose representative scenes and fix their resolution, depth, sampler, seeds and
sample budget before comparing implementations. Define a warmup interval and
exclude submissions crossing its boundary. Retain every raw submission, repeat
fresh processes and alternate implementation order. Keep preview disabled for
headless measurements. Fresh processes do not imply cold driver caches; record
thermal, power and cache conditions with the experiment in `out/measurements/`.

### Timing scopes

Report scene loading, scene upload/build, AS factory CPU time, kernel compile
CPU time, first completed batch latency, batch CPU/GPU time and image output
separately. AS factory time is already included in scene upload/build. GPU
timestamps cover the whole batch submission, including uniform transfers and
finite-status readback, rather than an isolated path kernel. Do not add nested
timings together. Report each process's median, mean and p10/p90 alongside the
raw series before aggregating repetitions. No speedup target is assumed.
