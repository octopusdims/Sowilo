# Validation methods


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
