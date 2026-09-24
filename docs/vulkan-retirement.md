# Vulkan submission retirement

Runes owns native submission completion and resource retirement. GPU completion
and host completion are separate: readbacks, timing and retirement must finish
before a completed submission can safely release its resources.

## Completion and reuse

Runes separates each batch's state from a reusable native context. Each
stream caches at most eight idle contexts; each context
retains its command pool, original command buffer and timestamp query pool.
Descriptor pools are retained in blocks supporting 32 sets with matching
descriptor-type counts. Contexts still in flight are not available for reuse.
The idle-count limit is not a fixed byte budget: each context retains the pool
capacity required by its previous workloads until that context is destroyed.

The normal completion path is:

```text
wait for GPU -> readback and timing -> reset command pool -> reset descriptor pools
            -> release per-batch references -> cache context -> finish()
```

Resetting precedes releasing referenced resources, and `finish()` runs without
internal locks so callbacks can submit again. The shared worker state owns the
cache, including when a callback releases the stream. Failed contexts are not
returned to the cache. Actual native-pool destruction remains serialized with
host recording/submission for errors, cache pressure and shutdown; ordinary
completion reuses the pools instead of destroying them. No GPU-idle wait is
added to the normal path.

## Verification

Native lifecycle tests cover reuse of pools and command-buffer handles,
descriptor capacity growth, readbacks, timing, retirement before notification,
callback reentrancy and worker-side stream destruction. Reset-failure injection
and concurrent submissions exercise recovery, cache limits and final cleanup.

Repeat the focused renderer regressions with native validation enabled:

```sh
ctest --test-dir build-release -R '^sowilo\.(volume_transport|mega_path)\.vulkan$' --repeat until-fail:5 --output-on-failure
```

Diagnose GPU and host progress separately. A successful
[timeline counter query](https://docs.vulkan.org/refpages/latest/refpages/source/vkGetSemaphoreCounterValue.html)
does not establish that host retirement has completed. Vulkan requires command
buffers to leave the pending state before
[their command pool is destroyed](https://docs.vulkan.org/refpages/latest/refpages/source/vkDestroyCommandPool.html).
Use native stack captures and test progress to locate a stall; repeated passing
runs alone do not identify a driver defect or establish coverage on other devices.
