# Vulkan submission retirement

Runes serializes destruction of a submission's query, descriptor and command
pools with host command recording and submission, using the device's existing
recursive submission mutex. This adds no GPU-idle wait and leaves sampling,
shader code and test tolerances unchanged.

## Verification

Volume transport reports named subcase progress and has a bounded CTest timeout
so stalled native execution preserves its location. Native checks exercise
concurrent producers, callback reentrancy and failed-submission cleanup.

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
