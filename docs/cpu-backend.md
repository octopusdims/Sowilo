# CPU rendering

`SOWILO_ENABLE_CPU=ON` links Runes's LLVM 22 backend and software triangle BVH.
Windows and Linux x86-64 are the initial targets. The shared DSL integrator retains
materials, texture graphs, affine and translating instances, volumes, MNEE,
cameras, reconstruction filters, numerical diagnostics, AOVs and image outputs.
OpenVDB import follows the normal build option; it is independent of the backend.
Runes does not depend on Embree.
When using the official Windows LLVM archive's static MSVC runtime, build the
pinned OpenVDB core with `SOWILO_BUILD_OPENVDB=ON`; Sowilo chooses a static core
for that runtime. Avoid mixing it with prebuilt OpenVDB libraries using `/MD`.

```sh
sowilo scenes/cornell_box/scene.json --backend cpu --cpu-threads 8 \
  --cpu-cache out/cpu-cache --size 640 640 --spp 256 --depth 8 \
  --preview --path out/cornell-cpu --film exr
```

`--cpu-threads 0` uses hardware concurrency; the default cache path is empty,
disabling disk caching. The flags also apply when automatic GPU selection falls
back to CPU. Render records contain the selected backend and CPU configuration.
LLVM lowering, cache lookup, optimization and native code generation/linking are
reported separately when available. Verified object-cache hits skip O3 and native
code generation while preserving optimized LLVM diagnostics. Fast math remains
disabled by the renderer.

CPU preview converts the last completed full-frame batch with the existing tone
mapper and calls `Runes::Window::present_rgba8`. Windows uses GDI, X11 uses native
images and Wayland uses bounded shared-memory buffers with release callbacks.
Resize redraws the retained complete frame. Window events continue during CPU
renderer preparation and rendering; closing or cancellation drains the current
batch and exports only completed samples under the existing session contract.
