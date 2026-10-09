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

CPU and GPU preview use the same Display conversion, RGBA32F Texture, Swapchain
and Stream. Exposure, tone mapping and sRGB conversion remain in Display. The CPU
stream consumes the texture into an owned RGBA8 frame; Runes::GUI scales and paints
that frame on the window thread during event polling, using GDI, X11 images or
Wayland shared memory. Submission completion allows texture reuse without waiting
for UI painting. Frame reservations are bounded by the swapchain buffer count.
Resize redraws the retained successful frame, and the initial black frame maps a
Wayland window before compilation. Window events continue during CPU renderer
preparation and rendering; closing or cancellation drains the current batch and
exports only completed samples under the existing session contract.
