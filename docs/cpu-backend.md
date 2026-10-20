# CPU rendering

`SOWILO_ENABLE_CPU=ON` links Runes's LLVM 22 backend and Embree ray tracing.
Windows and Linux x86-64 are the initial targets. The shared DSL integrator retains
materials, texture graphs, affine and translating instances, volumes,
cameras, reconstruction filters, numerical diagnostics, AOVs and image outputs.
OpenVDB import follows the normal build option; it is independent of the backend.
CPU rendering requires an installed Embree 4.4 or newer 4.x package with
triangles, instances and ray masks enabled and backface culling disabled.
Set `LLVM_DIR` to LLVM's CMake package directory and `CMAKE_PREFIX_PATH` to the
Embree installation prefix. GPU builds with CPU disabled require no Embree.
See [Runes CPU build requirements](../src/runes/docs/build.md#llvm-cpu-dependencies).
When using the official Windows LLVM archive's static MSVC runtime, build the
pinned OpenVDB core with `SOWILO_BUILD_OPENVDB=ON`; Sowilo chooses a static core
for that runtime. Build Embree with the same CRT, and avoid mixing in prebuilt
OpenVDB libraries using `/MD`.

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

Independent CPU kernels without private arrays compile as masked SIMD programs
automatically. Runes selects the FP32 lane count from the host ISA: 16 for
AVX-512, 8 for AVX2, 4 for SSE2/NEON, otherwise 1. Embree queries consume the same
lane layout, including sparse masks and dispatch tails. Kernels with private arrays retain scalar lowering;
cooperative kernels retain their scalar barrier scheduler. Unsupported Embree
packet widths fall back to scalar queries inside the same kernel.

Sowilo keeps pixel ownership, global sample seeds, compensated accumulation and
adaptive sample batches unchanged. Ray dispatch, sample layout and trigonometry
accuracy retain their existing contracts.
Strict scalar libm remains the reference for trigonometry; enabling SIMD does not
enable fast math. Shared vector-ABI libm helpers bound call-site code growth.
`--cpu-vector-width 0` retains ISA selection (the default). Explicit values
`1`, `4`, `8`, and `16` support reproducible comparisons; scalar-only kernels still
fall back to one lane. Render JSON records both the requested width and the
integrator's selected/effective compilation widths, including cache hits.
Native width is a compiler policy, not a guarantee of speedup. The paired benchmark
accepts `--reference-width` and `--candidate-width` to compare the same executable
at different widths, preserving separate caches and the exact-image check.
`--cpu-cache-mode both` measures disabled caching and verified hits separately;
`cold` or `cached` can select one condition for follow-up investigations. Use
`--candidate-first` on the second round to balance the alternating start order.
Vectorizing private-array kernels currently increases compilation and execution
cost in the volume regression workloads, so this optimization excludes them.
Compare both startup and steady rendering cost; the existing object cache can
amortize compilation on repeated identical kernels.

## Preview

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
