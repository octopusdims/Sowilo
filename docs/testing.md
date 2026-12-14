# Testing and current limits

[README](../README.md) · [Building](building.md) · [Rendering & CLI](rendering.md)

## Running tests

CTest groups tests into four labels (`host`, `gpu`, `window`, and `volume`):

```sh
# Everyday host suite (default for cmake/ctest presets — no GPU or desktop session needed)
ctest --preset windows

# GPU suite (Vulkan on Windows/Linux, Metal on macOS)
ctest --test-dir build/windows -C Release -L gpu --output-on-failure

# Native window & preview tests (requires an active desktop session)
ctest --test-dir build/windows -C Release -L window --output-on-failure

# Volume subset
ctest --test-dir build/windows -C Release -L volume --output-on-failure
```

- Native Vulkan/Metal tests share a CTest resource lock so parallel `-j` runs never contend on the GPU while host/interpreter tests still run in parallel.
- For the exhaustive multi-hour volume & render matrix, reconfigure with `-DSOWILO_TEST_EXTENDED=ON` and run `ctest --test-dir build/windows -C Release -L volume -j 1` (flip back to `OFF` afterward; no rebuild is needed).
- Run standalone Python EXR/OBJ comparison tests with `python -B tests/exr_comparison_tests.py` and `python -B tests/obj_repair_tests.py`.

## Enabling GPU validation layers

**Vulkan (Windows PowerShell):**

```powershell
$env:PYTHONUTF8 = '1'
$env:RUNES_VULKAN_VALIDATION = '1'
$env:VK_LAYER_VALIDATE_SYNC = '1'
ctest --test-dir build/windows -C Release -L gpu --output-on-failure
```

*(Unset `RUNES_VULKAN_VALIDATION` completely when benchmarking—setting it to `0` still enables validation because the CLI checks presence.)*

**Metal (macOS):**

```sh
MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1 \
  MTL_SHADER_VALIDATION_ENABLE_ERROR_REPORTING=1 \
  MTL_SHADER_VALIDATION_REPORT_TO_STDERR=1 \
  MTL_SHADER_VALIDATION_ABORT_ON_FAULT=1 \
  ctest --test-dir build/macos -L gpu --output-on-failure
```

## Numerical diagnostics (`SOWILO_ENABLE_NUMERICAL_CHECKS`)

Follows `NDEBUG`: enabled automatically in Debug and disabled in Release. Override with `-DSOWILO_ENABLE_NUMERICAL_CHECKS=ON|OFF`.

When enabled, shaders record per-pixel failure bits (NaN/Inf, invalid proposals, volume majorant or residual bound violations, missing phase support) into a status buffer checked before saving images (`numerics.enabled` in render JSON). Invalid samples are discarded without altering earlier valid sums, and any failed pixel rejects image export with the failing pixel coordinates and cause.

## Parity and benchmark tools

- **Cross-backend parity:** `python tools/check_render_parity.py` compares EXR/PFM outputs across backends or builds.
- **Paired benchmarks:** `python tools/benchmark_render_pair.py` runs alternating A/B renders with warmup and reports median/mean/p10/p90 timings.
- **Batch benchmark:** configure with `-DSOWILO_BUILD_BENCHMARKS=ON` to build `sowilo_batch_benchmark`.
- **Layer boundaries:** `python tools/check_layers.py` (also registered in CTest) verifies module include/link layering across `src/`.
- **Keep outputs untracked:** store scratch renders in `out/` and saved experiment runs in `archive/` (both gitignored). Disable validation layers and preview windows when timing.

## Feature support & current limits

| Area | Supported | Not yet supported / limits |
| --- | --- | --- |
| Backends | Vulkan 1.3, Metal (macOS 26+), LLVM 22 + Embree 4.4 CPU | CUDA |
| Color transport | RGB FP32 and single-wavelength spectral (360–830 nm) | `principled` is RGB-only |
| Geometry | OBJ/PLY triangles, `quad`/`box`, cubic B-spline curves (`.sowcv`), instances, `.sowpt` batches | Subdivision surfaces, displacement |
| Motion blur | Continuous translation (`velocity`) on cameras & instances | Rotation/deformation blur, animated media/lights |
| Cameras & film | Perspective/thin-lens, ortho, panorama, near/far clipping, Box/Tent/Gaussian/Mitchell filters, CIE response, TwoSum FP32 film, dithered display | Rolling shutter, OCIO/AgX |
| Surfaces | `matte`, `plastic`, `conductor`, `dielectric`, `thindielectric`, `diffusetransmission`, `dielectricdiffusetransmission`, `principled`, `coateddiffuse`, `coatedconductor`, `layered`, `mix`, `interface`, UV texture graphs, normal/bump/alpha | Subsurface scattering (BSSRDF), anisotropic image filtering |
| Lighting | Point, spot, directional, mesh area emitters, light linking (≤32 groups), lat-long & equal-area HDR environments + `camera_environment` | Textured area lights with emission MIS |
| Volumes | Homogeneous & OpenVDB/NanoVDB grids, spatial fields, HG/dual-HG/Rayleigh, mesh boundaries, grid/thermal emission, spectral volumes, RRT/RT/DT | Animated grids, unbounded non-vacuum `environment_medium`, Blosc-compressed `.nvdb` |
| Post / scheduling | Progressive preview, adaptive batching, diagnostic AOVs | Denoising, wavefront scheduling, neural rendering |
