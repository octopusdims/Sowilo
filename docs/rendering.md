# Rendering and CLI reference

[README](../README.md) · [Building](building.md) · [Scene format](scenes.md)

Commands below use `sowilo` for the built binary (`build/linux/sowilo`, `build/macos/sowilo`, or `build/windows/Release/sowilo.exe`). Run `sowilo --help` for common flags and `sowilo --help-all` for everything.

```sh
sowilo scenes/cornell_box/scene.json --size 640 640 --spp 256 --depth 8 --film exr --path out/cornell --time
sowilo scenes/shaderball/scene.json --size 1280 720 --spp 256 --depth 8 --preview --film png --path out/shaderball
```

## Integrator selection

`--integrator path` selects the default path tracer. Use `--integrator sppm` for [stochastic progressive photon mapping](sppm.md). Both override the scene integrator. Switching an SPPM scene to path tracing ignores its photon settings. Supplying photon flags on the command line requires SPPM. The integrator, photon settings and color mode can also be overridden during `--validate`.

SPPM supports static RGB scenes in vacuum with point lights and triangle area emitters. Supported surfaces are matte, plastic, conductor, dielectric and thin dielectric. The camera and photons can use normal maps. Environment maps, motion, medium interfaces, light links, alpha cutouts, per-sample clipping, AOVs, volume statistics and other surface types are rejected. Use path tracing for those cases.

## Command-line options

Options can appear before or after the scene path; repeated scalar options use the last value; `--` stops option parsing.

| Option | Values / Default | Purpose |
| --- | --- | --- |
| `--backend` | `auto` (default), `vulkan`, `metal`, `cpu` | [Try backends in order](#backend-selection) or select one explicitly without fallback |
| `--cpu-threads` | `N` (`0` = automatic) | Worker threads for the LLVM CPU backend |
| `--size` | `W H` (scene `film.resolution`, else `256 256`) | Override output resolution in pixels |
| `--integrator` | `path` or `sppm` | Override the scene integrator |
| `--spp` | `N` (`64`) | Samples per pixel for path tracing, complete iterations for SPPM |
| `--photons-per-iteration` | Positive integer (pixel count) | Light paths per SPPM iteration |
| `--initial-radius` | Positive length in metres (0.5% of the scene diagonal) | Initial SPPM search radius |
| `--sppm-alpha` | Number in (0, 1), default 2/3 | SPPM effective count increment per match |
| `--depth` | `N` (`4`, range `0..1024`) | Max surface/volume scattering events (`0` = camera-visible emission/environment only) |
| `--color-mode` | `rgb` (default), `spectral` | Override scene `integrator.color_mode` (also accepted by `--validate`) |
| `--film` | `ppm` (default), `pfm`, `exr`, `png` | Beauty output format |
| `--tone` | `standard` (default), `reinhard` | Display tone curve for PNG, PPM, and preview (`standard` = exposure + sRGB clip; `reinhard` = `x/(1+x)` + sRGB) |
| `--exposure` | `EV` (`0`) | Beauty display exposure in stops (`2^EV`) |
| `--path` | `DIR` (`out/<NAME>`) | Output directory for images and JSON record |
| `--out` | `NAME` | Override base file name (no directory separators; extensions are always appended) |
| `--aov` | `shadow,ng,ns,ns-raw` | Comma-separated diagnostic AOVs; repeated `--aov` flags merge |
| `--sampler` | `independent` (default), `sobol` | PCG or 128-D scrambled Sobol sequence |
| `--light-sampler` | `power` (default), `uniform`, `bvh` | Direct-light selection strategy |
| `--transmittance` | `rrt` (default), `rt`, `dt` | Volume transmittance estimator for shadows and pure absorption |
| `--volume-statistics` | flag | Count volume queries/intervals/events in render JSON |
| `--seed` | `N` (`0`, uint64) | 64-bit sampler seed |
| `--preview` | flag | Open a native progressive preview window |
| `--time` | flag | Print detailed per-stage timings to stdout |
| `--log` | `FILE` (`render.log`) | Write run log to `FILE` (overwritten per run; not created by diagnostic commands) |
| `--validate` | flag | Parse and validate `scene.json` without creating a device |
| `--device-info` | flag | Print selected backend/device info and exit |
| `--version` | flag | Print Sowilo and Runes build versions and exit |
| `--help` / `--help-all` | flag | Show common or complete usage text |

**Exit codes:** `0` success, `1` runtime/render error, `2` CLI argument error, `130` cancelled before completing any sample (no image written).

### Manifold connections

MNEE is an option on the path tracer. SPPM uses its own photon estimate. A command-line `--integrator sppm` overrides a path scene and leaves its MNEE settings inactive. Explicit `--mnee`, `--mnee-statistics` or `--mnee-trial-batch` with SPPM raises an error. Use `--validate` with `--mnee` or `--no-mnee` to check a scene before rendering.

| Option | Effect |
| --- | --- |
| `--mnee` / `--no-mnee` | Override `integrator.mnee` for this render. Requires eligible objects marked with `mnee_caster` when enabled. |
| `--mnee-trial-batch N` | Positive number of inverse-probability trials per worker per dispatch (default 4). Alters scheduling, with no total retry limit. |
| `--mnee-statistics` | Record optional `mnee_statistics` for an enabled render. |

See [Manifold next event estimation](manifold.md) for the path classes, depth convention, replay costs and verification commands.

## Backend selection

With `--backend auto`, Sowilo tries Metal, Vulkan, then CPU, skipping backends omitted from the build. It selects the first device that supports ray tracing. If a backend reports `backend_unavailable` or `unsupported`, or its device lacks ray tracing, Sowilo tries the next backend. Any other device creation error stops selection immediately.

Specifying `--backend metal`, `--backend vulkan`, or `--backend cpu` disables fallback. The [CPU backend](building.md#llvm--embree-cpu-backend) is optional and disabled by default.

## Output paths and formats

Without `--path`, Sowilo writes `out/<stem>/<stem>.<ext>` and `out/<stem>/<stem>.json`. With `--path DIR`, the base name defaults to `DIR`'s last path component (falling back to the scene stem for `.` or a root). `--out NAME` overrides the base name only. For example, `--path results/demo --out test --film exr` writes `results/demo/test.exr` and `results/demo/test.json`. Paths that would overwrite the input scene or collide with each other are rejected.

- **EXR / PFM:** linear FP32 averages (lossless ZIP FLOAT EXR; bottom-to-top PFM). Bypass `--tone` and `--exposure`.
- **PNG / PPM / preview:** apply `--exposure`, `--tone`, sRGB encoding, and 64×64 blue-noise dithering.

### Diagnostic AOVs (`--aov`)

Requested AOVs write `<NAME>_<AOV>.<ext>` next to the beauty image, integrate over the same camera samples, and bypass exposure/tone mapping/sRGB in every format:

- **`ng`, `ns`, `ns-raw`:** world-space unit normals encoded as `(n + 1) / 2` (geometric, corrected shading, and authored unflipped shading normal; background is black).
- **`shadow`:** diagnoses opaque primary-vertex light connections (runs an extra closest-hit query without altering beauty's RNG draws):
  - Dark gray: unobstructed connection · Green: blocked by another instance · Yellow: near-origin self-hit · Cyan: front-facing same-instance hit · Blue: back-facing self-hit · Magenta: back-facing self-hit near an open mesh edge · Red: shading/geometric normal hemisphere mismatch · Black: no connection sampled.

## Scheduling, preview, and cancellation

- **SPPM** submits one full iteration at a time, including all photon blocks. A preview or a cancelled run shows only completed iterations.
- **Adaptive batching:** The path tracer runs 1 SPP first, then adapts batch sizes between 1 and 64 SPP using an exponential moving average of backend submission time targeting **16 ms** with `--preview` or **100 ms** headless (at most 2× growth per step; immediate shrink). Sample streams depend only on `(seed, pixel, sample_index)`, so batching and preview never change pixel values.
- **Preview & progress:** `--preview` displays the first 1 SPP image immediately and refreshes at up to 30 Hz (polling window events every ≤5 ms). Terminal progress/ETA refreshes at up to 10 Hz (`SOWILO_NO_PROGRESS=1` hides it).
- **Cancellation:** press Ctrl+C, Escape, or close the preview window (Cmd+Q / Dock Quit on macOS) to finish the active batch cleanly and save all completed samples. An MNEE batch can span many submissions, so a rare solution can delay cancellation.

## Render JSON record (`sowilo.render`)

Every completed render writes a `<NAME>.json` sidecar containing:
- Effective `integrator`, resolution, `spp` / `submitted_spp` / `displayed_spp`, `depth`, `seed`, `color_mode`, `exposure_ev`, `tone_mapping`, `sampler`, `light_sampler`, `transmittance`, `scene_film.filter`, `camera`, `cancelled`, and `outputs`.
- Backend/device name, `cpu_threads`, `sowilo` and `runes` Git commits + dirty flags, and `numerics` (`enabled`, `failed_pixels`).
- `timing`: scene load, preparation phases, `startup` counters, `kernel_preparation` (recording regions `path.volume`/`path.surface`, call-policy decisions, `artifact_bytes`, `program_cache_hit`), `first_completed_submission_cpu_ms`, per-submission `timing.submissions` (`dispatch_count`, `dependency_count`, `submit_cpu_ms`, `cpu_ms`, optional `gpu_ms`, `elapsed_ms`), and `timing.preview_updates`.
- For SPPM, the `sppm` object gives the photon budget, emitted paths, matches, initial and mean radius, buffer bytes, submission and dispatch counts, dependencies and optional GPU timings. Preparation diagnostics are grouped by kernel.
- Optional `volume_statistics` when `--volume-statistics` is set.

## Current limitations

Not currently supported: rotation/deformation motion blur, animated volume grids, denoising, wavefront scheduling, and neural rendering.
