# Rendering and command-line reference

Examples below use `sowilo` as shorthand for the executable in your build directory; see [getting started](../README.md#getting-started) for platform paths.

Use `sowilo --help` for common options and `sowilo --help-all` for the full
option list, diagnostics and output naming rules.

```sh
sowilo scenes/cornell_box/scene.json --backend vulkan --size 640 640 --spp 256 --depth 8 --path out/cornell --film exr --time
sowilo scenes/shaderball/scene.json --backend vulkan --size 1280 720 --spp 256 --depth 8 --preview --path out/shaderball --film png
```

On macOS, Metal is selected automatically; `--preview` opens a native window:

```sh
./build-metal/sowilo scenes/cornell_box/scene.json --size 640 640 --spp 256 --depth 8 --path out/cornell-metal --film exr
./build-metal/sowilo scenes/shaderball/scene.json --preview --size 1280 720 --spp 256 --depth 8 --path out/shaderball-metal --film exr
```

Automatic selection prefers Metal, then Vulkan, then CPU among compiled backends.
An unavailable or unsupported GPU, including missing ray queries, falls back to CPU
when enabled. `--backend metal|vulkan|cpu` selects explicitly; `--backend auto`
restores automatic selection. An unavailable explicit backend fails.
Logs and render records identify the selected backend.

Defaults use the scene Film resolution (256x256 when absent), 64 SPP, depth 4
and seed 0. `--size` overrides the raster size. `--film ppm|pfm|exr|png`
selects one beauty image format (default PPM), accompanied by a JSON render record.
`--color-mode rgb|spectral` overrides `integrator.color_mode` for rendering and
`--validate`. The default is RGB. See [spectral scene inputs](scenes.md#spectral-surfaces-and-lights).
Without `--path`, write `out/NAME/NAME.FORMAT` relative
to the working directory. `--path DIR` writes directly inside DIR and defaults
NAME to DIR's last component, falling back to the scene stem for `.` or a root.
`--out NAME` overrides only the name; it cannot contain directories. Extensions
are appended, never inferred. For example `--path results/demo --out test --film exr`
writes `results/demo/test.exr` and `results/demo/test.json`.
Migrate old `--out out/name` commands to `--path out --out name` to retain the old
file location, or `--path out/name` for a per-render directory.
Output/log paths that would overwrite the scene or each other are rejected.
Generated outputs under `out/` are not tracked in Git.
PPM, PNG and preview share `--tone standard|reinhard` and `--exposure EV`.
Standard is the default: exposure followed by sRGB encoding, with negative values
clamped to black and highlights above the display range clipped to white.
Use `--tone reinhard` to restore the previous per-channel Reinhard tone mapping.
PFM and EXR preserve linear FP32 averages and bypass both display settings.
`--aov shadow,ng,ns,ns-raw` adds only the requested diagnostic images, using
`NAME_AOV.FORMAT` beside beauty. Repeated `--aov` options merge. Normal images
encode world-space unit normals as `(n+1)/2`: `ng` is geometric, `ns` is the
corrected shading normal and `ns-raw` retains the authored orientation before
correction. Background is black; edges average the actual camera samples.
AOVs bypass exposure, tone mapping and sRGB conversion in every output format.
All outputs use the same completed sample count, including cancelled renders.

Shadow diagnostics use dark gray for an unobstructed light connection, green
for another instance blocking it, yellow for a near-origin self-hit, cyan for
a front-facing hit on the same instance, blue for a back-facing self-hit and
magenta for such a hit near an open mesh boundary. Red marks a shading/geometric
normal hemisphere mismatch. These diagnose opaque primary-vertex light
connections; pixels without a sampled connection remain black. The diagnostic
performs an additional closest-hit query without changing beauty's random draws.

Use `--seed N` and `--exposure EV` to control the run. Samples
use all 64 seed bits. `--sampler independent|sobol` selects independent PCG
or scrambled 128-dimensional Sobol sampling with hashed fallback dimensions.
`--light-sampler power|uniform|bvh` selects power-weighted (default), uniform,
or spatial BVH light selection; direct lighting and MIS use matching probabilities.
Sample draws depend on seed, pixel and global sample index; batching and preview preserve
the sample sequence and FP32 accumulation order.
`--depth N` permits at most N real surface or volume scattering events and
evaluates emission or the environment along the final ray. Depth zero evaluates
only camera-visible emission/environment, including medium attenuation.

Options may precede or follow the scene. Repeated scalar options use the last
value; `--` ends option parsing. Argument errors return 2; runtime errors return 1.
`--log FILE` overrides the default project-root `render.log` (independent of
`--path`). Logs are overwritten per run and contain UTC timestamps, settings,
device/build provenance, stage timings, outputs and errors. Diagnostics do not
create a render log. `--time` prints detailed stage timings on success or failure;
timings are always recorded in the log and render JSON. Preparation details are
nested timings, not additional stages to add to the total. JSON timing excludes
its own serialization/write; the log and terminal include that final stage.
Preparation reports scene upload/build, integrator uploads, kernel recording
and compilation separately, retaining elapsed phases on failure. `--time` also
prints submission CPU/GPU totals and first-submission latency; unavailable GPU timing is
explicitly labelled.

For a newly recorded path program, `kernel_preparation.recording_regions`
reports host time and AST nodes in `path.volume` and `path.surface` when those
regions are present. These spans are included in kernel recording time.
Each `expansion_sources[].calls[]` entry gives the source location, operation
estimate, retention decision and reason. `artifact_bytes` reports the SPIR-V
binary, LLVM object or MSL source size when available. A null value means the
backend did not report a size. Compare like formats on the same backend.
A program cache hit may skip these phases entirely.

Sampling is scheduled automatically: the first submission is 1 SPP, then measured
completion times choose groups of 1–64 SPP, targeting 16 ms with preview or 100 ms
without it. Growth is limited to twice the previous group; slow samples still
finish in full. The removed `--batch-spp` option reports a migration error.

Progress and ETA are on by default and refresh at most every 100 ms, with forced
start/end updates. `SOWILO_NO_PROGRESS=1` disables text without changing sampling
or preview policy. ETA uses the completed-sample rate from the start of sampling
(including preview, excluding preparation and output). Redirected progress has
no terminal escape codes. Cancelled progress is not forced to 100%.

Preview attempts to show the first completed 1 SPP result immediately, then
shows the latest completed result at most 30 times per second. Intermediate
images may be skipped; normal completion forces a final presentation attempt.
A minimized window or unavailable drawable does not stop sampling. Window events
are handled at most 5 ms apart while waiting for a sampling submission; backend
completion wakes the wait immediately.
These are scheduling targets, not hard latency guarantees.

Close the window, press Escape or Ctrl+C to stop new submissions, finish the
current submission, then save completed samples. On macOS, Cmd+Q
and the Dock Quit action do the same. A failed submission invalidates the image;
cancellation before any completed samples writes no image.
The preview closes when rendering completes. Resizing it changes only the
display size, with drawable pixels following the screen backing scale on macOS.
Set `SOWILO_BUILD_PREVIEW=OFF` to omit native preview window support.

The JSON record uses `format: "sowilo.render"`. It includes dimensions, seed,
`exposure_ev`, `tone_mapping`, `color_mode`,
completed/requested/submitted/displayed SPP, depth, device/backend, both Git
revisions and build-time dirty flags. `scheduling` records the automatic policy;
`timing.submissions` records actual sample intervals, CPU/GPU times and backend
enqueue-to-completion `elapsed_ms`. The old `batch_spp` and `timing.batches`
fields are removed. `timing.preview_updates` records successful presentation
completion times relative to sampling and process start.
Kernel compilation, AS factory calls and first completed submission have
separate CPU timings. GPU sampling times cover the entire submission.
Each dispatch takes its first sample index and count by value. The separate
`validate_result` stage in checks-enabled builds reads numerical status before
output, including on cancellation.

`scene_film.filter` records the reconstruction kernel and parameters; `camera`
records projection, shutter interval and camera velocity. See
[scene contracts](scenes.md) and the combined `scenes/features/scene.json` fixture
for analytic lights, anisotropic/mixed materials and motion settings.

Rotation/deformation motion blur, animated media, curves, denoising, wavefront scheduling and neural rendering remain
unsupported. With numerical checks enabled, path failures stop continuation while preserving earlier
contributions. Non-finite Film
additions are discarded; every attempted sample still counts toward SPP. Numerical
failures reject output with a failing pixel and reason, including violated
volume majorants.


## Optional scenes

Additional scenes live in the private [Sowilo-scene repository](https://github.com/octopusdims/Sowilo-scene) and require access and Git LFS. The Cornell and Shaderball fixtures are included in this repository.
