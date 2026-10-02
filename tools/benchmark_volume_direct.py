#!/usr/bin/env python3
"""Compare collision and distance/equiangular MIS at calibrated GPU-time budgets.

All synthetic scenes and results live below out/. Raw linear RGB EXRs, independent
references, timing submissions, counters, commands and source provenance are kept.
Requires NumPy and the sowilo_exr_read executable. No plotting package is needed.
"""
import argparse
import copy
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import platform
import shutil
import struct
import subprocess
import sys
import time
import zipfile

import numpy as np

from benchmark_transmittance import check_render_result, run_environment, sha, VALIDATION_ENV
from compare_exr import read_exr

ROOT = Path(__file__).resolve().parents[1]
MODES = ("collision", "distance-equiangular-mis")
CASES = ("homogeneous-point", "homogeneous-spot", "homogeneous-area",
         "heterogeneous-vdb", "rgb-overlap", "environment-control", "dense-control")
PILOT_SEED = 982451653


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def capture(command, cwd=None, timeout=None):
    limits = {"timeout": timeout} if timeout is not None else {}
    result = subprocess.run(list(map(str, command)), cwd=cwd, capture_output=True,
                            text=True, encoding="utf-8", errors="replace", check=False, **limits)
    return {"command": list(map(str, command)), "returncode": result.returncode,
            "stdout": result.stdout, "stderr": result.stderr}


def gpu_snapshot(capture_operation=None):
    capture_operation = capture_operation or capture
    command = ["nvidia-smi", "--query-gpu=name,uuid,driver_version,pstate,temperature.gpu,"
               "clocks.gr,clocks.mem,power.draw,utilization.gpu", "--format=csv,noheader"]
    try:
        result = capture_operation(command)
        return {"utc": datetime.now(timezone.utc).isoformat(), **result}
    except OSError as error:
        return {"unavailable": str(error)}


def scene_suite(size, density, environment):
    base = {"format": "sowilo.scene", "integrator": {"type": "path"},
            "camera": {"type": "pinhole", "origin": [0, 0, -4], "target": [0, 0, 0], "fov": 35},
            "film": {"resolution": [size, size], "filter": {"type": "box", "radius": .5}},
            "media": [{"id": "fog", "type": "homogeneous", "sigma_a": [.05] * 3,
                       "sigma_s": [.65] * 3, "g": .2}],
            "volumes": [{"id": "fog-region", "medium": "fog", "min": [-1] * 3, "max": [1] * 3}],
            "surfaces": [], "area_emitters": [], "geometry": [], "instances": [],
            "lights": [{"id": "near", "type": "point", "position": [.17, .23, .1],
                        "intensity": [6, 5, 4]}]}
    scenes = {name: copy.deepcopy(base) for name in CASES}
    scenes["homogeneous-spot"]["lights"][0].update(
        type="spot", position=[.3, .45, .3], direction=[-.3, -.45, -1], inner_angle=22, outer_angle=42)

    def area(scene, y, half_width, radiance):
        scene["lights"] = []
        scene["surfaces"] = [{"id": "black", "type": "matte", "color": [0] * 3}]
        scene["area_emitters"] = [{"id": "key", "type": "area", "radiance": radiance,
                                   "double_sided": True}]
        scene["geometry"] = [{"id": "key", "type": "quad", "p0": [-half_width, y, -.1],
                              "p1": [half_width, y, -.1], "p2": [half_width, y, .1],
                              "p3": [-half_width, y, .1]}]
        scene["instances"] = [{"id": "key", "geometry": "key", "surface": "black",
                               "area_emitter": "key"}]

    # A quad supplies two native triangle emitters; it is outside the camera crop.
    area(scenes["homogeneous-area"], 1.35, .15, [180, 150, 120])
    grid = scenes["heterogeneous-vdb"]
    grid["camera"].update(origin=[0, .2, -4], target=[0, .2, 0])
    grid["media"][0].update(type="grid", filename=str(density), grid="density", density_scale=1)
    grid["volumes"] = [{"id": "fog-region", "medium": "fog"}]
    rgb = scenes["rgb-overlap"]
    rgb["media"] = [{"id": channel, "type": "homogeneous", "sigma_a": [.02] * 3,
                     "sigma_s": sigma, "g": g} for channel, sigma, g in
                    (("red", [.9, .05, .05], -.2), ("green", [.05, .9, .05], .1),
                     ("blue", [.05, .05, .9], .45))]
    rgb["volumes"] = [{"id": channel, "medium": channel,
                       "min": [-1 + shift, -1, -1], "max": [1 + shift, 1, 1]}
                      for channel, shift in (("red", -.2), ("green", 0), ("blue", .2))]
    env = scenes["environment-control"]
    env["lights"] = []
    env["environment"] = {"type": "image", "filename": str(environment)}
    dense = scenes["dense-control"]
    dense["media"][0].update(sigma_a=[.3] * 3, sigma_s=[3] * 3, g=.6)
    area(dense, 2.5, 1, [30, 25, 20])
    return scenes


def prepare(args):
    folder = args.output / "scenes"
    folder.mkdir(parents=True, exist_ok=True)
    manifest_path = args.output / "inputs.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        for path, digest in manifest["file_sha256"].items():
            if sha(path) != digest:
                raise RuntimeError("Prepared input changed: " + path)
        return manifest
    density = folder / "density.vdb"
    density_source = None
    fixture_command = None
    if "heterogeneous-vdb" in args.cases:
        if args.fixture:
            fixture_command = [str(args.fixture), str(density)]
            result = capture(fixture_command)
            write_json(args.output / "fixture.json", result)
            if result["returncode"]:
                raise RuntimeError("Density fixture generation failed; see fixture.json")
        else:
            density_source = args.density or ROOT / "out/volume-example/density.vdb"
            if not density_source.is_file():
                raise RuntimeError("VDB fixture missing: supply --fixture sowilo_volume_fixture or --density FILE")
            shutil.copyfile(density_source, density)
    environment = folder / "constant.pfm"
    environment.write_bytes(b"PF\n1 1\n-1.0\n" + struct.pack("<3f", .25, .3, .4))
    scenes = scene_suite(args.size, density, environment)
    for case in args.cases:
        write_json(folder / (case + ".json"), scenes[case])
    manifest = {"scene_generator_sha256": sha(__file__), "fixture_command": fixture_command,
                "density_source": str(density_source) if density_source else None,
                "file_sha256": {str(path): sha(path) for path in sorted(folder.iterdir()) if path.is_file()},
                "cases": {case: str(folder / (case + ".json")) for case in args.cases},
                "physical_conventions": "World metres; linear RGB; box filter; no film sample clamp; finite depth target."}
    write_json(manifest_path, manifest)
    return manifest


def source_provenance(folder, capture_operation=None):
    capture_operation = capture_operation or capture
    sources = {}
    for name, root in (("Sowilo", ROOT), ("Runes", ROOT / "src/runes")):
        git = lambda *args: capture_operation(["git", "-C", root, *args])
        listing = git("ls-files", "-z", "--cached", "--others", "--exclude-standard")
        if listing["returncode"]:
            raise RuntimeError("Cannot capture source files: " + str(root))
        hashes = {}
        archive_path = folder / (name + "-source.zip")
        with zipfile.ZipFile(archive_path, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as archive:
            for relative in sorted(set(listing["stdout"].split("\0")) - {""}):
                file = root / relative
                if file.is_file():
                    hashes[relative] = sha(file)
                    archive.write(file, relative)
        diff = git("diff", "HEAD", "--binary")
        (folder / (name + "-source.diff")).write_text(diff["stdout"], encoding="utf-8")
        sources[name] = {"revision": git("rev-parse", "HEAD"), "status": git("status", "--porcelain"),
                         "file_sha256": hashes, "archive_sha256": sha(archive_path),
                         "diff_sha256": sha(folder / (name + "-source.diff"))}
    return sources


def provenance(args, config, capture_operation=None, gpu_operation=None):
    capture_operation = capture_operation or capture
    gpu_operation = gpu_operation or gpu_snapshot
    path = args.output / "provenance.json"
    runtime_files = sorted({p for pattern in ("*.dll", "*.dylib", "*.so", "*.so.*")
                            for p in args.renderer.parent.glob(pattern)})
    binaries = {str(p): sha(p) for p in [args.renderer, args.reader,
                *runtime_files, *([args.fixture] if args.fixture else [])]}
    if path.exists():
        saved = json.loads(path.read_text(encoding="utf-8"))
        if saved["binary_sha256"] != binaries or saved["config"] != config:
            raise RuntimeError("Renderer/runtime or configuration changed; use a fresh output directory")
        return saved
    record = {"created_utc": datetime.now(timezone.utc).isoformat(), "platform": platform.platform(),
              "python": sys.version, "numpy": np.__version__, "invocation": sys.argv,
              "binary_sha256": binaries, "config": config,
              "sources": source_provenance(args.output, capture_operation),
              "version": capture_operation([args.renderer, "--version"]),
              "device_info": capture_operation([args.renderer, "--device-info", "--backend", args.backend]),
              "submodules": capture_operation(["git", "-C", ROOT, "submodule", "status", "--recursive"]),
              "gpu": gpu_operation(), "power_conditions": "Uncontrolled; driver caches are not cleared."}
    cache = args.renderer.parent / "CMakeCache.txt"
    if cache.exists():
        shutil.copyfile(cache, args.output / "CMakeCache.txt")
        record["cmake_cache_sha256"] = sha(cache)
        compiler = next((line.split("=", 1)[1] for line in cache.read_text(encoding="utf-8").splitlines()
                         if line.startswith(("CMAKE_CXX_COMPILER:FILEPATH=", "CMAKE_CXX_COMPILER:STRING="))), None)
        if compiler:
            record["compiler_version"] = capture_operation([compiler, "--version"])
    write_json(path, record)
    return record


def render(args, saved_provenance, inputs, case, mode, spp, seed, label):
    for path, digest in saved_provenance["binary_sha256"].items():
        if sha(path) != digest:
            raise RuntimeError("Executable/runtime changed during experiment: " + path)
    for path, digest in inputs["file_sha256"].items():
        if sha(path) != digest:
            raise RuntimeError("Input changed during experiment: " + path)
    folder = args.output / label
    folder.mkdir(exist_ok=True)
    command = [str(args.renderer), inputs["cases"][case], "--backend", args.backend,
               "--size", str(args.size), str(args.size), "--depth", str(args.depth),
               "--spp", str(spp), "--seed", str(seed), "--sampler", "independent",
               "--light-sampler", "power", "--volume-sampling", "collision",
               "--volume-direct-sampling", mode, "--transmittance", "rrt",
               "--film", "exr", "--path", str(folder), "--out", "image",
               "--log", str(folder / "render.log"), "--time", "--validate-numerics", "--volume-statistics"]
    path = folder / "record.json"
    if path.exists():
        saved = json.loads(path.read_text(encoding="utf-8"))
        if saved["command"] != command or saved["image_sha256"] != sha(folder / "image.exr"):
            raise RuntimeError("Existing render differs: " + str(folder))
        return saved
    env = run_environment(args.backend, False)
    record = {"case": case, "mode": mode, "spp": spp, "seed": seed, "command": command,
              "utc": datetime.now(timezone.utc).isoformat(), "gpu_before": gpu_snapshot(),
              "environment": {key: env.get(key) for key in (*VALIDATION_ENV["vulkan"],
                              *VALIDATION_ENV["metal"], "VK_LAYER_PATH", "VK_ICD_FILENAMES", "SOWILO_NO_PROGRESS")}}
    write_json(folder / "request.json", record)
    print(label + " starting (" + str(spp) + " spp)", flush=True)
    start = time.perf_counter()
    with (folder / "console.log").open("w", encoding="utf-8") as log:
        subprocess.run(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    record["wall_seconds"] = time.perf_counter() - start
    record["gpu_after"] = gpu_snapshot()
    metadata = json.loads((folder / "image.json").read_text(encoding="utf-8"))
    check_render_result(metadata, (folder / "console.log").read_text(encoding="utf-8"), args.backend)
    if metadata["spp"] != spp or metadata["cancelled"]:
        raise RuntimeError("Render did not complete the requested sample count")
    if (metadata["volume_direct_sampling"] != mode or metadata["volume_sampling"] != "collision"
            or metadata["transmittance"] != "rrt"):
        raise RuntimeError("Renderer metadata does not match requested estimators")
    submissions = metadata["timing"]["submissions"]
    gpu_times = [entry.get("gpu_ms") for entry in submissions]
    if not gpu_times or any(value is None or not math.isfinite(value) or value < 0 for value in gpu_times):
        raise RuntimeError("GPU timestamp measurements are unavailable")
    milliseconds = sum(gpu_times)
    if milliseconds <= 0:
        raise RuntimeError("GPU timestamp sum must be positive")
    record.update(metadata=metadata, gpu_ms=milliseconds,
                  cpu_ms=sum(entry["cpu_ms"] for entry in submissions),
                  volume_statistics=metadata["volume_statistics"],
                  volume_statistics_per_pixel={key: value / args.size**2
                                               for key, value in metadata["volume_statistics"].items()},
                  volume_statistics_per_camera_sample={key: value / (args.size**2 * spp)
                                                       for key, value in metadata["volume_statistics"].items()},
                  queries_per_pixel=metadata["volume_statistics"]["coefficient_queries"] / args.size**2,
                  image_sha256=sha(folder / "image.exr"),
                  binary_sha256=saved_provenance["binary_sha256"][str(args.renderer)],
                  input_sha256=sha(inputs["cases"][case]), record=str(path))
    write_json(path, record)
    print(f"{label}: {milliseconds:.3f} GPU ms; {record['wall_seconds']:.2f} s wall", flush=True)
    return record


def calibrate(args, run, case, mode):
    records = []
    spp = args.pilot_spp
    # Fixed pilot policy depends only on cost, never image error. Every pilot is
    # retained, and none becomes a measured or reference sample.
    for attempt in range(3):
        record = run(case, mode, spp, PILOT_SEED + attempt, f"pilot-{case}-{mode}-{attempt}")
        records.append(record["record"])
        estimate = max(1, round(spp * args.target_gpu_ms / record["gpu_ms"]))
        if abs(record["gpu_ms"] / args.target_gpu_ms - 1) <= args.time_tolerance or estimate == spp:
            break
        spp = estimate
    return {"spp": estimate, "pilot_records": records,
            "last_pilot_gpu_ms": record["gpu_ms"], "target_gpu_ms": args.target_gpu_ms}


def aggregate(rows):
    result = {key: float(np.mean([row[key] for row in rows])) for key in
              ("mse", "gpu_ms", "queries_per_pixel", "gpu_error_product", "wall_seconds")}
    result.update(count=len(rows), spp=rows[0]["spp"], seeds=[row["seed"] for row in rows],
                  mse_range=[min(r["mse"] for r in rows), max(r["mse"] for r in rows)],
                  mse_standard_error=float(np.std([r["mse"] for r in rows], ddof=1) / math.sqrt(len(rows)))
                  if len(rows) > 1 else None,
                  signed_mean_rgb=np.mean([row["signed_mean_rgb"] for row in rows], axis=0).tolist())
    for field in ("volume_statistics", "volume_statistics_per_pixel", "volume_statistics_per_camera_sample"):
        result[field] = {key: float(np.mean([row[field][key] for row in rows])) for key in rows[0][field]}
    return result


def tail_statistics(images):
    # With the canonical box filter at 1 spp, each output pixel is one camera
    # sample. Keep RGB magnitudes, including negative finite values, unclipped.
    values = np.stack(images).reshape(-1, 3)
    finite = np.isfinite(values).all(axis=1)
    magnitudes = np.max(np.abs(values[finite]), axis=1)
    return {"sample_count": int(len(values)), "finite_sample_count": int(finite.sum()),
            "nonfinite_sample_count": int((~finite).sum()),
            "nonfinite_rgb_component_count": int((~np.isfinite(values)).sum()),
            "absolute_rgb_max_component": {
                "mean": float(magnitudes.mean()) if len(magnitudes) else None,
                **{name: float(np.quantile(magnitudes, q)) if len(magnitudes) else None
                   for name, q in (("p95", .95), ("p99", .99), ("p99_9", .999))},
                "max": float(magnitudes.max()) if len(magnitudes) else None}}


def reference_statistics(images):
    if len(images) < 2:
        raise ValueError("At least two independent reference blocks are required")
    values = np.stack(images).astype(np.float64, copy=False)
    return (values.mean(axis=0, dtype=np.float64),
            float(values.var(axis=0, ddof=1).mean(dtype=np.float64) / len(images)))


def report(args, summary, records):
    write_json(args.output / "summary.json", summary)
    write_json(args.output / "records.json", records)
    lines = ["# Volume direct sampling benchmark", "", f"Status: {summary['status']}.", "",
             "Both variants use collision continuation, RRT connection transmittance, independent sampling, "
             "power light selection, numerical checks and volume counters. Native validation is disabled.", "",
             f"Target: {args.target_gpu_ms:g} sampling GPU ms per image; {args.size} × {args.size}; "
             f"depth {args.depth}; measured seeds {args.seeds}; references {len(args.reference_seeds)} blocks × "
             f"{args.reference_spp} spp, seeds {args.reference_seeds} ({args.reference_mode} + RRT).", "",
             "| Case | Mode | spp | GPU ms | Linear RGB MSE ± seed SE | MSE × GPU ms |", "|---|---|---:|---:|---:|---:|"]
    for case, data in summary["cases"].items():
        for mode, stats in data.get("measured", {}).items():
            error = f" ± {stats['mse_standard_error']:.3g}" if stats["mse_standard_error"] is not None else ""
            lines.append(f"| {case} | {mode} | {stats['spp']} | {stats['gpu_ms']:.3f} | "
                         f"{stats['mse']:.6g}{error} | {stats['gpu_error_product']:.6g} |")
    lines += ["", "Mean counters per camera sample (raw totals and per-pixel values are retained in JSON):", "",
              "| Case | Mode | Coefficient queries | Distance candidates | Finite endpoint attempts | Finite NEE connections |",
              "|---|---|---:|---:|---:|---:|"]
    for case, data in summary["cases"].items():
        for mode, stats in data.get("measured", {}).items():
            counters = stats["volume_statistics_per_camera_sample"]
            values = " | ".join(f"{counters[key]:.6g}" for key in
                                ("coefficient_queries", "direct_tracking_events", "direct_attempts", "direct_connections"))
            lines.append(f"| {case} | {mode} | {values} |")
    lines += ["", "Distance candidates include continuation events for both modes and the new mode's hypothetical null tail; "
              "shadow-transmittance events are excluded. Finite endpoint attempts instrument only the new endpoint path; "
              "finite NEE connections are counted for both modes in the current instrumented renderer. "
              "Coefficient queries include phase and shadow work; zero endpoint-attempt counters on collision do not mean zero NEE."]
    lines += ["", "| Case | MIS / collision MSE | MIS / collision GPU time | Time matched | Extra finite NEE / camera sample | Reference noise MSE |",
              "|---|---:|---:|---|---:|---:|"]
    for case, data in summary["cases"].items():
        ratio = data.get("comparison")
        if ratio:
            mse = f"{ratio['mse_ratio']:.4g}" if ratio["mse_ratio"] is not None else "n/a"
            lines.append(f"| {case} | {mse} | {ratio['gpu_time_ratio']:.4g} | "
                         f"{'yes' if ratio['time_matched'] else 'NO'} | "
                         f"{ratio['finite_connections_per_camera_sample_delta']:.6g} | {data['reference_noise_mse']:.6g} |")
    warnings = [f"{case}: {warning}" for case, data in summary["cases"].items()
                for warning in data.get("reference_warnings", [])]
    if warnings:
        lines += ["", "Reference diagnostics (not estimator-failure tests):", "", *["- " + warning for warning in warnings]]
    lines += ["", f"Independent 1 spp tail probes use seeds {args.tail_seeds}; "
              "each raw linear RGB pixel is one box-filtered camera sample. Their timing is separate from the equal-time results.", "",
              "| Case | Mode | Samples | Nonfinite samples | Mean absolute RGB max | p95 | p99 | p99.9 | Max |",
              "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for case, data in summary["cases"].items():
        for mode, stats in data.get("tail_probes", {}).items():
            values = stats["absolute_rgb_max_component"]
            formatted = " | ".join(f"{values[key]:.6g}" if values[key] is not None else "n/a"
                                   for key in ("mean", "p95", "p99", "p99_9", "max"))
            lines.append(f"| {case} | {mode} | {stats['sample_count']} | {stats['nonfinite_sample_count']} | {formatted} |")
    lines += ["", f"Time matched requires both mean times within {args.time_tolerance:.0%} of the target and "
              f"their ratio within {args.time_tolerance:.0%} of one. Integer spp and execution noise may prevent this.", "",
              "MSE is computed on raw linear RGB without clipping, exposure, resizing, or denoising. "
              "Independent reference blocks are averaged in CPU FP64; the pixel/channel mean of their sample variance "
              "(ddof=1), divided by the block count, estimates noise in that average. "
              "For two blocks this equals mean(((A−B)/2)²). "
              "Reported candidate MSE includes reference noise. Seed standard errors describe variation across measured seeds "
              "conditional on the fixed reference; they exclude uncertainty in that reference. A finite seed set gives limited "
              "uncertainty estimates, and this benchmark alone cannot establish unbiasedness.", "",
              "The tail table pools the 1 spp probe images per mode/case, including zero-valued samples. "
              "Quantiles describe finite absolute RGB max-components; numerical validation rejects failed renders, "
              "and EXR decoding rejects nonfinite RGB. These small finite probes cannot establish an extreme-tail "
              "bound or rule out rare large contributions. They must not be interpreted as the tail of a converged pixel mean.", "",
              "GPU cost is the sum of all sampling submission timestamps, including sampling-side counter/check "
              "overhead. Scene loading, kernel recording/compilation and export are excluded from GPU cost and "
              "retained in wall time and metadata. Counters affect performance. Depth truncation defines the "
              "reference target. Power/thermal conditions are uncontrolled; see per-run GPU snapshots. "
              "Environment is a fallback/control case; dense media may favor collision. No universal speedup is assumed.", "",
              "See inputs.json, provenance.json, source archives/diffs, calibration.json, records.json, and each "
              "run's request.json / record.json / image.json / console.log / render.log / image.exr for raw evidence."]
    (args.output / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--renderer", type=Path, required=True)
    parser.add_argument("--reader", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="Fresh or matching resumable directory below out/")
    parser.add_argument("--backend", choices=("vulkan", "metal"), default="vulkan")
    parser.add_argument("--fixture", type=Path, help="Optional sowilo_volume_fixture executable; preferred for a fresh VDB")
    parser.add_argument("--density", type=Path, help="Existing density.vdb; otherwise out/volume-example/density.vdb")
    parser.add_argument("--cases", choices=CASES, nargs="+", default=list(CASES))
    parser.add_argument("--size", type=int, default=32)
    parser.add_argument("--depth", type=int, default=4)
    parser.add_argument("--target-gpu-ms", type=float, default=500)
    parser.add_argument("--pilot-spp", type=int, default=16)
    parser.add_argument("--reference-spp", type=int, default=4096)
    parser.add_argument("--reference-mode", choices=MODES, default="collision")
    parser.add_argument("--seeds", type=int, nargs="+", default=[7, 19, 43])
    parser.add_argument("--reference-seeds", type=int, nargs="+", default=[190739, 590839],
                        help="At least two independent reference blocks, averaged in CPU FP64")
    parser.add_argument("--tail-seeds", type=int, nargs="+", default=[230101, 230113, 230123],
                        help="Independent 1 spp probe seeds, separate from equal-time and reference renders")
    parser.add_argument("--time-tolerance", type=float, default=.15)
    parser.add_argument("--prepare-only", action="store_true", help="Write synthetic inputs/config only; do not invoke renderer")
    args = parser.parse_args()
    for name in ("renderer", "reader", "output", "fixture", "density"):
        value = getattr(args, name)
        if value:
            setattr(args, name, value.resolve())
    if not args.output.is_relative_to(ROOT / "out") or args.output == ROOT / "out":
        parser.error("--output must be a subdirectory of the repository's ignored out/ directory")
    if min(args.size, args.pilot_spp, args.reference_spp) < 1 or args.depth < 1:
        parser.error("image size, sample counts and depth must be positive")
    if not math.isfinite(args.target_gpu_ms) or args.target_gpu_ms <= 0 or not 0 < args.time_tolerance < 1:
        parser.error("target GPU time must be finite and positive; tolerance must be in (0,1)")
    all_seeds = args.seeds + args.reference_seeds + args.tail_seeds + [PILOT_SEED + i for i in range(3)]
    if len(set(all_seeds)) != len(all_seeds) or any(s < 0 or s >= 2**64 for s in all_seeds):
        parser.error("measured, reference, tail and pilot seeds must be distinct unsigned 64-bit values")
    if len(set(args.cases)) != len(args.cases):
        parser.error("cases must not be repeated")
    if args.fixture and args.density:
        parser.error("choose either --fixture or --density")
    if len(args.reference_seeds) < 2:
        parser.error("at least two independent --reference-seeds are required")
    config = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()
              if key != "prepare_only"}
    args.output.mkdir(parents=True, exist_ok=True)
    config_path = args.output / "config.json"
    if config_path.exists() and json.loads(config_path.read_text(encoding="utf-8")) != config:
        parser.error("output configuration differs; use a new output directory")
    write_json(config_path, config)
    inputs = prepare(args)
    if args.prepare_only:
        print("Prepared synthetic scenes at " + str(args.output / "scenes"))
        return
    saved_provenance = provenance(args, config)
    run = lambda *values: render(args, saved_provenance, inputs, *values)
    summary = {"status": "incomplete", "config": config, "cases": {}}
    calibrations = {}
    records = []
    for case in args.cases:
        data = summary["cases"][case] = {"measured": {}}
        calibrations[case] = {mode: calibrate(args, run, case, mode) for mode in MODES}
        write_json(args.output / "calibration.json", calibrations)
        reference_images = []
        reference_records = []
        for seed in args.reference_seeds:
            label = f"reference-{case}-{seed}"
            row = run(case, args.reference_mode, args.reference_spp, seed, label)
            records.append(row)
            reference_records.append(row["record"])
            reference_images.append(read_exr(args.output / label / "image.exr", args.reader))
        if any(image.shape != (args.size, args.size, 3) for image in reference_images):
            raise RuntimeError("Reference dimensions do not match the requested image size")
        reference, data["reference_noise_mse"] = reference_statistics(reference_images)
        data["reference_mode"] = args.reference_mode
        data["reference_block_count"] = len(reference_images)
        data["reference_noise_method"] = "mean_over_pixels_and_RGB(sample_variance_across_blocks_ddof1) / block_count"
        data["reference_mean_dtype"] = "float64"
        data["reference_records"] = reference_records
        data["reference_mean_rgb"] = reference.mean(axis=(0, 1)).tolist()
        measured = {mode: [] for mode in MODES}
        for index, seed in enumerate(args.seeds):
            for mode in MODES[index % 2:] + MODES[:index % 2]:
                label = f"measure-{case}-{mode}-{seed}"
                row = run(case, mode, calibrations[case][mode]["spp"], seed, label)
                image = read_exr(args.output / label / "image.exr", args.reader)
                if image.shape != reference.shape:
                    raise RuntimeError("Candidate/reference dimensions differ")
                delta = image - reference
                row.update(mse=float(np.mean(delta * delta)),
                           signed_mean_rgb=delta.mean(axis=(0, 1)).tolist())
                row["gpu_error_product"] = row["mse"] * row["gpu_ms"]
                write_json(Path(row["record"]), row)
                records.append(row)
                measured[mode].append(row)
                data["measured"][mode] = aggregate(measured[mode])
            baseline, candidate = (data["measured"][mode] for mode in MODES)
            ratio = candidate["gpu_ms"] / baseline["gpu_ms"]
            data["comparison"] = {
                "mse_ratio": candidate["mse"] / baseline["mse"] if baseline["mse"] else None,
                "gpu_time_ratio": ratio,
                "finite_connections_per_camera_sample_delta":
                    candidate["volume_statistics_per_camera_sample"]["direct_connections"] -
                    baseline["volume_statistics_per_camera_sample"]["direct_connections"],
                "time_matched": abs(ratio - 1) <= args.time_tolerance and all(
                    abs(value["gpu_ms"] / args.target_gpu_ms - 1) <= args.time_tolerance
                    for value in (baseline, candidate))}
            data["reference_noise_fraction_of_mse"] = {
                mode: data["reference_noise_mse"] / values["mse"] if values["mse"] else None
                for mode, values in data["measured"].items()}
            data["reference_warnings"] = []
            if args.reference_spp < max(values["spp"] for values in data["measured"].values()):
                data["reference_warnings"].append(
                    "Each reference uses fewer spp than at least one calibrated candidate; inspect the reference noise floor.")
            if any(value is not None and value >= .1 for value in data["reference_noise_fraction_of_mse"].values()):
                data["reference_warnings"].append(
                    "Estimated reference noise is at least 10% of a measured MSE; the reference limits the error comparison.")
            report(args, summary, records)
        data["tail_probes"] = {}
        tail_images = {mode: [] for mode in MODES}
        tail_records = {mode: [] for mode in MODES}
        for index, seed in enumerate(args.tail_seeds):
            for mode in MODES[index % 2:] + MODES[:index % 2]:
                label = f"tail-{case}-{mode}-{seed}"
                row = run(case, mode, 1, seed, label)
                row["role"] = "tail_probe"
                image = read_exr(args.output / label / "image.exr", args.reader)
                if image.shape != (args.size, args.size, 3):
                    raise RuntimeError("Tail probe dimensions do not match the requested image size")
                row["tail_statistics"] = tail_statistics([image])
                write_json(Path(row["record"]), row)
                records.append(row)
                tail_images[mode].append(image)
                tail_records[mode].append(row)
                data["tail_probes"][mode] = {
                    **tail_statistics(tail_images[mode]), "spp": 1,
                    "seeds": [r["seed"] for r in tail_records[mode]],
                    "gpu_ms_total": sum(r["gpu_ms"] for r in tail_records[mode]),
                    "wall_seconds_total": sum(r["wall_seconds"] for r in tail_records[mode]),
                    "records": [r["record"] for r in tail_records[mode]]}
            report(args, summary, records)
    summary["status"] = "complete"
    report(args, summary, records)


if __name__ == "__main__":
    main()
