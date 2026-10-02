#!/usr/bin/env python3
"""Measure volume distance strategies and static illumination guiding at equal GPU time.

Invoking this script explicitly starts sequential renders; importing it is inert.
Use --prepare-only to generate the held-out scenes without launching the renderer.
Raw unclamped linear RGB EXRs, independent references, pilots and startup costs
are retained below out/. NumPy and sowilo_exr_read are required for measurement.
"""
import argparse
import copy
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import re
import shutil
import struct
import subprocess
import time

import numpy as np

from benchmark_transmittance import check_render_result, run_environment, sha, VALIDATION_ENV
from benchmark_volume_direct import (aggregate, capture, gpu_snapshot, provenance,
                                     reference_statistics, tail_statistics, write_json)
from compare_exr import read_exr

ROOT = Path(__file__).resolve().parents[1]
VARIANTS = {
    "collision-phase": ("collision", "phase"),
    "distance-equiangular-mis-phase": ("distance-equiangular-mis", "phase"),
    "auto-phase": ("auto", "phase"),
    "auto-lighting-cache": ("auto", "lighting-cache"),
    "collision-lighting-cache": ("collision", "lighting-cache"),
}
BASELINE = "collision-phase"
CASES = ("offset-point", "offset-spot", "heterogeneous-colored-lights", "dense-control",
         "large-area", "anisotropic-bright-environment", "flat-environment-control")
# Keep the original scenes and labels readable, but do not use internal delta
# lights to certify efficiency: collision shadow-NEE has an infinite second
# moment in the continuous model when nonzero scattering surrounds a point.
STRESS_CASES = frozenset(("offset-point", "heterogeneous-colored-lights"))
CASES += ("exterior-point",)
STRESS_REASON = ("Internal point-light stress: continuous collision shadow-NEE can have an infinite second moment "
                 "when nonzero scattering surrounds the source. "
                 "Finite observed MSE/tail values are retained, but seed SE, reference-variance confidence "
                 "and relative efficiency conclusions are not supported.")
# These roles are disjoint. Pilots never become measurements or reference blocks.
PILOT_SEEDS = (731923489, 731923507, 731923531)
VERIFICATION_SEED = 731923563
MEASUREMENT_SEEDS = (310019, 310027, 310043, 310069, 310081, 310093, 310111)
REFERENCE_SEEDS = (870013, 870037, 870061, 870103)
MAX_SPP = 2**32 - 1
DEFAULT_RENDER_TIMEOUT_SECONDS = 600.
DEFAULT_MAX_CALIBRATED_SPP = 131072
DEFAULT_TOTAL_DEADLINE_SECONDS = 21600.
CACHE_BYTES = (4 + 8**3) * 16
ANGULAR_CASES = frozenset(("dense-control", "large-area", "anisotropic-bright-environment"))
AUTO_FALLBACK_REASONS = {
    "auto-no-validated-policy",
    "auto-unknown-region-data", "auto-too-many-scattering-regions",
    "auto-unbounded-extinction-support", "auto-no-supported-scattering",
    "auto-optical-depth-bound-exceeds-4", "auto-unsupported-light-kind",
    "auto-unknown-light-data", "auto-too-many-analytic-lights", "auto-no-supported-analytic-lights",
}


def case_role(case):
    return "internal-point-stress" if case in STRESS_CASES else "efficiency-measurement"


class BenchmarkDeadlineExceeded(RuntimeError):
    pass


def execution_limits(args):
    return {"render_timeout_seconds": getattr(args, "render_timeout_seconds", DEFAULT_RENDER_TIMEOUT_SECONDS),
            "max_calibrated_spp": getattr(args, "max_calibrated_spp", DEFAULT_MAX_CALIBRATED_SPP),
            "total_deadline_seconds": getattr(args, "total_deadline_seconds", DEFAULT_TOTAL_DEADLINE_SECONDS),
            "scope": "Total wall budget per invocation, checked around CPU stages; every external process has a timeout. "
                     "Resuming starts a fresh budget with unchanged configured limits and reuses verified artifacts."}


def remaining_seconds(args):
    deadline = getattr(args, "_benchmark_deadline", None)
    if deadline is None:
        return execution_limits(args)["total_deadline_seconds"]
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise BenchmarkDeadlineExceeded("Total benchmark deadline exceeded; completed artifacts remain resumable")
    return remaining


def process_timeout(args):
    return min(execution_limits(args)["render_timeout_seconds"], remaining_seconds(args))


def budgeted_capture(args, command, cwd=None):
    result = capture(command, cwd=cwd, timeout=process_timeout(args))
    remaining_seconds(args)
    return result


def budgeted_gpu_snapshot(args):
    return gpu_snapshot(capture_operation=lambda command, cwd=None: budgeted_capture(args, command, cwd))


def read_benchmark_image(args, path):
    image = read_exr(path, args.reader, timeout=process_timeout(args))
    remaining_seconds(args)
    return image


def retain_failed_attempt(folder, error):
    # A later resumable retry may replace canonical output paths. Keep the
    # failed command, timeout and partial logs before that can happen.
    attempt = folder / ("failed-attempt-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ"))
    attempt.mkdir()
    error["retained_attempt_directory"] = str(attempt)
    write_json(folder / "error.json", error)
    for name in ("request.json", "error.json", "console.log", "render.log", "image.json", "image.exr"):
        path = folder / name
        if path.is_file():
            shutil.copy2(path, attempt / name)


def sampling_contract(metadata, variant, case=None):
    """Require prepared strategies and real allocations, rather than CLI requests alone."""
    direct, direction = VARIANTS[variant]
    requested = metadata.get("volume_direct_sampling_requested")
    effective = metadata.get("volume_direct_sampling_effective")
    reason = metadata.get("volume_direct_sampling_reason")
    if requested != direct or effective not in ("collision", "distance-equiangular-mis"):
        raise RuntimeError("Direct strategy request is inconsistent or Auto was not resolved")
    depth = metadata.get("volume_direct_sampling_optical_depth_bound")
    if direct == "auto":
        if "volume_direct_sampling_optical_depth_bound" not in metadata or (
                depth is not None and (type(depth) not in (int, float) or not math.isfinite(depth) or depth < 0)):
            raise RuntimeError("Auto must publish its finite nonnegative optical-depth bound or explicit null")
        if effective == "distance-equiangular-mis":
            if reason != "auto-small-bounded-point-spot" or depth is None or not 0 < depth <= 4:
                raise RuntimeError("Auto MIS metadata does not match the fixed bounded point/spot policy")
        elif reason not in AUTO_FALLBACK_REASONS:
            raise RuntimeError("Auto collision fallback has an unknown or inconsistent decision reason")
        if reason == "auto-optical-depth-bound-exceeds-4" and (depth is None or depth <= 4):
            raise RuntimeError("Auto dense fallback does not publish a bound exceeding four")
    elif effective != direct or reason != "explicit-" + direct:
        raise RuntimeError("An explicit direct strategy was changed or its decision reason was lost")
    cache = direction == "lighting-cache"
    if metadata.get("volume_direction_guide_enabled") is not cache:
        raise RuntimeError("Requested lighting-cache was ignored or phase-only mode enabled a cache")
    angular = metadata.get("volume_direction_guide_angular_enabled")
    if type(angular) is not bool or (angular and not cache):
        raise RuntimeError("Actual angular guiding enablement is missing or inconsistent")
    if case in CASES and angular != (cache and case in ANGULAR_CASES):
        raise RuntimeError("Angular guiding differs from the fixed scene's finite-area/environment illumination")
    counts = metadata["timing"]["startup"]["counts"]
    required = ("volume_regions", "volume_asset_bytes", "volume_field_program_bytes", "volume_cell_bytes",
                "volume_emitter_bytes", "volume_table_bytes", "volume_aggregate_bytes",
                "volume_emitter_aggregate_bytes", "volume_gpu_bytes", "volume_resource_count")
    if any(type(counts.get(key)) is not int or counts[key] < 0 for key in required):
        raise RuntimeError("Actual compact volume allocation counters are missing or invalid")
    if not all(counts[key] > 0 for key in ("volume_regions", "volume_cell_bytes",
                                          "volume_table_bytes", "volume_aggregate_bytes",
                                          "volume_emitter_aggregate_bytes")):
        raise RuntimeError("Held-out scenes require actual tracking and aggregate uploads")
    if any(counts[key] > counts["volume_table_bytes"] for key in
           ("volume_asset_bytes", "volume_field_program_bytes", "volume_cell_bytes", "volume_emitter_bytes")):
        raise RuntimeError("Volume table components exceed the actual table allocation")
    guide_bytes = counts.get("volume_direction_guide_bytes", 0)
    guide_enabled = counts.get("volume_direction_guide_enabled", 0)
    if type(guide_bytes) is not int or type(guide_enabled) is not int or (
            guide_bytes != (CACHE_BYTES if cache else 0) or guide_enabled != int(cache)):
        raise RuntimeError("Actual lighting cache counters differ from the fixed 8x8x8 affine-row allocation")
    physical_bytes = sum(counts[key] for key in
                         ("volume_table_bytes", "volume_aggregate_bytes", "volume_emitter_aggregate_bytes"))
    if counts["volume_resource_count"] != 7 + int(cache) or counts["volume_gpu_bytes"] != physical_bytes + guide_bytes:
        raise RuntimeError("Volume resource count or GPU bytes omit physical aggregates or the cache")
    return {"volume_direct_sampling_requested": requested, "volume_direct_sampling_effective": effective,
            "volume_direct_sampling_reason": reason, "volume_direct_sampling_optical_depth_bound": depth,
            "volume_direction_guide": direction, "volume_direction_guide_enabled": cache,
            "volume_direction_guide_angular_enabled": angular,
            "volume_direction_guide_bytes": guide_bytes, "volume_resource_count": counts["volume_resource_count"],
            "volume_gpu_bytes": counts["volume_gpu_bytes"]}


def scene_suite(size, density, bright_environment, flat_environment):
    """Independent test scenes; no parameters or modes are fitted to measured error."""
    base = {
        "format": "sowilo.scene", "integrator": {"type": "path"},
        "camera": {"type": "pinhole", "origin": [.2, -.1, -4.6],
                   "target": [.05, .05, .15], "fov": 31},
        "film": {"resolution": [size, size], "filter": {"type": "box", "radius": .5}},
        "media": [{"id": "heldout-fog", "type": "homogeneous",
                   "sigma_a": [.03, .07, .045], "sigma_s": [.52, .71, .44], "g": .35}],
        "volumes": [{"id": "heldout-region", "medium": "heldout-fog",
                     "min": [-1.15, -.95, -.9], "max": [1.05, 1.25, 1.3]}],
        "surfaces": [], "area_emitters": [], "geometry": [], "instances": [],
        "lights": [{"id": "offset", "type": "point", "position": [.73, .84, .64],
                    "intensity": [9, 4, 1.5]}],
    }
    scenes = {case: copy.deepcopy(base) for case in CASES}
    # Every nonzero-density point is inside this unchanged finite AABB. Moving
    # the delta light beyond max.x gives a strict 0.42-world-metre separation.
    scenes["exterior-point"]["lights"][0].update(position=[1.47, .84, .64])
    scenes["offset-spot"]["lights"][0].update(
        type="spot", position=[1.47, .59, .77], direction=[-.9, -.5, -1.4],
        inner_angle=13, outer_angle=31, intensity=[8, 15, 6])
    heterogeneous = scenes["heterogeneous-colored-lights"]
    heterogeneous["camera"].update(origin=[-.17, .38, -4.3], target=[.09, .24, .1], fov=33)
    heterogeneous["media"][0].update(type="grid", filename=str(density), grid="density",
                                    density_scale=.57, sigma_a=[.04, .07, .035],
                                    sigma_s=[.75, .44, .68], g=-.18)
    heterogeneous["volumes"] = [{"id": "heldout-region", "medium": "heldout-fog"}]
    heterogeneous["lights"] = [
        {"id": "warm", "type": "point", "position": [-.61, .32, .46], "intensity": [12, 2, .5]},
        {"id": "cool", "type": "point", "position": [.91, .88, -.12], "intensity": [.7, 3, 14]},
        {"id": "green", "type": "spot", "position": [1.42, 1.68, .93],
         "direction": [-1.1, -1.3, -.8], "intensity": [1, 11, 2], "inner_angle": 17, "outer_angle": 37},
    ]

    def area(scene, y, half_width, half_depth, radiance):
        scene["lights"] = []
        scene["surfaces"] = [{"id": "black", "type": "matte", "color": [0, 0, 0]}]
        scene["area_emitters"] = [{"id": "large-key", "type": "area", "radiance": radiance,
                                   "double_sided": True}]
        scene["geometry"] = [{"id": "large-key", "type": "quad",
                              "p0": [-half_width, y, -half_depth], "p1": [half_width, y, -half_depth],
                              "p2": [half_width, y, half_depth], "p3": [-half_width, y, half_depth]}]
        scene["instances"] = [{"id": "large-key", "geometry": "large-key", "surface": "black",
                               "area_emitter": "large-key"}]

    area(scenes["large-area"], 1.83, 1.9, 1.45, [3.5, 6, 9])
    dense = scenes["dense-control"]
    dense["media"][0].update(sigma_a=[.28, .39, .22], sigma_s=[4.1, 3.5, 4.6], g=.73)
    area(dense, 1.91, 1.6, 1.2, [11, 5, 2])
    for case, image in (("anisotropic-bright-environment", bright_environment),
                        ("flat-environment-control", flat_environment)):
        scene = scenes[case]
        scene["lights"] = []
        scene["media"][0].update(sigma_a=[.018, .032, .025], sigma_s=[.92, .68, .85], g=.81)
        scene["environment"] = {"type": "image", "filename": str(image), "projection": "latlong"}
    return scenes


def write_environments(bright_path, flat_path):
    # PFM scanlines are bottom-up; the finite positive HDR patch is intentionally
    # wider than a single pixel, with no clipping of its linear RGB amplitude.
    width, height = 64, 32
    pixels = []
    for row in range(height):
        v = 1 - (row + .5) / height
        for column in range(width):
            u = (column + .5) / width
            patch = math.exp(-.5 * (((u - .19) / .018)**2 + ((v - .42) / .031)**2))
            pixels.extend((.017 + 140 * patch, .023 + 65 * patch, .031 + 24 * patch))
    bright_path.write_bytes(f"PF\n{width} {height}\n-1.0\n".encode("ascii") +
                            struct.pack("<" + "f" * len(pixels), *pixels))
    flat_path.write_bytes(b"PF\n1 1\n-1.0\n" + struct.pack("<3f", .37, .49, .28))


def verify_hashes(files, description):
    for path, digest in files.items():
        if not Path(path).is_file() or sha(path) != digest:
            raise RuntimeError(description + " changed or missing: " + path)


def prepare(args):
    folder = args.output / "scenes"
    folder.mkdir(parents=True, exist_ok=True)
    manifest_path = args.output / "inputs.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        verify_hashes(manifest["file_sha256"], "Prepared input")
        if manifest["scene_generator_sha256"] != sha(__file__) or set(manifest["cases"]) != set(args.cases):
            raise RuntimeError("Scene generator or selected cases changed; use a fresh output directory")
        return manifest
    density = folder / "heldout-density.vdb"
    density_source = None
    fixture_record = None
    if "heterogeneous-colored-lights" in args.cases:
        if args.fixture:
            fixture_record = budgeted_capture(args, [args.fixture, density])
            write_json(args.output / "fixture.json", fixture_record)
            if fixture_record["returncode"] or not density.is_file():
                raise RuntimeError("Density fixture generation failed; see fixture.json")
        else:
            density_source = args.density or ROOT / "out/volume-example/density.vdb"
            if not density_source.is_file():
                raise RuntimeError("Supply --fixture sowilo_volume_fixture or --density FILE for the heterogeneous case")
            shutil.copyfile(density_source, density)
    bright_environment, flat_environment = folder / "bright-patch.pfm", folder / "flat.pfm"
    write_environments(bright_environment, flat_environment)
    scenes = scene_suite(args.size, density, bright_environment, flat_environment)
    for case in args.cases:
        write_json(folder / (case + ".json"), scenes[case])
    manifest = {
        "scene_generator_sha256": sha(__file__), "suite_role": "predeclared-efficiency-and-stress",
        "case_roles": {case: case_role(case) for case in args.cases},
        "fixture_command": fixture_record["command"] if fixture_record else None,
        "density_source": str(density_source) if density_source else None,
        "density_source_sha256": sha(density_source) if density_source else None,
        "file_sha256": {str(path): sha(path) for path in sorted(folder.iterdir()) if path.is_file()},
        "cases": {case: str(folder / (case + ".json")) for case in args.cases},
        "physical_conventions": "World metres; raw linear RGB; unclamped Film; box filter; fixed finite depth.",
        "selection_policy": "Fixed variants and scenes; no image-error-driven mode selection or cache training.",
    }
    write_json(manifest_path, manifest)
    return manifest


def render_command(args, inputs, case, variant, spp, seed, folder):
    direct, direction = VARIANTS[variant]
    return [str(args.renderer), inputs["cases"][case], "--backend", args.backend,
            "--size", str(args.size), str(args.size), "--depth", str(args.depth),
            "--spp", str(spp), "--seed", str(seed), "--sampler", "independent",
            "--light-sampler", "power", "--volume-sampling", "collision",
            "--volume-direct-sampling", direct, "--volume-direction-guide", direction,
            "--transmittance", "rrt", "--film", "exr", "--path", str(folder), "--out", "image",
            "--log", str(folder / "render.log"), "--time", "--validate-numerics", "--volume-statistics"]


def validate_metadata(metadata, log, args, variant, spp, seed, case=None):
    check_render_result(metadata, log, args.backend)
    if re.search(r"VK_ERROR_[A-Z_]+|\bdevice(?: was)? lost\b|\bGPU (?:fault|crash)\b", log, re.IGNORECASE):
        raise RuntimeError("Native integrity failure in renderer log")
    direct, direction = VARIANTS[variant]
    expected = {"volume_direct_sampling": direct, "volume_direction_guide": direction,
                "volume_sampling": "collision", "transmittance": "rrt", "sampler": "independent",
                "light_sampler": "power", "film": "exr", "spp": spp, "requested_spp": spp,
                "submitted_spp": spp, "seed": seed,
                "width": args.size, "height": args.size, "depth": args.depth, "cancelled": False}
    if any(metadata.get(key) != value for key, value in expected.items()):
        raise RuntimeError("Renderer metadata differs from the requested estimators, seed or image configuration")
    sampling_contract(metadata, variant, case)
    if metadata["scene_film"]["max_component"] is not None:
        raise RuntimeError("Film sample clamp is enabled")
    submissions = metadata["timing"]["submissions"]
    completed = 0
    for entry in submissions:
        count = entry.get("sample_count")
        if type(count) is not int or count <= 0 or entry.get("first_sample") != completed:
            raise RuntimeError("Sampling submissions are missing or are not contiguous")
        completed += count
        if entry.get("completed_spp") != completed:
            raise RuntimeError("Sampling submission publication count is inconsistent")
    if completed != spp:
        raise RuntimeError("Sampling submissions do not cover the requested final Film")
    gpu_times = [entry.get("gpu_ms") for entry in submissions]
    if not gpu_times or any(not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0
                            for value in gpu_times) or sum(gpu_times) <= 0:
        raise RuntimeError("Positive finite GPU sampling timestamps are required")
    cpu_times = [entry["cpu_ms"] for entry in submissions]
    if any(not math.isfinite(value) or value < 0 for value in cpu_times):
        raise RuntimeError("Invalid CPU submission timestamps")
    counters = metadata["volume_statistics"]
    if "coefficient_queries" not in counters or any(not isinstance(value, (int, float)) or
            not math.isfinite(value) or value < 0 for value in counters.values()):
        raise RuntimeError("Finite nonnegative volume counters are required")
    startup = metadata["timing"]["startup"]
    if any(not isinstance(startup[key], dict) for key in ("counts", "cpu_operation_ms", "gpu_submission_ms")):
        raise RuntimeError("Startup costs and resource counts must be recorded separately")
    return sum(gpu_times), sum(cpu_times)


def render(args, saved_provenance, inputs, case, variant, spp, seed, label):
    remaining_seconds(args)
    verify_hashes(saved_provenance["binary_sha256"], "Executable/runtime")
    verify_hashes(inputs["file_sha256"], "Input")
    folder = args.output / label
    folder.mkdir(exist_ok=True)
    command = render_command(args, inputs, case, variant, spp, seed, folder)
    path = folder / "record.json"
    if path.exists():
        saved = json.loads(path.read_text(encoding="utf-8"))
        verify_hashes(saved["output_sha256"], "Existing render output")
        metadata = json.loads((folder / "image.json").read_text(encoding="utf-8"))
        gpu_ms, cpu_ms = validate_metadata(metadata, (folder / "console.log").read_text(encoding="utf-8"),
                                           args, variant, spp, seed, case)
        if (saved["command"] != command or saved["metadata"] != metadata or
                saved.get("sampling_contract") != sampling_contract(metadata, variant, case) or saved["gpu_ms"] != gpu_ms or
                saved["cpu_ms"] != cpu_ms or saved["binary_sha256"] != sha(args.renderer) or
                saved["input_sha256"] != sha(inputs["cases"][case]) or
                saved.get("execution_limits") != execution_limits(args)):
            raise RuntimeError("Existing render differs; use a fresh output directory: " + str(folder))
        remaining_seconds(args)
        return saved
    env = run_environment(args.backend, False)
    record = {"case": case, "variant": variant, "spp": spp, "seed": seed, "command": command,
              "utc": datetime.now(timezone.utc).isoformat(), "execution_limits": execution_limits(args),
              "environment": {key: env.get(key) for key in (*VALIDATION_ENV["vulkan"],
                  *VALIDATION_ENV["metal"], "VK_LAYER_PATH", "VK_ICD_FILENAMES", "SOWILO_NO_PROGRESS")}}
    write_json(folder / "request.json", record)
    print(f"{label} starting ({spp} spp)", flush=True)
    start = time.perf_counter()
    try:
        record["gpu_before"] = budgeted_gpu_snapshot(args)
        record["effective_process_timeout_seconds"] = process_timeout(args)
        write_json(folder / "request.json", record)
        with (folder / "console.log").open("w", encoding="utf-8") as log:
            result = subprocess.run(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, check=False,
                                    timeout=record["effective_process_timeout_seconds"])
        if result.returncode:
            raise RuntimeError(f"Renderer exited with code {result.returncode}; see {folder / 'console.log'}")
        wall_seconds = time.perf_counter() - start
        metadata = json.loads((folder / "image.json").read_text(encoding="utf-8"))
        gpu_ms, cpu_ms = validate_metadata(metadata, (folder / "console.log").read_text(encoding="utf-8"),
                                           args, variant, spp, seed, case)
        verify_hashes(saved_provenance["binary_sha256"], "Executable/runtime")
        verify_hashes(inputs["file_sha256"], "Input")
        record["gpu_after"] = budgeted_gpu_snapshot(args)
        remaining_seconds(args)
    except Exception as error:
        retain_failed_attempt(folder, {"command": command, "error": str(error),
                   "error_type": type(error).__name__, "timeout_seconds": getattr(error, "timeout", None),
                   "execution_limits": execution_limits(args),
                   "utc": datetime.now(timezone.utc).isoformat(), "wall_seconds": time.perf_counter() - start})
        raise
    statistics = metadata["volume_statistics"]
    timing = metadata["timing"]
    record.update(
        metadata=metadata, sampling_contract=sampling_contract(metadata, variant, case),
        gpu_ms=gpu_ms, cpu_ms=cpu_ms, wall_seconds=wall_seconds,
        volume_statistics=statistics,
        volume_statistics_per_pixel={key: value / args.size**2 for key, value in statistics.items()},
        volume_statistics_per_camera_sample={key: value / (args.size**2 * spp) for key, value in statistics.items()},
        queries_per_pixel=statistics["coefficient_queries"] / args.size**2,
        startup_cost={"operations": timing["startup"],
                      "scene_load_cpu_ms": timing.get("scene_load_cpu_ms"),
                      "renderer_prepare_cpu_ms": timing.get("stages_cpu_ms", {}).get("prepare_renderer"),
                      "kernel_compile_cpu_ms": timing.get("kernel_compile_cpu_ms"),
                      "preparation_phases_cpu_ms": timing.get("preparation_phases_cpu_ms"),
                      "stages_cpu_ms": timing.get("stages_cpu_ms"),
                      "total_through_image_output_cpu_ms": timing.get("total_through_image_output_cpu_ms"),
                      "scope": "Nested operations overlap; excluded from sampling GPU budget; do not sum into wall time."},
        image_sha256=sha(folder / "image.exr"), binary_sha256=sha(args.renderer),
        input_sha256=sha(inputs["cases"][case]), record=str(path),
        output_sha256={str(folder / name): sha(folder / name) for name in ("image.exr", "image.json", "console.log")})
    write_json(path, record)
    print(f"{label}: {gpu_ms:.3f} sampling GPU ms; {wall_seconds:.2f} s wall", flush=True)
    return record


def calibrate(args, run, case, variant, on_update=None):
    spp, records, estimate = args.pilot_spp, [], args.pilot_spp
    limit = execution_limits(args)["max_calibrated_spp"]
    policy = "Up to three fresh-seed pilots and one independent final timing verification; " \
             "sample count uses only sampling GPU time, never image error. " \
             "An estimate exceeding max_calibrated_spp is rejected explicitly, never clamped to claim equal time."
    state = {"status": "running", "spp": spp, "pilot_records": records, "max_calibrated_spp": limit,
             "timing_verified": False,
             "target_gpu_ms": args.target_gpu_ms, "policy": policy}
    for attempt, seed in enumerate(PILOT_SEEDS):
        remaining_seconds(args)
        record = run(case, variant, spp, seed, f"pilot-{case}-{variant}-{attempt}")
        records.append(record["record"])
        milliseconds = record["gpu_ms"]
        if not math.isfinite(milliseconds) or milliseconds <= 0:
            raise RuntimeError("Pilot GPU time must be finite and positive")
        raw_estimate = spp * args.target_gpu_ms / milliseconds
        estimate = max(1, round(raw_estimate)) if math.isfinite(raw_estimate) else limit + 1
        within_target = abs(milliseconds / args.target_gpu_ms - 1) <= args.time_tolerance
        if within_target:
            estimate = spp
        state.update(last_pilot_gpu_ms=milliseconds, estimated_spp=estimate,
                     raw_estimated_spp=raw_estimate if math.isfinite(raw_estimate) else None)
        if estimate > limit:
            message = f"Calibration for {case}/{variant} requires {estimate} spp, exceeding " \
                      f"--max-calibrated-spp {limit}; increase the explicit budget or choose a fresh lower-time target"
            state.update(status="rejected-over-budget", error=message)
            if on_update:
                on_update(state)
            raise RuntimeError(message)
        state["spp"] = estimate
        if on_update:
            on_update(state)
        if within_target:
            state.update(status="complete", spp=spp, timing_verified=True)
            if on_update:
                on_update(state)
            return state
        if estimate == spp:
            break
        spp = estimate
    # A last proportional forecast has not been measured. Verify exactly that
    # count with a disjoint timing seed; do not start measurements if it fails.
    remaining_seconds(args)
    state.update(status="verification-pending", spp=estimate)
    if on_update:
        on_update(state)
    record = run(case, variant, estimate, VERIFICATION_SEED, f"pilot-{case}-{variant}-verify")
    records.append(record["record"])
    milliseconds = record["gpu_ms"]
    if not math.isfinite(milliseconds) or milliseconds <= 0:
        raise RuntimeError("Final calibration GPU time must be finite and positive")
    verified = abs(milliseconds / args.target_gpu_ms - 1) <= args.time_tolerance
    state.update(status="complete" if verified else "uncalibrated", spp=estimate,
                 last_pilot_gpu_ms=milliseconds, timing_verified=verified,
                 verification_record=record["record"])
    if not verified:
        state["error"] = (f"Calibration for {case}/{variant} remains outside the timing tolerance "
                          f"at {estimate} spp ({milliseconds:g} GPU ms); no measurements were started")
    if on_update:
        on_update(state)
    if not verified:
        raise RuntimeError(state["error"])
    return state


def measure_error(image, reference, gpu_ms):
    values, target = np.asarray(image, dtype=np.float64), np.asarray(reference, dtype=np.float64)
    if values.shape != target.shape or values.ndim != 3 or values.shape[-1] != 3:
        raise RuntimeError("Candidate/reference dimensions differ or RGB layout is invalid")
    if not np.isfinite(values).all() or not np.isfinite(target).all():
        raise RuntimeError("Raw linear RGB must be finite")
    delta = values - target
    mse = float(np.mean(delta * delta, dtype=np.float64))
    return {"mean_rgb": values.mean(axis=(0, 1), dtype=np.float64).tolist(),
            "signed_mean_rgb": delta.mean(axis=(0, 1), dtype=np.float64).tolist(),
            "mse": mse, "gpu_error_product": mse * gpu_ms,
            "minimum_rgb_component": float(values.min()), "maximum_rgb_component": float(values.max()),
            "negative_rgb_component_count": int((values < 0).sum())}


def aggregate_measurements(rows, case=None):
    result = aggregate(rows)
    contracts = [row["sampling_contract"] for row in rows]
    if any(contract != contracts[0] for contract in contracts[1:]):
        raise RuntimeError("A fixed held-out scene changed its prepared strategy or cache allocation across seeds")
    result["sampling_contract"] = contracts[0]
    result["mean_rgb"] = np.mean([row["mean_rgb"] for row in rows], axis=0).tolist()
    result["records"] = [row["record"] for row in rows]
    result["startup_cost_records"] = [row["record"] for row in rows]
    if case in STRESS_CASES:
        result["mse_standard_error"] = None
        result["error_statistics_scope"] = STRESS_REASON
    else:
        result["error_statistics_scope"] = "Conditional on a fixed Monte Carlo reference; excludes reference uncertainty."
    return result


def compare_times(baseline, candidate, target_gpu_ms, tolerance):
    if [row["seed"] for row in baseline] != [row["seed"] for row in candidate]:
        raise ValueError("Time matching requires identical measurement seed order")
    before = float(np.mean([row["gpu_ms"] for row in baseline]))
    after = float(np.mean([row["gpu_ms"] for row in candidate]))
    ratio = after / before
    gate = lambda value: abs(value - 1) <= tolerance + 1e-12
    paired = [{"seed": a["seed"], "baseline_gpu_ms": a["gpu_ms"], "candidate_gpu_ms": b["gpu_ms"],
               "gpu_time_ratio": b["gpu_ms"] / a["gpu_ms"],
               "time_matched": gate(a["gpu_ms"] / target_gpu_ms) and gate(b["gpu_ms"] / target_gpu_ms)
                               and gate(b["gpu_ms"] / a["gpu_ms"])} for a, b in zip(baseline, candidate)]
    mean_match = gate(before / target_gpu_ms) and gate(after / target_gpu_ms) and gate(ratio)
    return {"gpu_time_ratio": ratio, "mean_time_matched": mean_match, "paired_seed_times": paired,
            "time_matched": mean_match and all(row["time_matched"] for row in paired)}


def compare_measurements(case, baseline, candidate, before_rows, after_rows, target_gpu_ms, tolerance):
    stress = case in STRESS_CASES
    return {**compare_times(before_rows, after_rows, target_gpu_ms, tolerance),
            "efficiency_comparison_allowed": not stress,
            "conclusion_scope": STRESS_REASON if stress else "Conditional Monte Carlo reference comparison, not proof of a gain.",
            "mse_ratio": candidate["mse"] / baseline["mse"] if not stress and baseline["mse"] else None,
            "gpu_error_product_ratio": candidate["gpu_error_product"] / baseline["gpu_error_product"]
                                       if not stress and baseline["gpu_error_product"] else None}


def reference_diagnostics(data):
    if data.get("case_role") == "internal-point-stress":
        # Four sampled blocks cannot establish a finite reference variance.
        data["reference_noise_fraction_of_mse"] = {variant: None for variant in data["measured"]}
        data["reference_warnings"] = [STRESS_REASON]
        return
    data["reference_noise_fraction_of_mse"] = {
        variant: data["reference_noise_mse"] / values["mse"] if values["mse"] else None
        for variant, values in data["measured"].items()}
    warnings = []
    if data["reference_spp"] < max(values["spp"] for values in data["measured"].values()):
        warnings.append("Each reference block has fewer spp than a calibrated candidate; inspect reference noise.")
    if any(value is not None and value >= .1 for value in data["reference_noise_fraction_of_mse"].values()):
        warnings.append("Estimated reference noise is at least 10% of a measured MSE; the reference limits comparison.")
    data["reference_warnings"] = warnings


def report(args, summary, records):
    write_json(args.output / "summary.json", summary)
    write_json(args.output / "records.json", records)
    lines = ["# Volume strategies and illumination guiding benchmark", "",
             f"Status: {summary['status']}.", "",
             f"Execution limits: {args.render_timeout_seconds:g} seconds per process, "
             f"{args.total_deadline_seconds:g} seconds per invocation, {args.max_calibrated_spp} maximum calibrated spp. "
             "Over-budget calibration stops explicitly; completed evidence stays available for resumption.", "",
             f"Fixed target: {args.target_gpu_ms:g} sampling GPU ms, {args.size} × {args.size}, depth {args.depth}; "
             f"{len(args.seeds)} measurement seeds. References: {len(args.reference_seeds)} independent "
             f"collision + phase blocks × {args.reference_spp} spp, averaged in CPU FP64.", "",
             "The lighting cache is a static unoccluded illumination proposal. It is not trained on these renders. "
             "Internal point-light cases are stress observations: no seed SE, relative error/efficiency ratios "
             "or reference-variance confidence are reported for them. References are Monte Carlo estimates, "
             "including exterior-point; they are not analytic pixel ground truth.", "",
             "All selected variants are specified before measurement; calibration uses timing alone and never selects "
             "a mode from test error. No universal winner or speedup is assumed.", "",
             "| Case | Variant | Effective direct / reason | Cache bytes | spp | Sampling GPU ms | Raw RGB MSE ± seed SE | MSE × GPU ms | Time matched |",
             "|---|---|---|---:|---:|---:|---:|---:|---|"]
    for case, data in summary["cases"].items():
        for variant, values in data.get("measured", {}).items():
            # Also suppress invalid conclusions if a historical summary is
            # rendered with this reporter; do not mutate its retained JSON.
            se = None if case in STRESS_CASES else values["mse_standard_error"]
            error = f" ± {se:.3g}" if se is not None else ""
            match = data.get("comparisons", {}).get(variant, {}).get("time_matched")
            contract = values["sampling_contract"]
            resolved = contract["volume_direct_sampling_effective"] + " / " + contract["volume_direct_sampling_reason"]
            lines.append(f"| {case} | {variant} | {resolved} | {contract['volume_direction_guide_bytes']} | "
                         f"{values['spp']} | {values['gpu_ms']:.3f} | "
                         f"{values['mse']:.6g}{error} | {values['gpu_error_product']:.6g} | "
                         f"{'stress / timing only' if case in STRESS_CASES else 'yes' if match else 'NO / pending'} |")
    lines += ["", "| Case | Variant / collision-phase | MSE ratio | GPU time ratio | Reference noise MSE |",
              "|---|---|---:|---:|---:|"]
    for case, data in summary["cases"].items():
        for variant, comparison in data.get("comparisons", {}).items():
            mse = f"{comparison['mse_ratio']:.5g}" if case not in STRESS_CASES and comparison["mse_ratio"] is not None else "n/a"
            lines.append(f"| {case} | {variant} | {mse} | {comparison['gpu_time_ratio']:.5g} | "
                         f"{data['reference_noise_mse']:.6g} |")
        for warning in data.get("reference_warnings", []):
            lines += ["", f"Reference diagnostic for {case}: {warning}"]
    lines += ["", "| Case | Variant | Renderer preparation CPU ms | Kernel compile CPU ms | Wall seconds |",
              "|---|---|---:|---:|---:|"]
    for case, data in summary["cases"].items():
        for variant, values in data.get("measured", {}).items():
            rows = [row for row in records if row.get("role") == "measurement" and
                    row["case"] == case and row["variant"] == variant]
            def startup_mean(key):
                samples = [row["startup_cost"].get(key) for row in rows]
                return f"{np.mean(samples):.3f}" if all(value is not None for value in samples) else "n/a"
            lines.append(f"| {case} | {variant} | {startup_mean('renderer_prepare_cpu_ms')} | "
                         f"{startup_mean('kernel_compile_cpu_ms')} | {values['wall_seconds']:.3f} |")
    lines += ["", f"Time matching requires mean times and every paired measurement seed to be within "
              f"±{args.time_tolerance:.0%} of the GPU target, and the candidate/baseline ratios within "
              f"±{args.time_tolerance:.0%} of one. Unmatched rows retain evidence but support no equal-time claim.", "",
              "MSE uses raw unclamped linear RGB, including signed finite values, with no exposure, clipping, "
              "denoising or resizing. The reference-noise estimate is the pixel/channel mean of the reference "
              "block variance (ddof=1) divided by block count. It is reported without subtracting it from MSE. "
              "For efficiency cases, seed standard errors are conditional on the fixed reference and exclude "
              "reference uncertainty. Stress reference-block dispersion is descriptive, not a noise bound.", "",
              "Sampling GPU cost sums all sampling submission timestamps, including counters and numerical-check "
              "overhead. Startup operations, compilation, loading and export are retained separately. Startup "
              "metrics overlap parent stages and must not be added to wall time. Native validation layers are "
              "disabled for timing; numerical and native-integrity failures invalidate a run. Power and thermal "
              "conditions are uncontrolled, and driver caches are not cleared.", "",
              f"Optional 1 spp tail probes use seeds {args.tail_seeds}, at most 32 independent images per variant. "
              "Their raw EXRs and absolute-RGB quantiles are retained separately in JSON; they neither enter "
              "time calibration nor provide a bound on rare tails. A finite test suite cannot establish unbiasedness.", "",
              "See inputs.json, provenance.json, source archives/diffs, calibration.json, records.json, "
              "reference-*-mean.npy and each run's image.exr/image.json/record.json/console.log for evidence. "
              "Each measurement record contains mean RGB, signed difference, MSE, GPU cost product and all counters."]
    if summary.get("failure"):
        lines += ["", "Incomplete execution: " + summary["failure"]["error"]]
    (args.output / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--renderer", type=Path, required=True)
    parser.add_argument("--reader", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="New or matching resumable subdirectory below out/")
    parser.add_argument("--backend", choices=("vulkan",), default="vulkan")
    parser.add_argument("--fixture", type=Path, help="Optional sowilo_volume_fixture executable")
    parser.add_argument("--density", type=Path, help="Existing density.vdb for the held-out heterogeneous scene")
    parser.add_argument("--cases", choices=CASES, nargs="+", default=list(CASES))
    parser.add_argument("--variants", choices=tuple(VARIANTS), nargs="+", default=list(VARIANTS),
                        help="Predeclared modes to calibrate and measure; must be unique and include collision-phase")
    parser.add_argument("--size", type=int, default=32)
    parser.add_argument("--depth", type=int, default=4)
    parser.add_argument("--target-gpu-ms", type=float, default=500)
    parser.add_argument("--pilot-spp", type=int, default=32)
    parser.add_argument("--reference-spp", type=int, default=65536)
    parser.add_argument("--render-timeout-seconds", type=float, default=DEFAULT_RENDER_TIMEOUT_SECONDS,
                        help="Per-render and auxiliary-process wall timeout, also capped by the remaining total budget")
    parser.add_argument("--max-calibrated-spp", type=int, default=DEFAULT_MAX_CALIBRATED_SPP,
                        help="Maximum pilot/calibrated candidate spp; over-budget estimates are rejected. "
                             "Reference spp is independently specified and remains bounded by process/total deadlines.")
    parser.add_argument("--total-deadline-seconds", type=float, default=DEFAULT_TOTAL_DEADLINE_SECONDS,
                        help="Total wall budget per execution, including preparation/provenance and image decoding; "
                             "resuming starts a fresh invocation budget with the same configured limits")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(MEASUREMENT_SEEDS))
    parser.add_argument("--reference-seeds", type=int, nargs="+", default=list(REFERENCE_SEEDS))
    parser.add_argument("--tail-seeds", type=int, nargs="*", default=[], help="Optional bounded independent 1 spp probes")
    parser.add_argument("--time-tolerance", type=float, default=.15)
    parser.add_argument("--prepare-only", action="store_true", help="Prepare scenes/config only; do not invoke the renderer")
    args = parser.parse_args(argv)
    for name in ("renderer", "reader", "output", "fixture", "density"):
        value = getattr(args, name)
        if value is not None:
            setattr(args, name, value.resolve())
    if not args.output.is_relative_to(ROOT / "out") or args.output == ROOT / "out":
        parser.error("--output must be a subdirectory of the repository's ignored out/ directory")
    if args.size < 1 or args.depth < 1 or not (1 <= args.pilot_spp <= MAX_SPP and 1 <= args.reference_spp <= MAX_SPP):
        parser.error("image size, sample counts and depth must be positive; spp must fit uint32")
    if not 1 <= args.max_calibrated_spp <= MAX_SPP or args.pilot_spp > args.max_calibrated_spp:
        parser.error("maximum calibrated spp must be in [1,uint32 max] and include the requested pilot spp")
    if any(not math.isfinite(value) or value <= 0 for value in
           (args.render_timeout_seconds, args.total_deadline_seconds)):
        parser.error("process timeout and total deadline must be positive finite seconds")
    if not math.isfinite(args.target_gpu_ms) or args.target_gpu_ms <= 0 or not 0 < args.time_tolerance <= .15:
        parser.error("GPU target must be positive and finite; tolerance must be in (0, .15]")
    all_seeds = args.seeds + args.reference_seeds + args.tail_seeds + list(PILOT_SEEDS) + [VERIFICATION_SEED]
    if len(set(all_seeds)) != len(all_seeds) or any(seed < 0 or seed >= 2**64 for seed in all_seeds):
        parser.error("measurement, reference, tail and pilot seeds must be distinct unsigned 64-bit values")
    if len(args.seeds) < 2 or len(args.reference_seeds) < 2 or len(args.tail_seeds) > 32:
        parser.error("at least two measurement/reference seeds are required; tail probes are limited to 32 seeds")
    if len(set(args.cases)) != len(args.cases):
        parser.error("cases must not be repeated")
    if len(set(args.variants)) != len(args.variants) or BASELINE not in args.variants:
        parser.error("variants must be unique and include the collision-phase baseline")
    if args.fixture and args.density:
        parser.error("choose either --fixture or --density")
    return args


def main(argv=None):
    args = parse_arguments(argv)
    config = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()
              if key != "prepare_only"}
    config.update(case_roles={case: case_role(case) for case in args.cases},
                  calibration_verification_seed=VERIFICATION_SEED,
                  variant_names=list(args.variants),
                  variants={name: {"direct_sampling": VARIANTS[name][0], "direction_guide": VARIANTS[name][1]}
                            for name in args.variants}, reference_variant=BASELINE,
                  benchmark_code_sha256={str(ROOT / "tools" / name): sha(ROOT / "tools" / name) for name in
                      ("benchmark_volume_guiding.py", "benchmark_volume_direct.py", "benchmark_transmittance.py", "compare_exr.py")})
    args.output.mkdir(parents=True, exist_ok=True)
    config_path = args.output / "config.json"
    if config_path.exists() and json.loads(config_path.read_text(encoding="utf-8")) != config:
        raise RuntimeError("Output configuration or benchmark code changed; use a fresh output directory")
    write_json(config_path, config)
    if args.prepare_only:
        prepare(args)
        print("Prepared held-out scenes at " + str(args.output / "scenes"))
        return
    started = time.monotonic()
    args._benchmark_deadline = started + args.total_deadline_seconds
    summary = {"status": "incomplete", "config": config, "cases": {},
               "execution_limits": execution_limits(args), "equal_time_comparisons_valid": False,
               "efficiency_case_names": [case for case in args.cases if case not in STRESS_CASES],
               "stress_case_names": [case for case in args.cases if case in STRESS_CASES],
               "efficiency_comparisons_valid": False}
    calibrations, records = {}, []
    report(args, summary, records)
    try:
        inputs = prepare(args)
        remaining_seconds(args)
        saved_provenance = provenance(
            args, config, capture_operation=lambda command, cwd=None: budgeted_capture(args, command, cwd),
            gpu_operation=lambda: budgeted_gpu_snapshot(args))
        remaining_seconds(args)
        run = lambda *values: render(args, saved_provenance, inputs, *values)
        for case in args.cases:
            data = summary["cases"][case] = {"case_role": case_role(case), "measured": {}, "comparisons": {}}
            calibrations[case] = {}
            recorded_pilots = set()
            for variant in args.variants:
                def publish_calibration(value):
                    calibrations[case][variant] = value
                    write_json(args.output / "calibration.json", calibrations)
                    for path in value["pilot_records"]:
                        if path not in recorded_pilots:
                            row = json.loads(Path(path).read_text(encoding="utf-8"))
                            row["role"] = "pilot"
                            write_json(Path(path), row)
                            records.append(row)
                            recorded_pilots.add(path)
                    report(args, summary, records)
                calibrate(args, run, case, variant, on_update=publish_calibration)
            reference_images, reference_records = [], []
            for seed in args.reference_seeds:
                label = f"reference-{case}-{seed}"
                row = run(case, BASELINE, args.reference_spp, seed, label)
                row["role"] = "reference"
                write_json(Path(row["record"]), row)
                records.append(row)
                reference_records.append(row["record"])
                reference_images.append(read_benchmark_image(args, args.output / label / "image.exr"))
            if any(image.shape != (args.size, args.size, 3) for image in reference_images):
                raise RuntimeError("Reference dimensions do not match the requested image size")
            reference, noise_mse = reference_statistics(reference_images)
            reference_path = args.output / f"reference-{case}-mean.npy"
            np.save(reference_path, reference, allow_pickle=False)
            data.update(reference_noise_mse=noise_mse, reference_variant=BASELINE,
                        reference_spp=args.reference_spp, reference_block_count=len(reference_images),
                        reference_noise_method="mean_over_pixels_and_RGB(sample_variance_across_blocks_ddof1) / block_count",
                        reference_kind="monte-carlo-image-average-not-analytic-pixel-truth",
                        reference_noise_interpretation="descriptive-block-dispersion-only" if case in STRESS_CASES
                                                       else "finite-block-variance-estimate",
                        reference_mean_dtype="float64", reference_records=reference_records,
                        reference_mean_rgb=reference.mean(axis=(0, 1)).tolist(),
                        reference_mean_path=str(reference_path), reference_mean_sha256=sha(reference_path))
            measured = {variant: [] for variant in args.variants}
            variants = tuple(args.variants)
            for index, seed in enumerate(args.seeds):
                order = variants[index % len(variants):] + variants[:index % len(variants)]
                for variant in order:
                    label = f"measure-{case}-{variant}-{seed}"
                    row = run(case, variant, calibrations[case][variant]["spp"], seed, label)
                    image = read_benchmark_image(args, args.output / label / "image.exr")
                    row.update(measure_error(image, reference, row["gpu_ms"]), role="measurement")
                    write_json(Path(row["record"]), row)
                    records.append(row)
                    measured[variant].append(row)
                    data["measured"][variant] = aggregate_measurements(measured[variant], case)
                baseline = data["measured"][BASELINE]
                for variant in variants:
                    candidate = data["measured"][variant]
                    data["comparisons"][variant] = compare_measurements(
                        case, baseline, candidate, measured[BASELINE], measured[variant],
                        args.target_gpu_ms, args.time_tolerance)
                reference_diagnostics(data)
                report(args, summary, records)
            data["tail_probes"] = {}
            tail_images, tail_records = {variant: [] for variant in variants}, {variant: [] for variant in variants}
            for index, seed in enumerate(args.tail_seeds):
                order = variants[index % len(variants):] + variants[:index % len(variants)]
                for variant in order:
                    label = f"tail-{case}-{variant}-{seed}"
                    row = run(case, variant, 1, seed, label)
                    image = read_benchmark_image(args, args.output / label / "image.exr")
                    if image.shape != (args.size, args.size, 3):
                        raise RuntimeError("Tail probe dimensions differ")
                    row.update(role="tail_probe", tail_statistics=tail_statistics([image]))
                    write_json(Path(row["record"]), row)
                    records.append(row)
                    tail_images[variant].append(image)
                    tail_records[variant].append(row)
                    data["tail_probes"][variant] = {
                        **tail_statistics(tail_images[variant]), "spp": 1,
                        "seeds": [row["seed"] for row in tail_records[variant]],
                        "records": [row["record"] for row in tail_records[variant]],
                        "gpu_ms_total": sum(row["gpu_ms"] for row in tail_records[variant])}
                report(args, summary, records)
        remaining_seconds(args)
        summary["status"] = "complete"
        summary["equal_time_comparisons_valid"] = all(comparison["time_matched"]
            for data in summary["cases"].values() for comparison in data["comparisons"].values())
        summary["efficiency_comparisons_valid"] = bool(summary["efficiency_case_names"]) and all(
            comparison["time_matched"] for case in summary["efficiency_case_names"]
            for comparison in summary["cases"][case]["comparisons"].values())
        report(args, summary, records)
    except Exception as error:
        summary["status"] = "incomplete"
        summary["equal_time_comparisons_valid"] = False
        summary["efficiency_comparisons_valid"] = False
        summary["failure"] = {"error_type": type(error).__name__, "error": str(error),
                              "utc": datetime.now(timezone.utc).isoformat()}
        raise
    finally:
        summary["invocation_wall_seconds"] = max(0., time.monotonic() - started)
        report(args, summary, records)


if __name__ == "__main__":
    main()
