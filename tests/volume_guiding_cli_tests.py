"""Bounded native CLI contracts for auto direct sampling and lighting-cache.

Usage: volume_guiding_cli_tests.py BINARY BACKEND [--preview]
       [--output-directory DIRECTORY | --output-root DIRECTORY]

An output root retains a fresh child directory per run, including failed runs.

All renders run sequentially at 24x24, 4 spp, depth 4. There are 16 renders,
or 18 with preview, with a 180-second process and 1700-second total deadline.
No renderer launches when importing this module. These are correctness checks,
not an error comparison or evidence that a sampling mode is universally faster.
"""
import argparse
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import struct
import subprocess
import tempfile
import time

from volume_coefficient_cli_tests import AOVS, NATIVE_ERRORS, check, digest, read_images, write_json

SIZE, SPP, DEPTH, SEED = 24, 4, 4, 431
PROCESS_SECONDS, TOTAL_SECONDS, MAX_RENDERS = 180, 1700, 18
CACHE_BYTES = (4 + 8**3) * 16


def write_environment(path):
    width, height = 32, 16
    pixels = []
    for row in range(height):
        v = 1 - (row + .5) / height  # PFM rows are bottom-up.
        for column in range(width):
            u = (column + .5) / width
            patch = math.exp(-.5 * (((u - .27) / .045)**2 + ((v - .38) / .08)**2))
            pixels.extend((.025 + 40 * patch, .035 + 18 * patch, .05 + 7 * patch))
    path.write_bytes(f"PF\n{width} {height}\n-1.0\n".encode("ascii") +
                     struct.pack("<" + "f" * len(pixels), *pixels))


def scene_suite(environment):
    base = {
        "format": "sowilo.scene", "integrator": {"type": "path"},
        "camera": {"type": "pinhole", "origin": [.1, .05, -4], "target": [0, .1, 1.3], "fov": 30},
        "film": {"resolution": [SIZE, SIZE], "filter": {"type": "box", "radius": .5}},
        "volume_materials": [
            {"id": "warm-medium", "extinction": [.09, .14, .11], "albedo": [.82, .35, .12],
             "phase": {"type": "dual_hg", "g1": .7, "g2": -.25, "weight": .6}},
            {"id": "cool-medium", "extinction": [.08, .1, .07], "albedo": [.18, .48, .9],
             "phase": {"type": "dual_hg", "g1": .25, "g2": -.6, "weight": .35}},
        ],
        "media": [
            {"id": "warm", "type": "homogeneous", "material": "warm-medium"},
            {"id": "cool", "type": "homogeneous", "material": "cool-medium"},
            {"id": "source", "type": "homogeneous", "sigma_a": [0, 0, 0], "sigma_s": [0, 0, 0],
             "emission": [.006, .01, .02]},
        ],
        "volumes": [
            {"id": "warm-region", "medium": "warm", "min": [-1, -1, 0], "max": [1, 1, 3]},
            {"id": "cool-region", "medium": "cool", "min": [-.8, -.9, .4], "max": [.9, .8, 2.6]},
            {"id": "source-region", "medium": "source", "min": [-.3, -.4, .8], "max": [.35, .3, 1.8]},
        ],
        "surfaces": [], "area_emitters": [], "geometry": [], "instances": [],
        "lights": [{"id": "point", "type": "point", "position": [.6, .7, 1.2], "intensity": [8, 4, 2]}],
    }
    area = copy.deepcopy(base)
    area["lights"] = []
    area["surfaces"] = [{"id": "black", "type": "matte", "color": [0, 0, 0]}]
    area["area_emitters"] = [{"id": "area", "type": "area", "radiance": [6, 9, 3], "double_sided": True}]
    area["geometry"] = [{"id": "area", "type": "quad", "p0": [-1.4, 1.7, -.2],
                          "p1": [1.4, 1.7, -.2], "p2": [1.4, 1.7, 2.8], "p3": [-1.4, 1.7, 2.8]}]
    area["instances"] = [{"id": "area", "geometry": "area", "surface": "black", "area_emitter": "area"}]
    bright_environment = copy.deepcopy(base)
    bright_environment["lights"] = []
    bright_environment["environment"] = {"type": "image", "filename": environment.as_posix(), "projection": "latlong"}
    return {"point": base, "area": area, "bright-environment": bright_environment}


def execute(command, deadline, directory, name):
    remaining = deadline - time.monotonic()
    check(remaining > 0, "guiding CLI verification exceeded its total deadline")
    command = [str(value) for value in command]
    timeout = min(PROCESS_SECONDS, remaining)
    write_json(directory / f"{name}.request.json", {"command": command, "timeout_seconds": timeout})
    try:
        result = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", errors="replace",
                                timeout=timeout, env=dict(os.environ, SOWILO_NO_PROGRESS="1"))
    except subprocess.TimeoutExpired as error:
        for suffix, value in (("stdout", error.stdout), ("stderr", error.stderr)):
            if value is not None:
                text = value.decode("utf-8", "replace") if isinstance(value, bytes) else value
                (directory / f"{name}.{suffix}.log").write_text(text, encoding="utf-8")
        write_json(directory / f"{name}.error.json", {"command": command, "error": str(error)})
        raise AssertionError("guiding CLI process exceeded its bounded deadline: " + name) from error
    (directory / f"{name}.stdout.log").write_text(result.stdout, encoding="utf-8")
    (directory / f"{name}.stderr.log").write_text(result.stderr, encoding="utf-8")
    check(result.returncode == 0 and not NATIVE_ERRORS.search(result.stdout + result.stderr),
          f"{name} failed native verification:\n{result.stdout}{result.stderr}")


def validate_submissions(record):
    check(record["spp"] == record["submitted_spp"] == record["requested_spp"] == SPP,
          "CLI did not publish the requested sample count")
    check(record["width"] == record["height"] == SIZE and record["depth"] == DEPTH,
          "CLI ignored bounded resolution or depth")
    check(record["numerics"]["failed_pixels"] == 0 and not record["cancelled"],
          "CLI numerical validation failed or rendering was cancelled")
    check(record["film"] == "exr" and record["scene_film"]["max_component"] is None,
          "guiding correctness output must remain an unclamped linear EXR")
    submissions = record["timing"]["submissions"]
    check(bool(submissions) and submissions[0]["sample_count"] == 1, "first-image scheduling contract changed")
    completed, gpu_ms, cpu_ms, gpu_available = 0, 0., 0., True
    for submission in submissions:
        check(submission["first_sample"] == completed and submission["sample_count"] > 0,
              "submission intervals are not contiguous")
        completed += submission["sample_count"]
        check(submission["completed_spp"] == completed, "submission publication count is inconsistent")
        cpu = submission["cpu_ms"]
        check(math.isfinite(cpu) and cpu >= 0, "invalid submission CPU timing")
        cpu_ms += cpu
        gpu = submission["gpu_ms"]
        if gpu is None:
            gpu_available = False
        else:
            check(math.isfinite(gpu) and gpu >= 0, "invalid submission GPU timing")
            gpu_ms += gpu
    check(completed == SPP, "submissions do not cover the final Film")
    compile_ms = record["timing"]["kernel_compile_cpu_ms"]
    check(math.isfinite(compile_ms) and compile_ms >= 0, "invalid kernel compilation timing")
    return gpu_ms if gpu_available else None, cpu_ms, compile_ms


def validate_upload(record, cache):
    counts = record["timing"]["startup"]["counts"]
    check(counts["volume_regions"] == 3, "guiding added regions or omitted the independent zero-extinction source")
    check(counts["volume_field_program_bytes"] > 0 and counts["volume_cell_bytes"] > 0,
          "dual-HG material and tracking tables were not uploaded")
    check(counts["volume_asset_bytes"] == 0, "homogeneous fixture unexpectedly uploaded grid assets")
    check(record["volume_direction_guide_enabled"] is cache, "actual cache enabled metadata differs from its request")
    expected_bytes = CACHE_BYTES if cache else 0
    if cache:
        check(counts["volume_direction_guide_enabled"] == 1 and counts["volume_direction_guide_bytes"] == CACHE_BYTES,
              "lighting cache did not upload its actual 8x8x8 affine table")
    else:
        check(("volume_direction_guide_enabled" not in counts or counts["volume_direction_guide_enabled"] == 0) and
              ("volume_direction_guide_bytes" not in counts or counts["volume_direction_guide_bytes"] == 0),
              "phase default unexpectedly prepared a lighting cache")
    check(counts["volume_resource_count"] == (8 if cache else 7), "compact resource count must include one cache buffer")
    physical_bytes = sum(counts[key] for key in
                         ("volume_table_bytes", "volume_aggregate_bytes", "volume_emitter_aggregate_bytes"))
    check(physical_bytes > 0 and counts["volume_gpu_bytes"] == physical_bytes + expected_bytes,
          "reported GPU bytes do not match actual physical tables plus cache allocation")
    for key, value in counts.items():
        if key.startswith("volume_"):
            check(type(value) is int and value >= 0, "invalid actual volume startup counter: " + key)
    return counts


def verify(options, directory):
    directory.mkdir(parents=True, exist_ok=True)
    stale = sorted(directory.glob("guiding-*"))
    check(not stale and not (directory / "volume-guiding-costs.json").exists(),
          "guiding CLI output directory contains prior artifacts; use a fresh --output-directory")
    deadline = time.monotonic() + TOTAL_SECONDS
    environment = directory / "guiding-bright-environment.pfm"
    write_environment(environment)
    scenes = scene_suite(environment)
    scene_paths = {}
    for case, document in scenes.items():
        path = directory / f"guiding-{case}.scene.json"
        write_json(path, document)
        scene_paths[case] = path
    source_files = (Path(__file__).resolve(), Path(__file__).with_name("volume_coefficient_cli_tests.py").resolve())
    binary_files = (options.binary, *sorted(options.binary.parent.glob("*.dll")),
                    *sorted(options.binary.parent.glob("*.dylib")))
    locked_files = {str(path): digest(path) for path in (*binary_files, environment, *scene_paths.values(), *source_files)}
    summary = {
        "format": "sowilo.volume-guiding-cli-costs", "verification": "running",
        "backend": options.backend, "resolution": [SIZE, SIZE], "spp": SPP, "depth": DEPTH, "seed": SEED,
        "deadlines_seconds": {"per_process": PROCESS_SECONDS, "total": TOTAL_SECONDS},
        "max_render_count": MAX_RENDERS, "preview_requested": options.preview,
        "binary_sha256": {str(path): locked_files[str(path)] for path in binary_files},
        "input_sha256": {str(path): locked_files[str(path)] for path in (environment, *scene_paths.values())},
        "source_sha256": {str(path): locked_files[str(path)] for path in source_files},
        "validation_environment": {key: os.environ.get(key) for key in
                                    ("RUNES_VULKAN_VALIDATION", "VK_LAYER_VALIDATE_SYNC")},
        "records": [], "exact_comparisons": [],
        "timing_scope": "bounded correctness renders; preparation and compilation recorded separately; no speedup claim",
        "guide_scope": "static unoccluded illumination proposal; no image-error training or measured mode selection",
        "urm_replay_observation": "actual functional URM cache outputs and counters; scratch retries use separate native tests",
    }
    summary_path = directory / "volume-guiding-costs.json"
    write_json(summary_path, summary)

    def verify_provenance():
        for path, expected in locked_files.items():
            check(digest(path) == expected, "input/executable/source changed during verification: " + path)

    def render(label, case="point", direct="collision", effective=None, guide="phase", sampling="collision",
               transmittance="rrt", counted=False, preview=False, default_options=False):
        check(len(summary["records"]) < MAX_RENDERS, "guiding CLI render budget exceeded")
        verify_provenance()
        expected_effective = effective if effective is not None else direct
        name = "guiding-" + label
        arguments = [options.binary, scene_paths[case], "--backend", options.backend, "--size", SIZE, SIZE,
                     "--spp", SPP, "--depth", DEPTH, "--seed", SEED, "--film", "exr", "--path", directory,
                     "--out", name, "--log", directory / f"{name}.renderer.log", "--time"]
        if not default_options:
            arguments.extend(("--volume-direct-sampling", direct, "--volume-direction-guide", guide,
                              "--volume-sampling", sampling, "--transmittance", transmittance))
        if counted:
            arguments.extend(("--volume-statistics", "--aov", ",".join(AOVS)))
        if preview:
            arguments.append("--preview")
        started = time.monotonic()
        execute(arguments, deadline, directory, name)
        wall_ms = (time.monotonic() - started) * 1000
        verify_provenance()
        renderer_log = directory / f"{name}.renderer.log"
        check(not NATIVE_ERRORS.search(renderer_log.read_text(encoding="utf-8")), "native error in renderer log")
        metadata_path = directory / f"{name}.json"
        record = json.loads(metadata_path.read_text(encoding="utf-8"))
        gpu_ms, cpu_ms, compile_ms = validate_submissions(record)
        expected = {"backend": options.backend, "seed": SEED, "volume_direct_sampling": direct,
                    "volume_direct_sampling_requested": direct, "volume_direct_sampling_effective": expected_effective,
                    "volume_direction_guide": guide, "volume_sampling": sampling, "transmittance": transmittance,
                    "preview": preview}
        check(all(record[key] == value for key, value in expected.items()), "requested/effective estimator metadata mismatch")
        reason = record["volume_direct_sampling_reason"]
        if direct == "auto":
            check(reason == "auto-no-validated-policy", "auto silently re-enabled an unvalidated policy")
            check(record["volume_direct_sampling_optical_depth_bound"] is None,
                  "auto fallback must not report an unevaluated optical-depth estimate")
        else:
            check(reason == "explicit-" + direct, "explicit direct sampling request was not preserved")
        counts = validate_upload(record, guide == "lighting-cache")
        check(record["volume_direction_guide_angular_enabled"] == (guide == "lighting-cache" and case != "point"),
              "angular proposal must bypass delta-only illumination and activate for the area/environment fixtures")
        if counted:
            check(set(record["aov"]) == set(AOVS), "requested AOVs were not exported")
            statistics = record["volume_statistics"]
            check(statistics["coefficient_queries"] > 0 and statistics["intervals"] > 0,
                  "statistics do not demonstrate actual volume transport")
            check(all(type(value) in (int, float) and math.isfinite(value) and value >= 0
                      for value in statistics.values()), "invalid published volume statistics")
        if preview:
            check(record["displayed_spp"] == SPP, "preview did not publish the final Film")
        images = read_images(directory, name, counted)
        log_paths = [directory / f"{name}.{kind}.log" for kind in ("stdout", "stderr", "renderer")]
        summary["records"].append({
            "name": name, "scene_case": case, **expected, "spp": SPP, "device": record["device"],
            "direct_sampling_reason": reason, "cache_enabled": record["volume_direction_guide_enabled"],
            "sampling_gpu_ms": gpu_ms, "sampling_cpu_ms": cpu_ms, "kernel_compile_cpu_ms": compile_ms,
            "wall_ms": wall_ms, "startup": record["timing"]["startup"],
            "preparation_phases_cpu_ms": record["timing"]["preparation_phases_cpu_ms"],
            "upload_bytes": {key: value for key, value in counts.items() if key.endswith("_bytes")},
            "volume_resource_count": counts["volume_resource_count"],
            "volume_statistics": record.get("volume_statistics"), "aov": list(record.get("aov", [])),
            "sowilo": record["sowilo"], "runes": record["runes"],
            "metadata_path": str(metadata_path), "metadata_sha256": digest(metadata_path),
            "native_log_sha256": {str(path): digest(path) for path in log_paths},
            "raw_exr_sha256": {key: hashlib.sha256(value).hexdigest() for key, value in images.items()},
        })
        write_json(summary_path, summary)
        return images, record, name

    def same(first, second, label, all_images=False, statistics=False):
        check(first[0] == second[0] if all_images else first[0]["beauty"] == second[0]["beauty"],
              label + ": exact linear EXR output changed")
        if statistics:
            check(first[1]["volume_statistics"] == second[1]["volume_statistics"], label + ": counters changed")
        summary["exact_comparisons"].append({"name": label, "first": first[2], "second": second[2],
                                              "scope": "beauty and all AOVs" if all_images else "beauty",
                                              "statistics_compared": statistics})
        write_json(summary_path, summary)

    try:
        default = render("default", default_options=True)
        same(default, render("explicit-collision-phase"), "default collision plus phase")
        point_auto = render("point-auto-phase", direct="auto", effective="collision")
        same(point_auto, default, "auto retains baseline collision")
        render("point-mis-phase", direct="distance-equiangular-mis")
        cache_plain = render("collision-cache", guide="lighting-cache")
        same(default, cache_plain, "delta-only lighting does not perturb the angular proposal")
        cache_counted = render("collision-cache-counted-aov", guide="lighting-cache", counted=True)
        same(cache_plain, cache_counted, "cache statistics and AOV isolation")
        if options.preview:
            cache_preview = render("collision-cache-preview", guide="lighting-cache", counted=True, preview=True)
            same(cache_counted, cache_preview, "cache preview publication", all_images=True, statistics=True)
        point_auto_cache = render("point-auto-cache", direct="auto", effective="collision",
                                  guide="lighting-cache")
        same(point_auto_cache, cache_plain, "auto retains baseline collision with cache")
        render("point-mis-cache", direct="distance-equiangular-mis", guide="lighting-cache")
        functional = render("functional-cache", guide="lighting-cache", sampling="functional")
        functional_counted = render("functional-cache-counted-aov", guide="lighting-cache", sampling="functional",
                                    counted=True)
        same(functional, functional_counted, "functional cache statistics and AOV isolation")
        urm = render("functional-urm-cache", guide="lighting-cache", sampling="functional", transmittance="urm")
        urm_counted = render("functional-urm-cache-counted-aov", guide="lighting-cache", sampling="functional",
                             transmittance="urm", counted=True)
        same(urm, urm_counted, "functional URM cache statistics and AOV isolation")
        if options.preview:
            urm_preview = render("functional-urm-cache-preview", guide="lighting-cache", sampling="functional",
                                 transmittance="urm", counted=True, preview=True)
            same(urm_counted, urm_preview, "functional URM cache preview replay", all_images=True, statistics=True)
        for case in ("area", "bright-environment"):
            automatic = render(case + "-auto-cache", case=case, direct="auto", effective="collision",
                               guide="lighting-cache")
            collision = render(case + "-collision-cache", case=case, guide="lighting-cache")
            same(automatic, collision, case + " auto falls back to collision with cache")
        check(len(summary["records"]) == (18 if options.preview else 16), "bounded render matrix changed")
        verify_provenance()
        check(time.monotonic() < deadline, "guiding CLI verification exceeded its total deadline")
        summary["functional_urm_cache_verified"] = True
        summary["preview_verified"] = options.preview
        summary["verification"] = "passed"
    except Exception as error:
        summary["verification"] = "failed"
        summary["error"] = str(error)
        write_json(summary_path, summary)
        print("guiding_costs=" + json.dumps(summary, separators=(",", ":"), allow_nan=False))
        raise
    write_json(summary_path, summary)
    print("guiding_costs=" + json.dumps(summary, separators=(",", ":"), allow_nan=False))
    print(f"{options.backend}: requested/effective direct strategies, actual cache allocation, dual HG/RGB overlap/source, "
          f"functional/URM cache output, statistics/AOV and requested preview contracts passed; costs: {summary_path}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("backend", choices=("vulkan", "metal", "cpu"))
    parser.add_argument("--preview", action="store_true")
    output = parser.add_mutually_exclusive_group()
    output.add_argument("--output-directory", type=Path)
    output.add_argument("--output-root", type=Path,
                        help="retain each invocation in a fresh child directory")
    options = parser.parse_args(argv)
    options.binary = options.binary.resolve()
    if options.output_root:
        root = options.output_root.resolve()
        root.mkdir(parents=True, exist_ok=True)
        directory = Path(tempfile.mkdtemp(prefix="run-", dir=root))
        print(f"CLI evidence directory: {directory}", flush=True)
        verify(options, directory)
    elif options.output_directory:
        verify(options, options.output_directory.resolve())
    else:
        with tempfile.TemporaryDirectory(prefix="sowilo-volume-guiding-cli-") as directory:
            verify(options, Path(directory))


if __name__ == "__main__":
    main()
