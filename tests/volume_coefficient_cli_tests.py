"""Native CLI contracts for independent spatial extinction and dual HG materials.

Usage: volume_coefficient_cli_tests.py BINARY FIXTURE EXTINCTION_SCENE PHASE_SCENE BACKEND
       [--preview] [--output-directory DIRECTORY] [--render-timeout-seconds SECONDS]
       [--fixture-timeout-seconds SECONDS] [--scene-margin-seconds SECONDS] [--total-margin-seconds SECONDS]

Renders run serially at 24x24, 4 spp. Each of two scenes retains all four modes
and its shared-asset placement comparison: 13 renders with preview, 9 without.
Scene and total deadlines derive from this fixed call count and explicit process
limits. Costs describe small correctness renders; they do not establish a speedup.
Importing this file does not launch the renderer.
"""
import argparse
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import tempfile
import time

SIZE, SPP, DEPTH, SEED = 24, 4, 3, 128
RENDER_SECONDS, FIXTURE_SECONDS, SCENE_MARGIN_SECONDS, TOTAL_MARGIN_SECONDS = 120, 60, 60, 60
AOVS = ("shadow", "ng", "ns", "ns-raw")
NATIVE_ERRORS = re.compile(
    r"Vulkan validation error:|SYNC-HAZARD|Shader Validation.*[Ee]rror|"
    r"AGX:.*[Ee]rror|\bvalidate\w*:.*failed assertion|VK_ERROR_[A-Z_]+|"
    r"\bdevice(?: was)? lost\b|\bGPU (?:fault|crash)\b", re.IGNORECASE)


def check(condition, message):
    if not condition:
        raise AssertionError(message)


def digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def positive_seconds(value):
    seconds = float(value)
    if not math.isfinite(seconds) or seconds <= 0:
        raise argparse.ArgumentTypeError("timeout seconds must be finite and positive")
    return seconds


def verification_budget(options):
    renders_per_scene = 4 * (3 if options.preview else 2) + 1
    scene_seconds = renders_per_scene * options.render_timeout_seconds + options.scene_margin_seconds
    total_seconds = 2 * scene_seconds + options.fixture_timeout_seconds + options.total_margin_seconds
    check(math.isfinite(scene_seconds) and math.isfinite(total_seconds), "coefficient CLI deadline arithmetic overflow")
    return renders_per_scene, scene_seconds, total_seconds


def process_event(name, event, **values):
    print("coefficient_process=" + json.dumps({"name": name, "event": event, **values},
          separators=(",", ":"), allow_nan=False), flush=True)


def captured_text(value):
    return value.decode("utf-8", errors="replace") if isinstance(value, bytes) else value or ""


def execute(arguments, deadline, directory, name, maximum_seconds=120):
    remaining = deadline - time.monotonic()
    check(remaining > 0, "coefficient CLI verification exceeded its bounded deadline")
    command = [str(value) for value in arguments]
    timeout_seconds = min(maximum_seconds, remaining)
    write_json(directory / f"{name}.request.json", {"command": command, "timeout_seconds": timeout_seconds,
               "maximum_process_seconds": maximum_seconds, "deadline_remaining_seconds": remaining})
    process_event(name, "started", timeout_seconds=timeout_seconds)
    started = time.monotonic()
    try:
        result = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", errors="replace",
                                timeout=timeout_seconds,
                                env=dict(os.environ, SOWILO_NO_PROGRESS="1"))
    except subprocess.TimeoutExpired as error:
        wall_ms = (time.monotonic() - started) * 1000
        (directory / f"{name}.stdout.log").write_text(captured_text(error.stdout), encoding="utf-8")
        (directory / f"{name}.stderr.log").write_text(captured_text(error.stderr), encoding="utf-8")
        write_json(directory / f"{name}.error.json", {"command": command, "error": str(error),
                   "timeout_seconds": timeout_seconds, "wall_ms": wall_ms,
                   "partial_stdout": str(directory / f"{name}.stdout.log"),
                   "partial_stderr": str(directory / f"{name}.stderr.log")})
        process_event(name, "timeout", timeout_seconds=timeout_seconds, wall_ms=wall_ms)
        raise AssertionError("coefficient CLI process exceeded its bounded deadline: " + name) from error
    (directory / f"{name}.stdout.log").write_text(result.stdout, encoding="utf-8")
    (directory / f"{name}.stderr.log").write_text(result.stderr, encoding="utf-8")
    process_event(name, "completed", returncode=result.returncode, wall_ms=(time.monotonic() - started) * 1000)
    check(result.returncode == 0 and not NATIVE_ERRORS.search(result.stdout + result.stderr),
          f"{name} failed native verification:\n{result.stdout}{result.stderr}")
    return result


def rewrite_document(source, density, attributes, expected_kind, expected_phase):
    document = json.loads(source.read_text(encoding="utf-8"))
    check(len(document["media"]) == 1, "coefficient example must contain exactly one medium")
    medium = document["media"][0]
    check(medium["type"] == expected_kind, "coefficient example has the wrong medium kind")
    if expected_kind == "grid":
        medium["filename"] = density.as_posix()
        medium["grid"] = "density"
    else:
        # Independent attribute fields do not turn a homogeneous support into
        # a density grid. Do not add even an unused density filename here.
        check("filename" not in medium and "grid" not in medium,
              "homogeneous independent-extinction example unexpectedly references a density file")
    materials = {item["id"]: item for item in document["volume_materials"]}
    material = materials[medium["material"]]
    check(material["phase"]["type"] == expected_phase, "coefficient example has the wrong phase model")
    check(isinstance(material["extinction"], str), "coefficient example must use an independent extinction field")
    attribute_count = 0
    for field in document["volume_fields"]:
        if field["type"] == "grid":
            check(field["grid"] in ("height", "direction"), "fixture cannot supply this attribute grid")
            field["filename"] = attributes.as_posix()
            attribute_count += 1
    check(attribute_count > 0, "coefficient example has no spatial attribute grids")
    check(len(document["volumes"]) == 1, "coefficient example must start with one physical region")
    return document


def validate_upload(counts, expected_kind, expected_regions):
    check(counts["volume_regions"] == expected_regions, "material fields created extra physical regions")
    if "volume_asset_bytes" in counts:
        # Compact tables pool density and attribute NanoVDB words together.
        # Field programs, control cells, metadata and aggregates are separate.
        check(counts["volume_asset_bytes"] > 0 and counts["volume_field_program_bytes"] > 0,
              "compact coefficient upload is missing field assets or material programs")
        check(counts["volume_cell_bytes"] > 0, "compact coefficient upload has no tracking cells")
        return "compact", {"volume_asset_bytes": counts["volume_asset_bytes"]}
    check(counts["volume_field_bytes"] > 0, "spatial coefficient fields were not uploaded")
    density_bytes = counts["volume_density_bytes"]
    if expected_kind == "homogeneous":
        check(density_bytes == 0, "independent extinction incorrectly uploaded a density grid")
    else:
        check(density_bytes > 0 and counts["volume_majorant_bytes"] > 0,
              "grid coefficient example did not upload density and tracking bounds")
    return "legacy", {"volume_density_bytes": density_bytes, "volume_field_bytes": counts["volume_field_bytes"]}


def validate_submissions(record):
    check(record["spp"] == record["submitted_spp"] == record["requested_spp"] == SPP,
          "CLI did not publish the requested sample count")
    check(record["numerics"]["failed_pixels"] == 0 and not record["cancelled"],
          "CLI numerical validation failed or rendering was cancelled")
    check(record["width"] == record["height"] == SIZE and record["depth"] == DEPTH,
          "CLI ignored bounded image/depth settings")
    check(record["film"] == "exr" and record["scene_film"]["max_component"] is None,
          "CLI correctness output must be an unclamped linear EXR")
    submissions = record["timing"]["submissions"]
    check(bool(submissions) and submissions[0]["sample_count"] == 1, "first-image scheduling contract changed")
    completed, gpu_ms, cpu_ms, gpu_available = 0, 0., 0., True
    for submission in submissions:
        check(submission["first_sample"] == completed and submission["sample_count"] > 0,
              "submission sample intervals are not contiguous")
        completed += submission["sample_count"]
        check(submission["completed_spp"] == completed, "submission publication count is inconsistent")
        cpu = submission["cpu_ms"]
        check(math.isfinite(cpu) and cpu >= 0, "invalid CPU submission timing")
        cpu_ms += cpu
        gpu = submission["gpu_ms"]
        if gpu is None:
            gpu_available = False
        else:
            check(math.isfinite(gpu) and gpu >= 0, "invalid GPU submission timing")
            gpu_ms += gpu
    check(completed == SPP, "submission samples do not cover the final Film")
    compile_ms = record["timing"]["kernel_compile_cpu_ms"]
    check(math.isfinite(compile_ms) and compile_ms >= 0, "invalid kernel compilation timing")
    return gpu_ms if gpu_available else None, cpu_ms, compile_ms


def read_images(directory, name, aovs=False):
    images = {}
    for label, suffix in (("beauty", ""), *((aov, "_" + aov) for aov in AOVS if aovs)):
        path = directory / f"{name}{suffix}.exr"
        data = path.read_bytes()
        check(len(data) > 64 and data[:4] == b"\x76\x2f\x31\x01", "missing or invalid actual EXR output: " + str(path))
        images[label] = data
    return images


def verify(options, directory):
    directory.mkdir(parents=True, exist_ok=True)
    renders_per_scene, scene_seconds, total_seconds = verification_budget(options)
    verification_started = time.monotonic()
    total_deadline = verification_started + total_seconds
    binary, fixture = options.binary, options.fixture
    sources = {"spatial-extinction": options.extinction_scene, "dual-hg-smoke": options.phase_scene}
    summary = {
        "format": "sowilo.volume-coefficient-cli-costs", "format_version": 1, "verification": "running",
        "backend": options.backend, "resolution": [SIZE, SIZE], "spp": SPP, "depth": DEPTH, "seed": SEED,
        "deadlines_seconds": {"per_scene": scene_seconds, "total": total_seconds,
            "per_process": options.render_timeout_seconds, "fixture": options.fixture_timeout_seconds,
            "scene_margin": options.scene_margin_seconds, "total_margin": options.total_margin_seconds},
        "deadline_derivation": {"scene_count": 2, "modes_per_scene": 4,
            "renders_per_mode": 3 if options.preview else 2, "shared_asset_renders_per_scene": 1,
            "renders_per_scene": renders_per_scene, "total_renders": 2 * renders_per_scene,
            "scene": "renders_per_scene * per_process + scene_margin",
            "total": "scene_count * per_scene + fixture + total_margin"},
        "verification_script_sha256": digest(Path(__file__)), "preview_requested": options.preview,
        "validation_environment": {key: os.environ.get(key) for key in
            ("RUNES_VULKAN_VALIDATION", "VK_LAYER_VALIDATE_SYNC", "MTL_DEBUG_LAYER", "MTL_SHADER_VALIDATION")},
        "source_sha256": {str(path): digest(path) for path in sources.values()},
        "binary_sha256": {str(path): digest(path) for path in (binary, fixture)},
        "records": [], "scenes": {},
        "timing_scope": "small correctness renders; timings are diagnostic and make no speedup claim",
        "sharing_scope": "only immutable field/density asset uploads must be shared; placement-derived controls and tables may grow",
        "urm_replay_observation": "actual EXR output and published transport counters checked; scratch retry counts are not exposed by CLI metadata",
    }
    summary_path = directory / "volume-coefficient-costs.json"
    write_json(summary_path, summary)
    try:
        density, attributes = directory / "coefficient-density.vdb", directory / "coefficient-attributes.vdb"
        execute((fixture, density, attributes), total_deadline, directory, "coefficient-fixture",
                maximum_seconds=options.fixture_timeout_seconds)
        summary["generated_asset_sha256"] = {str(path): digest(path) for path in (density, attributes)}
        for case, kind, phase in (("spatial-extinction", "homogeneous", "hg"), ("dual-hg-smoke", "grid", "dual_hg")):
            source = sources[case]
            document = rewrite_document(source, density, attributes, kind, phase)
            deadline = min(total_deadline, time.monotonic() + scene_seconds)
            scene_rows = []

            def render(label, arguments=(), current=None, expected_regions=1, counted=False, preview=False,
                       sampling="collision", transmittance="rrt", direct="collision"):
                name = case + "-" + label
                scene = directory / f"{name}.scene.json"
                write_json(scene, document if current is None else current)
                for path, expected in {**summary["binary_sha256"], **summary["generated_asset_sha256"]}.items():
                    check(digest(path) == expected, "executable or generated field asset changed during verification: " + path)
                before = time.monotonic()
                execute((binary, scene, "--backend", options.backend, "--size", SIZE, SIZE, "--spp", SPP,
                         "--depth", DEPTH, "--seed", SEED, "--film", "exr", "--path", directory,
                         "--out", name, "--log", directory / f"{name}.renderer.log", "--time", "--validate-numerics",
                         *arguments), deadline, directory, name, maximum_seconds=options.render_timeout_seconds)
                wall_ms = (time.monotonic() - before) * 1000
                record_path = directory / f"{name}.json"
                record = json.loads(record_path.read_text(encoding="utf-8"))
                gpu_ms, cpu_ms, compile_ms = validate_submissions(record)
                check(record["backend"] == options.backend and record["seed"] == SEED, "backend or sampling seed changed")
                check(record["volume_sampling"] == sampling and record["transmittance"] == transmittance and
                      record["volume_direct_sampling"] == direct, "CLI estimator metadata differs from the requested mode")
                counts = record["timing"]["startup"]["counts"]
                schema, assets = validate_upload(counts, kind, expected_regions)
                if counted:
                    check(set(record["aov"]) == set(AOVS), "requested AOVs were not produced")
                    counters = record["volume_statistics"]
                    check(counters["coefficient_queries"] > 0 and counters["intervals"] > 0,
                          "published counters do not demonstrate actual spatial-coefficient transport")
                    check(all(isinstance(value, (int, float)) and math.isfinite(value) and value >= 0
                              for value in counters.values()), "invalid volume transport counters")
                if preview:
                    check(record["displayed_spp"] == SPP, "preview did not publish the final Film")
                images = read_images(directory, name, counted)
                row = {
                    "name": name, "scene_case": case, "medium_kind": kind, "phase": phase,
                    "backend": record["backend"], "device": record["device"], "spp": SPP,
                    "volume_sampling": sampling, "transmittance": transmittance, "volume_direct_sampling": direct,
                    "sampling_gpu_ms": gpu_ms, "sampling_cpu_ms": cpu_ms, "wall_ms": wall_ms,
                    "kernel_compile_cpu_ms": compile_ms,
                    "upload_schema": schema, "asset_upload_bytes": assets,
                    "upload_bytes": {key: value for key, value in counts.items() if key.startswith("volume_") and key.endswith("_bytes")},
                    "startup": record["timing"]["startup"],
                    "preparation_phases_cpu_ms": record["timing"].get("preparation_phases_cpu_ms"),
                    "volume_regions": counts["volume_regions"], "volume_statistics": record.get("volume_statistics"),
                    "preview": preview, "aov": list(record.get("aov", [])),
                    "prepared_scene": str(scene), "prepared_scene_sha256": digest(scene),
                    "metadata": str(record_path), "metadata_sha256": digest(record_path),
                    "raw_exr_sha256": {key: hashlib.sha256(value).hexdigest() for key, value in images.items()},
                }
                scene_rows.append(row)
                summary["records"].append(row)
                write_json(summary_path, summary)
                print("coefficient_render_cost=" + json.dumps({key: row[key] for key in (
                    "name", "volume_sampling", "transmittance", "volume_direct_sampling", "wall_ms",
                    "kernel_compile_cpu_ms", "sampling_gpu_ms", "sampling_cpu_ms", "asset_upload_bytes", "upload_bytes")},
                    separators=(",", ":"), allow_nan=False), flush=True)
                return images, record

            extras = ("--volume-statistics", "--aov", ",".join(AOVS))
            modes = (
                ("collision", (), "collision", "rrt", "collision"),
                ("functional", ("--volume-sampling", "functional"), "functional", "rrt", "collision"),
                ("direct-mis", ("--volume-direct-sampling", "distance-equiangular-mis"), "collision", "rrt", "distance-equiangular-mis"),
                ("functional-urm", ("--volume-sampling", "functional", "--transmittance", "urm"), "functional", "urm", "collision"),
            )
            baseline_assets = None
            for label, arguments, sampling, transmittance, direct in modes:
                mode = {"sampling": sampling, "transmittance": transmittance, "direct": direct}
                plain, _ = render(label, arguments, **mode)
                if baseline_assets is None:
                    baseline_assets = scene_rows[-1]["asset_upload_bytes"]
                counted, counters = render(label + "-counted-aov", (*arguments, *extras), counted=True, **mode)
                check(counted["beauty"] == plain["beauty"], f"{case}/{label}: statistics or AOVs changed exact beauty EXR")
                if options.preview:
                    shown, preview_record = render(label + "-preview", (*arguments, *extras, "--preview"),
                                                   counted=True, preview=True, **mode)
                    check(shown == counted, f"{case}/{label}: preview changed exact beauty/AOV EXRs")
                    check(preview_record["volume_statistics"] == counters["volume_statistics"],
                          f"{case}/{label}: preview changed published transport counters")
                if transmittance == "urm":
                    summary["scenes"][case] = {
                        "medium_kind": kind, "phase": phase, "urm_output_verified": True,
                        "urm_published_counters": counters["volume_statistics"],
                        "preview_verified": options.preview,
                    }
            for row in scene_rows:
                check(row["asset_upload_bytes"] == baseline_assets, "diagnostic or estimator options changed immutable field uploads")
            shared = copy.deepcopy(document)
            region = copy.deepcopy(shared["volumes"][0])
            region.update(id="shared-coefficient-copy", translate=[12, 0, 0], scale=[1.4, .8, 1.1])
            shared["volumes"].append(region)
            render("shared-assets", current=shared, expected_regions=2)
            check(scene_rows[-1]["asset_upload_bytes"] == baseline_assets, "displaced shared material duplicated immutable field assets")
            summary["scenes"][case]["shared_asset_upload_verified"] = True
            summary["scenes"][case]["derived_upload_bytes"] = {
                "single_region": scene_rows[0]["upload_bytes"], "displaced_scaled_shared_region": scene_rows[-1]["upload_bytes"]}
            check(len(scene_rows) == renders_per_scene, "coefficient CLI scene did not retain every planned render")
            write_json(summary_path, summary)
            check(time.monotonic() <= deadline, "coefficient CLI scene verification exceeded its bounded deadline: " + case)
        check(len(summary["records"]) == 2 * renders_per_scene, "coefficient CLI did not retain every planned scene/render")
        check(time.monotonic() <= total_deadline, "coefficient CLI verification exceeded its bounded total deadline")
    except Exception as error:
        summary["verification"] = "failed"
        summary["error"] = str(error)
        summary["elapsed_wall_ms"] = (time.monotonic() - verification_started) * 1000
        write_json(summary_path, summary)
        print("coefficient_costs=" + json.dumps(summary, separators=(",", ":"), allow_nan=False), flush=True)
        raise
    summary["verification"] = "passed"
    summary["elapsed_wall_ms"] = (time.monotonic() - verification_started) * 1000
    write_json(summary_path, summary)
    # CTest retains this evidence even when generated assets were temporary.
    print("coefficient_costs=" + json.dumps(summary, separators=(",", ":"), allow_nan=False), flush=True)
    print(f"{options.backend}: spatial extinction and dual HG collision/functional/direct MIS, actual functional URM "
          f"outputs/counters, shared assets, statistics/AOV and requested preview passed; costs: {summary_path}", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("fixture", type=Path)
    parser.add_argument("extinction_scene", type=Path)
    parser.add_argument("phase_scene", type=Path)
    parser.add_argument("backend", choices=("vulkan", "metal"))
    parser.add_argument("--preview", action="store_true")
    parser.add_argument("--output-directory", type=Path)
    parser.add_argument("--render-timeout-seconds", type=positive_seconds, default=RENDER_SECONDS)
    parser.add_argument("--fixture-timeout-seconds", type=positive_seconds, default=FIXTURE_SECONDS)
    parser.add_argument("--scene-margin-seconds", type=positive_seconds, default=SCENE_MARGIN_SECONDS)
    parser.add_argument("--total-margin-seconds", type=positive_seconds, default=TOTAL_MARGIN_SECONDS)
    options = parser.parse_args(argv)
    for key in ("binary", "fixture", "extinction_scene", "phase_scene", "output_directory"):
        value = getattr(options, key)
        if value is not None:
            setattr(options, key, value.resolve())
    if options.output_directory:
        verify(options, options.output_directory)
    else:
        with tempfile.TemporaryDirectory(prefix="sowilo-volume-coefficient-cli-") as directory:
            verify(options, Path(directory))


if __name__ == "__main__":
    main()
