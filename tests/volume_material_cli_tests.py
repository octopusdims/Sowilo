"""Native CLI contracts for spatial volume materials, with retained cost records.

Usage: volume_material_cli_tests.py BINARY FIXTURE SCENE BACKEND
       [--preview] [--output-directory DIRECTORY]

Without an output directory, generated assets and partial process evidence are
retained below the binary directory. Timings are correctness diagnostics.
"""
import argparse
import copy
import json
import math
import os
from pathlib import Path
import re
import subprocess
import tempfile
import time


def positive_seconds(value):
    seconds = float(value)
    if not math.isfinite(seconds) or seconds <= 0:
        raise argparse.ArgumentTypeError("timeout must be a finite positive number")
    return seconds


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("binary", type=Path)
parser.add_argument("fixture", type=Path)
parser.add_argument("scene", type=Path)
parser.add_argument("backend", choices=("vulkan", "metal"))
parser.add_argument("--preview", action="store_true")
parser.add_argument("--output-directory", type=Path)
parser.add_argument("--render-timeout-seconds", type=positive_seconds, default=120)
parser.add_argument("--fixture-timeout-seconds", type=positive_seconds, default=30)
parser.add_argument("--total-timeout-seconds", type=positive_seconds, default=1020)
options = parser.parse_args()
binary, fixture, source = (p.resolve() for p in (options.binary, options.fixture, options.scene))
# At most eight renderer invocations (seven without preview), plus one fixture.
# Release default: 8*120 + fixture30 + finalization30 = 1020 seconds.
verification_started = time.monotonic()
deadline = verification_started + options.total_timeout_seconds
limits = {"render": options.render_timeout_seconds, "fixture": options.fixture_timeout_seconds,
          "total": options.total_timeout_seconds}
planned_render_count = 7 + int(options.preview)
print("material_budget=" + json.dumps({"limits_seconds": limits, "max_render_count": 8,
                                      "planned_render_count": planned_render_count,
                                      "fixture_process_count": 1}, separators=(",", ":")), flush=True)


# Retain a fresh run below a fixed binary-directory root, including failures.
# These files are diagnostics; only the original full assertions establish pass.
evidence_root = binary.parent / ("volume-material-cli-evidence-" + options.backend)
evidence_root.mkdir(parents=True, exist_ok=True)
evidence_directory = Path(tempfile.mkdtemp(prefix="run-", dir=evidence_root))
evidence_path = evidence_directory / "partial-evidence.json"
evidence = {"format": "sowilo.volume-material-cli-partial-evidence", "format_version": 1,
            "verification": "incomplete", "binary": str(binary), "fixture": str(fixture),
            "source": str(source), "backend": options.backend, "processes": [], "records": []}


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def captured_text(value):
    return value.decode("utf-8", errors="replace") if isinstance(value, bytes) else value or ""


def persist_evidence(verification="incomplete", error=None):
    evidence["verification"] = verification
    evidence["elapsed_seconds"] = time.monotonic() - verification_started
    if error is not None:
        evidence["error"] = f"{type(error).__name__}: {error}"
    write_json(evidence_path, evidence)


def begin_process(arguments, phase, timeout, maximum, remaining):
    command = [str(value) for value in arguments]
    name = f"{len(evidence['processes']):02d}-" + re.sub(r"[^A-Za-z0-9_.-]+", "-", phase)
    request = {"phase": phase, "command": command, "state": "started",
               "timeout_seconds": timeout, "maximum_process_seconds": maximum,
               "deadline_remaining_seconds": remaining,
               "request": str(evidence_directory / f"{name}.request.json"),
               "stdout": str(evidence_directory / f"{name}.stdout.log"),
               "stderr": str(evidence_directory / f"{name}.stderr.log")}
    if len(command) > 1:
        scene_input = Path(command[1])
        if scene_input.suffix == ".json" and scene_input.is_file():
            snapshot = evidence_directory / f"{name}.scene.json"
            snapshot.write_bytes(scene_input.read_bytes())
            request["scene_snapshot"] = str(snapshot)
    evidence["processes"].append(request)
    write_json(Path(request["request"]), request)
    persist_evidence()
    print("cli_evidence=" + json.dumps({"phase": phase, "request": request["request"],
          "report": str(evidence_path)}, separators=(",", ":")), flush=True)
    return request


def finish_process(request, state, wall_seconds, stdout, stderr, returncode=None, error=None):
    Path(request["stdout"]).write_text(captured_text(stdout), encoding="utf-8")
    Path(request["stderr"]).write_text(captured_text(stderr), encoding="utf-8")
    request.update(state=state, wall_seconds=wall_seconds)
    if returncode is not None:
        request["returncode"] = returncode
    if error is not None:
        request["error"] = str(error)
    write_json(Path(request["request"]), request)
    persist_evidence()


persist_evidence()


def execute(arguments, *, stage, timeout_seconds):
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise AssertionError(f"spatial-material CLI exceeded its {options.total_timeout_seconds:g}-second "
                             f"total budget before {stage}")
    timeout = min(timeout_seconds, remaining)
    started = time.monotonic()
    print("material_process=" + json.dumps({"stage": stage, "state": "started",
          "timeout_seconds": timeout, "remaining_total_seconds": remaining}, separators=(",", ":")), flush=True)
    request = begin_process(arguments, stage, timeout, timeout_seconds, remaining)
    try:
        result = subprocess.run(
            [str(a) for a in arguments], capture_output=True, text=True, encoding="utf-8",
            timeout=timeout, env=dict(os.environ, SOWILO_NO_PROGRESS="1"))
    except subprocess.TimeoutExpired as error:
        finish_process(request, "timeout", time.monotonic() - started, error.stdout, error.stderr, error=error)
        print("material_process=" + json.dumps({"stage": stage, "state": "timeout",
              "timeout_seconds": timeout, "wall_seconds": time.monotonic() - started,
              "elapsed_total_seconds": time.monotonic() - verification_started}, separators=(",", ":")), flush=True)
        for output in (error.stdout, error.stderr):
            if output:
                print(output.decode("utf-8", errors="replace") if isinstance(output, bytes) else output, flush=True)
        raise AssertionError(f"spatial-material CLI process {stage} exceeded its bounded "
                             f"{timeout:g}-second timeout") from error
    finish_process(request, "completed", time.monotonic() - started, result.stdout, result.stderr,
                   returncode=result.returncode)
    print("material_process=" + json.dumps({"stage": stage, "state": "completed",
          "returncode": result.returncode, "wall_seconds": time.monotonic() - started,
          "elapsed_total_seconds": time.monotonic() - verification_started}, separators=(",", ":")), flush=True)
    if result.returncode or re.search(
            r"Vulkan validation error:|SYNC-HAZARD|Shader Validation.*[Ee]rror|VK_ERROR_[A-Z_]+",
            result.stdout + result.stderr):
        raise AssertionError(result.stdout + result.stderr)
    return result


def verify(directory):
    directory.mkdir(parents=True, exist_ok=True)
    density, attributes = directory / "material-density.vdb", directory / "material-attributes.vdb"
    execute((fixture, density, attributes), stage="material-fixture",
            timeout_seconds=options.fixture_timeout_seconds)
    document = json.loads(source.read_text(encoding="utf-8"))
    document["media"][0]["filename"] = density.as_posix()
    for field in document["volume_fields"]:
        if field["type"] == "grid":
            field["filename"] = attributes.as_posix()
    scene = directory / "spatial-material.json"
    costs = []
    evidence["records"] = costs
    evidence["artifact_directory"] = str(directory)
    evidence["limits_seconds"] = limits
    evidence["planned_render_count"] = planned_render_count
    persist_evidence()
    def upload_costs(counts):
        if "volume_asset_bytes" in counts:
            required = ("volume_asset_bytes", "volume_field_program_bytes", "volume_cell_bytes",
                        "volume_table_bytes", "volume_aggregate_bytes", "volume_emitter_aggregate_bytes",
                        "volume_emitter_bytes", "volume_gpu_bytes")
            assert all(key in counts for key in required), "compact upload omitted resource costs"
            assert all(isinstance(counts[key], int) and counts[key] >= 0 for key in required)
            assert counts["volume_asset_bytes"] > 0 and counts["volume_field_program_bytes"] > 0
            assert counts["volume_cell_bytes"] > 0 and counts["volume_table_bytes"] > 0
            assert counts["volume_aggregate_bytes"] > 0
            immutable = {key: counts[key] for key in ("volume_asset_bytes", "volume_field_program_bytes")}
            schema = "compact"
        else:
            assert counts["volume_density_bytes"] > 0 and counts["volume_field_bytes"] > 0
            assert counts["volume_majorant_bytes"] > 0
            immutable = {key: counts[key] for key in ("volume_density_bytes", "volume_field_bytes")}
            schema = "legacy"
        # Record only real counters. A missing legacy name is not a zero-byte
        # compact upload, and placement-dependent controls are not assets.
        uploaded = {key: value for key, value in counts.items()
                    if key.startswith("volume_") and key.endswith("_bytes")}
        return schema, immutable, uploaded

    def render(name, arguments=(), scene_document=None, spp=4, expected_regions=1):
        current = document if scene_document is None else scene_document
        scene.write_text(json.dumps(current, indent=2), encoding="utf-8")
        execute((binary, scene, "--backend", options.backend, "--size", "24", "24", "--spp", str(spp),
                 "--depth", "3", "--seed", "128", "--film", "exr", "--path", directory,
                 "--out", name, "--log", directory / f"{name}.log", "--validate-numerics", *arguments),
                stage=name, timeout_seconds=options.render_timeout_seconds)
        record = json.loads((directory / f"{name}.json").read_text(encoding="utf-8"))
        assert record["spp"] == record["submitted_spp"] == record["requested_spp"] == spp
        assert record["numerics"]["failed_pixels"] == 0 and not record["cancelled"]
        assert record["backend"] == options.backend
        counts = record["timing"]["startup"]["counts"]
        assert counts["volume_regions"] == expected_regions, "attribute fields created extra transport regions"
        schema, immutable, uploaded = upload_costs(counts)
        assert record["timing"]["submissions"][0]["sample_count"] == 1
        completed = 0
        gpu_ms = 0.0
        gpu_available = True
        for submission in record["timing"]["submissions"]:
            assert submission["first_sample"] == completed
            completed += submission["sample_count"]
            assert submission["completed_spp"] == completed
            gpu = submission["gpu_ms"]
            if gpu is None:
                gpu_available = False
            else:
                assert math.isfinite(gpu) and gpu >= 0
                gpu_ms += gpu
        assert completed == spp
        compile_ms = record["timing"]["kernel_compile_cpu_ms"]
        assert math.isfinite(compile_ms) and compile_ms >= 0
        costs.append({"name": name, "spp": spp, "backend": record["backend"], "device": record["device"],
                      "volume_sampling": record["volume_sampling"], "transmittance": record["transmittance"],
                      "volume_direct_sampling": record["volume_direct_sampling"],
                      "sampling_gpu_ms": gpu_ms if gpu_available else None,
                      "kernel_compile_cpu_ms": compile_ms,
                      "upload_schema": schema, "immutable_asset_and_program_bytes": immutable,
                      "upload_bytes": uploaded, "startup": record["timing"]["startup"],
                      "volume_regions": counts["volume_regions"]})
        beauty = (directory / f"{name}.exr").read_bytes()
        assert beauty[:4] == b"\x76\x2f\x31\x01"
        # Retain each completed render's real costs before the next expensive compile.
        # Partial evidence cannot claim that later cross-render comparisons passed.
        partial = {"format": "sowilo.volume-material-cli-costs", "format_version": 2,
                   "verification": "incomplete", "records": costs, "limits_seconds": limits,
                   "max_render_count": 8, "planned_render_count": planned_render_count,
                   "elapsed_seconds": time.monotonic() - verification_started}
        (directory / "volume-material-costs.partial.json").write_text(
            json.dumps(partial, indent=2) + "\n", encoding="utf-8")
        print("material_cost_record=" + json.dumps(costs[-1], separators=(",", ":")), flush=True)
        persist_evidence()
        return beauty, record

    collision, baseline = render("material-collision")
    assert baseline["volume_sampling"] == "collision" and baseline["transmittance"] == "rrt"
    assert baseline["volume_direct_sampling"] == "collision"
    extras = ("--volume-statistics", "--aov", "shadow,ng,ns,ns-raw")
    counted, record = render("material-collision-counted-aov", extras)
    assert counted == collision, "statistics or AOV recording changed spatial-material beauty"
    assert record["volume_statistics"]["coefficient_queries"] > 0
    assert set(record["aov"]) == {"shadow", "ng", "ns", "ns-raw"}
    if options.preview:
        shown, preview = render("material-preview", ("--preview",))
        assert shown == collision, "preview scheduling changed spatial-material samples"
        assert preview["displayed_spp"] == 4

    _, functional = render("material-functional", ("--volume-sampling", "functional"))
    assert functional["volume_sampling"] == "functional"
    _, direct = render("material-direct-mis", ("--volume-direct-sampling", "distance-equiangular-mis"))
    assert direct["volume_sampling"] == "collision" and direct["transmittance"] == "rrt"
    assert direct["volume_direct_sampling"] == "distance-equiangular-mis"

    # This is genuine heterogeneous density, so native URM uses the automatic
    # scratch/publication path. Retry counts are not exposed in CLI metadata;
    # the native volume_transport test separately observes actual scratch growth.
    urm_args = ("--volume-sampling", "functional", "--transmittance", "urm")
    urm, urm_record = render("material-urm", urm_args)
    urm_counted, _ = render("material-urm-counted-aov", (*urm_args, *extras))
    assert urm_counted == urm, "URM scratch publication/statistics/AOV recording changed beauty"
    assert urm_record["transmittance"] == "urm" and urm_record["volume_sampling"] == "functional"

    # Reuse immutable assets and programs in a displaced, scaled region.
    # Placement-dependent controls, metadata and aggregates may grow.
    shared = copy.deepcopy(document)
    shared["volumes"].append({"id": "shared-material-copy", "medium": shared["media"][0]["id"],
                              "translate": [12, 0, 0], "scale": [1.4, .8, 1.1]})
    _, shared_record = render("material-shared-assets", scene_document=shared, spp=1, expected_regions=2)
    for record_cost in costs[:-1]:
        assert record_cost["upload_bytes"] == costs[0]["upload_bytes"], "diagnostic options changed volume asset uploads"
    assert costs[-1]["upload_schema"] == costs[0]["upload_schema"], "shared upload changed resource schema"
    assert costs[-1]["immutable_asset_and_program_bytes"] == costs[0]["immutable_asset_and_program_bytes"], \
        "shared material duplicated immutable field assets or programs"
    assert time.monotonic() <= deadline, "spatial-material CLI exceeded its total budget during final comparisons"
    assert len(costs) == planned_render_count, "spatial-material CLI omitted a planned render"
    summary = {"format": "sowilo.volume-material-cli-costs", "format_version": 2,
               "verification": "passed", "scene": source.as_posix(), "resolution": [24, 24], "records": costs,
               "limits_seconds": limits, "max_render_count": 8, "planned_render_count": planned_render_count,
               "elapsed_seconds": time.monotonic() - verification_started,
               "timing_scope": "small correctness renders; diagnostic measurements, no speedup claim",
               "sharing_scope": "immutable assets/programs shared; placement-derived controls and per-instance tables may grow",
               "urm_replay_observation": "CLI executes automatic scratch/publication; retry counts are unavailable in its metadata"}
    (directory / "volume-material-costs.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    # CTest retains stdout even when the temporary asset directory is removed.
    print("material_costs=" + json.dumps(summary, separators=(",", ":")))
    print(f"{options.backend}: spatial collision/functional/direct MIS, URM publication, asset sharing, "
          f"statistics/AOV and requested preview passed; costs: {directory / 'volume-material-costs.json'}")


try:
    if options.output_directory:
        verify(options.output_directory.resolve())
    else:
        verify(evidence_directory / "artifacts")
except Exception as error:
    persist_evidence("failed", error)
    print(f"{options.backend}: partial material CLI evidence retained at {evidence_directory}", flush=True)
    raise
persist_evidence("passed")
