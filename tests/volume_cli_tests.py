"""Real OpenVDB import through rendering, scheduling, Film export and preview."""
import argparse
import json
import math
import re
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path

def positive_seconds(value):
    result = float(value)
    if not math.isfinite(result) or result <= 0:
        raise argparse.ArgumentTypeError("deadline values must be positive and finite")
    return result


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("binary", type=Path)
parser.add_argument("fixture", type=Path)
parser.add_argument("source", type=Path)
parser.add_argument("backend")
parser.add_argument("preview", nargs="?", choices=("preview",))
parser.add_argument("--process-seconds", type=positive_seconds, default=150.0)
parser.add_argument("--fixture-seconds", type=positive_seconds, default=30.0)
parser.add_argument("--margin-seconds", type=positive_seconds, default=30.0)
options = parser.parse_args()
binary, fixture, source = (p.resolve() for p in (options.binary, options.fixture, options.source))
backend = options.backend
preview = options.preview == "preview"
max_renders = 6 + 2 * int(preview)
total_seconds = options.fixture_seconds + max_renders * options.process_seconds + options.margin_seconds
if not math.isfinite(total_seconds):
    raise ValueError("computed whole-script deadline must be finite")
started = time.monotonic()
deadline = started + total_seconds
print(f"{backend}: volume CLI budget renders={max_renders} process_seconds={options.process_seconds:g} "
      f"fixture_seconds={options.fixture_seconds:g} margin_seconds={options.margin_seconds:g} "
      f"total_seconds={total_seconds:g}", flush=True)


# Retain a fresh run below a fixed binary-directory root, including failures.
# These files are diagnostics; only the original full assertions establish pass.
evidence_root = binary.parent / ("volume-cli-evidence-" + backend)
evidence_root.mkdir(parents=True, exist_ok=True)
evidence_directory = Path(tempfile.mkdtemp(prefix="run-", dir=evidence_root))
evidence_path = evidence_directory / "partial-evidence.json"
evidence = {"format": "sowilo.volume-cli-partial-evidence", "format_version": 1,
            "verification": "incomplete", "binary": str(binary), "fixture": str(fixture),
            "source": str(source), "backend": backend, "processes": [], "records": []}


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def captured_text(value):
    return value.decode("utf-8", errors="replace") if isinstance(value, bytes) else value or ""


def persist_evidence(verification="incomplete", error=None):
    evidence["verification"] = verification
    evidence["elapsed_seconds"] = time.monotonic() - started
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


def execute(args, *, phase, process_seconds):
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise AssertionError(f"{phase}: whole-script deadline exhausted")
    seconds = min(process_seconds, remaining)
    begin = time.monotonic()
    print(f"{backend}: {phase} process started timeout_seconds={seconds:.3f} "
          f"total_remaining_seconds={remaining:.3f}", flush=True)
    request = begin_process(args, phase, seconds, process_seconds, remaining)
    try:
        result = subprocess.run([str(a) for a in args], capture_output=True, text=True, encoding="utf-8", timeout=seconds)
    except subprocess.TimeoutExpired as error:
        finish_process(request, "timeout", time.monotonic() - begin, error.stdout, error.stderr, error=error)
        raise
    finish_process(request, "completed", time.monotonic() - begin, result.stdout, result.stderr,
                   returncode=result.returncode)
    print(f"{backend}: {phase} process finished wall_seconds={time.monotonic() - begin:.3f} "
          f"returncode={result.returncode}", flush=True)
    if result.returncode or re.search(r"Vulkan validation error:|SYNC-HAZARD|Shader Validation.*error|VK_ERROR_[A-Z_]+",
                                      result.stdout + result.stderr):
        raise AssertionError(result.stdout + result.stderr)
    return result


directory = evidence_directory / "artifacts"
directory.mkdir()
evidence["artifact_directory"] = str(directory)
evidence["execution_budget"] = {"max_renders": max_renders, "process_seconds": options.process_seconds,
                                "fixture_seconds": options.fixture_seconds, "margin_seconds": options.margin_seconds,
                                "total_seconds": total_seconds}
persist_evidence()
try:
    density = directory / "density.vdb"
    execute([fixture, density], phase="fixture", process_seconds=options.fixture_seconds)
    document = json.loads(source.read_text(encoding="utf-8"))
    document["media"][0]["filename"] = density.as_posix()
    scene = directory / "scene.json"
    costs = []
    render_calls = []
    evidence["records"] = costs
    evidence["render_calls"] = render_calls

    def render(name, extra=()):
        assert len(render_calls) < max_renders, "volume CLI exceeded its fixed render count"
        render_calls.append(name)
        phase = f"render {len(render_calls)}/{max_renders} {name}"
        scene.write_text(json.dumps(document), encoding="utf-8")
        render_begin = time.monotonic()
        execute([binary, scene, "--backend", backend, "--volume-sampling", "functional", "--size", "24", "24", "--spp", "8", "--depth", "5",
                 "--seed", "128", "--film", "exr", "--path", directory, "--out", name,
                 "--validate-numerics", "--time", *extra], phase=phase, process_seconds=options.process_seconds)
        process_wall_ms = (time.monotonic() - render_begin) * 1000.0
        record = json.loads((directory / f"{name}.json").read_text(encoding="utf-8"))
        assert record["spp"] == record["submitted_spp"] == record["requested_spp"] == 8
        assert record["numerics"]["failed_pixels"] == 0
        assert record["width"] == record["height"] == 24 and record["film"] == "exr"
        assert record["volume_sampling"] == "functional" and record["transmittance"] == "rrt"
        assert record["volume_direct_sampling"] == "collision"
        assert record["backend"] == backend and not record["cancelled"]
        counts = record["timing"]["startup"]["counts"]
        assert counts["volume_regions"] == 1
        if "volume_asset_bytes" in counts:
            required = ("volume_asset_bytes", "volume_field_program_bytes", "volume_cell_bytes",
                        "volume_table_bytes", "volume_aggregate_bytes", "volume_emitter_aggregate_bytes",
                        "volume_emitter_bytes", "volume_gpu_bytes")
            assert all(key in counts for key in required), "compact upload omitted resource costs"
            assert all(isinstance(counts[key], int) and counts[key] >= 0 for key in required)
            assert counts["volume_asset_bytes"] > 0 and counts["volume_cell_bytes"] > 0
            assert counts["volume_table_bytes"] > 0 and counts["volume_aggregate_bytes"] > 0
            schema = "compact"
        else:
            assert counts["volume_density_bytes"] > 0 and counts["volume_majorant_bytes"] > 0
            schema = "legacy"
        submissions = record["timing"]["submissions"]
        assert submissions, "render did not submit actual sampling work"
        gpu_times = [entry["gpu_ms"] for entry in submissions]
        assert all(value is None or math.isfinite(value) and value >= 0 for value in gpu_times)
        compile_ms = record["timing"]["kernel_compile_cpu_ms"]
        assert math.isfinite(compile_ms) and compile_ms >= 0
        costs.append({"name": name, "backend": backend, "device": record["device"],
                      "volume_sampling": record["volume_sampling"], "transmittance": record["transmittance"],
                      "volume_direct_sampling": record["volume_direct_sampling"],
                      "sampling_gpu_ms": sum(gpu_times) if all(value is not None for value in gpu_times) else None,
                      "kernel_compile_cpu_ms": compile_ms, "process_wall_ms": process_wall_ms, "upload_schema": schema,
                      "upload_bytes": {key: value for key, value in counts.items()
                                       if key.startswith("volume_") and key.endswith("_bytes")},
                      "startup": record["timing"]["startup"]})
        beauty = (directory / f"{name}.exr").read_bytes()
        assert beauty[:4] == b"\x76\x2f\x31\x01"
        print(f"{backend}: {phase} verified process_wall_ms={process_wall_ms:.3f} "
              f"kernel_compile_cpu_ms={compile_ms:.3f} sampling_gpu_ms={costs[-1]['sampling_gpu_ms']} "
              f"elapsed_seconds={time.monotonic() - started:.3f}", flush=True)
        persist_evidence()
        return beauty, record

    expected, record = render("headless")
    counted, counters = render("counted", ["--volume-statistics"])
    assert counted == expected and counters["volume_statistics"]["coefficient_queries"] > 0
    assert render("aovs", ["--aov", "shadow,ng,ns,ns-raw"])[0] == expected
    if preview:
        actual, shown = render("preview", ["--preview"])
        assert actual == expected and shown["displayed_spp"] == 8
    # Emission adds a second direct-light estimator and additional sampler draws.
    # Neither AOV recording nor preview scheduling may change those samples.
    document["media"][0]["emission"] = [1.0, 0.3, 0.05]
    emissive, source_record = render("emissive")
    assert source_record["timing"]["startup"]["counts"]["volume_emitters"] == 1
    assert source_record["timing"]["startup"]["counts"]["volume_emitter_bytes"] > 0
    assert emissive != expected, "adding a volume source did not affect the film"
    assert render("emissive-aovs", ["--aov", "shadow,ng,ns,ns-raw"])[0] == emissive
    if preview:
        assert render("emissive-preview", ["--preview"])[0] == emissive
    del document["media"][0]["emission"]
    # Mesh-free smoke lit by an environment must avoid constructing any triangle AS.
    environment = directory / "environment.pfm"
    environment.write_bytes(b"PF\n1 1\n-1.0\n" + struct.pack("<3f", 1, 1, 1))
    document["geometry"] = document["instances"] = document["surfaces"] = document["area_emitters"] = []
    document["environment"] = {"type": "image", "filename": environment.as_posix()}
    _, pure = render("pure")
    assert pure["timing"]["as_build_cpu_ms"] == 0
    assert len(render_calls) == max_renders, "volume CLI omitted a render contract"
    assert time.monotonic() <= deadline, "volume CLI exceeded its whole-script deadline"
    summary = {"format": "sowilo.volume-cli-costs", "format_version": 1, "verification": "passed",
               "backend": backend, "records": costs,
               "execution_budget": {"max_renders": max_renders, "process_seconds": options.process_seconds,
                                    "fixture_seconds": options.fixture_seconds, "margin_seconds": options.margin_seconds,
                                    "total_seconds": total_seconds, "elapsed_seconds": time.monotonic() - started},
               "timing_scope": "small correctness renders; actual upload types and diagnostic timings, no speedup claim"}
    (directory / "volume-cli-costs.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    assert time.monotonic() <= deadline, "volume CLI exceeded its whole-script deadline while writing costs"
    persist_evidence("passed")
    print("volume_costs=" + json.dumps(summary, separators=(",", ":")), flush=True)
    print(f"{backend}: OpenVDB smoke/emission, Film/AOV consistency, pure volumes and requested preview passed", flush=True)
except Exception as error:
    persist_evidence("failed", error)
    print(f"{backend}: partial volume CLI evidence retained at {evidence_directory}", flush=True)
    raise
