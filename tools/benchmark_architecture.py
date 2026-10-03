"""Paired fixed-work architecture costs. Vulkan only; no image-quality claim.

Baseline and candidate run sequentially, alternating order for each seed. The
manifest is written before measurement and locks script, binary, adjacent DLL,
scene and asset hashes. Every process uses those same inputs, checked before
and after execution; effective renderer metadata must match the fixed modes.
Compiler/storage diagnostics are required in the candidate format. Fixed sample
work does not imply identical automatic batch schedules or URM retry work;
reported GPU timestamps include transfers and result-publication submissions.
"""
import argparse
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import re
import statistics
import subprocess
import time


def digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def nonnegative_integer(value, label):
    require(type(value) is int and value >= 0, label + ": expected a nonnegative integer")


def finite_nonnegative(value, label):
    require(type(value) in (int, float) and math.isfinite(value) and value >= 0,
            label + ": expected a finite nonnegative timing")


def validate_kernel_preparation(record, binary):
    diagnostic = record.get("kernel_preparation")
    if diagnostic is None and binary == "baseline":
        return None
    require(isinstance(diagnostic, dict), binary + ": kernel_preparation is required")
    require(type(diagnostic.get("version")) is int and diagnostic["version"] == 1,
            binary + ": unsupported kernel_preparation version")
    require(diagnostic.get("optimization_enabled") is True,
            binary + ": expected the default enabled IR optimizer")
    for stage in ("recorded", "expanded", "optimized"):
        metrics = diagnostic.get(stage)
        require(isinstance(metrics, dict), binary + ": missing " + stage + " metrics")
        for field in ("functions", "nodes", "locals", "blocks", "statements", "parameters",
                      "private_array_declarations", "private_array_declared_bytes",
                      "shared_array_declarations", "shared_array_declared_bytes"):
            nonnegative_integer(metrics.get(field), binary + ": " + stage + "." + field)
        require(metrics["functions"] > 0 and metrics["nodes"] > 0,
                binary + ": empty " + stage + " program")
    for field in ("recording_cpu_ms", "record_validation_cpu_ms", "expansion_cpu_ms",
                  "finalization_expanded_validation_cpu_ms", "compile_input_validation_cpu_ms",
                  "optimization_cpu_ms", "optimized_validation_cpu_ms", "backend_lowering_and_compile_cpu_ms"):
        finite_nonnegative(diagnostic.get(field), binary + ": " + field)
    for field in ("constants_folded", "copy_candidates", "copies_propagated",
                  "constant_branches_removed", "dead_nodes_removed"):
        nonnegative_integer(diagnostic.get(field), binary + ": " + field)
    require(type(diagnostic.get("backend_cache_hit")) is bool and
            diagnostic.get("backend_cache_lookup_reported") is True,
            binary + ": missing Vulkan backend cache diagnostics")
    require(isinstance(diagnostic.get("expansion_sources"), list),
            binary + ": missing expansion source contributions")
    for source in diagnostic["expansion_sources"]:
        require(isinstance(source, dict) and isinstance(source.get("function"), str) and
                isinstance(source.get("file"), str), binary + ": malformed expansion source")
        for field in ("recorded_hash", "invocations", "nodes", "statements", "private_array_declarations", "line"):
            nonnegative_integer(source.get(field), binary + ": expansion source." + field)
    backend_stages = diagnostic.get("backend_compile_stages")
    if backend_stages is not None or binary != "baseline":
        require(isinstance(backend_stages, dict), binary + ": separate backend compile stages are required")
        require(all(field in backend_stages for field in
                    ("spirv_codegen_and_validation_cpu_ms", "native_pipeline_creation_cpu_ms", "specialization_cache_hit", "scope")),
                binary + ": incomplete backend stage schema")
        require(isinstance(backend_stages["scope"], str) and backend_stages["scope"],
                binary + ": missing backend stage timing scope")
        codegen_ms = backend_stages["spirv_codegen_and_validation_cpu_ms"]
        native_ms = backend_stages["native_pipeline_creation_cpu_ms"]
        group_hit = backend_stages["specialization_cache_hit"]
        require(type(group_hit) is bool, binary + ": Vulkan specialization lookup must be reported")
        if diagnostic["backend_cache_hit"]:
            require(codegen_ms is None, binary + ": cached shader reported codegen that did not execute")
        else:
            finite_nonnegative(codegen_ms, binary + ": SPIR-V codegen/validation")
            require(group_hit is False, binary + ": cold shader cannot hit a native specialization")
        if group_hit:
            require(native_ms is None, binary + ": cached specialization reported stale native creation time")
        else:
            finite_nonnegative(native_ms, binary + ": native pipeline creation")
        require((codegen_ms or 0.) + (native_ms or 0.) <= diagnostic["backend_lowering_and_compile_cpu_ms"] + 1e-6,
                binary + ": substages exceed inclusive backend time")
    storage = diagnostic.get("spirv_local_storage")
    if storage is None and binary == "baseline":
        return diagnostic
    require(isinstance(storage, dict), binary + ": SPIR-V local storage diagnostics are required")
    require(storage.get("supported") is True and storage.get("enabled") is True,
            binary + ": expected enabled Vulkan immutable-local lowering")
    require(type(storage.get("control_flow_fallback")) is bool, binary + ": missing lowering fallback flag")
    for field in ("eligible", "lowered", "retained", "mutable_locals", "function_variables"):
        nonnegative_integer(storage.get(field), binary + ": SPIR-V local storage." + field)
    require(storage["lowered"] + storage["retained"] == diagnostic["optimized"]["locals"] and
            storage["mutable_locals"] <= storage["retained"] and storage["lowered"] <= storage["eligible"],
            binary + ": inconsistent lowered/retained local counts")
    require(storage["lowered"] == (0 if storage["control_flow_fallback"] else storage["eligible"]),
            binary + ": enabled local lowering disagrees with its fallback flag")
    require(storage["function_variables"] >= storage["retained"] +
            diagnostic["optimized"]["private_array_declarations"],
            binary + ": emitted Function variables omit retained locals or private arrays")
    return diagnostic


def lock_software_versions(manifest, binary, record):
    versions = {}
    for component in ("sowilo", "runes"):
        version = record.get(component)
        require(isinstance(version, dict) and isinstance(version.get("commit"), str) and
                bool(version["commit"]) and type(version.get("dirty")) is bool,
                binary + ": missing " + component + " software identity")
        if component == "sowilo":
            require(isinstance(version.get("version"), str) and bool(version["version"]),
                    binary + ": missing Sowilo software version")
        versions[component] = copy.deepcopy(version)
    locked = manifest.setdefault("software_versions", {})
    if binary in locked:
        require(versions == locked[binary], binary + ": software version metadata changed between runs")
    else:
        locked[binary] = versions
    return versions


def dlls(path):
    return tuple(sorted(path.parent.glob("*.dll")))


def verify_provenance(locked, libraries):
    for path, expected in locked.items():
        require(digest(path) == expected, "locked benchmark input changed: " + path)
    for executable, expected in libraries.items():
        require([str(path) for path in dlls(Path(executable))] == expected,
                "adjacent DLL inventory changed: " + executable)


def validate_record(record, case, seed):
    expected = {"backend": "vulkan", "width": 32, "height": 32, "depth": 4,
                "seed": seed, "spp": 256, "submitted_spp": 256, "requested_spp": 256,
                "film": "exr", "preview": False,
                "volume_sampling": "functional" if case == "functional-urm" else "collision",
                "transmittance": "urm" if case == "functional-urm" else "rrt",
                "volume_direct_sampling": "collision", "volume_direct_sampling_requested": "collision",
                "volume_direct_sampling_effective": "collision",
                "volume_direct_sampling_reason": "explicit-collision", "volume_direction_guide": "phase",
                "volume_direction_guide_enabled": False, "volume_direction_guide_angular_enabled": False}
    for key, value in expected.items():
        require(record.get(key) == value, f"{case}: effective metadata {key}={record.get(key)!r}, expected {value!r}")
    require(record["numerics"]["failed_pixels"] == 0 and not record["cancelled"],
            case + ": numerical failure or cancelled render")
    require(record["scene_film"]["max_component"] is None, case + ": benchmark Film must remain unclamped")
    expected_regions = {"constant": 1, "spatial": 1, "overlap": 8, "overflow": 69, "functional-urm": 1}
    require(record["timing"]["startup"]["counts"]["volume_regions"] == expected_regions[case],
            case + ": runtime region count differs from the fixed scene")
    require(isinstance(record.get("scheduling"), dict) and record["scheduling"].get("mode") == "automatic",
            case + ": automatic scheduling metadata is required")
    completed, gpu_ms = 0, 0.
    for part in record["timing"]["submissions"]:
        require(part["first_sample"] == completed and part["sample_count"] > 0,
                case + ": submission intervals are not contiguous")
        completed += part["sample_count"]
        require(part["completed_spp"] == completed, case + ": submitted sample count mismatch")
        value = part["gpu_ms"]
        require(value is not None and math.isfinite(value) and value >= 0,
                "native GPU timestamps are required for this comparison")
        gpu_ms += value
    require(completed == 256 and gpu_ms > 0, case + ": timing does not cover fixed sampling work")
    compile_ms = record["timing"]["kernel_compile_cpu_ms"]
    require(math.isfinite(compile_ms) and compile_ms > 0, case + ": invalid kernel compilation timing")
    return expected, gpu_ms


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def prepare(root, folder, fixture):
    density, attributes = folder / "density.vdb", folder / "attributes.vdb"
    subprocess.run([str(fixture), str(density), str(attributes)], check=True, timeout=120,
                   stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    constant = json.loads((root / "scenes/volumes/homogeneous.json").read_text())
    spatial = json.loads((root / "scenes/volumes/spatial-smoke.json").read_text())
    spatial["media"][0]["filename"] = density.as_posix()
    for field in spatial["volume_fields"]:
        if field["type"] == "grid":
            field["filename"] = attributes.as_posix()
    overlap = copy.deepcopy(constant)
    overlap["media"] = []
    overlap["volumes"] = []
    for index in range(8):
        name = f"layer-{index}"
        medium = copy.deepcopy(constant["media"][0])
        medium.update(id=name, sigma_a=[.01, .02, .03], sigma_s=[.12, .1, .08], g=-.4 + .1 * index)
        volume = copy.deepcopy(constant["volumes"][0])
        volume.update(id=name, medium=name, translate=[.025 * index, 0, 0])
        overlap["media"].append(medium)
        overlap["volumes"].append(volume)
    overflow = copy.deepcopy(overlap)
    overflow["media"], overflow["volumes"] = [], []
    for index in range(69):
        name = f"overflow-{index}"
        medium = copy.deepcopy(overlap["media"][index % 8])
        medium["id"] = name
        for coefficient in ("sigma_a", "sigma_s"):
            medium[coefficient] = [value * 8 / 69 for value in medium[coefficient]]
        volume = copy.deepcopy(constant["volumes"][0])
        volume.update(id=name, medium=name)
        overflow["media"].append(medium)
        overflow["volumes"].append(volume)
    scenes = {"constant": constant, "spatial": spatial, "overlap": overlap,
              "overflow": overflow, "functional-urm": spatial}
    cases = {}
    for name, document in scenes.items():
        path = folder / f"{name}.json"
        write(path, document)
        cases[name] = {"scene": str(path), "sha256": digest(path),
                       "arguments": ["--volume-sampling", "functional", "--transmittance", "urm"]
                                    if name == "functional-urm" else []}
    return cases, {str(path): digest(path) for path in (density, attributes)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("fixture", type=Path)
    parser.add_argument("output", type=Path)
    options = parser.parse_args()
    binaries = {name: getattr(options, name).resolve() for name in ("baseline", "candidate")}
    output = options.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    cases, assets = prepare(Path(__file__).resolve().parents[1], output, options.fixture.resolve())
    executable_files = (*binaries.values(), options.fixture.resolve())
    libraries = {str(path): [str(library) for library in dlls(path)] for path in executable_files}
    locked_paths = {Path(__file__).resolve(), *executable_files,
                    *(Path(path) for paths in libraries.values() for path in paths),
                    *(Path(spec["scene"]) for spec in cases.values()), *(Path(path) for path in assets)}
    locked = {str(path): digest(path) for path in sorted(locked_paths)}
    manifest = {"format": "sowilo.architecture-costs", "status": "running", "backend": "vulkan",
                "size": 32, "spp": 256, "depth": 4, "seeds": [310019, 310027, 310043],
                "per_process_timeout_seconds": 300,
                "locked_sha256": locked, "adjacent_dll_inventory": libraries,
                "validation_environment": {key: os.environ.get(key) for key in
                                           ("RUNES_VULKAN_VALIDATION", "VK_LAYER_VALIDATE_SYNC")},
                "binaries": {name: {"path": str(path), "sha256": digest(path)} for name, path in binaries.items()},
                "cases": cases, "assets": assets, "runs": [], "paired": {},
                "scope": "fixed 32x32x256 sample work; end-to-end sampling GPU timestamps include transfers, automatic batch and URM retry/publication differences; not identical dispatch work or kernel-only timing; no quality or speedup target",
                "storage_scope": "IR declared private array bytes are not registers/spills/device allocation"}
    summary = output / "summary.json"
    write(summary, manifest)
    try:
        for case, spec in cases.items():
            for pair, seed in enumerate(manifest["seeds"]):
                order = ("baseline", "candidate") if pair % 2 == 0 else ("candidate", "baseline")
                for name in order:
                    verify_provenance(locked, libraries)
                    label = f"{case}-{pair}-{name}"
                    command = [str(binaries[name]), spec["scene"], "--backend", "vulkan", "--size", "32", "32",
                               "--spp", "256", "--depth", "4", "--seed", str(seed), "--film", "exr",
                               "--path", str(output), "--out", label, "--validate-numerics", *spec["arguments"]]
                    write(output / (label + ".request.json"), {"command": command, "timeout_seconds": 300})
                    started = time.perf_counter()
                    try:
                        result = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=300)
                    except subprocess.TimeoutExpired as error:
                        (output / (label + ".log")).write_bytes(error.stdout or b"")
                        raise
                    wall_ms = 1000 * (time.perf_counter() - started)
                    (output / (label + ".log")).write_bytes(result.stdout)
                    verify_provenance(locked, libraries)
                    if result.returncode:
                        raise RuntimeError(f"{label}: exit {result.returncode}; see saved log")
                    require(not re.search(rb"Vulkan validation error:|SYNC-HAZARD|VK_ERROR_[A-Z_]+|device(?: was)? lost",
                                          result.stdout, re.IGNORECASE), label + ": native validation error in saved log")
                    record = json.loads((output / (label + ".json")).read_text(encoding="utf-8"))
                    effective, gpu_ms = validate_record(record, case, seed)
                    kernel_preparation = validate_kernel_preparation(record, name)
                    versions = lock_software_versions(manifest, name, record)
                    if "device" in manifest:
                        require(record["device"] == manifest["device"], "benchmark device changed between processes")
                    else:
                        manifest["device"] = record["device"]
                    timings = record["timing"]
                    row = {"case": case, "pair": pair, "seed": seed, "binary": name,
                           "wall_ms": wall_ms, "gpu_ms": gpu_ms, "effective": effective,
                           "command": command, "device": record["device"],
                           "render_settings": {key: record[key] for key in
                                               ("sampler", "light_sampler", "mnee", "transmittance_parameters",
                                                "functional_sampling", "volume_control", "scene_film", "scheduling")},
                           "software_versions": versions,
                           "submission_vector": copy.deepcopy(timings["submissions"]),
                           "compile_ms": timings["kernel_compile_cpu_ms"],
                           "preparation_phases_cpu_ms": timings["preparation_phases_cpu_ms"],
                           "kernel_preparation": kernel_preparation,
                           "startup": timings["startup"],
                           "upload_bytes": {key: value for key, value in timings["startup"]["counts"].items()
                                            if key.startswith("volume_") and key.endswith("_bytes")},
                           "record": label + ".json", "record_sha256": digest(output / (label + ".json"))}
                    manifest["runs"].append(row)
                    write(summary, manifest)
                    print(json.dumps({key: row[key] for key in ("case", "pair", "binary", "gpu_ms", "compile_ms")}), flush=True)
            rows = [row for row in manifest["runs"] if row["case"] == case]
            pairs = [{name: next(row for row in rows if row["pair"] == pair and row["binary"] == name)
                      for name in binaries} for pair in range(3)]
            for pair in pairs:
                require(pair["baseline"]["render_settings"] == pair["candidate"]["render_settings"],
                        case + ": baseline/candidate effective render settings differ")
            manifest["paired"][case] = {metric: {"candidate_over_baseline": [pair["candidate"][metric] / pair["baseline"][metric]
                                                                            for pair in pairs],
                                                 **{name: statistics.median(pair[name][metric] for pair in pairs) for name in binaries}}
                                         for metric in ("gpu_ms", "compile_ms")}
            manifest["paired"][case]["sample_count_vectors"] = [
                {**{name: [part["sample_count"] for part in pair[name]["submission_vector"]]
                    for name in binaries},
                 "identical": [part["sample_count"] for part in pair["baseline"]["submission_vector"]] ==
                              [part["sample_count"] for part in pair["candidate"]["submission_vector"]]}
                for pair in pairs]
            write(summary, manifest)
        verify_provenance(locked, libraries)
        manifest["status"] = "complete"
    except Exception as error:
        manifest["status"], manifest["error"] = "failed", str(error)
        raise
    finally:
        write(summary, manifest)


if __name__ == "__main__":
    main()
