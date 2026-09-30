"""Native CLI contracts for spatial volume materials, with retained cost records.

Usage: volume_material_cli_tests.py BINARY FIXTURE SCENE BACKEND
       [--preview] [--output-directory DIRECTORY]

Without an output directory, all generated assets are temporary. Timings are
diagnostics for these small correctness scenes, not performance comparisons.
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


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("binary", type=Path)
parser.add_argument("fixture", type=Path)
parser.add_argument("scene", type=Path)
parser.add_argument("backend", choices=("vulkan", "metal"))
parser.add_argument("--preview", action="store_true")
parser.add_argument("--output-directory", type=Path)
options = parser.parse_args()
binary, fixture, source = (p.resolve() for p in (options.binary, options.fixture, options.scene))
deadline = time.monotonic() + 240


def execute(arguments):
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise AssertionError("spatial-material CLI verification exceeded its 240-second budget")
    result = subprocess.run(
        [str(a) for a in arguments], capture_output=True, text=True, encoding="utf-8",
        timeout=min(120, remaining), env=dict(os.environ, SOWILO_NO_PROGRESS="1"))
    if result.returncode or re.search(
            r"Vulkan validation error:|SYNC-HAZARD|Shader Validation.*error", result.stderr):
        raise AssertionError(result.stdout + result.stderr)
    return result


def verify(directory):
    directory.mkdir(parents=True, exist_ok=True)
    density, attributes = directory / "material-density.vdb", directory / "material-attributes.vdb"
    execute((fixture, density, attributes))
    document = json.loads(source.read_text(encoding="utf-8"))
    document["media"][0]["filename"] = density.as_posix()
    for field in document["volume_fields"]:
        if field["type"] == "grid":
            field["filename"] = attributes.as_posix()
    scene = directory / "spatial-material.json"
    costs = []
    upload_keys = ("volume_density_bytes", "volume_field_bytes", "volume_majorant_bytes",
                   "volume_residual_control_bytes", "volume_emitter_bytes")

    def render(name, arguments=(), scene_document=None, spp=4, expected_regions=1):
        current = document if scene_document is None else scene_document
        scene.write_text(json.dumps(current, indent=2), encoding="utf-8")
        execute((binary, scene, "--backend", options.backend, "--size", "24", "24", "--spp", str(spp),
                 "--depth", "3", "--seed", "128", "--film", "exr", "--path", directory,
                 "--out", name, "--log", directory / f"{name}.log", "--validate-numerics", *arguments))
        record = json.loads((directory / f"{name}.json").read_text(encoding="utf-8"))
        assert record["spp"] == record["submitted_spp"] == record["requested_spp"] == spp
        assert record["numerics"]["failed_pixels"] == 0 and not record["cancelled"]
        assert record["backend"] == options.backend
        counts = record["timing"]["startup"]["counts"]
        assert counts["volume_regions"] == expected_regions, "attribute fields created extra transport regions"
        assert counts["volume_density_bytes"] > 0 and counts["volume_field_bytes"] > 0
        assert counts["volume_majorant_bytes"] > 0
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
                      "upload_bytes": {key: counts.get(key, 0) for key in upload_keys},
                      "volume_regions": counts["volume_regions"]})
        beauty = (directory / f"{name}.exr").read_bytes()
        assert beauty[:4] == b"\x76\x2f\x31\x01"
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

    # Reuse the same material and assets in another region. Buffer totals must
    # stay unchanged even though the declared region count increases to two.
    shared = copy.deepcopy(document)
    shared["volumes"].append({"id": "shared-material-copy", "medium": shared["media"][0]["id"],
                              "translate": [12, 0, 0]})
    _, shared_record = render("material-shared-assets", scene_document=shared, spp=1, expected_regions=2)
    reference_counts = baseline["timing"]["startup"]["counts"]
    for record_cost in costs[:-1]:
        assert record_cost["upload_bytes"] == costs[0]["upload_bytes"], "diagnostic options changed volume asset uploads"
    shared_counts = shared_record["timing"]["startup"]["counts"]
    for key in upload_keys:
        assert shared_counts.get(key, 0) == reference_counts.get(key, 0), f"shared material duplicated {key}"
    summary = {"format": "sowilo.volume-material-cli-costs", "format_version": 1,
               "verification": "passed", "scene": source.as_posix(), "resolution": [24, 24], "records": costs,
               "timing_scope": "small correctness renders; diagnostic measurements, no speedup claim",
               "urm_replay_observation": "CLI executes automatic scratch/publication; retry counts are unavailable in its metadata"}
    (directory / "volume-material-costs.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    # CTest retains stdout even when the temporary asset directory is removed.
    print("material_costs=" + json.dumps(summary, separators=(",", ":")))
    print(f"{options.backend}: spatial collision/functional/direct MIS, URM publication, asset sharing, "
          f"statistics/AOV and requested preview passed; costs: {directory / 'volume-material-costs.json'}")


if options.output_directory:
    verify(options.output_directory.resolve())
else:
    with tempfile.TemporaryDirectory(prefix="sowilo-volume-material-cli-") as temporary:
        verify(Path(temporary))
