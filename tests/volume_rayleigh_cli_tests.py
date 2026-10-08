"""Bounded native CLI replay contracts for a Rayleigh/HG/dual-HG RGB mixture.

Each selected mode runs plain and statistics+AOV headless renders, plus preview
when requested, at the established guiding suite's 24x24, 4 spp, depth 4.
The process bound is 180 s; the total bound derives from the fixed render count.
Explicit 32 versus 11+21 batch splitting and real URM scratch replay are covered
by the separate rayleigh-* selectors of volume_guiding_replay_tests.cpp. The CLI
uses automatic scheduling and reports its actual submission intervals.
Importing this module never launches a renderer.
Use --output-root to retain a fresh child directory for each successful or failed
run, or --output-directory to supply an explicit directory without prior artifacts.
"""
import argparse
import copy
import hashlib
import json
import math
from pathlib import Path
import tempfile
import time

import volume_guiding_cli_tests as guiding
from volume_coefficient_cli_tests import AOVS, NATIVE_ERRORS, check, digest, read_images, write_json

SIZE, SPP, DEPTH, SEED = guiding.SIZE, guiding.SPP, guiding.DEPTH, guiding.SEED
MODES = {
    "collision-rrt": ("collision", "collision", "rrt"),
    "functional-rrt": ("functional", "collision", "rrt"),
    "mis-rrt": ("collision", "distance-equiangular-mis", "rrt"),
    "functional-urm": ("functional", "collision", "urm"),
}


def scene(directory):
    # Reuse the existing area-light geometry and source-only medium. Original
    # guiding scene_suite and every original native contract remain unchanged.
    document = copy.deepcopy(guiding.scene_suite(directory / "unused.pfm")["area"])
    document["volume_materials"][0]["phase"] = {"type": "rayleigh"}
    document["volume_materials"].append({"id": "hg-medium", "extinction": [.04, .035, .02],
        "albedo": [.6, .8, .4], "phase": {"type": "hg", "g": -.35}})
    document["media"].append({"id": "hg", "type": "homogeneous", "material": "hg-medium"})
    document["volumes"].append({"id": "hg-region", "medium": "hg",
        "min": [-.7, -.8, .5], "max": [.8, .7, 2.5]})
    document["geometry"].append({"id": "terminal", "type": "quad", "p0": [-3, -3, 3.4],
        "p1": [3, -3, 3.4], "p2": [3, 3, 3.4], "p3": [-3, 3, 3.4]})
    document["instances"].append({"id": "terminal", "geometry": "terminal", "surface": "black"})
    return document


def validate_upload(record):
    counts = record["timing"]["startup"]["counts"]
    check(counts["volume_regions"] == 4, "Rayleigh mixture or independent source region was omitted")
    check(counts["volume_asset_bytes"] == 0 and counts["volume_cell_bytes"] > 0 and
          counts["volume_field_program_bytes"] > 0, "unexpected homogeneous material upload")
    check(record["volume_direction_guide_enabled"] and record["volume_direction_guide_angular_enabled"],
          "Rayleigh mixture failed to activate the area-light angular guide")
    check(counts["volume_direction_guide_bytes"] == guiding.CACHE_BYTES and
          counts["volume_resource_count"] == 8, "Rayleigh added an unexpected resource or lost guiding")
    physical_bytes = sum(counts[key] for key in
                         ("volume_table_bytes", "volume_aggregate_bytes", "volume_emitter_aggregate_bytes"))
    check(counts["volume_gpu_bytes"] == physical_bytes + guiding.CACHE_BYTES,
          "Rayleigh GPU storage accounting differs from uploaded resources")


def verify(options, directory):
    directory.mkdir(parents=True, exist_ok=True)
    check(not list(directory.glob("rayleigh-*")), "use a fresh Rayleigh CLI output directory")
    modes = tuple(MODES) if options.mode == "all" else (options.mode,)
    render_count = len(modes) * (3 if options.preview else 2)
    total_seconds = render_count * guiding.PROCESS_SECONDS + 30
    deadline = time.monotonic() + total_seconds
    scene_path = directory / "rayleigh-mixture.scene.json"
    write_json(scene_path, scene(directory))
    sources = (Path(__file__).resolve(), Path(guiding.__file__).resolve(),
               Path(__file__).with_name("volume_coefficient_cli_tests.py").resolve())
    binaries = (options.binary, *sorted(options.binary.parent.glob("*.dll")),
                *sorted(options.binary.parent.glob("*.dylib")))
    locked = {str(path): digest(path) for path in (*binaries, scene_path, *sources)}
    summary = {"format": "sowilo.rayleigh-cli-replay", "verification": "running", "backend": options.backend,
        "resolution": [SIZE, SIZE], "spp": SPP, "depth": DEPTH, "seed": SEED, "modes": list(modes),
        "max_render_count": render_count, "preview_requested": options.preview,
        "deadlines_seconds": {"per_process": guiding.PROCESS_SECONDS, "total": total_seconds},
        "locked_sha256": locked, "records": [], "exact_comparisons": [],
        "batch_scope": "actual automatic CLI submissions; explicit whole/split checks are separate native rayleigh-* CTests",
        "urm_scope": "CLI estimator/export replay; real scratch growth is asserted by native rayleigh-functional-urm"}
    summary_path = directory / "rayleigh-summary.json"
    write_json(summary_path, summary)

    def provenance():
        for path, expected in locked.items():
            check(digest(path) == expected, "Rayleigh validation input changed: " + path)

    def render(mode, counted=False, preview=False):
        provenance()
        check(len(summary["records"]) < render_count, "Rayleigh render budget exceeded")
        sampling, direct, transmittance = MODES[mode]
        name = "rayleigh-" + mode + ("-preview" if preview else "-counted" if counted else "-plain")
        arguments = [options.binary, scene_path, "--backend", options.backend, "--size", SIZE, SIZE,
            "--spp", SPP, "--depth", DEPTH, "--seed", SEED, "--film", "exr", "--path", directory,
            "--out", name, "--log", directory / f"{name}.renderer.log", "--time", "--volume-sampling", sampling, "--volume-direct-sampling", direct,
            "--transmittance", transmittance, "--volume-direction-guide", "lighting-cache"]
        if counted:
            arguments.extend(("--volume-statistics", "--aov", ",".join(AOVS)))
        if preview:
            arguments.append("--preview")
        guiding.execute(arguments, deadline, directory, name)
        provenance()
        check(not NATIVE_ERRORS.search((directory / f"{name}.renderer.log").read_text(encoding="utf-8")),
              "native validation error in Rayleigh renderer log")
        record = json.loads((directory / f"{name}.json").read_text(encoding="utf-8"))
        guiding.validate_submissions(record)
        expected = {"backend": options.backend, "seed": SEED, "volume_sampling": sampling,
            "volume_direct_sampling": direct, "volume_direct_sampling_requested": direct,
            "volume_direct_sampling_effective": direct, "transmittance": transmittance,
            "volume_direction_guide": "lighting-cache", "preview": preview}
        check(all(record[key] == value for key, value in expected.items()), "Rayleigh estimator metadata mismatch")
        check(record["volume_direct_sampling_reason"] == "explicit-" + direct,
              "Rayleigh direct strategy was silently replaced")
        validate_upload(record)
        if counted:
            check(set(record["aov"]) == set(AOVS), "Rayleigh AOV export set changed")
            counters = record["volume_statistics"]
            check(counters["coefficient_queries"] > 0 and counters["intervals"] > 0,
                  "Rayleigh fixture did not exercise actual transport")
            check(all(type(v) in (int, float) and math.isfinite(v) and v >= 0 for v in counters.values()),
                  "Rayleigh volume counters are invalid")
            check((counters["direct_attempts"] > 0) == (mode == "mis-rrt"),
                  "Rayleigh fixture did not exercise its requested direct estimator")
        if preview:
            check(record["displayed_spp"] == SPP, "Rayleigh preview did not publish the final Film")
        images = read_images(directory, name, counted)
        summary["records"].append({"name": name, "mode": mode, **expected,
            "metadata_sha256": digest(directory / f"{name}.json"),
            "raw_exr_sha256": {key: hashlib.sha256(data).hexdigest() for key, data in images.items()},
            "submissions": record["timing"]["submissions"], "statistics": record.get("volume_statistics")})
        write_json(summary_path, summary)
        return name, images, record

    def same(first, second, all_images=False):
        check(first[1] == second[1] if all_images else first[1]["beauty"] == second[1]["beauty"],
              "Rayleigh exact Film/AOV replay mismatch: " + first[0] + " versus " + second[0])
        if all_images:
            check(first[2]["volume_statistics"] == second[2]["volume_statistics"],
                  "Rayleigh preview changed committed counters")
        summary["exact_comparisons"].append({"first": first[0], "second": second[0],
            "scope": "beauty/AOVs/counters" if all_images else "beauty"})

    try:
        for mode in modes:
            plain, counted = render(mode), render(mode, counted=True)
            same(plain, counted)
            if options.preview:
                same(counted, render(mode, counted=True, preview=True), all_images=True)
        check(len(summary["records"]) == render_count, "Rayleigh bounded render matrix changed")
        provenance()
        check(time.monotonic() < deadline, "Rayleigh CLI total deadline exceeded")
        summary["verification"] = "passed"
    except Exception as error:
        summary["verification"], summary["error"] = "failed", str(error)
        raise
    finally:
        write_json(summary_path, summary)
    print("Rayleigh CLI contracts passed: " + ", ".join(modes) + "; " + str(summary_path))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("backend", choices=("vulkan", "metal", "cpu"))
    parser.add_argument("--mode", choices=("all", *MODES), default="all")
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
        with tempfile.TemporaryDirectory(prefix="sowilo-rayleigh-cli-") as directory:
            verify(options, Path(directory))


if __name__ == "__main__":
    main()
