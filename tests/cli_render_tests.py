"""Exercise the user-facing render path, output records and automatic scheduling."""
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

exe = Path(sys.argv[1]).resolve()
scene = Path(sys.argv[2]).resolve()
# Accept binary scene [backend] [preview], preserving the original Vulkan invocation.
extra = sys.argv[3:]
backend = extra.pop(0) if extra and extra[0] in ("vulkan", "metal", "cpu") else "vulkan"
preview_requested = extra == ["preview"]
if extra and not preview_requested:
    raise ValueError("usage: cli_render_tests.py BINARY SCENE [vulkan|metal|cpu] [preview]")


def run(prefix, preview=False, quiet=False, scene_path=scene, sampler="independent", light="power", seed=19, aovs=False,
        view="standard", exposure=.25, color_mode=None):
    args = [str(exe), str(scene_path), "--backend", backend, "--size", "40", "32",
            "--spp", "4", "--depth", "4", "--seed", str(seed),
            "--sampler", sampler, "--light-sampler", light,
            "--tone", view, "--exposure", str(exposure), "--path", str(prefix.parent), "--out", prefix.name,
            "--film", "exr", "--log", str(prefix.parent / (prefix.name + ".log")), "--time"]
    if preview:
        args.append("--preview")
    if color_mode is not None:
        args += ["--color-mode", color_mode]
    if aovs:
        args += ["--aov", "ng,ns", "--aov", "shadow,ns-raw,ng"]
    env = dict(os.environ, SOWILO_NO_PROGRESS="1" if quiet else "0")
    try:
        result = subprocess.run(args, text=True, encoding="utf-8", capture_output=True, timeout=120, env=env)
    except subprocess.TimeoutExpired as error:
        for captured, stream in ((error.stdout, sys.stdout), (error.stderr, sys.stderr)):
            if isinstance(captured, bytes):
                captured = captured.decode(errors="replace")
            print(captured or "", end="", file=stream, flush=True)
        raise
    print(result.stdout, end="")
    print(result.stderr, end="", file=sys.stderr)
    if result.returncode or re.search(r"Vulkan validation error:|SYNC-HAZARD", result.stderr):
        raise AssertionError(f"renderer exited {result.returncode}; stderr:\n{result.stderr}")
    metadata = json.loads(prefix.with_suffix(".json").read_text(encoding="utf-8"))
    assert metadata["scene"] == scene_path.absolute().as_posix()
    assert metadata["format"] == "sowilo.render" and "format_version" not in metadata
    assert metadata["color_mode"] == (color_mode or "rgb")
    assert metadata["spp"] == metadata["requested_spp"] == 4 and metadata["seed"] == seed
    assert metadata["sampler"] == sampler and metadata["light_sampler"] == light
    assert metadata["tone_mapping"] == view and metadata["exposure_ev"] == exposure
    assert metadata["width"] == 40 and metadata["height"] == 32 and metadata["depth"] == 4
    assert metadata["preview"] == preview and not metadata["cancelled"]
    assert metadata["device"] and metadata["backend"] == backend
    for component in ("sowilo", "runes"):
        assert re.fullmatch(r"[0-9a-f]{40}", metadata[component]["commit"])
        assert type(metadata[component]["dirty"]) is bool
    assert "batch_spp" not in metadata and "batches" not in metadata["timing"]
    startup = metadata["timing"]["startup"]
    assert {"json_read", "json_parse", "instance_conversion"} <= startup["cpu_operation_ms"].keys()
    assert startup["counts"]["scene_instances"] > 0 and startup["counts"]["json_bytes"] > 0
    assert all(value >= 0 for value in startup["cpu_operation_ms"].values())
    assert metadata["scheduling"] == {
        "mode": "automatic", "first_spp": 1, "max_spp": 64, "target_ms": 16 if preview else 100,
        "smoothing": .25, "max_growth": 2, "poll_ms": 5, "preview_hz": 30, "progress_ms": 100}
    records = metadata["timing"]["submissions"]
    assert records[0]["sample_count"] == 1
    previous = 1
    completed = 0
    for record in records:
        assert record["first_sample"] == completed and 1 <= record["sample_count"] <= min(64, previous * 2)
        previous = record["sample_count"]
        completed += previous
        assert record["completed_spp"] == completed and record["cpu_ms"] >= 0
        assert record["gpu_ms"] is None or record["gpu_ms"] >= 0
        assert math.isfinite(record["elapsed_ms"]) and record["elapsed_ms"] >= 0
    assert completed == 4 == metadata["submitted_spp"]
    frames = metadata["timing"]["preview_updates"]
    if preview:
        assert frames[0]["completed_spp"] == 1 and frames[-1]["completed_spp"] == 4
        assert metadata["displayed_spp"] == 4
        for a, b in zip(frames, frames[1:-1]):
            assert b["sample_elapsed_ms"] - a["sample_elapsed_ms"] >= 1000 / 30 - .001
    else:
        assert frames == [] and metadata["displayed_spp"] == 0
    assert "Stage timings" in result.stdout and "\x1b" not in result.stderr
    progress = [int(n) for n in re.findall(r"(\d+)/4 SPP", result.stderr)]
    if quiet:
        assert progress == [] and "ETA" not in result.stderr
    else:
        assert progress[0] == 0 and progress[-1] == 4 and "ETA" in result.stderr
        assert progress == sorted(progress)
        assert set(progress) <= {0, *(r["completed_spp"] for r in records)}
    assert "Completed submission CPU:" in result.stdout and "GPU:" in result.stdout and "First completed submission" in result.stdout
    assert set(metadata["timing"]["preparation_phases_cpu_ms"]) == {
        "upload_scene_and_build", "prepare_render_resources", "upload_integrator", "record_kernel", "compile_kernel"}
    log = prefix.with_suffix(".log").read_text(encoding="utf-8")
    assert "[INFO] [stage]" in log and "[INFO] [output]" in log and "\x1b" not in log
    assert metadata["film"] == "exr" and metadata["outputs"]["beauty"] == prefix.with_suffix(".exr").as_posix()
    exr = prefix.with_suffix(".exr").read_bytes()
    assert exr[:4] == b"\x76\x2f\x31\x01"
    assert not prefix.with_suffix(".png").exists(), "unrequested image format written"
    if aovs:
        assert set(metadata["aov"]) == {"shadow", "ng", "ns", "ns-raw"}
        for name in metadata["aov"]:
            assert Path(metadata["outputs"][name]).read_bytes()[:4] == exr[:4]
    return exr


with tempfile.TemporaryDirectory(prefix="sowilo-cli-") as directory:
    directory = Path(directory)
    one = run(directory / "one")
    assert run(directory / "rgb_explicit", color_mode="rgb") == one, "explicit RGB changed rendered samples"
    assert run(directory / "quiet", quiet=True, view="reinhard", exposure=-2) == one, "progress or display settings changed linear pixels"
    if preview_requested:
        assert run(directory / "preview", preview=True, view="reinhard") == one, "preview changed rendered samples"
    # Cornell uses built-in geometry, so its exact JSON can be relocated without assets.
    localized_scene = directory / "中文场景.json"
    localized_scene.write_bytes(scene.read_bytes())
    assert run(directory / "localized", scene_path=localized_scene) == one
    assert run(directory / "中文输出", aovs=True) == one, "AOV changed beauty"
    assert run(directory / "high_seed", seed=19 + 2**32) != one, "independent seed high bits ignored"
    for light in ("power", "uniform", "bvh"):
        sobol = run(directory / (light + "_sobol"), sampler="sobol", light=light, seed=2**63 + 19)
        assert run(directory / (light + "_split"), quiet=True, sampler="sobol", light=light, seed=2**63 + 19) == sobol
        assert run(directory / (light + "_aovs"), quiet=True, sampler="sobol", light=light, seed=2**63 + 19, aovs=True) == sobol
        if preview_requested:
            assert run(directory / (light + "_preview"), preview=True, sampler="sobol", light=light, seed=2**63 + 19) == sobol
    spectral = run(directory / "spectral", sampler="sobol", color_mode="spectral")
    assert run(directory / "spectral_aovs", quiet=True, aovs=True, sampler="sobol", color_mode="spectral") == spectral
    if preview_requested:
        assert run(directory / "spectral_preview", preview=True, sampler="sobol", color_mode="spectral") == spectral
print("CLI output metadata, image formats, automatic scheduling and requested preview checks passed")
