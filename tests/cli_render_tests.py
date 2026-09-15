"""Exercise the user-facing render path, output records and batching."""
import json
from pathlib import Path
import re
import struct
import subprocess
import sys
import tempfile

exe = Path(sys.argv[1]).resolve()
scene = Path(sys.argv[2]).resolve()
# Accept binary scene [backend] [preview], preserving the original Vulkan invocation.
extra = sys.argv[3:]
backend = extra.pop(0) if extra and extra[0] in ("vulkan", "metal") else "vulkan"
preview_requested = extra == ["preview"]
if extra and not preview_requested:
    raise ValueError("usage: cli_render_tests.py BINARY SCENE [vulkan|metal] [preview]")


def run(prefix, batch, preview=False, scene_path=scene, sampler="independent", light="power", seed=19, aovs=False):
    args = [str(exe), str(scene_path), "--backend", backend, "--size", "40", "32",
            "--spp", "4", "--depth", "4", "--seed", str(seed), "--batch-spp", str(batch),
            "--sampler", sampler, "--light-sampler", light,
            "--exposure", "0.25", "--path", str(prefix.parent), "--out", prefix.name,
            "--film", "exr", "--log", str(prefix.parent / (prefix.name + ".log")), "--time"]
    if preview:
        args.append("--preview")
    if aovs:
        args += ["--aov", "ng,ns", "--aov", "shadow,ns-raw,ng"]
    try:
        result = subprocess.run(args, text=True, encoding="utf-8", capture_output=True, timeout=120)
    except subprocess.TimeoutExpired as error:
        for captured, stream in ((error.stdout, sys.stdout), (error.stderr, sys.stderr)):
            if isinstance(captured, bytes):
                captured = captured.decode(errors="replace")
            print(captured or "", end="", file=stream, flush=True)
        raise
    print(result.stdout, end="")
    print(result.stderr, end="", file=sys.stderr)
    if result.returncode or re.search(r"Vulkan validation error:|SYNC-HAZARD", result.stderr):
        raise AssertionError(result.stderr or f"renderer exited {result.returncode}")
    metadata = json.loads(prefix.with_suffix(".json").read_text(encoding="utf-8"))
    assert metadata["scene"] == scene_path.absolute().as_posix()
    assert metadata["format"] == "sowilo.render" and metadata["format_version"] == 1
    assert metadata["spp"] == metadata["requested_spp"] == 4 and metadata["seed"] == seed
    assert metadata["sampler"] == sampler and metadata["light_sampler"] == light
    assert metadata["width"] == 40 and metadata["height"] == 32 and metadata["depth"] == 4
    assert metadata["preview"] == preview and not metadata["cancelled"]
    assert metadata["device"] and metadata["backend"] == backend
    for component in ("sowilo", "runes"):
        assert re.fullmatch(r"[0-9a-f]{40}", metadata[component]["commit"])
        assert type(metadata[component]["dirty"]) is bool
    records = metadata["timing"]["batches"]
    assert len(records) == (4 + batch - 1) // batch
    completed = 0
    for record in records:
        assert record["first_sample"] == completed and record["sample_count"] > 0
        completed += record["sample_count"]
        assert record["completed_spp"] == completed and record["cpu_ms"] >= 0
        assert record["gpu_ms"] is None or record["gpu_ms"] >= 0
    assert "Stage timings" in result.stdout and "ETA" in result.stderr and "\x1b" not in result.stderr
    assert re.findall(r"(\d+)/4 SPP", result.stderr) == ["0", "1", "2", "3", "4"], \
        "progress must refresh after every spp, including inside a larger batch"
    assert "Completed batch CPU:" in result.stdout and "GPU:" in result.stdout and "First completed batch" in result.stdout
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
    one = run(directory / "one", 4)
    assert run(directory / "batches", 1) == one, "batching changed encoded linear or displayed pixels"
    if preview_requested:
        assert run(directory / "preview", 2, True) == one, "preview changed rendered samples"
    # Cornell uses built-in geometry, so its exact JSON can be relocated without assets.
    localized_scene = directory / "中文场景.json"
    localized_scene.write_bytes(scene.read_bytes())
    assert run(directory / "localized", 4, scene_path=localized_scene) == one
    assert run(directory / "中文输出", 4, aovs=True) == one, "AOV changed beauty"
    assert run(directory / "high_seed", 4, seed=19 + 2**32) != one, "independent seed high bits ignored"
    for light in ("power", "uniform", "bvh"):
        sobol = run(directory / (light + "_sobol"), 4, sampler="sobol", light=light, seed=2**63 + 19)
        assert run(directory / (light + "_split"), 3, sampler="sobol", light=light, seed=2**63 + 19) == sobol
        assert run(directory / (light + "_aovs"), 3, sampler="sobol", light=light, seed=2**63 + 19, aovs=True) == sobol
        if preview_requested:
            assert run(directory / (light + "_preview"), 2, True, sampler="sobol", light=light, seed=2**63 + 19) == sobol
print("CLI output metadata, image formats, batching and requested preview checks passed")
