"""Real OpenVDB import through rendering, scheduling, Film export and preview."""
import json
import re
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

binary, fixture, source = (Path(p).resolve() for p in sys.argv[1:4])
backend = sys.argv[4]
preview = len(sys.argv) > 5 and sys.argv[5] == "preview"


def execute(args):
    result = subprocess.run([str(a) for a in args], capture_output=True, text=True, encoding="utf-8", timeout=150)
    if result.returncode or re.search(r"Vulkan validation error:|SYNC-HAZARD|Shader Validation.*error", result.stderr):
        raise AssertionError(result.stdout + result.stderr)
    return result


with tempfile.TemporaryDirectory(prefix="sowilo-volume-cli-") as temporary:
    directory = Path(temporary)
    density = directory / "density.vdb"
    execute([fixture, density])
    document = json.loads(source.read_text(encoding="utf-8"))
    document["media"][0]["filename"] = density.as_posix()
    scene = directory / "scene.json"

    def render(name, extra=()):
        scene.write_text(json.dumps(document), encoding="utf-8")
        execute([binary, scene, "--backend", backend, "--volume-sampling", "functional", "--size", "24", "24", "--spp", "8", "--depth", "5",
                 "--seed", "128", "--film", "exr", "--path", directory, "--out", name, *extra])
        record = json.loads((directory / f"{name}.json").read_text(encoding="utf-8"))
        assert record["spp"] == 8 and record["numerics"]["failed_pixels"] == 0
        assert record["timing"]["startup"]["counts"]["volume_regions"] == 1
        return (directory / f"{name}.exr").read_bytes(), record

    expected, record = render("headless")
    counted, counters = render("counted", ["--volume-statistics"])
    assert counted == expected and counters["volume_statistics"]["coefficient_queries"] > 0
    assert render("aovs", ["--aov", "shadow,ng,ns,ns-raw"])[0] == expected
    if preview:
        actual, shown = render("preview", ["--preview"])
        assert actual == expected and shown["displayed_spp"] == 8
    assert record["timing"]["startup"]["counts"]["volume_density_bytes"] > 0
    assert record["timing"]["startup"]["counts"]["volume_majorant_bytes"] > 0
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
    print(f"{backend}: OpenVDB smoke/emission, Film/AOV consistency, pure volumes and requested preview passed")
