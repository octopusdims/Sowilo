"""Small native SPPM regressions with analytic direct and specular transport."""
import copy
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

exe = Path(sys.argv[1]).resolve()
backend = sys.argv[2]
size = 16
radius = 0.2
photons = 65537  # Exercise partial threadgroups.


def quad(name, extent, z):
    return dict(id=name, type="quad", p0=[-extent, -extent, z], p1=[extent, -extent, z],
                p2=[extent, extent, z], p3=[-extent, extent, z])


def receiver():
    return {
        "format": "sowilo.scene",
        "integrator": {"type": "sppm", "spp": 2, "depth": 2, "seed": 39},
        "camera": {"type": "orthographic", "scale": 0.4, "origin": [0, 0, 0.8], "target": [0, 0, 0]},
        "film": {"resolution": [size, size]},
        "surfaces": [{"id": "mat", "type": "matte", "color": [0.8] * 3}],
        "geometry": [quad("plane", 2, 0)],
        "instances": [{"id": "receiver", "surface": "mat", "geometry": "plane"}],
    }


def invoke(scene, *options, code=0):
    path = root / "input.json"
    path.write_text(json.dumps(scene), encoding="utf-8")
    cmd = [str(exe), str(path), "--backend", backend, *map(str, options)]
    if "--validate" not in options and "--log" not in options:
        cmd.extend(["--log", str(root / "render.log")])
    result = subprocess.run(cmd, cwd=root, text=True, encoding="utf-8", errors="replace", capture_output=True,
                            timeout=180)
    assert result.returncode == code, (cmd, result.returncode, result.stdout, result.stderr)
    assert "Vulkan validation error:" not in result.stderr and "SYNC-HAZARD" not in result.stderr, result.stderr
    return result


def render(name, scene, *options):
    invoke(scene, "--path", root, "--out", name, "--film", "pfm", "--log", root / (name + ".log"), *options)
    record = json.loads((root / (name + ".json")).read_text(encoding="utf-8"))
    assert record["backend"] == backend and record["spp"] == record["requested_spp"] == record["submitted_spp"]
    assert not record["cancelled"] and not record["numerics"]["failed_pixels"]
    assert record["integrator"] == "sppm" and record["kernel_preparation"]["kernels"]
    assert not record["mnee"] and "mnee_statistics" not in record and "mnee_trial_batch" not in record
    assert record["scheduling"]["max_spp"] == 1
    assert [s["sample_count"] for s in record["timing"]["submissions"]] == [1] * record["spp"]
    stats = record["sppm"]
    submissions = record["timing"]["submissions"]
    assert stats["submission_count"] == len(submissions) == record["spp"]
    for field in ("dispatch_count", "dependency_count"):
        assert stats[field] == sum(row[field] for row in submissions)
    assert all(math.isfinite(row["submit_cpu_ms"]) and row["submit_cpu_ms"] >= 0 for row in submissions)
    assert stats["dependency_count"] >= stats["submission_count"]  # Camera writes feed update.
    stages = {"camera", "update"}
    if stats["emitted_photons"]:
        stages.update(("clear_and_trace", "index", "gather"))
    if stats["stage_ms"]:
        assert set(stats["stage_ms"]) == stages
        assert all(math.isfinite(ms) and ms >= 0 for ms in stats["stage_ms"].values())
    with (root / (name + ".pfm")).open("rb") as image:
        assert image.readline().strip() == b"PF"
        assert list(map(int, image.readline().split())) == [size, size]
        dtype = "<f4" if float(image.readline()) < 0 else ">f4"
        pixels = np.fromfile(image, dtype=dtype).reshape(size, size, 3)
    assert np.isfinite(pixels).all() and pixels.min() >= 0
    return pixels, record["sppm"]


with tempfile.TemporaryDirectory(prefix="sowilo-sppm-") as directory:
    root = Path(directory)
    dark = receiver()
    black, stats = render("dark", dark)
    assert not black.any() and stats["photon_hits"] == stats["emitted_photons"] == 0
    assert stats["dispatch_count"] == 2 * stats["submission_count"]
    assert stats["photons_per_iteration"] == size * size and stats["initial_radius"] > 0
    assert math.isclose(stats["initial_radius"], stats["mean_radius"], rel_tol=1e-5)

    visible = receiver()
    visible["integrator"]["type"] = "path"
    visible["area_emitters"] = [{"id": "light", "type": "area", "radiance": [1, 2, 3]}]
    visible["instances"][0]["area_emitter"] = "light"
    image, stats = render("visible", visible, "--integrator", "sppm", "--depth", 0)
    np.testing.assert_allclose(image, np.broadcast_to([1, 2, 3], image.shape), rtol=1e-5)
    assert stats["photon_hits"] == stats["emitted_photons"] == 0

    direct = receiver()
    direct["lights"] = [{"id": "source", "type": "point", "position": [0, 0, 3], "intensity": [61] * 3}]
    # This plane can only receive direct light. First-hit photon deposits
    # would incorrectly double the analytical value at greater depth.
    for depth in (1, 2):
        image, stats = render(f"direct-{depth}", direct, "--depth", depth, "--initial-radius", radius,
                              "--photons-per-iteration", photons)
        assert stats["photon_hits"] == 0
        assert stats["emitted_photons"] == (0 if depth == 1 else 2 * photons)
        assert math.isclose(stats["mean_radius"], radius, rel_tol=1e-5)
        assert math.isclose(float(image.mean()), 0.8 * 61 / (9 * math.pi), rel_tol=0.02)

    # A parallel glass plate replaces 0.5 m of a 3 m free-space ray.
    # Near normal incidence its angular footprint has effective distance
    # 2.5 + 0.5 / eta. The two interfaces each transmit 96% of the power.
    slab = copy.deepcopy(direct)
    slab["camera"]["scale"] = 0.1
    slab["surfaces"].append(dict(id="glass", type="dielectric", roughness=0, ior=1.5))
    slab["geometry"].append(dict(id="plate", type="box", min=[-2, -2, 1], max=[2, 2, 1.5]))
    slab["instances"].append(dict(id="plate", geometry="plate", surface="glass", reverse_orientation=True))
    slab["integrator"].update(initial_radius=radius, photons_per_iteration=2 * photons)
    blocked, info = render("slab-short", slab, "--depth", 2)
    assert not blocked.any() and info["photon_hits"] == 0
    transmitted, info = render("slab", slab, "--depth", 3, "--spp", 4)
    target = 0.8 * 61 * 0.96**2 / (math.pi * (2.5 + 0.5 / 1.5)**2)
    assert info["photon_hits"] > 0
    assert math.isclose(float(transmitted.mean()), target, rel_tol=0.15), (transmitted.mean(), target)
    print("Glass slab (measured, paraxial)", float(transmitted.mean()), target, flush=True)

    # A black card occludes every camera-visible point from the real light.
    # A perfect planar reflector at x=1 creates a virtual light at (2, 0, 3).
    # At depth 2 the only possible transport is light -> mirror -> receiver.
    reflected = copy.deepcopy(direct)
    reflected["surfaces"] += [
        {"id": "black", "type": "matte", "color": [0] * 3},
        {"id": "mirror", "type": "conductor", "roughness": 0, "eta": [0.1] * 3, "k": [10] * 3},
    ]
    reflected["geometry"] += [
        quad("card", 0.4, 1.5),
        dict(id="side", type="quad", p0=[1, -1, 0.5], p1=[1, -1, 2.5],
             p2=[1, 1, 2.5], p3=[1, 1, 0.5]),
    ]
    reflected["instances"] += [
        dict(id="card", geometry="card", surface="black"),
        dict(id="side", geometry="side", surface="mirror"),
    ]
    reflected["integrator"].update(initial_radius=radius, photons_per_iteration=photons, sppm_alpha=0.5)
    shadow, _ = render("shadow", reflected, "--depth", 1)
    assert not shadow.any()
    first, one = render("first", reflected, "--spp", 1)
    later, four = render("later", reflected, "--spp", 4)
    assert first.mean() > 0 and four["photon_hits"] > one["photon_hits"] > 0
    assert four["emitted_photons"] == 4 * photons and four["sppm_alpha"] == 0.5
    assert four["dispatch_count"] == 4 * 7 and four["submission_count"] == 4
    assert math.isclose(one["mean_radius"], radius * math.sqrt(0.5), rel_tol=0.01)
    assert 0 < four["mean_radius"] < one["mean_radius"] < radius
    # Allow sampling error, finite kernel support and the near-unit Fresnel factor.
    expected = 0.8 * 61 * 3 / (math.pi * 13 ** 1.5)
    assert math.isclose(float(later.mean()), expected, rel_tol=0.35), (later.mean(), expected, four)

    # Depth 2 uses one deposit slot per photon. With independent sampling and
    # seed 9832, photon 0 goes upwards, but photon 2^20 reflects to (0.046,
    # -0.015, 0). Zoom in so that every pixel's disk includes that last photon.
    # Reusing local index 0 in the second block would miss it entirely.
    block = 1 << 20
    zoomed = copy.deepcopy(reflected)
    zoomed["camera"]["scale"] = 0.04
    zoomed["integrator"].update(sampler="independent", seed=9832, depth=2, spp=1)
    full, before = render("full-block", zoomed, "--photons-per-iteration", block)
    tail, after = render("one-more", zoomed, "--photons-per-iteration", block + 1)
    assert before["emitted_photons"] == block and after["emitted_photons"] == block + 1
    assert before["submission_count"] == after["submission_count"] == 1
    assert before["dispatch_count"] == 7 and after["dispatch_count"] == 12
    assert after["dependency_count"] > before["dependency_count"]
    assert after["photon_hits"] == before["photon_hits"] + size * size, (before, after)
    assert math.isclose(float(tail.mean()), expected, rel_tol=0.2), (tail.mean(), expected, after)
    assert math.isclose(after["mean_radius"], radius * math.sqrt(0.5), rel_tol=1e-5)
    # Remove the photon-count normalization. A single near-lossless reflection
    # adds 4*pi*I times the diffuse BSDF divided by the initial disk area.
    extra = tail.astype(np.float64) * (block + 1) - full.astype(np.float64) * block
    np.testing.assert_allclose(extra, 4 * 61 * 0.8 / (math.pi * radius ** 2), rtol=0.02)

    # Replace the point with a small, two-sided area emitter of equal normal
    # intensity. Only the downward hemisphere can reach the receiver via the
    # mirror. Its projected area contributes one more cosine than a point.
    area = copy.deepcopy(reflected)
    del area["lights"]
    intensity = np.array([61, 30.5, 15.25])
    area["area_emitters"] = [dict(id="source", type="area", double_sided=True,
                                  radiance=(intensity / 0.2 ** 2).tolist())]
    area["geometry"].append(quad("lamp", 0.1, 3))
    area["instances"].append(dict(id="lamp", geometry="lamp", surface="black", area_emitter="source"))
    indirect, stats = render("area-mirror", area, "--spp", 4)
    assert stats["emitted_photons"] == 4 * photons and stats["photon_hits"] > 0
    np.testing.assert_allclose(indirect.mean(axis=(0, 1)), 0.8 * intensity * 9 / (math.pi * 13 ** 2), rtol=0.25)

    # Use one marked mirror for both estimates. Explicitly selecting another
    # integrator must neither inherit its competitor nor hide a CLI conflict.
    shared = copy.deepcopy(reflected)
    shared["instances"][-1]["mnee_caster"] = True
    invoke(shared, "--validate", "--integrator", "path", "--mnee")
    invoke(shared, "--integrator", "path", "--mnee", "--mnee-statistics",
           "--path", root, "--out", "as-path", "--film", "pfm")
    record = json.loads((root / "as-path.json").read_text(encoding="utf-8"))
    assert record["integrator"] == "path" and record["mnee"] and "sppm" not in record
    assert record["mnee_statistics"]["connections"] > 0
    for flags in (("--mnee",), ("--mnee-statistics",), ("--mnee-trial-batch", 4)):
        assert "MNEE" in invoke(shared, *flags, code=1).stderr
    shared["integrator"]["mnee"] = True
    assert "mnee" in invoke(shared, "--validate", code=1).stderr.lower()
    shared["integrator"] = dict(type="path", mnee=True, depth=2, spp=2, seed=39)
    invoke(shared, "--validate")
    invoke(shared, "--validate", "--integrator", "sppm")
    assert "MNEE" in invoke(shared, "--integrator", "sppm", "--mnee", code=1).stderr
    _, switched = render("as-sppm", shared, "--integrator", "sppm",
                         "--initial-radius", radius, "--photons-per-iteration", photons)
    assert switched["photon_hits"] > 0
    assert "mnee_caster" in invoke(direct, "--validate", "--integrator", "path", "--mnee", code=1).stderr

    invoke(reflected, "--validate", "--integrator", "path")
    invoke(reflected, "--validate", "--integrator", "sppm", "--sppm-alpha", 0.7)
    for flags in (("--color-mode", "spectral"), ("--aov", "ng"), ("--volume-statistics",)):
        result = invoke(reflected, "--log", root / "invalid.log", *flags, code=1)
        assert "SPPM" in result.stderr
    reflected["film"]["max_component"] = 10
    assert "max_component" in invoke(reflected, "--validate", code=1).stderr
print("SPPM emission, direct illumination, mirror caustics and progressive updates passed")
