"""Small linear-film, end-to-end tests for smooth manifold connections."""

import cmath
import json
import math
import os
import statistics
import struct
import subprocess
import sys
import tempfile
from array import array
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from mnee_scenes import add, extended, mirror, prism, slab


def fresnel(c):
    """Unpolarized power via complex Snell refraction, independent of the shader."""
    eta = complex(0.2, 3)
    ct = cmath.sqrt(1 - (1 - c * c) / (eta * eta))
    return (
        abs((c - eta * ct) / (c + eta * ct)) ** 2
        + abs((eta * c - ct) / (eta * c + ct)) ** 2
    ) / 2


def reference(kind, n=80):
    if kind == "cutout":
        return 0.5 * reference("point", n)
    if kind == "stack":
        return 0.8 / math.pi * 0.96**12
    if kind == "slab":
        return 0.8 / math.pi * 0.96**2
    if kind == "nested":
        return reference("slab") * 0.96**2
    if kind == "absorption":
        return reference("slab") * math.exp(-0.25)
    if kind == "directional":
        return 0.8 / math.pi * fresnel(math.sqrt(0.5)) * math.sqrt(0.5)
    if kind == "tir":
        return 0.8 / math.pi * math.sqrt(0.75)
    # The mirror image of the point light is (2,0,2). Integrate the
    # complete camera footprint, including the angular Fresnel variation.
    total = 0
    for i in range(n):
        for j in range(n):
            x = 2 + 0.4 * ((i + 0.5) / n - 0.5)
            y = 0.4 * ((j + 0.5) / n - 0.5)
            r = math.sqrt(x * x + y * y + 4)
            total += 16 / r**3 * fresnel(x / r)
    return 0.8 / math.pi * total / (n * n) * (2 if kind == "pair" else 1)


def curved_jacobian(mapped=False):
    # Shoot perturbed unit rays at the explicit OBJ plane. Both tangent
    # vectors span one steradian locally. Project onto the final normal.
    from math import sqrt

    h = 1e-5

    def trace(u, v):
        d = [(1 - v) / sqrt(2), u, (1 + v) / sqrt(2)]
        p = [x / d[0] for x in d]
        slope = 103 / 510 if mapped else 0.2
        n = [1, -0.3 * p[1], -slope * (p[2] - 1)]
        k = 2 * sum(x * y for x, y in zip(d, n)) / sum(x * x for x in n)
        w = [x - k * y for x, y in zip(d, n)]
        t = (2 + p[0] - p[2]) / (w[2] - w[0])
        return p[1] + t * w[1], (p[0] + p[2] + t * (w[0] + w[2])) / sqrt(2)

    a, b = (
        [(x - y) / (2 * h) for x, y in zip(trace(u, v), trace(-u, -v))]
        for u, v in [(h, 0), (0, h)]
    )
    return abs(a[0] * b[1] - b[0] * a[1])


def render(exe, backend, folder, name, doc, spp, *opts):
    path = folder / (name + ".json")
    path.write_text(json.dumps(doc))
    cmd = [
        str(exe),
        str(path),
        "--backend",
        backend,
        "--film",
        "pfm",
        "--size",
        "56",
        "56",
        "--spp",
        str(spp),
        "--path",
        str(folder / name),
        "--log",
        str(folder / (name + ".log")),
        "--mnee-statistics",
        *opts,
    ]
    subprocess.run(
        cmd,
        cwd=folder,
        check=True,
        env=dict(os.environ, SOWILO_NO_PROGRESS="1"),
        stdout=subprocess.DEVNULL,
        timeout=260,
    )
    with (folder / name / (name + ".pfm")).open("rb") as stream:
        assert stream.readline().strip() == b"PF"
        assert stream.readline().split() == [b"56", b"56"]
        little = float(stream.readline()) < 0
        rgb = array("f")
        rgb.fromfile(stream, 56 * 56 * 3)
        if little != (sys.byteorder == "little"):
            rgb.byteswap()
        assert all(math.isfinite(f) for f in rgb)
    meta = json.loads((folder / name / (name + ".json")).read_text())
    assert meta["numerics"]["failed_pixels"] == 0
    assert meta["integrator"] == "path" and "sppm" not in meta
    assert meta["mnee"] == ("--no-mnee" not in opts)
    assert ("mnee_statistics" in meta) == meta["mnee"]
    return rgb, meta.get("mnee_statistics", {})


def cutout_mirror(folder, light="point"):
    scene = mirror(light)
    (folder / "mask.pfm").write_bytes(
        b"PF\n4 1\n-1\n" + struct.pack("<12f", *([0.0] * 3 + [1.0] * 6 + [0.0] * 3))
    )
    scene["textures"].append(
        dict(
            id="mask",
            type="image",
            filename="mask.pfm",
            value_type="float",
            channel="r",
            coordinates={"type": "uv_mapping"},
        )
    )
    if light == "area":
        # At mip zero the emitter samples only opaque texels. The large V
        # gradient forces trilinear filtering to the 50% mip on every path.
        (folder / "light.obj").write_text(
            "v -0.7 -0.7 2\nv 0.7 -0.7 2\nv 0.7 0.7 2\nv -0.7 0.7 2\n"
            "vt 0.45 0\nvt 0.55 0\nvt 0.55 64\nvt 0.45 64\n"
            "f 1/1 2/2 3/3\nf 3/3 4/4 1/1\n"
        )
        scene["geometry"][2] = dict(id="light", type="obj", filename="light.obj")
        scene["instances"][2]["alpha_texture"] = "mask"
        return scene

    # Just below the point source, reflected rays meet the opaque middle
    # of the mask. Their footprints cover the whole pattern (50% coverage).
    (folder / "baffle.obj").write_text(
        "v 0.002 -0.002 1.996\nv 0.006 -0.002 1.996\n"
        "v 0.006 0.002 1.996\nv 0.002 0.002 1.996\n"
        "vt 0 0\nvt 1 0\nvt 1 1\nvt 0 1\nf 1/1 2/2 3/3\nf 3/3 4/4 1/1\n"
    )
    add(
        scene,
        dict(id="baffle", type="obj", filename="baffle.obj"),
        "black",
        alpha_texture="mask",
    )
    return scene


def main():
    exe = Path(sys.argv[1]).resolve()
    backend = sys.argv[2]
    with tempfile.TemporaryDirectory(prefix="sowilo-mnee-") as directory:
        folder = Path(directory)
        scenes = {
            name: mirror(name) for name in ("point", "spot", "directional", "area")
        }
        scenes["slab"] = slab()
        scenes["cutout"] = cutout_mirror(folder)
        scenes["cutout-area"] = cutout_mirror(folder, "area")
        extended(folder, scenes)
        area_cases = {"area", "mapped-area", "cutout-area"}
        for kind, scene in scenes.items():
            spp = 128 if kind in area_cases else {"nested": 384, "stack": 192}.get(kind, 48)
            a, counts = render(exe, backend, folder, kind, scene, spp)
            b, _ = render(exe, backend, folder, kind + "-pt", scene, spp, "--no-mnee")
            assert counts["candidates"] == sum(
                counts[k]
                for k in ["projection_failed", "converged", "singular", "stalled"]
            )
            extra = (sum(a) - sum(b)) / len(a)
            if kind in area_cases:
                assert counts["pt_owned"] > 0 and counts["connections"] > 0
                print(kind, sum(a) / len(a), sum(b) / len(b), flush=True)
                assert abs(sum(a) / sum(b) - 1) < 0.02
            elif kind in ("curved", "mapped"):
                # All paths in this tiny footprint have effectively the same
                # scattering factor. Divide out the realized inverse draws.
                k = math.sqrt(0.5)
                observed = (
                    (0.8 / math.pi)
                    * k
                    * 8
                    * fresnel(k)
                    * counts["inverse_trials"]
                    / (56**2 * spp * extra)
                )
                expected = curved_jacobian(kind == "mapped")
                print(kind, observed, expected, flush=True)
                assert abs(observed / expected - 1) < 1e-3
            elif kind == "blocked":
                assert counts["connections"] == 0 and a == b
            elif kind == "fog":
                print(kind, extra, flush=True)
                assert extra > 0 and counts["connections"] > 0
            else:
                expected = reference(kind)
                print(kind, extra, expected, flush=True)
                assert abs(extra / expected - 1) < 0.02
        a, c = render(
            exe, backend, folder, "one", scenes["point"], 4, "--mnee-trial-batch", "1"
        )
        b, d = render(
            exe, backend, folder, "many", scenes["point"], 4, "--mnee-trial-batch", "16"
        )
        assert (
            c["resumes"] > d["resumes"] and c["inverse_trials"] == d["inverse_trials"]
        )
        assert a == b, "trial scheduling changed the film"
        print(
            "Identical film from two trial schedules", c["inverse_trials"], flush=True
        )
        spectral = prism(folder)
        colored, _ = render(exe, backend, folder, "white", spectral, 256)
        dark, _ = render(
            exe, backend, folder, "no_connection", spectral, 16, "--no-mnee"
        )
        # A few ordinary paths can bounce back to a lit patch of the screen.
        # Measure the missing band over the film, rather than requiring every
        # pixel to be black.
        control_ratio = sum(map(abs, dark)) / sum(map(abs, colored))
        print("Ordinary PT / MNEE absolute signal", control_ratio, flush=True)
        assert control_ratio < 0.01

        def centroids(pixels):
            coordinates = []
            for k in range(3):
                weights = [max(value, 0) for value in pixels[k::3]]
                coordinates.append(
                    sum(i % 56 * w for i, w in enumerate(weights)) / sum(weights)
                )
            return coordinates

        red, green, blue = centroids(colored)
        print("Dispersive slit RGB centroids", red, green, blue, flush=True)
        assert red + 1 < green < blue - 1
        del spectral["surfaces"][2]["abbe_number"]
        fixed, _ = render(exe, backend, folder, "fixed_ior", spectral, 256)
        achromatic = centroids(fixed)
        print("Constant IOR", *achromatic, flush=True)
        assert max(achromatic) - min(achromatic) < 0.5

        # Keep the original camera and vary both the primary and solver seeds.
        estimates = []
        for seed in (0, 1, 177, 7331, 12345):
            opts = ["--seed", str(seed)]
            x, _ = render(
                exe, backend, folder, "replica" + str(seed), scenes["pair"], 16, *opts
            )
            y, _ = render(
                exe,
                backend,
                folder,
                "control" + str(seed),
                scenes["pair"],
                16,
                "--no-mnee",
                *opts,
            )
            estimates.append((sum(x) - sum(y)) / len(x))
        mean = statistics.mean(estimates)
        radius = 2.776 * statistics.stdev(estimates) / math.sqrt(len(estimates))
        print(
            "Two roots / 5 seeds, mean and 95% Student interval",
            mean,
            mean - radius,
            mean + radius,
            flush=True,
        )
        assert abs(mean / reference("pair") - 1) < 0.02


if __name__ == "__main__":
    main()
