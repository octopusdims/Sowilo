"""Reproducible small MNEE fixtures. Never modifies source scenes."""

import argparse
import json
import math
import struct
import zlib
from pathlib import Path


def quad(name, a, b, z, lo=-3, hi=3):
    return {
        "id": name,
        "type": "quad",
        "p0": [a, lo, z],
        "p1": [b, lo, z],
        "p2": [b, hi, z],
        "p3": [a, hi, z],
    }


def add(s, geometry, surface, **kwargs):
    name = geometry["id"]
    s["geometry"].append(geometry)
    s["instances"].append(dict(id=name, geometry=name, surface=surface, **kwargs))


def fixture():
    s = {
        "format": "sowilo.scene",
        "meters_per_unit": 1,
        "environment_medium": "air",
        "integrator": {
            "type": "path",
            "mnee": True,
            "spp": 32,
            "depth": 2,
            "sampler": "sobol",
        },
        "camera": {
            "type": "orthographic",
            "origin": [0, 0, 0.3],
            "target": [0, 0, 0],
            "scale": 0.4,
        },
        "film": {"resolution": [96, 64]},
        "textures": [],
        "media": [{"id": "air", "type": "vacuum"}],
        "surfaces": [
            {"id": "screen", "type": "matte", "color": [0.8] * 3},
            {"id": "black", "type": "matte", "color": [0] * 3},
            {"id": "glass", "type": "dielectric", "ior": 1.5, "roughness": 0},
            {
                "id": "metal",
                "type": "conductor",
                "eta": [0.2] * 3,
                "k": [3] * 3,
                "roughness": 0,
            },
        ],
        "geometry": [],
        "instances": [],
        "area_emitters": [],
        "lights": [],
    }
    add(s, quad("receiver", -5, 5, 0), "screen")
    return s


def mirror(light):
    s = fixture()
    # Vertical mirror x=1. Image of the source at (2,0,2).
    add(
        s,
        {
            "id": "mirror",
            "type": "quad",
            "p0": [1, -4, 0.02],
            "p1": [1, 4, 0.02],
            "p2": [1, 4, 3],
            "p3": [1, -4, 3],
        },
        "metal",
        mnee_caster=True,
    )
    if light == "directional":
        s["lights"] = [
            {"id": "sun", "type": light, "direction": [1, 0, -1], "irradiance": [1] * 3}
        ]
    elif light == "area":
        s["area_emitters"] = [
            {"id": "lamp", "type": "area", "radiance": [6] * 3, "double_sided": True}
        ]
        add(s, quad("light", -0.7, 0.7, 2, -0.7, 0.7), "black", area_emitter="lamp")
    else:
        source = {
            "id": "lamp",
            "type": light,
            "position": [0, 0, 2],
            "intensity": [8] * 3,
        }
        if light == "spot":
            source.update(direction=[1, 0, -1], inner_angle=15, outer_angle=20)
        s["lights"] = [source]
    return s


def slab():
    s = fixture()
    s["integrator"]["depth"] = 3
    # Native room boxes face inward. Glass interfaces need outward winding.
    add(
        s,
        {"id": "plate", "type": "box", "min": [-2, -2, 1], "max": [2, 2, 1.25]},
        "glass",
        mnee_caster=True,
        reverse_orientation=True,
    )
    s["lights"] = [
        {
            "id": "sun",
            "type": "directional",
            "direction": [0, 0, -1],
            "irradiance": [1] * 3,
        }
    ]
    return s


def mapped_mirror(out):
    # Bilinear tangent normal with known slopes around the chief ray. UVs
    # span eight world units so the 2x2 data stays at mip zero in this test.
    scene = mirror("spot")
    scene["camera"]["scale"] = 0.00002
    scene["geometry"][1] = {"id": "mirror", "type": "obj", "filename": "mapped.obj"}
    scene["surfaces"][3]["normal_texture"] = "slope"
    scene["textures"] = [
        {
            "id": "slope",
            "type": "image",
            "filename": "slope.png",
            "encoding": "linear",
            "coordinates": {"type": "uv_mapping"},
        }
    ]
    coords = [(-0.6, -0.6), (0.6, -0.6), (0.6, 0.6), (-0.6, 0.6)]
    lines = [f"v 1 {y} {1 + z}" for y, z in coords]
    lines += [f"vt {0.5 + y / 8} {0.5 + z / 8}" for y, z in coords]
    lines += ["f 1/1 2/2 3/3", "f 3/3 4/4 1/1"]
    (out / "mapped.obj").write_text("\n".join(lines) + "\n")

    def chunk(tag, data):
        return (
            struct.pack(">I", len(data))
            + tag
            + data
            + struct.pack(">I", zlib.crc32(tag + data))
        )

    rows = b"".join(bytes([0, 204, g, 255, 51, g, 255]) for g in (76, 179))
    (out / "slope.png").write_bytes(
        bytes.fromhex("89504e470d0a1a0a")
        + chunk(b"IHDR", struct.pack(">IIBBBBB", 2, 2, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(rows))
        + chunk(b"IEND", b"")
    )
    return scene


def stack(out, count=12):
    # Alternate winding on parallel planes within one marked mesh. At the
    # minimum depth only transmission at every interface reaches the sun.
    scene = slab()
    scene["integrator"]["depth"] = 1 + count
    scene["geometry"][1] = {"type": "obj", "id": "plate", "filename": "stack.obj"}
    scene["instances"][1].pop("reverse_orientation")
    lines = []
    for i in range(count):
        lines.extend(
            f"v {x} {y} {1 + i * 0.05}" for x, y in [(-3, -3), (3, -3), (3, 3), (-3, 3)]
        )
        a, b, c, d = range(1 + 4 * i, 5 + 4 * i)
        if not i % 2:
            a, d = d, a
            b, c = c, b
        lines.extend([f"f {a} {b} {c}", f"f {a} {c} {d}"])
    (out / "stack.obj").write_text("\n".join(lines) + "\n")
    return scene


def extended(out, scenes, stack_interfaces=12):
    mapped = mapped_mirror(out)
    scenes["mapped"] = mapped
    area = mirror("area")
    area["geometry"][1] = mapped["geometry"][1]
    area["textures"] = mapped["textures"]
    area["surfaces"][3] = mapped["surfaces"][3]
    scenes["mapped-area"] = area
    scenes["stack"] = stack(out, stack_interfaces)
    curved = mirror("spot")
    curved["camera"]["scale"] = 0.00002
    curved["geometry"][1] = {"id": "mirror", "type": "obj", "filename": "curved.obj"}
    points = [(-0.6, -0.6), (0.6, -0.6), (0.6, 0.6), (-0.6, 0.6)]
    lines = [f"v 1 {y} {1 + z}" for y, z in points]
    lines += [f"vn 1 {-y * 0.3} {-z * 0.2}" for y, z in points]
    lines += ["f 1//1 2//2 3//3", "f 3//3 4//4 1//1"]
    (out / "curved.obj").write_text("\n".join(lines) + "\n")
    scenes["curved"] = curved

    pair = mirror("point")
    pair["geometry"][1] = {"id": "mirror", "type": "obj", "filename": "pair.obj"}
    lines = [
        f"v {x} {y} {z}"
        for x in [-1, 1]
        for y, z in [(-4, 0.02), (4, 0.02), (4, 3), (-4, 3)]
    ]
    lines.extend(["f 1 2 3", "f 3 4 1", "f 5 6 7", "f 7 8 5"])
    (out / "pair.obj").write_text("\n".join(lines) + "\n")
    scenes["pair"] = pair

    tir = mirror("directional")
    tir["instances"][1]["surface"] = "glass"
    tir["lights"][0]["direction"] = [1, 0, -math.sqrt(3)]
    scenes["tir"] = tir

    blocked = mirror("spot")
    add(blocked, quad("baffle", 0.25, 0.75, 1.5), "black")
    scenes["blocked"] = blocked

    # An air pocket inside a solid slab. The two inner faces use the
    # opposite relative IOR, taken from the explicit medium assignments.
    nested = slab()
    nested["integrator"]["depth"] = 5
    nested["media"].append(
        {
            "id": "bulk",
            "type": "homogeneous",
            "ior": 1.5,
            "sigma_a": [0.0] * 3,
            "sigma_s": [0.0] * 3,
        }
    )
    nested["instances"][1].update(interior="bulk", exterior="air")
    add(
        nested,
        {"id": "pocket", "type": "box", "min": [-1, -1, 1.08], "max": [1, 1, 1.17]},
        "glass",
        mnee_caster=True,
        reverse_orientation=True,
        interior="air",
        exterior="bulk",
    )
    scenes["nested"] = nested

    for fog in [False, True]:
        medium = slab()
        medium["media"].append(
            {
                "id": "interior",
                "type": "homogeneous",
                "ior": 1.5,
                "sigma_a": [1] * 3,
                "sigma_s": [0] * 3,
            }
        )
        medium["instances"][1].update(interior="interior", exterior="air")
        if fog:
            medium["media"].append(
                {
                    "id": "mist",
                    "type": "homogeneous",
                    "sigma_a": [0] * 3,
                    "sigma_s": [0.6] * 3,
                }
            )
            medium["volumes"] = [
                {
                    "id": "fog",
                    "medium": "mist",
                    "min": [-1, -1, 0.01],
                    "max": [1, 1, 0.29],
                }
            ]
            medium["instances"][0]["surface"] = "black"
        scenes["fog" if fog else "absorption"] = medium


def mixed():
    # Two light measures and a second receiver can coexist on a replayed path.
    scene = mirror("area")
    scene["integrator"].update(depth=4, color_mode="spectral")
    scene["lights"] = [
        {"id": "pin", "type": "point", "position": [0, 0, 1.85], "intensity": [8, 8, 8]}
    ]
    scene["instances"][2]["translate"] = [-1.2, 0, 0]
    return scene


def prism(out):
    s = fixture()
    s["integrator"].update(depth=3, color_mode="spectral", spp=256)
    s["film"].update(resolution=[512, 288], tone="reinhard")
    s["camera"].update(origin=[-1.06, 0, 0.3], target=[-1.06, 0, 0], scale=0.67)
    s["surfaces"][2].update(ior=1.64, abbe_number=14.5)
    angle = math.radians(25)
    theta = math.asin(1.64 * math.sin(angle)) - angle
    s["lights"] = [
        {
            "id": "white",
            "type": "directional",
            "direction": [math.sin(theta), 0, -math.cos(theta)],
            "irradiance": [130] * 3,
        }
    ]
    h = 1.5 * math.tan(angle)
    vertices = [(0.5, 2.5), (-1, 2.5 + h), (-1, 2.5 - h)]
    lines = [f"v {x} {y} {z}" for y in [-1, 1] for x, z in vertices]
    lines += [
        "f 1 2 3",
        "f 6 5 4",
        "f 1 4 5",
        "f 1 5 2",
        "f 2 5 6",
        "f 2 6 3",
        "f 3 6 4",
        "f 3 4 1",
    ]
    (out / "prism.obj").write_text("\n".join(lines) + "\n")
    add(
        s,
        {"id": "flint", "type": "obj", "filename": "prism.obj"},
        "glass",
        mnee_caster=True,
    )
    slit = -0.3 - (3.5 - 0.8 * math.tan(angle) - 2.5) * math.tan(theta)
    add(s, quad("left", -6, slit - 0.015, 3.5), "black")
    add(s, quad("right", slit + 0.015, 6, 3.5), "black")
    return s


def portfolio(folder, name):
    path, marked = {
        "dispersion": ("dispersion/slit.json", ["core", "wafer", "crown"]),
        "dew": ("dew/scene.json", ["droplets"]),
        "vow": ("vow/scene.json", ["film", "pearls", "vow"]),
        "vow-water": ("vow/scene.json", ["film", "pearls"]),
        "vow-smooth": ("vow/scene.json", ["film", "pearls", "vow"]),
    }[name]
    src = folder / path
    s = json.loads(src.read_text(encoding="utf-8-sig"))

    def resolve(item):
        if isinstance(item, dict):
            for k, v in item.items():
                if k == "filename":
                    item[k] = (src.parent / v).resolve().as_posix()
                else:
                    resolve(v)
        if isinstance(item, list):
            for v in item:
                resolve(v)

    resolve(s)
    for key in ["initial_radius", "photons_per_iteration", "sppm_alpha"]:
        s["integrator"].pop(key, None)
    s["integrator"].update(type="path", mnee=True)
    for m in s["surfaces"]:
        if name == "dispersion" and m["id"] == "flint":
            m["abbe_number"] = 14.5
            s["integrator"]["color_mode"] = "spectral"
        if name == "vow-smooth" and m["id"] == "sunmetal":
            del m["normal_texture"]
    for instance in s["instances"]:
        if instance["id"] in marked:
            instance["mnee_caster"] = True
            marked.remove(instance["id"])
    assert not marked, marked
    return s


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--portfolio", type=Path)
    parser.add_argument(
        "--stack-interfaces",
        type=int,
        default=12,
        choices=range(2, 33, 2),
        help="Even number of refracting surfaces for the slab stress test",
    )
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    scenes = {kind: mirror(kind) for kind in ["point", "directional", "spot", "area"]}
    scenes.update(slab=slab(), prism=prism(args.out), mixed=mixed())
    extended(args.out, scenes, args.stack_interfaces)
    if args.portfolio:
        for name in ["dispersion", "dew", "vow", "vow-smooth", "vow-water"]:
            scenes[name] = portfolio(args.portfolio, name)
    for name, scene in scenes.items():
        (args.out / (name + ".json")).write_text(json.dumps(scene, indent=2) + "\n")


if __name__ == "__main__":
    main()
