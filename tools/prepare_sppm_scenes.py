#!/usr/bin/env python3
"""Prepare external scenes for the SPPM comparison under ignored out/.

Requires Python 3.10+, NumPy, Pillow and curl. To prepare only the public inputs:

    python tools/prepare_sppm_scenes.py plane slab slabs crab

Use --scene-pack to point at the private, LFS-populated Sowilo-scene checkout.
The Water Caustic scene also requires its local historical conversion, which can
be supplied separately with --water. Public research inputs are pinned by commit.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
from pathlib import Path
import posixpath
import shutil
import subprocess
import urllib.parse
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image

BBC = "mollnn/bound-caustics/b116d5326709cb5749a45be14c70105e224c9a9d"
PAPERS = {
    "plane": (BBC, "test/fig_plane/plane_mpg.xml"),
    "slab": (BBC, "test/fig_slab/slab_mpg.xml"),
    "slabs": ("mollnn/manifold-path-guiding/e59443c98a324e5a82641eef4e71fdefb597c466",
              "scenes/slabs/slabs_reproduce.xml"),
    "crab": ("JustinBenoist/NPPM/8a0a9f7586fb7939d845b5c4090ba715f6dc5e11",
             "scenes/scene_crab/scene.xml"),
}

NATIVE = {
    "water": "_work/participating-media-20260925/excluded/papers-2017-water-caustic",
    "glass": "scenes/glass-of-water",
    "sphere": "scenes/volumetric-caustic",
    "glass-matte": "scenes/glass-of-water",
}


def save_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def copy_asset(source, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists() or digest(source) != digest(target):
        shutil.copyfile(source, target)


def native_scene(name, root, args):
    source = args.water if name == "water" and args.water else args.scene_pack / NATIVE[name]
    if source.is_dir():
        source = source / "scene.json"
    if not source.is_file():
        option = "--water or --scene-pack" if name == "water" else "--scene-pack"
        raise FileNotFoundError(f"Missing {name} scene at {source}. Supply it with {option}.")
    scene = json.loads(source.read_text(encoding="utf-8"))
    changes = []
    if name == "sphere":
        # Remove the front boundary and gas together. Preserve the standalone
        # smooth dielectric sphere's IOR and its original mesh and placement.
        scene["instances"] = [inst for inst in scene["instances"] if inst["surface"] != "surface::2_FrontWall"]
        for inst in scene["instances"]:
            inst.pop("interior", None)
            inst.pop("exterior", None)
        for key in ("geometry", "surface"):
            used = {inst[key] for inst in scene["instances"]}
            field = "surfaces" if key == "surface" else key
            scene[field] = [entry for entry in scene[field] if entry["id"] in used]
        scene["media"] = [{"id": "medium::vacuum", "type": "vacuum"}]
        changes.append("Surface-only derivative. Removed the gas and its front boundary. Kept glass IOR 1.5.")
    elif name == "glass-matte":
        floor = next(item for item in scene["surfaces"] if item["id"] == "Floor")
        floor.clear()
        floor.update(id="Floor", type="matte", color=[0.7] * 3)
        scene["meta"] = [item for item in scene["meta"] if item["name"] != "variant"]
        changes.append("Derivative with a matte floor (linear RGB 0.7) in place of the original rough conductor.")
    if changes:
        scene["meta"].append({"name": "sppm_variant", "value": changes[0]})
    files = {"scene.json": digest(source)}
    for item in scene["geometry"]:
        if "filename" in item:
            relative = Path(item["filename"])
            if relative.anchor or ".." in relative.parts:
                raise ValueError(f"Expected an asset inside {source.parent}: {relative}")
            path = source.parent / relative
            files[item["filename"]] = digest(path)
            copy_asset(path, root / item["filename"])
    return scene, {"source": NATIVE[name], "inputs": files, "changes": changes}


def paper_inputs(name, cache):
    """Only fetch files referenced by the pinned XML. No external Python code runs."""
    pin, entry = PAPERS[name]

    def fetch(relative):
        if relative.startswith(("../", "/")) or relative == ".." or ":" in relative or "\\" in relative:
            raise ValueError(f"Expected a repository-relative path: {relative}")
        target = cache / pin / relative
        if not target.is_file():
            target.parent.mkdir(parents=True, exist_ok=True)
            url = "https://raw.githubusercontent.com/" + pin + "/" + urllib.parse.quote(relative)
            temporary = target.with_suffix(target.suffix + ".part")
            subprocess.run(["curl", "--globoff", "--fail", "--silent", "--show-error", "--location",
                            "--retry", "3", "--retry-all-errors", "--connect-timeout", "20",
                            "--max-time", "600", "--output", str(temporary), url], check=True)
            temporary.replace(target)
        return target

    xml_path = fetch(entry)
    xml = ET.parse(xml_path).getroot()
    filenames = sorted({node.get("value") for node in xml.findall(".//string[@name='filename']")})
    relative = [posixpath.normpath(posixpath.join(posixpath.dirname(entry), f)) for f in filenames]
    with ThreadPoolExecutor(max_workers=4) as pool:
        sources = dict(zip(filenames, pool.map(fetch, relative)))
    hashes = {entry: digest(xml_path)}
    hashes.update({path: digest(sources[f]) for path, f in zip(relative, filenames)})
    return xml, sources, {"source": f"https://raw.githubusercontent.com/{pin}/{entry}", "inputs": hashes}


def convert_obj(source, target):
    # Mitsuba triangulates n-gons as fans. Preserve all v/vt/vn data and corner
    # indices. Materials are bound by the XML, and all meshes supply normals.
    with source.open("rb") as src, target.open("wb") as dst:
        for line in src:
            if line.startswith((b"mtllib ", b"usemtl ", b"s ")):
                continue
            if line.startswith(b"f "):
                _, a, b, *others = line.split()
                for c in others:
                    dst.write(b"f " + a + b" " + b + b" " + c + b"\n")
                    b = c
            else:
                dst.write(line)


def vec(value):
    return [float(v) for v in value.replace(",", " ").split()]


def matrix(node):
    result = np.eye(4)
    for op in node.findall("./transform[@name='to_world']/*"):
        m = np.eye(4)
        xyz = [float(op.get(k, 0)) for k in "xyz"]
        if op.tag == "matrix":
            m = np.array(vec(op.get("value"))).reshape((4, 4))
        elif op.tag == "translate":
            m[:3, 3] = xyz
        elif op.tag == "scale":
            for i, axis in enumerate("xyz"):
                m[i, i] = float(op.get(axis, op.get("value", 1)))
        elif op.tag == "rotate":
            idx = xyz.index(1.0)  # all four files use positive coordinate axes
            i, j = (idx + 1) % 3, (idx + 2) % 3
            angle = math.radians(float(op.get("angle")))
            m[i, i] = m[j, j] = math.cos(angle)
            m[j, i] = math.sin(angle)
            m[i, j] = -m[j, i]
        else:
            raise ValueError(f"Unsupported transform {op.tag}")
        result = m @ result
    return result


def camera_film(xml):
    sensor = xml.find("sensor")
    look = sensor.find("transform/lookat")
    if look is None:
        m = matrix(sensor)
        origin = m[:3, 3]
        camera = dict(origin=origin.tolist(), target=(origin + m[:3, 2]).tolist(), up=m[:3, 1].tolist())
    else:
        camera = {k: vec(look.get(k)) for k in ("origin", "target", "up")}
    film = xml.find(".//film")
    defaults = {"$" + e.get("name"): e.get("value") for e in xml.findall("default")}

    def dimension(key):
        v = film.find(f"integer[@name='{key}']").get("value")
        return int(defaults.get(v, v))

    width, height = dimension("width"), dimension("height")
    fov = float(sensor.find("float[@name='fov']").get("value"))
    # x-axis FOV in the 16:9 scenes. The other two use square frames.
    half_y = float(height) / width
    camera.update(type="perspective", horizontal_flip=True, fov=fov, screen_window=[-1, 1, -half_y, half_y])
    near = sensor.find("float[@name='near_clip']")
    camera["clipping_range"] = [float(near.get("value")) if near is not None else 0.01, 10000.0]
    return camera, {"resolution": [width, height], "filter": {"type": film.find("rfilter").get("type")}}


# A native Sowilo quad has no texture coordinates. Mitsuba's rectangle is
# parametrized from (-1,-1) to (1,1), with v=0 addressing the first image row.
RECTANGLE = """v -1 -1 0
v 1 -1 0
v 1 1 0
v -1 1 0
vt 0 1
vt 1 1
vt 1 0
vt 0 0
f 1/1 2/2 3/3
f 1/1 3/3 4/4
"""


def convert_material(bsdf, key, sources, root, textures):
    material = {"id": key, "type": "matte"}

    def image(node, normal=False):
        path = sources[node.find("string[@name='filename']").get("value")]
        target = root / f"{key}-{'normal' if normal else 'color'}.png"
        with Image.open(path) as img:
            img.convert("RGB").save(target, compress_level=2)
        scale = node.find("transform/scale")
        uv = [float(scale.get(k, 1)) for k in "xy"] if scale is not None else [1, 1]
        textures.append(dict(id=target.stem, type="image", filename=target.name, value_type="color",
                             encoding="linear" if normal else "srgb", coordinates=dict(type="uv_mapping", scale=uv)))
        return target.stem

    if bsdf is None:  # MPG's area light, emitted radiance only
        material["color"] = [0, 0, 0]
        return material
    if bsdf.get("type") in ("normalmap", "twosided"):
        if bsdf.get("type") == "normalmap":
            material["normal_texture"] = image(bsdf.find("texture"), normal=True)
        bsdf = bsdf.find("bsdf")
    kind = bsdf.get("type")
    if kind == "diffuse":
        param = bsdf.find("*[@name='reflectance']")
        if param.get("type") == "bitmap":
            material["color_texture"] = image(param)
        else:
            material["color"] = vec(param.get("value"))
    elif kind == "dielectric":
        # The MPG XML omits ext_ior. Mitsuba's default is air.
        ext = bsdf.find("float[@name='ext_ior']")
        eta = float(bsdf.find("float[@name='int_ior']").get("value"))
        material.update(type="dielectric", ior=eta / (float(ext.get("value")) if ext is not None else 1.000277),
                        roughness=0, remap_roughness=False)
    elif kind == "conductor" and bsdf.find("string[@name='material']").get("value") == "Au":
        # Mitsuba 3.9.1 scalar_rgb conductor, material="Au".
        material.update(type="conductor", eta=[0.14303598, 0.37530708, 1.44204533],
                        k=[3.98299694, 2.38555646, 1.60335922], roughness=0, remap_roughness=False)
    else:
        raise ValueError(f"Unsupported material {kind}")
    return material


def paper_scene(name, root):
    xml, sources, record = paper_inputs(name, root.parent / "_source")
    camera, film = camera_film(xml)
    scene = {"format": "sowilo.scene", "format_version": 1, "meters_per_unit": 1,
             "integrator": {"type": "path"}, "camera": camera, "film": film, "textures": [],
             "geometry": [], "instances": [], "lights": [], "area_emitters": [],
             "meta": [{"name": "source", "value": record["source"]}]}
    meshes, materials = {}, {}
    for idx, shape in enumerate(xml.findall("shape")):
        if shape.get("type") == "rectangle":
            key = "rectangle"
            (root / "rectangle.obj").write_text(RECTANGLE, encoding="ascii")
        elif shape.get("type") == "obj":
            source = sources[shape.find("string[@name='filename']").get("value")]
            key = source.stem
            if key not in meshes:
                convert_obj(source, root / source.name)
        else:
            raise ValueError(f"Unsupported shape {shape.get('type')}")
        meshes[key] = dict(id=key, type="obj", filename=f"{key}.obj")
        ref = shape.find("ref")
        material = ref.get("id") if ref is not None else key
        if material not in materials:
            bsdf = xml.find(f"bsdf[@id='{material}']") if ref is not None else shape.find("bsdf")
            materials[material] = convert_material(bsdf, material, sources, root, scene["textures"])
        instance = dict(id=f"{key}-{idx}", geometry=key, surface=material, matrix=matrix(shape).flatten().tolist())
        emitter = shape.find("emitter")
        if emitter is not None:
            radiance = vec(emitter.find("*[@name='radiance']").get("value"))
            instance["area_emitter"] = f"light{idx}"
            scene["area_emitters"].append(dict(id=instance["area_emitter"], type="area",
                                                radiance=radiance * 3 if len(radiance) == 1 else radiance))
        scene["instances"].append(instance)
    for e in xml.findall("emitter"):
        intensity = float(e.find("spectrum[@name='intensity']").get("value"))
        scene["lights"].append(dict(id="point", type="point", intensity=[intensity] * 3,
                                    position=matrix(e)[:3, 3].tolist()))
    scene["geometry"], scene["surfaces"] = list(meshes.values()), list(materials.values())
    record["changes"] = ["Triangulated OBJ polygons as in Mitsuba. XML supplies materials and source normals remain.",
                         "Re-encoded bitmap data to RGB PNG. Normal maps are linear, albedo maps are sRGB.",
                         "Used Sowilo RGB transport and image filtering."]
    if name == "plane":
        record["changes"].append("Au eta and k from Mitsuba 3.9.1 scalar_rgb.")
    if name == "crab":
        record["changes"].append("Both area sources are outside the primary frustum, so hide_emitters is omitted.")
    return scene, record


def main():
    cases = list(NATIVE) + list(PAPERS)
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("scenes", nargs="*", help="Default all. Choose among " + ", ".join(cases))
    parser.add_argument("--output", type=Path, default=Path("out/sppm-scenes"))
    parser.add_argument("--scene-pack", type=Path, default=Path("../Sowilo-scene"))
    parser.add_argument("--water", type=Path, help="Converted Water Caustic directory or scene.json")
    parser.add_argument("--validate", type=Path, help="Path to the sowilo executable")
    args = parser.parse_args()
    for name in args.scenes or cases:
        if name not in cases:
            parser.error("unknown scene ID: " + name)
        root = args.output / name
        root.mkdir(parents=True, exist_ok=True)
        print(f"Preparing {name}", flush=True)
        if name in NATIVE:
            scene, record = native_scene(name, root, args)
        else:
            scene, record = paper_scene(name, root)
        target = root / "scene.json"
        save_json(target, scene)
        record["scene_sha256"] = digest(target)
        save_json(root / "provenance.json", record)
        if args.validate:
            subprocess.run([str(args.validate.resolve()), "--validate", str(target), "--integrator", "sppm"], check=True)


if __name__ == "__main__":
    main()
