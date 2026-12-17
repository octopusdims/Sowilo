"""Render portfolio comparisons, inspect linear EXRs and build an offline wipe viewer.

The review is local. Input meshes, renders and the optional SPPM executable stay outside git.
"""

import argparse
import json
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import OpenEXR
from PIL import Image, ImageDraw, ImageFont


@dataclass(frozen=True)
class Pair:
    key: str
    scene: str
    width: int
    height: int
    spp: int
    title: str
    description: str
    left: str
    right: str
    reference: str = ""


PAIRS = [
    Pair(
        "prism",
        "prism",
        448,
        252,
        4096,
        "White light",
        "One white directional source, one slit and one spectral render. "
        "The camera faces the projection screen.",
        "prism-control",
        "prism-hq",
    ),
    Pair(
        "dispersion",
        "dispersion",
        1920,
        1080,
        64,
        "Dispersion",
        "Both sides add the same studio exposure to a spectral slit pass. "
        "The separate 1536 spp study below uses a smaller film.",
        "disp-off",
        "disp-on",
    ),
    Pair(
        "dew",
        "dew",
        1920,
        1080,
        12,
        "Dew",
        "Only the droplets are marked. The flower in the drop is visible in ordinary path tracing too.",
        "drop-off",
        "drop-on",
    ),
    Pair(
        "vow",
        "vow",
        960,
        540,
        1024,
        "Vow",
        "The worn metal retains its normal map. The ring, film and droplets "
        "all participate in manifold connections.",
        "ring-mapped-off",
        "ring-mapped-on",
        "vow-sppm",
    ),
    Pair(
        "smooth",
        "vow-smooth",
        960,
        540,
        1024,
        "Vow / smooth metal",
        "Same camera. The metal normal map is removed on both sides. "
        "The same three casters participate as in the original.",
        "smooth-control",
        "smooth-hq",
        "smooth-sppm",
    ),
]


def render(args):
    root = args.out
    scenes = root / "fixtures"
    subprocess.run(
        [
            sys.executable,
            str(Path(__file__).with_name("mnee_scenes.py")),
            str(scenes),
            "--portfolio",
            str(args.scenes),
        ],
        check=True,
    )

    def run(exe, src, label, w, h, spp, *flags):
        dest = root / label
        if args.resume and all(
            (dest / (label + ext)).exists() for ext in (".exr", ".json")
        ):
            return
        subprocess.run(
            [
                str(exe),
                str(src),
                "--backend",
                args.backend,
                "--film",
                "exr",
                "--path",
                str(dest),
                "--size",
                str(w),
                str(h),
                "--spp",
                str(spp),
                "--log",
                str(root / (label + ".log")),
                *flags,
            ],
            check=True,
            env=dict(os.environ, SOWILO_NO_PROGRESS="1"),
        )

    for p in PAIRS:
        name = p.scene
        width, height, spp = p.width, p.height, p.spp
        src = scenes / (name + ".json")
        run(args.exe, src, p.left, width, height, spp, "--no-mnee")
        run(
            args.exe,
            src,
            p.right,
            width,
            height,
            spp,
            "--mnee-statistics",
            "--mnee-trial-batch",
            "8",
        )
        if args.sppm and p.reference:
            doc = json.loads(src.read_text())
            doc["integrator"].pop("mnee")
            for instance in doc["instances"]:
                instance.pop("mnee_caster", None)
            plain = scenes / ("base-" + name + ".json")
            plain.write_text(json.dumps(doc, indent=2))
            run(
                args.sppm,
                plain,
                p.reference,
                960,
                540,
                32,
                "--integrator",
                "sppm",
                "--initial-radius",
                "0.023",
                "--photons-per-iteration",
                "786432",
            )
    run(args.exe, args.scenes / "dispersion/scene.json", "studio", 1920, 1080, 96)
    run(
        args.exe,
        scenes / "dispersion.json",
        "slit-hq",
        960,
        540,
        1536,
        "--mnee-statistics",
        "--mnee-trial-batch",
        "8",
    )


def rgb(a, exposure):
    b = np.maximum(a, 0) * exposure
    b = b / (1 + b)
    b = np.where(b <= 0.0031308, b * 12.92, 1.055 * b ** (1 / 2.4) - 0.055)
    return Image.fromarray(np.rint(np.clip(b * 255, 0, 255)).astype("uint8"))


def read(root, name, table):
    f = root / name / name
    a = OpenEXR.File(str(f.with_suffix(".exr"))).channels()["RGB"].pixels.copy()
    meta = json.loads(f.with_suffix(".json").read_text())
    if (
        not np.isfinite(a).all()
        or meta.get("cancelled")
        or meta["spp"] != meta["requested_spp"]
        or meta["numerics"]["failed_pixels"]
    ):
        raise ValueError("Invalid or incomplete film: " + name)
    h, w = a.shape[:2]
    info = {
        "size": [w, h],
        "spp": meta["requested_spp"],
        "seed": meta["seed"],
        "sample_ms": meta["timing"]["stages_cpu_ms"]["sample"],
        "mean_rgb": float(np.mean(a, dtype=np.float64)),
        "exposure": 2 ** meta["exposure_ev"],
        "statistics": meta.get("mnee_statistics", {}),
    }
    if name.startswith(("ring", "smooth", "vow")):
        info["inner_arc_mean"] = float(
            a[int(0.34 * h) : int(0.56 * h), int(0.52 * w) : int(0.69 * w)].mean()
        )
    table[name] = info
    return a


def font(size, bold=False):
    for name in (
        ("arialbd.ttf", "DejaVuSans-Bold.ttf")
        if bold
        else ("arial.ttf", "DejaVuSans.ttf")
    ):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default()


def review(root):
    output = root / "review"
    output.mkdir(exist_ok=True, parents=True)
    summary = Image.new("RGB", (1152, 2072), "#101217")
    pen = ImageDraw.Draw(summary)

    def label(x, y, title, size=20, color="#edeff1", bold=False):
        pen.text((x, y), title, font=font(size, bold), fill=color)

    label(32, 23, "SOWILO    /    SMOOTH CAUSTICS", 18, "#dbb780", True)
    label(32, 64, "Path tracing", 30, bold=True)
    label(584, 64, "Path tracing + MNEE", 30, bold=True)
    table = {}
    studio = read(root, "studio", table)
    fragments = []

    def link(n):
        return (
            f'<a href="../{n}/{n}.exr">EXR</a> · <a href="../{n}/{n}.json">Record</a>'
        )

    for i, p in enumerate(PAIRS):
        a, b = [read(root, name, table) for name in (p.left, p.right)]
        if (
            a.shape[1] != p.width
            or a.shape[0] != p.height
            or table[p.left]["spp"] != p.spp
            or table[p.right]["spp"] != p.spp
            or a.shape != b.shape
            or table[p.left]["seed"] != table[p.right]["seed"]
            or table[p.left]["exposure"] != table[p.right]["exposure"]
        ):
            raise ValueError("Mismatched pair: " + p.title)
        if p.key == "dispersion":
            a += studio
            b += studio
        gain = table[p.right]["exposure"] * (0.16 if p.key == "prism" else 1)
        h, w = a.shape[:2]
        y = 126 + i * 382
        notes = []
        for col, (arr, name) in enumerate([(a, p.left), (b, p.right)]):
            info = table[name]
            image = rgb(arr, gain)
            image.save(output / (name + ".png"))
            x = 32 + 552 * col
            label(
                x,
                y,
                f"{i + 1:02}    {p.title}"
                if not col
                else f"{w} × {h}    /    {table[p.right]['spp']} spp",
                18,
                "#e0c49a" if not col else "#bbc2ca",
            )
            # Average radiance over each footprint before the display transform.
            small = np.stack(
                [
                    np.asarray(
                        Image.fromarray(c.copy()).resize(
                            (536, 302), Image.Resampling.BOX
                        )
                    )
                    for c in arr.transpose(2, 0, 1)
                ],
                axis=-1,
            )
            summary.paste(rgb(small, gain), (x, y + 34))
            tag = ["PT", "MNEE"][col]
            notes.append(f"{tag} · {info['spp']} spp &nbsp; {link(name)}")
        rgb(abs(a - b), gain * 4).save(output / (p.key + "-diff.png"))
        extra = ""
        if p.reference and (root / p.reference).is_dir():
            ref = read(root, p.reference, table)
            rgb(ref, gain).save(output / (p.reference + ".png"))
            extra = f'<details><summary>SPPM reference · 32 iterations</summary><img src="{p.reference}.png" alt="Photon mapping reference">{link(p.reference)}</details>'
        if p.reference in table:
            if table[p.right]["size"] != table[p.reference]["size"]:
                raise ValueError("Check the reference resolution")
            extra += f"""<details open><summary>SPPM (left) · MNEE (right)</summary>
            <div class="wipe" style="--pos:50%"><img src="{p.right}.png" alt="MNEE">
            <img class="base" src="{p.reference}.png" alt="Matched SPPM">
            <input type="range" value="50" aria-label="Show more SPPM" oninput="this.parentNode.style.setProperty('--pos',this.value+'%')"></div></details>"""
        if p.key == "dispersion":
            code = "slit-hq"
            arr = read(root, code, table)
            arr += studio.reshape(540, 2, 960, 2, 3).mean((1, 3))
            rgb(arr, gain).save(output / (code + ".png"))
            extra += f'<details open><summary>Spectral slit · 1536 spp</summary><img src="{code}.png" alt="Dispersion at higher sample count">{link(code)}</details>'
            notes.append("Shared studio · 96 spp &nbsp; " + link("studio"))
        fragments.append(f"""<section id="{p.key}"><h2><small>0{i + 1}</small> {p.title}</h2><p>{p.description}</p>
        <div class="wipe" style="--pos:50%"><img src="{p.right}.png" alt="MNEE"><img class="base" src="{p.left}.png" alt="Path tracing">
        <input type="range" value="50" aria-label="Show more path tracing for {p.title}" oninput="this.parentNode.style.setProperty('--pos',this.value+'%')"></div>
        <div class="notes">{" &nbsp; / &nbsp; ".join(notes)}</div>
        <details><summary>Absolute linear difference ×4 · includes sampling noise</summary><img src="{p.key}-diff.png" loading="lazy" alt="Difference"></details>
        {extra}</section>""")
    label(
        32,
        2025,
        "Linear EXR   /   shared exposure per pair   /   no denoising",
        17,
        "#bec2cf",
    )
    summary.save(output / "comparison.png")
    (output / "metrics.json").write_text(json.dumps(table, indent=2) + "\n")
    (output / "index.html").write_text(
        PAGE + "\n".join(fragments) + "</main>", encoding="utf-8"
    )


PAGE = """<!doctype html><html lang="en"><meta charset="utf-8"><title>Sowilo · Manifold caustics</title>
<meta name="viewport" content="width=device-width,initial-scale=1"><style>
:root{color-scheme:dark}body{font:16px/1.55 system-ui;background:#101217;color:#eee;margin:auto}
main{max-width:1280px;margin:auto;padding:4vw}h1,h2{font-weight:520;line-height:1.12;letter-spacing:-.035em}
h1{font-size:clamp(36px,5vw,76px);margin:0}h2{font-size:clamp(25px,3.2vw,40px);margin:0}
section{margin:70px 0}p,.notes{color:#b7bdc8;max-width:78ch}.notes,details{font-size:14px;margin-top:14px}
a,small,summary{color:#e8cda4}small{font:14px monospace;margin-right:1em}summary{cursor:pointer}
img{width:100%;display:block}.wipe{position:relative}.base{position:absolute;inset:0;clip-path:inset(0 calc(100% - var(--pos)) 0 0)}
.wipe:after{content:"";position:absolute;left:var(--pos);width:2px;inset-block:0;background:white;pointer-events:none}
input{margin:0;position:absolute;inset:0;width:100%;height:100%;opacity:0;cursor:ew-resize}
.wipe:focus-within{outline:2px solid #e8cda4}details img{margin:15px 0}
</style><main><h1>Manifold caustics</h1>
<p>Drag the divider or use the arrow keys. Path tracing is on the left, MNEE on the right.
Both sides use the same camera, exposure and Reinhard display curve. Open the linear EXRs for measurement.</p>
<a href="metrics.json">Measurements</a> · <a href="comparison.png">Contact sheet</a>
"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument(
        "--exe",
        type=Path,
        help="Regenerate EXRs with this build before producing the review",
    )
    parser.add_argument("--scenes", type=Path, help="Sowilo-scene/scenes")
    parser.add_argument("--backend", default="vulkan")
    parser.add_argument("--sppm", type=Path, help="Sowilo binary for SPPM references (can match --exe)")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Reuse existing EXR / JSON pairs in this folder",
    )
    options = parser.parse_args()
    if options.exe:
        if not options.scenes:
            parser.error("--exe also needs --scenes")
        render(options)
    review(options.out)
