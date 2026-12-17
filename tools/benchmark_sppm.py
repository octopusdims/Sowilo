#!/usr/bin/env python3
"""Reproducible PT/SPPM comparisons on scenes from prepare_sppm_scenes.py.

Run smoke first, then bench and reference in either order. Report reads the
completed runs and never launches the renderer. Each render has one EXR and
a native Sowilo JSON record. Only visualizations use a display transform.
The optional long mode renders additional independent SPPM images for visual
inspection. It never changes the comparison target or the timing trials.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics
import subprocess
import tempfile
from typing import NamedTuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from compare_exr import LUMINANCE, difference_statistics, image_statistics, read_exr


class Case(NamedTuple):
    width: int
    height: int
    depth: int
    radius: float
    roi: tuple[float, float, float, float]  # normalized left, top, right, bottom
    point: bool = False


CASES = {
    "water": Case(512, 512, 9, .012, (.12, .46, .88, .95)),
    "sphere": Case(512, 512, 15, .012, (.20, .55, .80, .95)),
    "glass": Case(640, 360, 33, .07, (.10, .48, .90, .97)),
    "glass-matte": Case(640, 360, 33, .07, (.10, .48, .90, .97)),
    "crab": Case(512, 512, 10, .025, (.12, .35, .88, .92)),
    "plane": Case(640, 360, 10, .025, (.14, .33, .86, .95), True),
    "slab": Case(640, 360, 5, .025, (.12, .33, .88, .95), True),
    "slabs": Case(512, 512, 15, .02, (.12, .33, .88, .95)),
}
SEEDS = (17, 43, 89)
LEVELS = (16, 64, 128)
HALVES = (1009, 2039)
LONG_SEED = 4073
# Iterations and light paths per iteration in the supplementary images.
# Point-light scenes already have a long run from reference mode.
LONG = {"water": (2048, 524288), "sphere": (1024, 262144), "glass": (1024, 230400),
        "glass-matte": (1024, 230400), "crab": (2048, 2000000), "slabs": (1024, 524288)}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def table(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)


def bounds(case):
    return [round(v * dim) for v, dim in zip(case.roi, (case.width, case.height) * 2)]


def crop(image, case):
    x0, y0, x1, y1 = bounds(case)
    return image[y0:y1, x0:x1]


def compare(case, baseline, image):
    return {"full": difference_statistics(baseline, image),
            "roi": difference_statistics(crop(baseline, case), crop(image, case))}


def execution_metrics(info):
    """Report the cost of this run, including zero work on program hits."""
    times = info["timing"]
    submissions = times["submissions"]
    kernel = info["kernel_preparation"]
    programs = list(kernel["kernels"].values()) if "kernels" in kernel else [kernel]
    steady = submissions[1:]
    samples = sum(s["sample_count"] for s in steady)
    measured = samples and all(s["gpu_ms"] is not None for s in steady)
    return {
        "program_hits": sum(p["program_cache_hit"] is True for p in programs),
        "recording_cpu_ms": sum(p["recording_cpu_ms"] for p in programs),
        "record_validation_cpu_ms": sum(p["record_validation_cpu_ms"] for p in programs),
        "kernel_compile_cpu_ms": times["kernel_compile_cpu_ms"],
        "first_completed_submission_cpu_ms": times["first_completed_submission_cpu_ms"],
        "submit_cpu_ms": sum(s["submit_cpu_ms"] for s in submissions),
        "dispatch_count": sum(s["dispatch_count"] for s in submissions),
        "submission_count": len(submissions),
        "steady_gpu_ms_per_sample": sum(s["gpu_ms"] for s in steady) / samples if measured else None,
    }


def read(args, row):
    image = read_exr(args.out / row["image"], args.reader, timeout=90)
    if image.shape[:2] != (row["height"], row["width"]):
        raise ValueError("wrong EXR dimensions: " + row["image"])
    return image


class Session:
    def __init__(self, args, name):
        self.args = args
        self.name = name
        self.case = CASES[name]
        if args.mode == "smoke":
            self.case = self.case._replace(width=128, height=round(128 * self.case.height / self.case.width))
        self.root = args.out / name / args.mode
        self.root.mkdir(parents=True, exist_ok=True)
        self.scene = args.scenes / name / "scene.json"
        self.signature = {"binary": args.binary_hash, "scene": digest(self.scene), "backend": args.backend}
        provenance = self.scene.with_name("provenance.json")
        if provenance.is_file():
            self.signature["provenance"] = digest(provenance)
        self.warmed = set()

    def render(self, kind, spp, seed, *, warmup=False):
        case = self.case
        stem = f"{kind}-{spp}-{seed}"
        root = self.root
        if warmup:
            temp = tempfile.TemporaryDirectory(dir=root)
            root = Path(temp.name)
        exr = root / (stem + ".exr")
        record = root / (stem + ".json")
        done = root / (stem + ".run.json")
        command = [str(self.args.binary), str(self.scene), "--backend", self.args.backend, "--integrator", kind,
                   "--color-mode", "rgb", "--size", str(case.width), str(case.height),
                   "--spp", str(spp), "--seed", str(seed), "--depth", str(case.depth), "--sampler", "independent",
                   "--light-sampler", "power", "--film", "exr", "--path", str(root), "--out", stem,
                   "--log", str(root / "render.log")]
        photons = case.width * case.height * (4 if case.point else 1)
        if self.args.mode == "long":
            photons = LONG[self.name][1]
        if kind == "sppm":
            command += ["--photons-per-iteration", str(photons), "--initial-radius", str(case.radius)]
        if done.exists() and exr.exists() and record.exists():
            cached = load(done)
            if (cached["signature"] == self.signature and cached["command"] == command and
                    cached["sha256"] == digest(exr) and cached["record_sha256"] == digest(record)):
                print(f"Reuse {self.name}/{stem}", flush=True)
                return cached
        if self.args.mode == "bench" and not warmup and kind not in self.warmed:
            self.render(kind, 4, 3001, warmup=True)
            self.warmed.add(kind)
        print(f"{self.args.mode} {self.name}/{stem}" + (" warmup" if warmup else ""), flush=True)
        result = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                encoding="utf-8", errors="replace")
        if result.returncode:
            raise RuntimeError(f"{self.name}/{stem} failed ({result.returncode})\n{result.stdout[-4000:]}")
        info = load(record)
        expected = {"width": case.width, "height": case.height, "spp": spp, "seed": seed, "depth": case.depth,
                    "integrator": kind, "film": "exr", "cancelled": False, "color_mode": "rgb"}
        if any(info.get(k) != v for k, v in expected.items()) or info["numerics"]["failed_pixels"]:
            raise ValueError(f"inconsistent render record: {record}")
        if kind == "sppm":
            params = info["sppm"]
            if (params["photons_per_iteration"] != photons or
                    not math.isclose(params["initial_radius"], case.radius, rel_tol=1e-5)):
                raise ValueError(f"inconsistent photon settings: {record}")
        if warmup:
            temp.cleanup()
            return
        times = info["timing"]
        gpu = [s["gpu_ms"] for s in times["submissions"]]
        row = {**expected, "case": self.name, "signature": self.signature, "command": command,
               "image": exr.relative_to(self.args.out).as_posix(), "sha256": digest(exr),
               "record_sha256": digest(record), "device": info["device"],
               "sample_ms": times["stages_cpu_ms"]["sample"], "gpu_ms": sum(gpu) if gpu and None not in gpu else None,
               "total_ms": times["total_through_image_output_cpu_ms"], "sppm": info.get("sppm")}
        row.update(execution_metrics(info))
        row.update(image_statistics(read(self.args, row)))
        save(done, row)
        print(f"  {row['sample_ms']:.1f} ms sampling, mean Y {row['mean_luminance']:.6g}", flush=True)
        return row


def rgb8(image, exposure):
    rgb = np.maximum(0, image * exposure)
    rgb = rgb / (1 + rgb)
    srgb = np.where(rgb <= .0031308, 12.92 * rgb, 1.055 * rgb ** (1 / 2.4) - .055)
    return np.rint(255 * np.clip(srgb, 0, 1)).astype(np.uint8)


def font(size):
    for face in ("DejaVuSans.ttf", "arial.ttf"):
        try:
            return ImageFont.truetype(face, size)
        except OSError:
            pass
    return ImageFont.load_default()


def sheet(path, name, panels, caption, min_width=0):
    """Each panel is (label, RGB8). Never resize data used for metrics."""
    gap = 12
    h, w = panels[0][1].shape[:2]
    width = max(min_width, w)
    height = round(h * width / w)
    canvas = Image.new("RGB", ((width + gap) * len(panels) + gap, height + 107), "#101a26")
    draw = ImageDraw.Draw(canvas)
    draw.text((gap, 9), name, fill="#ebf2fb", font=font(19))
    for i, (label, rgb) in enumerate(panels):
        x = gap + i * (width + gap)
        draw.text((x, 39), label, fill="#91e5cf", font=font(15))
        tile = Image.fromarray(rgb)
        if width != w:
            tile = tile.resize((width, height), Image.Resampling.NEAREST)
        canvas.paste(tile, (x, 64))
    draw.text((gap, height + 76), caption, fill="#c4d4e7", font=font(13))
    canvas.save(path)


def smoke(session):
    pt, sppm = [session.render(k, 8, SEEDS[0]) for k in ("path", "sppm")]
    images = [read(session.args, r) for r in (pt, sppm)]
    scale = exposure(images)
    sheet(session.root / "compare.png", session.name + "   /   smoke",
          [(label, rgb8(image, scale)) for label, image in zip(("PT   8 spp", "SPPM   8 iterations"), images)],
          f"Shared exposure x{scale:.4g}   |   Reinhard + sRGB   |   nearest 2x", min_width=256)
    save(session.root / "summary.json", {"runs": [pt, sppm], "roi_xyxy": bounds(session.case),
         "roi_normalized": session.case.roi, "exposure": scale, "sppm_minus_pt": compare(session.case, *images)})


def exposure(images):
    peak = max(float(np.percentile(np.maximum(0, a @ LUMINANCE), 98)) for a in images)
    return 2.0 / peak if peak > 1e-9 else 1.0


def median(rows, field):
    values = [r[field] for r in rows if r[field] is not None]
    return statistics.median(values) if values else None


def group(rows):
    return {"integrator": rows[0]["integrator"], "spp": rows[0]["spp"],
            "seeds": [r["seed"] for r in rows], "images": [r["image"] for r in rows],
            "median_sample_ms": median(rows, "sample_ms"), "median_gpu_ms": median(rows, "gpu_ms"),
            "median_total_ms": median(rows, "total_ms")}


def bench(session):
    groups = {}
    for level, spp in enumerate(LEVELS):
        runs = {"path": [], "sppm": []}
        for i, seed in enumerate(SEEDS):
            for kind in (("path", "sppm") if (level + i) % 2 == 0 else ("sppm", "path")):
                runs[kind].append(session.render(kind, spp, seed))
        for kind in runs:
            groups[(kind, spp)] = group(runs[kind])

    # Match median wall time of the whole sample stage. Samples include all
    # dispatches per iteration. Startup, kernel preparation and I/O are separate.
    target = groups[("sppm", LEVELS[-1])]["median_sample_ms"]
    base = [g for (kind, _), g in groups.items() if kind == "path"]
    trials = {g["spp"]: g for g in base}
    current = base[-1]
    for attempt in range(4):
        if min(abs(g["median_sample_ms"] / target - 1) for g in trials.values()) <= .05:
            break
        ratio = target / current["median_sample_ms"]
        spp = max(1, round(current["spp"] * ratio))
        while spp in trials:
            if spp == 1 and ratio < 1:
                break
            spp += 1 if ratio > 1 else -1
        if spp in trials:
            break
        current = group([session.render("path", spp, seed) for seed in SEEDS])
        trials[spp] = current
    match = min(trials.values(), key=lambda g: abs(g["median_sample_ms"] - target))
    gap = match["median_sample_ms"] / target - 1
    result = {"regular": list(groups.values()), "pt_match": match, "trials": list(trials.values()),
              "target_ms": target, "relative_time_gap": gap, "within_5_percent": abs(gap) <= .05}
    save(session.root / "summary.json", result)
    table(session.root / "summary.csv", [*groups.values(), match])
    print(f"{session.name} PT {match['spp']} spp vs SPPM {LEVELS[-1]} iterations, time gap {gap:+.2%}", flush=True)


def reference(session):
    halves = [session.render("path", 4096, seed) for seed in HALVES]
    images = [read(session.args, row) for row in halves]
    delta = compare(session.case, *images)
    # Independent equal-sized halves: their difference has four times
    # the noise variance of their mean.
    error = {region: stats["linear_rgb_rmse"] * .5 for region, stats in delta.items()}
    result = {"pt": group(halves), "pt_role": "baseline" if session.case.point else "reference",
              "pt_mean": image_statistics(np.mean(images, axis=0)), "pt_difference": delta,
              "estimated_pt_mean_noise_rms": error}
    if session.case.point:
        long_run = session.render("sppm", 1024, LONG_SEED)
        result["stability_only"] = group([long_run])
    save(session.root / "summary.json", result)


METRICS = {"rmse": "linear_rgb_rmse", "nrmse": "linear_rgb_nrmse", "mae": "linear_rgb_mae",
           "delta_y": "signed_mean_luminance_candidate_minus_reference",
           "relative_delta_y": "relative_signed_mean_luminance"}


def heatmap(error, high):
    # Dark blue to yellow, clipped at one shared, explicitly labelled threshold.
    ramp = np.array([[13, 20, 46], [32, 88, 142], [17, 166, 168], [159, 215, 114], [255, 226, 89]])
    levels = np.linspace(0, high, len(ramp))
    return np.stack([np.interp(error, levels, x) for x in ramp.T], axis=-1).astype(np.uint8)


def figures(root, name, case, panels, target, label):
    # Use one fixed seed for all panels, never the most favorable seed or a
    # three-image mean masquerading as a single render at the measured time.
    scale = exposure([a for _, a in panels])
    caption = f"Seed {SEEDS[0]}    |    Shared exposure x{scale:.4g}    |    Reinhard + sRGB"
    info = {"exposure": scale, "seed": SEEDS[0]}
    rendered = [(k, rgb8(a, scale)) for k, a in panels]
    sheet(root / "compare.png", name + "   /   full frame", rendered, caption)
    sheet(root / "detail.png", name + "   /   region of interest",
          [(k, crop(a, case)) for k, a in rendered], caption + "    |    xyxy " + str(bounds(case)),
          min_width=case.width)
    if target is not None:
        errors = [(k, np.sqrt(np.mean((a - target) ** 2, axis=2))) for k, a in panels if a is not target]
        high = max(1e-12, max(float(np.percentile(e, 99)) for _, e in errors))
        info["error_scale_max"] = high
        sheet(root / "error.png", name + "   /   difference from " + label,
              [(k, heatmap(e, high)) for k, e in errors],
              f"Seed {SEEDS[0]}    |    RMS across linear RGB channels    |    Blue 0   to   yellow >= {high:.5g}")
    return info


def get_run(args, image):
    file = args.out / image
    row = load(file.with_suffix(".run.json"))
    if row["image"] != image or row["sha256"] != digest(file) or row["record_sha256"] != digest(file.with_suffix(".json")):
        raise ValueError(f"stale or corrupted run: {image}")
    return row


def regional_means(image, case):
    """An 8 by 8 grid of linear means inside the ROI, including partial edge tiles."""
    values = crop(image, case)
    rows, cols = (np.linspace(0, n, 9, dtype=int) for n in values.shape[:2])
    sums = np.add.reduceat(np.add.reduceat(values, rows[:-1], axis=0), cols[:-1], axis=1)
    return sums / (np.diff(rows)[:, None, None] * np.diff(cols)[None, :, None])


def analyze_group(args, case, runs, target, role):
    images = [read(args, r) for r in runs]
    mean = np.mean(images, axis=0)
    values = []
    for row, image in zip(runs, images):
        point = {"seed": row["seed"], "sample_ms": row["sample_ms"], "gpu_ms": row["gpu_ms"],
                 "total_ms": row["total_ms"], "mean_y": row["mean_luminance"],
                 "roi_mean_y": float((crop(image, case) @ LUMINANCE).mean())}
        if target is not None:
            differences = compare(case, target, image)
            differences["roi_8x8"] = difference_statistics(regional_means(target, case), regional_means(image, case))
            for region, stats in differences.items():
                point.update({f"{region}_{short}": stats[key] for short, key in METRICS.items()})
        for key in ("photons_per_iteration", "photon_hits", "mean_radius", "buffer_bytes"):
            point[key] = (row["sppm"] or {}).get(key)
        values.append(point)
    result = group(runs)
    result["role"] = role
    result["per_seed"] = values
    if target is not None:
        result["ensemble_difference"] = compare(case, target, mean)
    result["median"] = {k: median(values, k) for k in values[0] if k != "seed"}
    if len(images) > 1:
        result["single_render_noise_rms"] = float(np.sqrt(np.var(images, axis=0, ddof=1).mean()))
        result["mean_y_stddev"] = float(np.std([v["mean_y"] for v in values], ddof=1))
    return result, images[0]


def statistics_for_target(case, target, noise):
    diagnostics = {}
    for key, image in (("full", target), ("roi", crop(target, case)), ("roi_8x8", regional_means(target, case))):
        y = (image @ LUMINANCE).ravel()
        brightest = max(1, math.ceil(y.size / 1000))
        rms = float(np.sqrt(np.mean(image ** 2)))
        diagnostics[key] = {
            "mean_y": float(y.mean()), "rgb_rms": rms, "zero_y_fraction": float(np.mean(y == 0)),
            "top_0_1_percent_y_share": float(np.partition(y, -brightest)[-brightest:].sum() / y.sum())
            if y.sum() > 0 and y.size >= 1000 else None,
            "noise_rms": noise.get(key),
            "noise_to_rms": noise[key] / rms if rms and key in noise else None,
        }
    return diagnostics


def plot_curves(path, comparison):
    """Compare actual sample times. Whiskers span the three independent seeds."""
    groups = comparison["groups"]
    target = comparison["target_statistics"]["roi"]
    image = Image.new("RGB", (1540, 590), "#f6f9fc")
    draw = ImageDraw.Draw(image)
    dark, muted, grid = "#162c41", "#4c6479", "#d6e2eb"
    colors = {"path": "#265bc0", "sppm": "#bb4823"}
    title, body, small = font(31), font(21), font(17)
    draw.text((42, 23), comparison["case"] + "   /   convergence in the selected region", fill=dark, font=title)
    draw.text((43, 72), "Sampling time in ms (log scale)    |    Median and range over 3 seeds    |    "
              + comparison["comparison_target"], fill=muted, font=small)
    for i, (kind, color) in enumerate(colors.items()):
        x = 1230 + i * 120
        draw.line((x, 45, x + 30, 45), fill=color, width=4)
        draw.text((x + 38, 45), "PT" if i == 0 else "SPPM", fill=color, font=body, anchor="lm")

    times = [g["median_sample_ms"] for g in groups]
    lo, hi = math.log(min(times)) - .10, math.log(max(times)) + .10
    plots = [("roi_mean_y", "Mean luminance", target["mean_y"], "target mean"),
             ("roi_rmse", "Linear RGB RMSE", target["noise_rms"], "estimated reference noise")]
    for col, (key, label, guide, guide_text) in enumerate(plots):
        x0, y0, w, h = 110 + col * 750, 177, 608, 282
        draw.text((x0, 123), label, fill=dark, font=body)
        peak = max([r[key] for g in groups for r in g["per_seed"]] + [guide or 0, 1e-10]) * 1.08

        def x_at(t):
            return x0 + round((math.log(t) - lo) / (hi - lo) * w)

        def y_at(value):
            return y0 + h - round(value / peak * h)

        for tick in np.linspace(0, peak, 5):
            y = y_at(tick)
            draw.line((x0, y, x0 + w, y), fill=grid)
            draw.text((x0 - 9, y), f"{tick:.3g}", fill=muted, font=small, anchor="rm")
        for tick in np.geomspace(min(times), max(times), 5):
            draw.text((x_at(tick), y0 + h + 16), f"{tick:.3g}", fill=muted, font=small, anchor="mt")
        if guide is not None:
            y = y_at(guide)
            for x in range(x0, x0 + w, 14):
                draw.line((x, y, x + 7, y), fill=muted, width=2)
            draw.text((x0 + w, 127), f"Dashed   {guide_text}  {guide:.4g}", fill=muted, font=small, anchor="rt")
        for kind, color in colors.items():
            records = sorted((g for g in groups if g["integrator"] == kind), key=lambda g: g["median_sample_ms"])
            points = [(x_at(g["median_sample_ms"]), y_at(g["median"][key])) for g in records]
            draw.line(points, fill=color, width=3)
            for g, (x, y) in zip(records, points):
                ys = [y_at(r[key]) for r in g["per_seed"]]
                draw.line((x, min(ys), x, max(ys)), fill=color, width=2)
                for end in (min(ys), max(ys)):
                    draw.line((x - 6, end, x + 6, end), fill=color, width=2)
                draw.ellipse((x - 6, y - 6, x + 6, y + 6), fill=color, outline="white", width=1)
    noise = target["noise_to_rms"]
    caveat = (f"Estimated reference noise / reference RMS in region   {noise:.2%}"
              if noise is not None else "Long SPPM run measures stability only")
    draw.text((44, 538), caveat, fill=dark, font=small)
    gap = comparison["relative_time_gap"]
    draw.text((1490, 538), f"PT {comparison['matched_pt_spp']} spp vs SPPM 128 iterations    |    time difference {gap:+.1%}",
              fill=dark, font=small, anchor="rt")
    image.save(path)


def report_case(args, name):
    case = CASES[name]
    folder = args.out / name
    benchmark = folder / "bench" / "summary.json"
    reference_file = folder / "reference" / "summary.json"
    if not benchmark.is_file():
        print(f"{name}: missing completed benchmark, skipped", flush=True)
        return None
    bench_info = load(benchmark)
    root = folder / "report"
    root.mkdir(exist_ok=True)
    comparison = {"case": name, "roi_xyxy": bounds(case), "roi_normalized": case.roi,
                  "size": [case.width, case.height], "depth": case.depth, "initial_radius": case.radius,
                  "matched_pt_spp": bench_info["pt_match"]["spp"],
                  "relative_time_gap": bench_info["relative_time_gap"],
                  "within_5_percent": bench_info["within_5_percent"], "groups": []}
    first = get_run(args, bench_info["regular"][0]["images"][0])
    comparison.update(signature=first["signature"], device=first["device"])

    def records(g):
        rows = [get_run(args, filename) for filename in g["images"]]
        for row in rows:
            if (row["signature"] != first["signature"] or row["device"] != first["device"] or
                    (row["width"], row["height"], row["depth"]) != case[:3] or row["case"] != name):
                raise ValueError(f"mismatched benchmark and reference settings: {row['image']}")
        if group(rows) != g:
            raise ValueError(f"outdated group summary for {name}, rerun the interrupted mode")
        return rows

    target = None
    reference_panels = []
    label = "no reference"
    if reference_file.exists():
        ref = load(reference_file)
        halves = [read(args, row) for row in records(ref["pt"])]
        pt = np.mean(halves, axis=0)
        comparison["reference"] = ref
        if case.point:
            # A point light seen only via ideal specular events has zero
            # probability under PT. The long SPPM run is a stability check.
            label = "SPPM 1024 iter (stability only)"
            target = read(args, records(ref["stability_only"])[0])
            reference_panels.append(("PT 8192 spp (baseline)", pt))
        else:
            label = "PT 8192 spp (noisy reference)"
            target = pt
        reference_panels.append((label, target))
        noise = {}
        if not case.point:
            noise.update(ref["estimated_pt_mean_noise_rms"])
            grids = [regional_means(h, case) for h in halves]
            noise["roi_8x8"] = difference_statistics(*grids)["linear_rgb_rmse"] * .5
        comparison["target_statistics"] = statistics_for_target(case, target, noise)
    comparison["comparison_target"] = label

    selected = {}
    groups = list(bench_info["regular"])
    match = bench_info["pt_match"]
    if match not in groups:
        groups.append(match)
    for g in groups:
        role = "matched" if g == match else "regular"
        if g == match and not comparison["within_5_percent"]:
            role = "nearest"
        summary, frame = analyze_group(args, case, records(g), target, role)
        comparison["groups"].append(summary)
        if g == match or g["spp"] == LEVELS[-1]:
            selected[g["integrator"], g["spp"]] = frame

    panels = [(f"PT   {LEVELS[-1]} spp", selected["path", LEVELS[-1]]),
              (f"SPPM   {LEVELS[-1]} iterations", selected["sppm", LEVELS[-1]])]
    if match["spp"] != LEVELS[-1]:
        gap = comparison["relative_time_gap"]
        panels.append((f"PT   {match['spp']} spp   ({gap:+.1%} time)", selected["path", match["spp"]]))
    comparison["display"] = figures(root, name, case, panels + reference_panels, target, label)
    if target is not None:
        plot_curves(root / "curves.png", comparison)
    save(root / "metrics.json", comparison)
    print(f"{name}: {root / 'compare.png'}", flush=True)
    return comparison


def report(args):
    summary, runs, cases, diagnostics = [], [], [], []
    for name in args.cases:
        case = report_case(args, name)
        if case is None:
            continue
        cases.append(case)
        for region, values in case.get("target_statistics", {}).items():
            diagnostics.append({"case": name, "region": region, "target": case["comparison_target"], **values})
        for g in case["groups"]:
            shared = {"case": name, "integrator": g["integrator"], "spp": g["spp"], "role": g["role"],
                      "comparison_target": case["comparison_target"], "relative_time_gap": case["relative_time_gap"],
                      "within_5_percent": case["within_5_percent"]}
            summary.append({**shared, **g["median"], "single_render_noise_rms": g.get("single_render_noise_rms"),
                            "mean_y_stddev": g.get("mean_y_stddev")})
            runs.extend({**shared, **row} for row in g["per_seed"])
    if not cases:
        raise ValueError("no completed benchmarks to report")
    save(args.out / "metrics.json", {"cases": cases})
    table(args.out / "medians.csv", summary)
    table(args.out / "runs.csv", runs)
    if diagnostics:
        table(args.out / "targets.csv", diagnostics)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=Path("build/vk/sowilo.exe"))
    parser.add_argument("--reader", type=Path, default=Path("build/vk/sowilo_exr_read.exe"))
    parser.add_argument("--backend", choices=["vulkan", "metal", "cpu"], default="vulkan")
    parser.add_argument("--scenes", type=Path, default=Path("out/sppm-scenes"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cases", choices=list(CASES), nargs="+", default=list(CASES))
    parser.add_argument("--mode", choices=("smoke", "bench", "reference", "long", "report"), required=True)
    args = parser.parse_args()
    for key in ("binary", "reader", "scenes", "out"):
        setattr(args, key, getattr(args, key).resolve())
    if args.mode == "report":
        report(args)
        return
    args.binary_hash = digest(args.binary)
    for name in args.cases:
        if args.mode == "long" and name not in LONG:
            continue
        session = Session(args, name)
        if args.mode == "smoke":
            smoke(session)
        elif args.mode == "long":
            session.render("sppm", LONG[name][0], LONG_SEED)
        elif args.mode == "bench":
            bench(session)
        else:
            reference(session)


if __name__ == "__main__":
    main()
