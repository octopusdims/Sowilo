"""Summarize the production manifold benchmark's independent renderer runs."""
import argparse
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path


def interval(values):
    n = len(values)
    mean = statistics.mean(values)
    # The committed benchmark uses eight independent seeds.
    half = 2.364624251 * statistics.stdev(values) / math.sqrt(n) if n == 8 else float("nan")
    return mean, half


def summarize(paths):
    groups = defaultdict(list)
    for path in paths:
        document = json.loads(path.read_text(encoding="utf-8"))
        for row in document["runs"]:
            groups[row["scene"], row["method"]].append(row)
    lines = ["# Smooth manifold rendering comparison", "",
             "Eight independent seeds per scene/method. Errors use the independent virtual-image integral; a black occluder removes direct light. Resolution: 8 × 8, depth: 2.", "",
             "The time-budget column uses sample counts calibrated from a separate pilot. Actual times are reported; these are not identical hard deadlines. No incomplete SMS job is discarded to meet a deadline. Intervals are Student-t 95% intervals across eight seed means, not pixel-wise confidence intervals.", "",
             "`mnee_4` uses the enhanced solver with four surface points per caster; it is not the historical five-point implementation.", "",
             "| Scene | Method | SPP (time budget) | Actual ms | Equal-sample MSE (128 spp) | Time-budget MSE | Energy error ± 95% CI |", "|---|---|---:|---:|---:|---:|---:|"]
    for (scene, method), rows in groups.items():
        if len(rows) != 8:
            raise ValueError(f"{scene}/{method}: expected 8 runs, found {len(rows)}")
        luminance = lambda v: sum(a*b for a,b in zip(v, (.2126,.7152,.0722)))
        errors = [100*(luminance(r["calibrated_time"]["mean"])/luminance(r["reference"])-1) for r in rows]
        energy, ci = interval(errors)
        ms = statistics.mean(r["calibrated_time"]["sample_ms"] for r in rows)
        es, es_ci = interval([r["equal_samples"]["mse"] for r in rows])
        et, et_ci = interval([r["calibrated_time"]["mse"] for r in rows])
        spp = rows[0]["calibrated_time"]["spp"]
        lines.append(f"| {scene} | {method} | {spp} | {ms:.1f} | {es:.4g} ± {es_ci:.2g} | {et:.4g} ± {et_ci:.2g} | {energy:+.2f}% ± {ci:.2f}% |")
    return "\n".join(lines)+"\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("inputs", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(summarize(args.inputs), encoding="utf-8")
