"""Summarize the production manifold benchmark's independent renderer runs."""
import argparse
import json
import math
import re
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
    references = []
    provenance = []
    devices = set()
    resolutions = set()
    sample_budgets = set()
    spatial_reference = False
    documents = [(path, json.loads(path.read_text(encoding="utf-8"))) for path in paths]
    revisions = defaultdict(set)
    for _, document in documents:
        for row in document["runs"]:
            revisions[row["scene"], row["method"]].add(document.get("implementation_commit", "unknown"))
    for path, document in documents:
        if document.get("complete") is False:
            raise ValueError(f"{path}: benchmark is incomplete")
        if "reference_metadata" in document:
            references.append((path.name, document["reference_metadata"]))
        devices.add(document["device"])
        resolutions.add((document.get("width", 8), document.get("height", 8)))
        sample_budgets.add(document.get("equal_spp", 128))
        spatial_reference |= document.get("spatial_reference", False)
        if "implementation_commit" in document:
            provenance.append(f"{path.name}: renderer sources `{document['implementation_commit']}`. "
                              + document.get("driver_note", ""))
        if "assessment" in document:
            provenance.append(document["assessment"])
        for row in document["runs"]:
            method = row["method"]
            if document.get("comparison_label"):
                method += " @ " + document["comparison_label"]
            elif len(revisions[row["scene"], method]) > 1:
                revision = document.get("implementation_commit", "unknown")
                # Keep ablation labels intact: truncation can merge two
                # distinct experiments based on the same source commit.
                label = revision[:7] if re.fullmatch(r"[0-9a-fA-F]{40}", revision) else revision
                method += " @ " + label
            groups[row["scene"], method].append(row)
    lines = ["# Manifold rendering comparison", "", "Devices: " + ", ".join(sorted(devices)) + ".", "",
             "Eight independent seeds per scene/method. Resolutions: " + ", ".join(f"{w} × {h}" for w, h in sorted(resolutions)) +
             ". Equal-sample budgets: " + ", ".join(str(n) for n in sorted(sample_budgets)) + " spp. " +
             ("Spatial image runs compare each pixel against an independently seeded high-sample PT reference; energy is the image-average RGB. Reference uncertainty is reported below." if spatial_reference else
              "Metal/glass planar scenes use an independent virtual-image integral at depth 2; a black occluder removes direct light. Curved glass (depth 3) and anisotropic rough scenes (depth 2) use separately seeded high-sample PT references."), "",
             "The time-budget column uses sample counts calibrated from a separate pilot. Actual times are reported; these are not identical hard deadlines. No incomplete SMS job is discarded to meet a deadline. Intervals are nominal Student-t 95% intervals across eight seed means, not pixel-wise confidence intervals; eight seeds cannot establish rare-root tail coverage.", "",
             "`mnee_4` uses the enhanced solver with four surface points per caster; it is not the historical five-point implementation.", "",
             "| Scene | Method | SPP (time budget) | Actual ms | Equal-sample MSE | Time-budget MSE | Energy error ± 95% CI |", "|---|---|---:|---:|---:|---:|---:|"]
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
    lines += ["", "Actual-time efficiency and production costs:", "",
              "`MSE × ms` describes the measured error-cost product; it is not a render stopped at an identical deadline or proof of inverse-time error scaling. Compilation is reported separately and is excluded from sampling time.", "",
              "| Scene | Method | MSE × ms ± 95% CI | GPU ms | Compile ms | Peak queue MiB | Largest observed wait |",
              "|---|---|---:|---:|---:|---:|---:|"]
    for (scene, method), rows in groups.items():
        values = [r["calibrated_time"] for r in rows]
        efficiency, ci = interval([v["mse"] * v["sample_ms"] for v in values])
        gpu = [v.get("gpu_ms") for v in values]
        gpu_label = f"{statistics.mean(gpu):.1f}" if all(v is not None for v in gpu) else "unavailable"
        compile_ms = statistics.mean(v["compile_ms"] for v in values)
        memory = max(v["queue_bytes"] for v in values) / (1024 * 1024)
        wait = max(v.get("session_maximum_trials", v.get("last_strip_max_trials", v.get("last_batch_max_trials", 0))) for v in values)
        lines.append(f"| {scene} | {method} | {efficiency:.4g} ± {ci:.2g} | {gpu_label} | {compile_ms:.1f} | {memory:.2f} | {wait} |")
    lines += ["", "Queue capacity is the maximum job storage allocated by each run. New measurements report the session-wide maximum inverse wait; archived measurements report only the final strip or batch. These maxima are not tail quantiles."]
    diagnostics = [(scene, method, [r["calibrated_time"] for r in rows])
                   for (scene, method), rows in groups.items()
                   if all("optimized_ir_nodes" in r["calibrated_time"] for r in rows)]
    if diagnostics:
        lines += ["", "Shader compilation diagnostics:", "",
                  "Logical private storage is the IR allocation total, not measured hardware registers, local-memory traffic or spills. These diagnostics describe the compiled pipeline; cached pipeline reuse is not a new compilation.", "",
                  "| Scene | Method | Expanded nodes | Optimized nodes | Logical private KiB | SPIR-V ms | Native pipeline ms |",
                  "|---|---|---:|---:|---:|---:|---:|"]
        for scene, method, values in diagnostics:
            def optional_mean(key):
                items = [v.get(key) for v in values]
                return f"{statistics.mean(items):.1f}" if all(v is not None for v in items) else "unavailable"
            lines.append(f"| {scene} | {method} | {max(v['expanded_ir_nodes'] for v in values)} | "
                         f"{max(v['optimized_ir_nodes'] for v in values)} | "
                         f"{max(v['logical_private_bytes'] for v in values) / 1024:.2f} | "
                         f"{optional_mean('spirv_codegen_ms')} | {optional_mean('native_pipeline_creation_ms')} |")
    for name, reference in references:
        lines += ["", f"Reference metadata ({name}): {reference['method']}. {reference['note']}",
                  f"RGB standard error of the reference mean: {reference['standard_error']}."]
    for note in provenance:
        lines += ["", note]
    return "\n".join(line.rstrip() for line in lines)+"\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("inputs", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(summarize(args.inputs), encoding="utf-8")
