"""Require byte-identical beauty/AOVs and exact recording/upload-work contracts."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def startup_contract_counts(counts):
    # TextureUploadBatch::complete_oldest counts a wait only when ready() is
    # false. This is completion timing, not work/bytes/resources or RNG state.
    # Preserve these observations in the raw report; all other counts stay exact.
    return {key: value for key, value in counts.items()
            if key not in {"texture_upload_waits", "texture_upload_budget_waits"}}

def compare_startup_counts(reference, candidate, changes=None):
    """Accept only documented, exact per-counter transitions; keep all others exact."""
    previous, current = startup_contract_counts(reference), startup_contract_counts(candidate)
    for key, change in (changes or {}).items():
        if (not isinstance(change, dict) or set(change) != {"reference", "candidate", "reason"} or
                not isinstance(change["reason"], str) or not change["reason"].strip()):
            raise ValueError(f"{key}: startup change requires exact values and a reason")
        if key not in previous and key not in current:
            raise ValueError(f"{key}: startup change names an absent counter")
        if previous.get(key) != change["reference"] or current.get(key) != change["candidate"]:
            raise ValueError(f"{key}: startup counts do not match the documented change")
        previous.pop(key, None)
        current.pop(key, None)
    if previous != current:
        raise ValueError("startup_counts differ from the reference")


def compare_manifests(reference, candidate):
    if (reference.get("format") != candidate["format"] or not reference.get("passed") or
            reference["backend"] != candidate["backend"] or reference["cases"].keys() != candidate["cases"].keys()):
        raise ValueError("reference must be a complete capture of the same backend and cases")
    for name, row in candidate["cases"].items():
        old = reference["cases"][name]
        for key in ("arguments", "inputs", "device", "images", "recording_contract", "startup_counts", "numerics"):
            previous, current = old[key], row[key]
            if key == "startup_counts":
                previous, current = startup_contract_counts(previous), startup_contract_counts(current)
            if previous != current:
                raise ValueError(f"{name}: {key} differ from the reference")


def capture(options):
    cases = json.loads(options.cases.read_text(encoding="utf-8"))
    names = [case["name"] for case in cases]
    if not names or len(names) != len(set(names)):
        raise ValueError("render cases must have unique names")
    if any(not name or any(c not in "abcdefghijklmnopqrstuvwxyz0123456789-_" for c in name) for name in names):
        raise ValueError("case names must contain only lowercase letters, digits, hyphens and underscores")
    options.output.mkdir(parents=True, exist_ok=False)
    manifest = {"format": "sowilo.render-parity", "backend": options.backend,
                "binary_sha256": digest(options.binary), "cases": {}, "passed": False}
    try:
        for case in cases:
            name = case["name"]
            scene = Path(case["scene"]).resolve()
            arguments = case.get("arguments", [])
            target = options.output / name
            command = [str(options.binary), str(scene), "--backend", options.backend,
                       "--size", "24", "16", "--spp", "4", "--depth", "4", "--seed", "20261013",
                       "--volume-sampling", "collision", "--volume-direct-sampling", "collision",
                       "--volume-direction-guide", "phase", "--volume-control", "constant",
                       "--volume-control-grid", "bounds", *arguments,
                       "--film", "pfm", "--aov", "shadow,ng,ns,ns-raw", "--path", str(target),
                       "--out", "image", "--log", str(options.output / (name + ".log"))]
            row = {"command": command, "arguments": arguments, "inputs": {
                str(path): digest(path) for path in [scene, *map(Path, case.get("dependencies", []))]}}
            manifest["cases"][name] = row
            result = subprocess.run(command, capture_output=True, timeout=options.timeout)
            (options.output / (name + ".stdout")).write_bytes(result.stdout)
            (options.output / (name + ".stderr")).write_bytes(result.stderr)
            if result.returncode:
                raise RuntimeError(f"{name}: render exited with {result.returncode}")
            diagnostics = result.stdout + result.stderr
            if b"Vulkan validation error:" in diagnostics or b"SYNC-HAZARD" in diagnostics:
                raise RuntimeError(f"{name}: Vulkan validation failed")
            record = json.loads((target / "image.json").read_text(encoding="utf-8"))
            if (record["cancelled"] or record["spp"] != 4 or record["backend"] != options.backend or
                    record["numerics"]["failed_pixels"]):
                raise RuntimeError(f"{name}: render is incomplete or has numerical failures")
            row["device"] = record["device"]
            kernel = record["kernel_preparation"]
            row["recording_contract"] = {key: kernel[key] for key in (
                "recorded", "expanded", "optimized", "expansion_sources", "optimization_enabled",
                "constants_folded", "constant_branches_removed", "copies_propagated", "dead_nodes_removed")}
            row["startup_counts"] = record["timing"]["startup"]["counts"]
            row["numerics"] = record["numerics"]
            row["images"] = {key: digest(path) for key, path in record["outputs"].items() if key != "record"}
            if set(row["images"]) != {"beauty", "shadow", "ng", "ns", "ns-raw"}:
                raise RuntimeError(f"{name}: beauty or requested AOVs are missing")
            print(f"{name}: captured", flush=True)
        if options.reference:
            reference = json.loads(options.reference.read_text(encoding="utf-8"))
            compare_manifests(reference, manifest)
            print("Beauty/AOVs, recording and upload-work contracts match exactly.", flush=True)
        manifest["passed"] = True
    except Exception as error:
        manifest["error"] = str(error)
        raise
    finally:
        (options.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("cases", type=Path, help="JSON array of name, scene, optional arguments and dependencies")
    parser.add_argument("output", type=Path, help="new directory for images, logs and the capture manifest")
    parser.add_argument("--backend", required=True, choices=("cpu", "vulkan", "metal"))
    parser.add_argument("--reference", type=Path, help="successful capture manifest to compare")
    parser.add_argument("--timeout", type=float, default=300, help="maximum seconds per render")
    options = parser.parse_args()
    options.binary = options.binary.resolve()
    options.output = options.output.resolve()
    capture(options)
