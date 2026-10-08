"""Capture or compare reproducible CLI images without treating timings as hashes."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
SETTINGS = {"width": 48, "height": 32, "spp": 4, "depth": 4,
            "seed": 20260915, "sampler": "sobol", "light_sampler": "power",
            "exposure_ev": 0.25, "tone_mapping": "standard", "aov": ["ng", "ns", "ns-raw", "shadow"]}


def digest(path):
    checksum = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            checksum.update(chunk)
    return checksum.hexdigest()


def git_state(path):
    def git(*args):
        return subprocess.check_output(["git", "-C", str(path), *args], text=True).strip()
    return {"commit": git("rev-parse", "HEAD"), "status": git("status", "--porcelain")}


def capture(exe, output, backend, preview):
    # Never overwrite an earlier baseline, including the evidence of a failed run.
    output.mkdir(parents=True, exist_ok=False)
    cache = exe.parent / "CMakeCache.txt"
    build = {}
    if cache.exists():
        for line in cache.read_text(encoding="utf-8").splitlines():
            if re.match(r"(?:CMAKE_(?:BUILD_TYPE|CXX_COMPILER)|SOWILO_|RUNES_)", line) and "=" in line:
                key, value = line.split("=", 1)
                build[key] = value
    env = os.environ.copy()
    manifest = {"format": "sowilo.baseline",
                "settings": SETTINGS, "backend": backend, "platform": platform.platform(),
                "source": {"sowilo": git_state(ROOT), "runes": git_state(ROOT / "src/runes")},
                "binary": {"path": str(exe), "sha256": digest(exe)}, "build": build,
                "runtime_libraries": {str(p): digest(p) for p in sorted(exe.parent.iterdir())
                                      if p.is_file() and (p.suffix.lower() == ".dll" or ".dylib" in p.name)},
                "validation_env": {k: v for k, v in env.items()
                                   if k.startswith(("MTL_", "RUNES_VULKAN_", "VK_LAYER_"))},
                "cases": {}, "passed": False}
    try:
        compiler = build.get("CMAKE_CXX_COMPILER:FILEPATH")
        if compiler:
            version = subprocess.run([compiler, "--version"], capture_output=True, text=True,
                                     encoding="utf-8", errors="replace", timeout=30)
            manifest["compiler"] = {"command": [compiler, "--version"], "returncode": version.returncode,
                                    "output": version.stdout + version.stderr}
        for option in ("--version", "--device-info"):
            command = [str(exe), option]
            if option == "--device-info":
                command += ["--backend", backend]
            manifest[option[2:]] = subprocess.check_output(command, text=True, encoding="utf-8", timeout=30).strip()
        for scene_name in ("cornell_box", "shaderball"):
            folder = ROOT / "scenes" / scene_name
            inputs = {str(p.relative_to(ROOT)): digest(p) for p in sorted(folder.rglob("*")) if p.is_file()}
            for film in ("pfm", "png"):
                variants = [("progress", False, False), ("quiet", True, False)]
                if preview:
                    variants.append(("preview", False, True))
                reference = None
                for variant, quiet, window in variants:
                    name = f"{scene_name}-{film}-{variant}"
                    target = output / name
                    target.mkdir()
                    command = [str(exe), str(folder / "scene.json"), "--backend", backend,
                               "--size", "48", "32", "--spp", "4", "--depth", "4",
                               "--seed", "20260915", "--sampler", "sobol", "--light-sampler", "power",
                               "--exposure", "0.25", "--tone", SETTINGS["tone_mapping"], "--aov", "ng,ns,ns-raw,shadow",
                               "--film", film, "--path", str(target), "--out", "image",
                               "--log", str(target / "render.log"), "--time"]
                    if window:
                        command.append("--preview")
                    env["SOWILO_NO_PROGRESS"] = "1"
                    if not quiet:
                        env.pop("SOWILO_NO_PROGRESS", None)
                    record = {"command": command, "no_progress": quiet, "inputs": inputs}
                    manifest["cases"][name] = record
                    begin = time.monotonic()
                    with (target / "stdout.log").open("w", encoding="utf-8") as stdout, \
                         (target / "stderr.log").open("w", encoding="utf-8") as stderr:
                        result = subprocess.run(command, stdout=stdout, stderr=stderr, env=env, timeout=240)
                    record.update(returncode=result.returncode, wall_ms=(time.monotonic() - begin) * 1000)
                    diagnostics = (target / "stderr.log").read_text(encoding="utf-8")
                    if result.returncode or re.search(r"Vulkan validation error:|SYNC-HAZARD", diagnostics):
                        raise RuntimeError(f"{name} failed; see {target / 'stderr.log'}")
                    metadata = json.loads((target / "image.json").read_text(encoding="utf-8"))
                    for key, value in SETTINGS.items():
                        actual = sorted(metadata[key]) if key == "aov" else metadata[key]
                        if actual != value:
                            raise RuntimeError(f"{name}: unexpected {key}: {actual}")
                    if metadata["cancelled"] or metadata["preview"] != window or metadata["backend"] != backend:
                        raise RuntimeError(f"{name}: unexpected render status")
                    record["images"] = {key: digest(Path(value)) for key, value in metadata["outputs"].items()
                                        if key != "record"}
                    record["metadata"] = metadata
                    if reference is None:
                        reference = record["images"]
                    elif record["images"] != reference:
                        raise RuntimeError(f"{name}: progress or preview changed the completed image")
                    print(f"{name}: verified", flush=True)
        for path, expected in manifest["runtime_libraries"].items():
            if digest(Path(path)) != expected:
                raise RuntimeError("runtime library changed during capture: " + path)
        if digest(exe) != manifest["binary"]["sha256"]:
            raise RuntimeError("executable changed during capture")
        manifest["passed"] = True
    except Exception as error:
        manifest["error"] = str(error)
        raise
    finally:
        (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def compare(reference, candidate):
    if any(manifest.get("format") != "sowilo.baseline" for manifest in (reference, candidate)):
        raise ValueError("both manifests must describe sowilo.baseline captures")
    if not reference.get("passed") or not candidate.get("passed"):
        raise ValueError("both manifests must describe successful complete captures")
    for field in ("settings", "backend"):
        if reference[field] != candidate[field]:
            raise ValueError(f"incompatible baseline {field}")
    if reference["cases"].keys() != candidate["cases"].keys():
        raise ValueError("baseline case sets differ (use the same preview option)")
    for name, old in reference["cases"].items():
        new = candidate["cases"][name]
        if old["inputs"] != new["inputs"] or old["images"] != new["images"]:
            raise ValueError(f"{name}: scene inputs or output image hashes differ")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("--output", type=Path, required=True, help="new evidence directory")
    parser.add_argument("--backend", choices=("metal", "vulkan"), required=True)
    parser.add_argument("--preview", action="store_true", help="also compare native preview runs")
    parser.add_argument("--compare", type=Path, help="previous manifest.json; require identical images")
    args = parser.parse_args()
    candidate = capture(args.binary.resolve(), args.output.resolve(), args.backend, args.preview)
    if args.compare:
        reference = json.loads(args.compare.read_text(encoding="utf-8"))
        try:
            compare(reference, candidate)
        except (ValueError, KeyError) as error:
            candidate["comparison"] = {"passed": False, "error": str(error)}
            raise
        else:
            candidate["comparison"] = {"passed": True, "reference": str(args.compare.resolve())}
        finally:
            (args.output / "manifest.json").write_text(json.dumps(candidate, indent=2) + "\n", encoding="utf-8")
    print(f"Evidence: {args.output / 'manifest.json'}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
        print(error, file=sys.stderr)
        sys.exit(1)
