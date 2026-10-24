"""Alternate rebuilt baseline/candidate renders under a declared backend/cache policy."""
import argparse
import ctypes
import functools
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time
from check_render_parity import compare_startup_counts
from compare_pfm import compare as compare_pfm


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class MacRusage(ctypes.Structure):
    # Public Darwin rusage_info_v4 layout, verified against the SDK's sizeof
    # (296) and ri_lifetime_max_phys_footprint offset (240).
    _fields_ = [("uuid", ctypes.c_uint8 * 16)] + [(name, ctypes.c_uint64) for name in (
        "user_time system_time pkg_idle_wkups interrupt_wkups pageins wired_size resident_size "
        "phys_footprint proc_start_abstime proc_exit_abstime child_user_time child_system_time "
        "child_pkg_idle_wkups child_interrupt_wkups child_pageins child_elapsed_abstime "
        "diskio_bytesread diskio_byteswritten cpu_time_qos_default cpu_time_qos_maintenance "
        "cpu_time_qos_background cpu_time_qos_utility cpu_time_qos_legacy cpu_time_qos_user_initiated "
        "cpu_time_qos_user_interactive billed_system_time serviced_system_time logical_writes "
        "lifetime_max_phys_footprint instructions cycles billed_energy serviced_energy "
        "interval_max_phys_footprint runnable_time").split()]


@functools.cache
def mac_rusage_function():
    library = ctypes.CDLL("/usr/lib/libproc.dylib", use_errno=True)
    function = library.proc_pid_rusage
    function.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
    function.restype = ctypes.c_int
    return function


def can_observe_unreaped_exit():
    return sys.platform == "darwin" and all(hasattr(os, name) for name in (
        "waitid", "P_PID", "WEXITED", "WNOHANG", "WNOWAIT"))


def process_exited(process):
    if can_observe_unreaped_exit():
        # Keep the exited child available for its final lifetime peak query.
        return os.waitid(os.P_PID, process.pid, os.WEXITED | os.WNOHANG | os.WNOWAIT) is not None
    return process.poll() is not None


def peak_memory(process):
    if sys.platform == "darwin":
        usage = MacRusage()
        if mac_rusage_function()(process.pid, 4, ctypes.byref(usage)) == 0:
            return usage.lifetime_max_phys_footprint
        return None
    if os.name != "nt":
        return None

    class Counters(ctypes.Structure):
        _fields_ = [("cb", ctypes.c_ulong), ("faults", ctypes.c_ulong)] + [
            (name, ctypes.c_size_t) for name in
            ("peak", "working", "peak_paged", "paged", "peak_nonpaged", "nonpaged", "pagefile", "peak_pagefile")]

    counters = Counters()
    counters.cb = ctypes.sizeof(counters)
    success = ctypes.windll.psapi.GetProcessMemoryInfo(
        ctypes.c_void_p(int(process._handle)), ctypes.byref(counters), counters.cb)
    return counters.peak if success else None


def summarize(values):
    median = statistics.median(values)
    return {"samples": values, "median": median,
            "median_absolute_deviation": statistics.median(abs(value - median) for value in values),
            "min": min(values), "max": max(values)}


def configure_cpu_scheduling(affinity, priority):
    if affinity is None and priority == "normal":
        return 0
    if os.name != "nt":
        raise ValueError("explicit CPU affinity/priority currently requires Windows")
    if affinity is not None:
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.GetCurrentProcess.restype = ctypes.c_void_p
        kernel.GetProcessAffinityMask.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t),
                                                  ctypes.POINTER(ctypes.c_size_t)]
        kernel.SetProcessAffinityMask.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        process, available = ctypes.c_size_t(), ctypes.c_size_t()
        handle = kernel.GetCurrentProcess()
        if not kernel.GetProcessAffinityMask(handle, ctypes.byref(process), ctypes.byref(available)):
            raise OSError(ctypes.get_last_error(), "cannot read process affinity")
        if affinity <= 0 or affinity & available.value != affinity:
            raise ValueError("CPU affinity must select available logical processors")
        # Children inherit this mask at process creation, before scene loading or JIT.
        # Only this benchmark process and its children are affected.
        if not kernel.SetProcessAffinityMask(handle, affinity):
            raise OSError(ctypes.get_last_error(), "cannot set benchmark affinity")
    return subprocess.ABOVE_NORMAL_PRIORITY_CLASS if priority == "above-normal" else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("cases", type=Path, help="same case manifest as check_render_parity.py")
    parser.add_argument("output", type=Path, help="new evidence directory")
    parser.add_argument("--samples", type=int, default=7)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--backend", choices=("cpu", "vulkan", "metal"), default="cpu")
    parser.add_argument("--size", nargs=2, type=int, default=[128, 96], metavar=("WIDTH", "HEIGHT"))
    parser.add_argument("--spp", type=int, default=64)
    parser.add_argument("--cpu-affinity", type=lambda value: int(value, 0),
                        help="Windows logical-processor mask inherited by both renderer processes, e.g. 0x550")
    parser.add_argument("--cpu-priority", choices=("normal", "above-normal"), default="normal",
                        help="Windows renderer process priority; normal by default")
    parser.add_argument("--image-comparison", choices=("exact", "bounded"), default="exact")
    args = parser.parse_args()
    if args.samples < 7:
        parser.error("at least seven samples per binary are required")
    if args.threads < 1:
        parser.error("CPU thread count must be positive")
    if min(args.size) < 1 or args.spp < 1:
        parser.error("image dimensions and sample count must be positive")
    if args.backend != "cpu" and (args.cpu_affinity is not None or args.cpu_priority != "normal"):
        parser.error("CPU scheduling options require --backend cpu")
    try:
        creation_flags = configure_cpu_scheduling(args.cpu_affinity, args.cpu_priority)
    except (ValueError, OSError) as error:
        parser.error(str(error))
    cases = json.loads(args.cases.read_text(encoding="utf-8"))
    names = [case["name"] for case in cases]
    if not names or len(names) != len(set(names)):
        parser.error("render cases must have unique names")
    if any(not name or any(c not in "abcdefghijklmnopqrstuvwxyz0123456789-_" for c in name) for name in names):
        parser.error("case names must contain only lowercase letters, digits, hyphens and underscores")
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=False)
    binaries = {name: getattr(args, name).resolve() for name in ("reference", "candidate")}
    groups = ("uncached",) if args.backend == "cpu" else ("driver-warm",)
    report = {"format": "sowilo.render-pair-performance", "passed": False,
              "binaries": {name: {"path": str(path), "sha256": digest(path)} for name, path in binaries.items()},
              "settings": {"image_comparison": args.image_comparison,
                           "absolute_tolerance": 1e-6, "relative_tolerance": 1e-5,
                           "size": args.size, "spp": args.spp, "depth": 4, "seed": 20261013,
                           "backend": args.backend, "cpu_threads": args.threads if args.backend == "cpu" else None,
                           "cpu_affinity_mask": hex(args.cpu_affinity) if args.cpu_affinity is not None else None,
                           "cpu_priority": args.cpu_priority if args.backend == "cpu" else None,
                           "memory_measure": ("Windows peak working set" if os.name == "nt" else
                                              "Darwin lifetime maximum physical footprint" if sys.platform == "darwin"
                                              else "unavailable"),
                           "memory_final_unreaped_sample": can_observe_unreaped_exit(),
                           "validation_environment": {key: os.environ.get(key) for key in (
                               "RUNES_VULKAN_VALIDATION", "VK_LAYER_VALIDATE_SYNC", "MTL_DEBUG_LAYER")},
                           "groups": list(groups), "cache_policy": (
                               "Fresh process per run; CPU object cache disabled"
                               if args.backend == "cpu" else
                               "Fresh process/pipeline per run; driver cache is opaque and warmed, not cleared or claimed cold")},
              "inputs": {str(Path(path).resolve()): digest(Path(path)) for case in cases
                         for path in [case["scene"], *case.get("dependencies", [])]},
              "runs": [], "comparisons": [], "investigate": []}
    try:
        for case in cases:
            for group in groups:
                rows = {name: [] for name in binaries}
                # One warmup per binary/group, then seven alternating measured pairs.
                for sample in range(-1, args.samples):
                    order = list(binaries) if sample % 2 == 0 else list(reversed(binaries))
                    for name in order:
                        folder = args.output / f"{case['name']}-{group}-{sample + 1}-{name}"
                        folder.mkdir()
                        command = [str(binaries[name]), str(Path(case["scene"]).resolve()), "--backend", args.backend,
                                   "--size", *map(str, args.size), "--spp", str(args.spp),
                                   "--depth", "4", "--seed", "20261013", *case.get("arguments", []),
                                   "--film", "pfm", "--path", str(folder), "--out", "image"]
                        if args.backend == "cpu":
                            command += ["--cpu-threads", str(args.threads)]
                        start, peak = time.perf_counter(), None
                        with (folder / "stdout.log").open("wb") as stdout, (folder / "stderr.log").open("wb") as stderr:
                            process = subprocess.Popen(command, stdout=stdout, stderr=stderr,
                                                       creationflags=creation_flags)
                            while True:
                                value = peak_memory(process)
                                if value is not None:
                                    peak = max(peak or 0, value)
                                if process_exited(process):
                                    value = peak_memory(process)
                                    if value is not None:
                                        peak = max(peak or 0, value)
                                    process.wait()
                                    break
                                if time.perf_counter() - start > 300:
                                    process.kill()
                                    process.wait()
                                    raise TimeoutError(f"render timed out: {folder}")
                                time.sleep(.02)
                            if process.returncode:
                                raise RuntimeError(f"render failed: {folder}")
                        record = json.loads((folder / "image.json").read_text(encoding="utf-8"))
                        diagnostics = (folder / "stdout.log").read_bytes() + (folder / "stderr.log").read_bytes()
                        if b"Vulkan validation error:" in diagnostics or b"SYNC-HAZARD" in diagnostics:
                            raise RuntimeError(f"Vulkan validation failed: {folder}")
                        if (record["cancelled"] or record["spp"] != args.spp or record["numerics"]["failed_pixels"] or
                                record["backend"] != args.backend):
                            raise RuntimeError(f"invalid render: {folder}")
                        kernel, timing = record["kernel_preparation"], record["timing"]
                        if not kernel["optimization_enabled"]:
                            raise RuntimeError(f"unexpected shared optimization policy: {folder}")
                        hit = kernel["backend_compile_stages"]["cpu_object_cache_hit"] if args.backend == "cpu" else None
                        if args.backend == "cpu" and hit:
                            raise RuntimeError(f"unexpected object cache status: {folder}")
                        row = {"case": case["name"], "group": group, "binary": name, "sample": sample,
                               "command": command, "record": str(folder / "image.json"),
                               "device": record["device"],
                               "cpu_settings": record["cpu"],
                               "wall_ms": (time.perf_counter() - start) * 1000,
                               "peak_working_set_bytes": peak if os.name == "nt" else None,
                               "peak_phys_footprint_bytes": peak if sys.platform == "darwin" else None,
                               "render_ms": sum(value["elapsed_ms"] for value in timing["submissions"]),
                               "first_submission_ms": timing["submissions"][0]["elapsed_ms"],
                               "steady_ms_per_spp": (
                                   sum(value["elapsed_ms"] for value in timing["submissions"][1:]) /
                                   sum(value["sample_count"] for value in timing["submissions"][1:])
                                   if len(timing["submissions"]) > 1 else None),
                               "device_ms": (sum(value["gpu_ms"] for value in timing["submissions"])
                                             if all(value.get("gpu_ms") is not None for value in timing["submissions"])
                                             else None),
                               "backend_compile_ms": kernel["backend_lowering_and_compile_cpu_ms"],
                               "compile_ms": timing["preparation_phases_cpu_ms"]["compile_kernel"],
                               "cpu_selected_vector_width": kernel["backend_compile_stages"].get("cpu_selected_vector_width"),
                               "cpu_effective_vector_width": kernel["backend_compile_stages"].get("cpu_effective_vector_width"),
                               "scene_load_ms": timing["scene_load_cpu_ms"],
                               "scene_upload_build_ms": timing["scene_upload_build_cpu_ms"],
                               "prepare_render_resources_ms": timing["preparation_phases_cpu_ms"]["prepare_render_resources"],
                               "first_completed_ms": timing["first_completed_submission_cpu_ms"],
                               "recording_ms": kernel["recording_cpu_ms"], "cache_hit": hit,
                               "expansion_ms": kernel["expansion_cpu_ms"],
                               "optimization_ms": kernel["optimization_cpu_ms"],
                               "source": {"sowilo": record["sowilo"], "runes": record["runes"]},
                               "numerics": record["numerics"], "optimization_enabled": kernel["optimization_enabled"],
                               "image_sha256": digest(folder / "image.pfm"),
                               "recorded": kernel["recorded"], "expanded": kernel["expanded"],
                               "optimized": kernel["optimized"], "startup_counts": timing["startup"]["counts"]}
                        report["runs"].append(row)
                        if sample >= 0:
                            rows[name].append(row)
                        print(case["name"], group, sample, name, f"{row['render_ms']:.2f} ms", flush=True)
                image_rows = [row for values in rows.values() for row in values]
                if args.image_comparison == "exact":
                    parity = len({row["image_sha256"] for row in image_rows}) == 1
                else:
                    reference_image = Path(rows["reference"][0]["record"]).with_suffix(".pfm")
                    parity = all(compare_pfm(reference_image, Path(row["record"]).with_suffix(".pfm"))
                                 for row in image_rows)
                if not parity:
                    raise RuntimeError(f"image parity failed: {case['name']} {group}")
                for key in ("device", "numerics", "optimization_enabled"):
                    if len({json.dumps(row[key], sort_keys=True) for values in rows.values() for row in values}) != 1:
                        raise RuntimeError(f"{key} parity failed: {case['name']} {group}")
                for previous in rows["reference"]:
                    for current in rows["candidate"]:
                        compare_startup_counts(previous["startup_counts"], current["startup_counts"],
                                               case.get("startup_changes"))
                comparison = {"case": case["name"], "group": group, "metrics": {}}
                for metric in ("render_ms", "device_ms", "compile_ms", "backend_compile_ms", "recording_ms", "wall_ms",
                               "first_submission_ms", "steady_ms_per_spp", "expansion_ms", "optimization_ms",
                               "first_completed_ms", "peak_working_set_bytes", "peak_phys_footprint_bytes", "scene_load_ms",
                               "scene_upload_build_ms", "prepare_render_resources_ms"):
                    if any(row[metric] is None for values in rows.values() for row in values):
                        continue
                    result = {name: summarize([row[metric] for row in values]) for name, values in rows.items()}
                    old = result["reference"]["median"]
                    result["candidate_change_percent"] = (result["candidate"]["median"] / old - 1) * 100 if old else None
                    comparison["metrics"][metric] = result
                    threshold = {"render_ms": 5, "compile_ms": 10, "backend_compile_ms": 10,
                                 "first_completed_ms": 10}.get(metric)
                    if threshold and result["candidate_change_percent"] is not None and result["candidate_change_percent"] > threshold:
                        report["investigate"].append({"case": case["name"], "group": group, "metric": metric,
                                                      "change_percent": result["candidate_change_percent"]})
                report["comparisons"].append(comparison)
        report["passed"] = not report["investigate"]
        return 0 if report["passed"] else 1
    except Exception as error:
        report["error"] = str(error)
        raise
    finally:
        (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
