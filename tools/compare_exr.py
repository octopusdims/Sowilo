#!/usr/bin/env python3
"""Compare linear RGB EXR ensembles, optionally against explicit frozen criteria.

Requires NumPy and the CPU-only sowilo_exr_read executable linked with TinyEXR.
No clipping, exposure, transfer, resizing, alignment, or alpha multiplication is
performed. Reference and candidate images must already share those conventions.
"""
import argparse
import hashlib
import itertools
import json
import math
import pathlib
import subprocess
import tempfile

import numpy as np


LUMINANCE = np.array([0.2126, 0.7152, 0.0722], dtype=np.float64)


def read_exr(path, reader, timeout=None):
    with tempfile.TemporaryDirectory(prefix="sowilo-exr-") as folder:
        raw = pathlib.Path(folder) / "pixels.rgba"
        limits = {"timeout": timeout} if timeout is not None else {}
        subprocess.run([str(reader), str(path), str(raw)], check=True, capture_output=True, text=True, **limits)
        with raw.open("rb") as stream:
            dimensions = np.fromfile(stream, dtype="<u4", count=2)
            if len(dimensions) != 2 or np.any(dimensions == 0):
                raise ValueError(f"invalid decoded EXR dimensions: {path}")
            width, height = (int(v) for v in dimensions)
            data = np.fromfile(stream, dtype="<f4")
        if data.size != width * height * 4:
            raise ValueError(f"invalid decoded EXR payload: {path}")
        rgb = data.reshape(height, width, 4)[:, :, :3].astype(np.float64)
        if not np.isfinite(rgb).all():
            raise ValueError(f"EXR contains non-finite RGB: {path}")
        return rgb


def image_statistics(image):
    return {
        "mean_rgb": image.mean(axis=(0, 1)).tolist(),
        "mean_luminance": float((image @ LUMINANCE).mean()),
        "min": float(image.min()),
        "max": float(image.max()),
        "negative_rgb_count": int((image < 0).sum()),
    }


def difference_statistics(reference, candidate):
    """RMSE, means, NRMSE, and peak-normalized absolute error for one region.

    NRMSE is sqrt(mean((candidate-reference)^2)) / sqrt(mean(reference^2))
    over every linear RGB component. A zero reference RMS has an undefined
    ratio: the value is 0 only when the candidate is exactly zero, otherwise
    null. The peak denominator is max(1, max(abs(reference))).
    """
    delta = candidate - reference
    ref_rms = float(np.sqrt(np.mean(reference * reference)))
    rmse = float(np.sqrt(np.mean(delta * delta)))
    mean_reference_luminance = float((reference @ LUMINANCE).mean())
    signed_luminance = float((delta @ LUMINANCE).mean())
    peak = float(np.max(np.abs(reference)))
    if ref_rms > 0.0:
        nrmse = rmse / ref_rms
    elif rmse == 0.0:
        nrmse = 0.0
    else:
        nrmse = None
    return {
        "linear_rgb_rmse": rmse,
        "linear_rgb_mae": float(np.mean(np.abs(delta))),
        "linear_rgb_max_abs": float(np.max(np.abs(delta))),
        "signed_mean_rgb_candidate_minus_reference": delta.mean(axis=(0, 1)).tolist(),
        "signed_mean_luminance_candidate_minus_reference": signed_luminance,
        "reference_rgb_rms_normalizer": ref_rms,
        "linear_rgb_nrmse_ref_rms": rmse / ref_rms if ref_rms else None,
        "linear_rgb_nrmse": nrmse,
        "linear_rgb_max_normalized_abs": float(np.max(np.abs(delta))) / max(1.0, peak),
        "relative_signed_mean_luminance": signed_luminance / mean_reference_luminance
        if mean_reference_luminance else None,
    }


def ensemble_statistics(images, paths):
    values = np.stack(images)
    result = {
        "count": len(images),
        "images": [
            {"path": str(path.resolve()), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
             **image_statistics(image)}
            for image, path in zip(images, paths)
        ],
        "ensemble_mean": image_statistics(values.mean(axis=0)),
        "pairwise": [
            {"reference_index": i, "candidate_index": j, **difference_statistics(images[i], images[j])}
            for i, j in itertools.combinations(range(len(images)), 2)
        ],
    }
    if len(images) > 1:
        variance = values.var(axis=0, ddof=1)
        result["estimated_single_image_pixel_noise_rms"] = float(np.sqrt(variance.mean()))
        result["estimated_ensemble_mean_pixel_noise_rms"] = float(np.sqrt(variance.mean() / len(images)))
        result["global_mean_luminance_seed_stddev"] = float(
            (values @ LUMINANCE).mean(axis=(1, 2)).std(ddof=1))
    return result


def compare(reference, candidate, grid):
    if reference.shape != candidate.shape or reference.ndim != 3 or reference.shape[2] != 3:
        raise ValueError("reference and candidate dimensions/channels must match")
    if not np.isfinite(reference).all() or not np.isfinite(candidate).all():
        raise ValueError("comparison inputs must be finite")
    height, width, _ = reference.shape
    if grid <= 0 or grid > min(width, height):
        raise ValueError("grid must be positive and no larger than either image dimension")
    result = difference_statistics(reference, candidate)
    result["tiles"] = []
    for row in range(grid):
        y0, y1 = height * row // grid, height * (row + 1) // grid
        for col in range(grid):
            x0, x1 = width * col // grid, width * (col + 1) // grid
            result["tiles"].append({"bounds_xyxy": [x0, y0, x1, y1],
                **difference_statistics(reference[y0:y1, x0:x1], candidate[y0:y1, x0:x1])})
    return result


def evaluate_criteria(result, criteria):
    """Evaluate stored absolute limits verbatim; never estimate or adjust them."""
    try:
        if not isinstance(criteria["id"], str):
            raise ValueError("invalid criteria identifier")
        requirements = criteria["requirements"]
        if result["size"] != requirements["size"] or result["grid"] != requirements["grid"]:
            raise ValueError("image size/grid do not match the frozen criteria")
        for name in ("reference", "candidate"):
            ensemble = result[name]
            if ensemble["count"] != requirements[f"{name}_count"]:
                raise ValueError(f"{name} image count does not match the frozen criteria")
            hashes = [image["sha256"] for image in ensemble["images"]]
            if requirements["distinct_image_hashes_per_ensemble"] and len(set(hashes)) != len(hashes):
                raise ValueError(f"{name} ensemble contains duplicate image content")
        expected_hashes = sorted(image["sha256"] for image in criteria["reference"]["images"])
        actual_hashes = sorted(image["sha256"] for image in result["reference"]["images"])
        if actual_hashes != expected_hashes:
            raise ValueError("reference image hashes do not match the frozen criteria")
        tiles = result["ensemble_difference"]["tiles"]
        if len(criteria["tiles"]) != len(tiles) or len(tiles) != result["grid"] ** 2:
            raise ValueError("tile count does not match the frozen criteria")
        checks = []

        def check(scope, metric, observed, limit):
            if isinstance(limit, bool) or not isinstance(limit, (float, int)) or not math.isfinite(limit) or limit < 0:
                raise ValueError(f"invalid frozen limit for {scope}.{metric}")
            if not math.isfinite(observed):
                raise ValueError(f"non-finite observed metric for {scope}.{metric}")
            checks.append({"scope": scope, "metric": metric, "observed": observed,
                           "limit": limit, "passed": observed <= limit})

        def check_nrmse(scope, observed, limit):
            if isinstance(limit, bool) or not isinstance(limit, (float, int)) or not math.isfinite(limit) or limit < 0:
                raise ValueError(f"invalid frozen limit for {scope}.linear_rgb_nrmse")
            # A zero reference RMS leaves NRMSE undefined unless the candidate
            # is exactly zero. That mismatch is a failed acceptance check.
            if observed is None:
                checks.append({"scope": scope, "metric": "linear_rgb_nrmse", "observed": None,
                               "limit": float(limit), "passed": False})
                return
            check(scope, "linear_rgb_nrmse", observed, limit)

        def check_region(scope, statistics, limits):
            check(scope, "linear_rgb_rmse", statistics["linear_rgb_rmse"], limits["linear_rgb_rmse"])
            check_nrmse(scope, statistics["linear_rgb_nrmse"], limits["linear_rgb_nrmse"])
            check(scope, "linear_rgb_max_normalized_abs", statistics["linear_rgb_max_normalized_abs"],
                  limits["linear_rgb_max_normalized_abs"])
            if len(limits["abs_mean_rgb"]) != 3:
                raise ValueError(f"frozen RGB mean limits must have three components: {scope}")
            for channel in range(3):
                check(scope, f"abs_mean_{'rgb'[channel]}",
                      abs(statistics["signed_mean_rgb_candidate_minus_reference"][channel]),
                      limits["abs_mean_rgb"][channel])
            check(scope, "abs_mean_luminance",
                  abs(statistics["signed_mean_luminance_candidate_minus_reference"]),
                  limits["abs_mean_luminance"])

        check_region("global", result["ensemble_difference"], criteria["global"]["limits"])
        for index, (actual, frozen) in enumerate(zip(tiles, criteria["tiles"])):
            if actual["bounds_xyxy"] != frozen["bounds_xyxy"]:
                raise ValueError(f"tile {index} bounds do not match the frozen criteria")
            check_region(f"tile[{index}]", actual, frozen["limits"])
        if requirements["nonnegative_candidate_rgb"]:
            for index, image in enumerate(result["candidate"]["images"]):
                check(f"candidate[{index}]", "negative_rgb_count", image["negative_rgb_count"], 0)
        failures = [check for check in checks if not check["passed"]]
        return {"passed": not failures, "checks_total": len(checks), "failed_checks": failures,
                "planned_settings": criteria["settings"],
                "settings_verification": requirements["settings_verification"]}
    except (KeyError, TypeError, IndexError) as error:
        raise ValueError(f"malformed criteria or comparison data: {error}") from error


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reader", type=pathlib.Path, required=True)
    parser.add_argument("--reference", nargs="+", type=pathlib.Path, required=True)
    parser.add_argument("--candidate", nargs="+", type=pathlib.Path, required=True)
    parser.add_argument("--grid", type=int, default=8, help="fixed spatial grid per dimension (default: 8)")
    parser.add_argument("--criteria", type=pathlib.Path,
                        help="explicit frozen criteria JSON; mismatch exits 1, invalid inputs exit 2")
    parser.add_argument("--output", type=pathlib.Path, required=True)
    args = parser.parse_args()
    try:
        reference = [read_exr(path, args.reader) for path in args.reference]
        candidate = [read_exr(path, args.reader) for path in args.candidate]
        shape = reference[0].shape
        if any(image.shape != shape for image in reference + candidate):
            raise ValueError("all reference/candidate EXR dimensions must match")
        result = {
            "color_domain": "decoded linear RGB; alpha ignored; no display/image transforms",
            "size": [shape[1], shape[0]], "grid": args.grid,
            "reference": ensemble_statistics(reference, args.reference),
            "candidate": ensemble_statistics(candidate, args.candidate),
            "ensemble_difference": compare(np.mean(reference, axis=0), np.mean(candidate, axis=0), args.grid),
            "notes": ["Measurements only; no acceptance threshold or automatic pass/fail.",
                      "Seed variance estimates require independent seeds with matching settings.",
                      "A small number of seeds does not establish calibrated confidence limits.",
                      "Camera, assets, depth, material models, filtering, and output semantics must be aligned before judging parity."],
        }
        if len(reference) > 1 and len(candidate) > 1:
            variance = (np.var(reference, axis=0, ddof=1).mean() / len(reference)
                        + np.var(candidate, axis=0, ddof=1).mean() / len(candidate))
            result["estimated_ensemble_difference_noise_rms"] = float(np.sqrt(variance))
        if args.criteria:
            criteria_bytes = args.criteria.read_bytes()
            criteria = json.loads(criteria_bytes)
            evaluation = evaluate_criteria(result, criteria)
            result["criteria"] = {"id": criteria["id"], "path": str(args.criteria.resolve()),
                                  "sha256": hashlib.sha256(criteria_bytes).hexdigest(),
                                  "evaluation": evaluation}
            result["notes"][0] = "Explicit frozen criteria applied without recalculating or adjusting limits."
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        print(json.dumps({key: value for key, value in result["ensemble_difference"].items()
                          if key != "tiles"}, indent=2, allow_nan=False))
        if args.criteria:
            print(json.dumps(result["criteria"], indent=2, allow_nan=False))
            return 0 if result["criteria"]["evaluation"]["passed"] else 1
        return 0
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        detail = error.stderr if isinstance(error, subprocess.CalledProcessError) else str(error)
        parser.exit(2, f"EXR comparison failed: {detail}\n")


if __name__ == "__main__":
    raise SystemExit(main())
