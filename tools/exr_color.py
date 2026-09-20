"""Decode EXR colorimetry and convert linear RGB primaries for Sowilo assets.

Uses sowilo_exr_read for HDR decoding. This preserves XYZ colorimetry; it does
not apply a display curve, exposure, gamut mapping or chromatic adaptation.
"""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np


SRGB_CHROMATICITIES = (.64, .33, .30, .60, .15, .06, .3127, .3290)


def to_linear_srgb(image, chromaticities):
    image = np.asarray(image, dtype=np.float64)
    if image.ndim != 3 or image.shape[2] != 3 or not np.isfinite(image).all():
        raise ValueError("EXR must contain finite RGB pixels")
    if chromaticities is None:
        return image
    xy = np.asarray(chromaticities, dtype=np.float64)
    if xy.shape != (8,) or not np.isfinite(xy).all():
        raise ValueError("invalid EXR chromaticities")
    if np.allclose(xy, SRGB_CHROMATICITIES, rtol=0, atol=1e-6):
        return image

    def rgb_to_xyz(values):
        pairs = np.asarray(values).reshape(4, 2)
        if np.any(pairs[:, 1] == 0):
            raise ValueError("zero chromaticity y")
        # ACES AP0's blue y is negative and must not be clamped.
        xyz = np.column_stack((pairs[:, 0], pairs[:, 1], 1-pairs.sum(axis=1))) / pairs[:, 1:2]
        primaries = xyz[:3].T
        # A singular solve can return finite garbage on some BLAS backends.
        # Check numerical rank explicitly before deriving primary scales.
        if np.linalg.matrix_rank(primaries) < 3:
            raise ValueError("singular EXR chromaticities")
        return primaries * np.linalg.solve(primaries, xyz[3])

    try:
        matrix = np.linalg.solve(rgb_to_xyz(SRGB_CHROMATICITIES), rgb_to_xyz(xy))
    except np.linalg.LinAlgError as error:
        raise ValueError("singular EXR chromaticities") from error
    image = image @ matrix.T
    if not np.isfinite(image).all():
        raise ValueError("EXR color conversion produced non-finite values")
    return image


def read_linear_srgb(path, reader):
    """Return top-to-bottom linear sRGB, preserving HDR and out-of-gamut values."""
    with tempfile.TemporaryDirectory(prefix="sowilo-color-exr-") as temporary:
        raw, metadata = (Path(temporary) / name for name in ("pixels.rgba", "metadata.json"))
        subprocess.run([str(reader), str(path), str(raw), str(metadata)], check=True,
                       capture_output=True, text=True, timeout=120)
        with raw.open("rb") as stream:
            dimensions = np.fromfile(stream, dtype="<u4", count=2)
            pixels = np.fromfile(stream, dtype="<f4")
        if len(dimensions) != 2 or np.any(dimensions == 0):
            raise ValueError("invalid EXR dimensions")
        width, height = map(int, dimensions)
        if pixels.size != width * height * 4:
            raise ValueError("invalid EXR payload")
        image = pixels.reshape(height, width, 4)[:, :, :3]
        chromaticities = json.loads(metadata.read_text())["chromaticities"]
    return to_linear_srgb(image, chromaticities)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path, help="linear sRGB .pfm file")
    parser.add_argument("--reader", type=Path, required=True, help="sowilo_exr_read executable")
    args = parser.parse_args()
    if args.output.suffix.lower() != ".pfm" or args.input.resolve() == args.output.resolve():
        parser.error("output must be a separate .pfm file")
    image = read_linear_srgb(args.input, args.reader)
    # Negative RGB is legitimate in color conversion, but cannot be a Sowilo
    # radiance input. Reject it rather than silently altering the illuminant.
    if np.any(image < 0):
        parser.error("converted image is outside nonnegative sRGB; explicit gamut mapping is required")
    if image.max() > np.finfo(np.float32).max:
        parser.error("converted image exceeds FP32 range")
    height, width, _ = image.shape
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("wb") as stream:
        stream.write(f"PF\n{width} {height}\n-1.0\n".encode("ascii"))
        stream.write(image[::-1].astype("<f4").tobytes())


if __name__ == "__main__":
    main()
