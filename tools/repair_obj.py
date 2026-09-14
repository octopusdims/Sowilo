#!/usr/bin/env python3
"""Explicitly copy a triangular OBJ, removing exact FP32 zero-area faces only.

This migration utility does not modify its source or overwrite its destination.
All surviving lines are copied byte-for-byte, including vertices, normals, UVs,
face indices, comments and line endings. It is not a runtime geometry filter.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import struct
import sys


class RepairError(ValueError):
    pass


def fail(where, message):
    raise RepairError(f"{where}: {message}")


def fp32(token, where):
    try:
        value = struct.unpack("<f", struct.pack("<f", float(token)))[0]
    except (ValueError, OverflowError, struct.error):
        fail(where, f"invalid finite FP32 value '{token}'")
    if not math.isfinite(value):
        fail(where, f"invalid finite FP32 value '{token}'")
    return value


def exact_position(values):
    # Every finite FP32 value is an integer multiple of 2^-149. Working in
    # these exact integer coordinates avoids false zeros from area underflow
    # and cancellation; even arbitrarily skinny nonzero faces are retained.
    result = []
    for value in values:
        numerator, denominator = value.as_integer_ratio()
        result.append(numerator << (149 - (denominator.bit_length() - 1)))
    return tuple(result)


def zero_area(a, b, c):
    u = tuple(y - x for x, y in zip(a, b))
    v = tuple(y - x for x, y in zip(a, c))
    return (u[1] * v[2] == u[2] * v[1] and
            u[2] * v[0] == u[0] * v[2] and
            u[0] * v[1] == u[1] * v[0])


def obj_index(token, count, where):
    try:
        # int accepts underscores, unlike the OBJ loader.
        digits = token[1:] if token.startswith("-") else token
        if not digits or not all("0" <= char <= "9" for char in digits):
            raise ValueError()
        index = int(token)
    except ValueError:
        fail(where, f"invalid OBJ index '{token}'")
    resolved = index - 1 if index > 0 else count + index
    if index == 0 or not 0 <= resolved < count:
        fail(where, "OBJ index is out of bounds")
    return resolved


def repaired_bytes(data, label):
    positions = []
    counts = {"vt": 0, "vn": 0}
    output = []
    removed = []
    faces = 0
    for line_number, raw in enumerate(data.splitlines(keepends=True), 1):
        where = f"{label}:{line_number}"
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            fail(where, "OBJ must be UTF-8")
        if line_number == 1:
            text = text.removeprefix("\ufeff")
        tokens = text.partition("#")[0].split()
        if not tokens:
            output.append(raw)
            continue
        command, arguments = tokens[0], tokens[1:]
        if command in ("v", "vn", "vt"):
            if len(arguments) != (2 if command == "vt" else 3):
                fail(where, f"unsupported {command} record dimension")
            values = tuple(fp32(value, where) for value in arguments)
            if command == "v":
                positions.append(exact_position(values))
            else:
                if command == "vn" and not any(values):
                    fail(where, "source normal must have nonzero length")
                counts[command] += 1
        elif command == "f":
            if len(arguments) != 3:
                fail(where, "only triangular OBJ faces are supported")
            corners = []
            attributes = []
            for argument in arguments:
                fields = argument.split("/")
                if len(fields) > 3:
                    fail(where, "unsupported OBJ corner")
                corners.append(obj_index(fields[0], len(positions), where))
                has_uv = len(fields) >= 2 and bool(fields[1])
                has_normal = len(fields) == 3 and bool(fields[2])
                if len(fields) == 2 and not has_uv or len(fields) == 3 and not has_normal:
                    fail(where, "missing OBJ attribute index after slash")
                if has_uv:
                    obj_index(fields[1], counts["vt"], where)
                if has_normal:
                    obj_index(fields[2], counts["vn"], where)
                attributes.append((has_uv, has_normal))
            if any(attribute != attributes[0] for attribute in attributes):
                fail(where, "each triangle must consistently supply normals and UVs")
            faces += 1
            if zero_area(*(positions[index] for index in corners)):
                removed.append(line_number)
                continue
        elif command == "s":
            if arguments not in (["off"], ["0"]):
                fail(where, "unsupported smoothing group")
        elif command not in ("o", "g"):
            fail(where, f"unsupported OBJ statement '{command}'")
        output.append(raw)
    if faces == 0 or faces == len(removed):
        fail(label, "repair would contain no triangles")
    return b"".join(output), {"source_faces": faces, "output_faces": faces - len(removed),
                             "removed_faces": len(removed), "removed_face_lines": removed}


def repair(source: Path, destination: Path):
    source, destination = Path(source), Path(destination)
    if source.resolve() == destination.resolve():
        fail(destination, "source and destination must be distinct")
    if destination.exists() or destination.is_symlink():
        fail(destination, "destination already exists")
    if source.stat().st_size > 512 << 20:
        fail(source, "OBJ exceeds 512 MiB limit")
    original = source.read_bytes()
    result, report = repaired_bytes(original, source)
    # Exclusive creation also closes the race between existence check and write.
    with destination.open("xb") as output:
        output.write(result)
    return {"source": str(source), "output": str(destination),
            "source_sha256": hashlib.sha256(original).hexdigest(),
            "output_sha256": hashlib.sha256(result).hexdigest(), **report}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args(argv)
    try:
        print(json.dumps(repair(args.source, args.output), indent=2))
        return 0
    except (OSError, RepairError) as error:
        print(f"OBJ repair failed: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
