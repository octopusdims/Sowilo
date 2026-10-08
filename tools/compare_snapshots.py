"""Compare optional Film and Runes test snapshots without weakening numeric checks."""
import argparse
from pathlib import Path
import re


# MSL's source_comment emits exactly one C++ source path followed by its line.
# Leave IR locations, SPIR-V, LLVM, reflection and every other comment untouched.
MSL_LOCATION = re.compile(rb"(?m)^(\s*// )[^\r\n]+\.(?:cpp|hpp|cc|hh|cxx|h|mm):[0-9]+\r?$")


def contents(path):
    raw = path.read_bytes()
    if path.suffix == ".msl" or (path.suffix == ".generated" and b"#include <metal_stdlib>" in raw):
        return MSL_LOCATION.sub(rb"\1<source-location>", raw)
    return raw


def compare(reference, candidate):
    old = {p.relative_to(reference): p for p in reference.rglob("*") if p.is_file()}
    new = {p.relative_to(candidate): p for p in candidate.rglob("*") if p.is_file()}
    if not old or old.keys() != new.keys():
        raise ValueError(f"snapshot sets differ or are empty: missing={old.keys() - new.keys()}, "
                         f"extra={new.keys() - old.keys()}")
    changed = [str(name) for name in old if contents(old[name]) != contents(new[name])]
    if changed:
        raise ValueError("snapshot contents differ: " + ", ".join(changed))
    return len(old)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    options = parser.parse_args()
    print(f"{compare(options.reference, options.candidate)} snapshots match")


if __name__ == "__main__":
    main()
