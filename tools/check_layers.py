"""Check production include boundaries and configured CMake link contracts."""
from __future__ import annotations

import argparse
from pathlib import Path
import re

LOWER = {
    "core": set(),
    "assets": {"core", "geometry"},
    "field": {"core", "assets"},
    "medium": {"core", "assets", "field"},
    "phasefunction": {"core"},
    "camera": {"core"},
    "geometry": {"core"},
    "texture": {"core", "assets"},
    "film": {"core"},
    "sampler": {"core", "film", "light"},
    "surface": {"core", "geometry", "texture"},
    "light": {"core", "assets", "geometry", "medium", "surface", "texture", "scene"},
    "transport": {"core", "field", "medium", "phasefunction", "scene"},
    "integrator": {"core", "camera", "film", "geometry", "light", "sampler", "scene", "surface", "transport"},
    "renderer": {"core", "camera", "film", "integrator", "scene", "sampler"},
}
INCLUDE = re.compile(r'^\s*#\s*include\s*["<]([^">]+)[">]', re.MULTILINE)


def cycle(graph: dict[str, set[str]]) -> list[str]:
    done: set[str] = set()
    stack: list[str] = []

    def visit(node: str) -> list[str]:
        if node in stack:
            return stack[stack.index(node):] + [node]
        if node in done:
            return []
        stack.append(node)
        for child in sorted(graph.get(node, ())):
            found = visit(child)
            if found:
                return found
        stack.pop()
        done.add(node)
        return []

    for node in sorted(graph):
        found = visit(node)
        if found:
            return found
    return []


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--targets", type=Path, required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    src = root / "src"
    errors: list[str] = []
    graph: dict[str, set[str]] = {}
    files = [p for p in src.rglob("*") if p.is_file() and p.suffix in {".hpp", ".cpp", ".mm"}
             and p.relative_to(src).parts[0] not in {"runes", "ext"}]
    for path in files:
        rel = path.relative_to(src).as_posix()
        domain = rel.split("/")[0]
        if "detail" in path.relative_to(src).parts or domain in {"volume", "sampling", "runtime", "prepare", "model"}:
            errors.append(f"retired directory: {rel}")
        if domain == "core" and len(path.relative_to(src).parts) != 2:
            errors.append(f"core must remain flat: {rel}")
        graph[rel] = set()
        for include in INCLUDE.findall(path.read_text(encoding="utf-8")):
            dep = include.split("/")[0]
            if dep in {"volume", "sampling"}:
                errors.append(f"retired include: {rel} -> {include}")
            if not (src / include).is_file():
                continue
            graph[rel].add(include)
            allowed = LOWER.get(domain)
            # Resource builders may consume HostScene; exported surface APIs may not.
            builder = path.suffix in {".cpp", ".mm"} and domain in {"surface", "light"} and dep == "scene"
            if allowed is not None and dep != domain and dep not in allowed and not builder:
                errors.append(f"include boundary: {rel} -> {include}")
            if rel.startswith("scene/query/") and dep in {"transport", "integrator", "renderer", "app"}:
                errors.append(f"scene query depends on estimator/execution: {rel} -> {include}")

    # Query/recording APIs must never acquire parsing or upload implementations transitively.
    query_roots = [p for p in graph if p.endswith(".hpp") and
                   (p.startswith(("scene/query/", "field/runtime", "medium/runtime", "light/runtime", "integrator/"))
                    or p in {"geometry/gpu_geometry.hpp", "surface/gpu_materials.hpp", "texture/gpu_images.hpp"})]
    forbidden = {"scene/scene.hpp", "scene/volume_table_cursor.hpp", "texture/prepare_images.hpp",
                 "texture/upload_batch.hpp", "texture/upload_images.hpp"}
    for start in query_roots:
        pending, seen = [start], set()
        while pending:
            current = pending.pop()
            if current in seen:
                continue
            seen.add(current)
            if current in forbidden or current.startswith("scene/io/"):
                errors.append(f"query/build transitive boundary: {start} -> {current}")
            pending.extend(graph.get(current, ()))

    # The standalone consumer is also a transitive CPU-header contract.
    pending = INCLUDE.findall((root / "tests/cpu_consumer/main.cpp").read_text(encoding="utf-8"))
    seen: set[str] = set()
    while pending:
        current = pending.pop()
        if current in seen:
            continue
        seen.add(current)
        if current.startswith(("runes/runtime", "runes/dsl", "nanovdb/", "openvdb/", "nlohmann/")):
            errors.append(f"CPU description requires runtime/loader: {current}")
        if (src / current).is_file():
            pending.extend(INCLUDE.findall((src / current).read_text(encoding="utf-8")))

    targets: dict[str, set[str]] = {}
    locations: dict[str, str] = {}
    records = []
    for row in args.targets.read_text(encoding="utf-8").splitlines():
        name, directory, scope, links = row.split("|", 3)
        domain = Path(directory).resolve().relative_to(src).parts
        locations[name] = domain[0] if domain else "core"
        dependencies = set(re.findall(r"\bsowilo_[A-Za-z0-9_]+", links))
        targets.setdefault(name, set()).update(dependencies)
        records.append((name, scope, dependencies))
    for name, scope, dependencies in records:
        domain = locations[name]
        for dependency in dependencies:
            dep = locations.get(dependency)
            allowed = LOWER.get(domain)
            if dep and dep != domain and allowed is not None and dep not in allowed:
                errors.append(f"target {scope} boundary: {name} -> {dependency}")
    for label, dependencies in (("header", graph), ("target", targets)):
        found = cycle(dependencies)
        if found:
            errors.append(f"{label} cycle: {' -> '.join(found)}")
    if errors:
        print("\n".join(sorted(set(errors))))
        return 1
    print(f"Layer contracts passed: {len(files)} production files, {len(query_roots)} query roots, "
          f"{len(targets)} CMake targets (private and public/interface links).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
