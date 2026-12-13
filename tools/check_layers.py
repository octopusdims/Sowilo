"""Check production include boundaries and configured CMake link contracts."""
from __future__ import annotations

import argparse
from pathlib import Path
import re

LOWER = {
    "core": set(),
    "assets": {"core"},
    "field": {"core", "assets"},
    "medium": {"core", "assets", "field", "phasefunction"},
    "phasefunction": {"core"},
    "camera": {"core"},
    "geometry": {"core", "assets"},
    "texture": {"core", "assets"},
    "film": {"core"},
    "sampler": {"core", "film", "light"},
    "surface": {"core", "geometry", "texture", "phasefunction"},
    "light": {"core", "assets", "geometry", "medium", "surface", "texture", "scene"},
    "transport": {"core", "field", "medium", "phasefunction", "scene"},
    "integrator": {"core", "camera", "film", "geometry", "light", "sampler", "scene", "surface", "transport"},
    "renderer": {"core", "camera", "film", "integrator", "scene", "sampler"},
}
CPU_TARGETS = {"sowilo_core", "sowilo_mesh_data", "sowilo_field", "sowilo_geometry",
               "sowilo_film", "sowilo_session_state", "sowilo_texture_program", "sowilo_images"}
RETIRED = {"volume", "sampling", "runtime", "prepare", "model", "device", "tables", "layout"}
FORBIDDEN_CPU = re.compile(r"runes(?:::|_)|"
                           r"nlohmann|nanovdb|openvdb|sowilo_(?:exr|stb|.*_io)|embree|llvm|glfw", re.I)
LINK_TOKEN = re.compile(r"[A-Za-z_][A-Za-z0-9_.:+-]*")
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
    parser.add_argument("--include-root", type=Path, action="append", default=[],
                        help="additional declared production include search root")
    args = parser.parse_args()
    root = args.root.resolve()
    src = root / "src"
    include_roots = [src, src / "runes/include", *args.include_root]

    def resolve(path: Path, include: str) -> Path | None:
        for base in [path.parent, *include_roots]:
            candidate = (base / include).resolve()
            if candidate.is_file():
                return candidate
        return None

    errors: list[str] = []
    graph: dict[str, set[str]] = {}
    files = [p for p in src.rglob("*") if p.is_file() and p.suffix in {".hpp", ".cpp", ".mm"}
             and p.relative_to(src).parts[0] not in {"runes", "ext"}]
    for path in files:
        rel = path.relative_to(src).as_posix()
        domain = rel.split("/")[0]
        if {"detail", "internal"}.intersection(path.relative_to(src).parts) or domain in RETIRED:
            errors.append(f"retired directory: {rel}")
        if domain == "core" and len(path.relative_to(src).parts) != 2:
            errors.append(f"core must remain flat: {rel}")
        graph[rel] = set()
        for include in INCLUDE.findall(path.read_text(encoding="utf-8")):
            resolved = resolve(path, include)
            if resolved is None:
                if include.split("/")[0] in RETIRED:
                    errors.append(f"retired include: {rel} -> {include}")
                continue
            if not resolved.is_relative_to(src):
                errors.append(f"include escapes production roots: {rel} -> {include}")
                continue
            dependency = resolved.relative_to(src).as_posix()
            dep = dependency.split("/")[0]
            if dep in {"runes", "ext"}:
                continue
            graph[rel].add(dependency)
            allowed = LOWER.get(domain)
            if allowed is not None and dep != domain and dep not in allowed:
                errors.append(f"include boundary: {rel} -> {dependency}")
            if domain == "sampler":
                family = path.relative_to(src).parts[1]
                permitted = dependency.startswith(f"sampler/{family}/") or dep == "core"
                permitted |= family == "light" and dependency == "light/selection_input.hpp"
                permitted |= family == "filter" and dependency in {"film/filter.hpp", "film/filter_evaluation.hpp"}
                if family not in {"sequence", "light", "filter"} or not permitted:
                    errors.append(f"sampler domain boundary: {rel} -> {dependency}")
            if domain == "light" and dep == "scene" and dependency not in {
                "scene/volume_tables.hpp", "scene/aggregate.hpp"
            } and not dependency.startswith("scene/query/"):
                errors.append(f"light depends on scene construction: {rel} -> {dependency}")
            if rel.startswith("scene/query/") and dep in {"transport", "integrator", "renderer", "app"}:
                errors.append(f"scene query depends on estimator/execution: {rel} -> {dependency}")

    # Query/recording APIs must never acquire parsing or upload implementations transitively.
    query_roots = [p for p in graph if p.endswith(".hpp") and
                   (p.startswith(("scene/query/", "field/runtime", "medium/runtime", "light/runtime", "integrator/", "phasefunction/"))
                    or p in {"geometry/resources.hpp", "geometry/ray_query.hpp", "surface/material_resources.hpp", "texture/image_resources.hpp", "texture/resources.hpp"})]
    forbidden = {"scene/scene.hpp", "scene/volume_table_cursor.hpp", "texture/prepare_images.hpp",
                 "texture/upload_batch.hpp", "texture/upload_images.hpp", "texture/program.hpp",
                 "texture/upload_textures.hpp", "surface/prepare_materials.hpp", "light/prepare_lights.hpp",
                 "scene/build_materials.hpp", "scene/build_lights.hpp"}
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

    # Independent consumers must exercise only their declared production domain,
    # including indirect includes. Missing fixtures are allowed for negative tests.
    consumer_domains = {
        "phasefunction": {"core", "phasefunction"},
        "sequence": {"core", "sampler/sequence"},
        "light_selection": {"core", "sampler/light", "light/selection_input.hpp"},
        "filter": {"core", "sampler/filter", "film"},
        "analytic_light": {"core", "light/analytic.hpp", "light/analytic_sampling.hpp"},
        "texture": {"core", "texture", "assets"},
        "field_medium": {"core", "field", "medium", "assets", "phasefunction"},
        "film_producer": {"core", "film"},
    }
    for consumer, permitted in consumer_domains.items():
        entry = root / f"tests/{consumer}_consumer_tests.cpp"
        if not entry.is_file():
            continue
        pending, seen = [entry], set()
        while pending:
            current = pending.pop()
            if current in seen:
                continue
            seen.add(current)
            for include in INCLUDE.findall(current.read_text(encoding="utf-8")):
                resolved = resolve(current, include)
                if not resolved or not resolved.is_relative_to(src) or resolved.is_relative_to(src / "runes"):
                    continue
                dependency = resolved.relative_to(src).as_posix()
                if not any(dependency == domain or dependency.startswith(domain + "/") for domain in permitted):
                    errors.append(f"independent consumer boundary: {consumer} -> {dependency}")
                pending.append(resolved)

    # The standalone consumer is also a transitive CPU-header contract.
    pending = [root / "tests/cpu_consumer/main.cpp"]
    seen_paths: set[Path] = set()
    while pending:
        current = pending.pop()
        if current in seen_paths:
            continue
        seen_paths.add(current)
        for include in INCLUDE.findall(current.read_text(encoding="utf-8")):
            resolved = resolve(current, include)
            normalized = (resolved.relative_to(src / "runes/include").as_posix()
                          if resolved and resolved.is_relative_to(src / "runes/include") else include)
            if normalized.startswith(("runes/runtime", "runes/dsl", "runes/ast", "runes/ir", "runes/codegen", "runes/backends",
                                      "runes/compute", "runes/graphics", "runes/raytracing", "runes/gui", "runes/interop",
                                      "nanovdb/", "openvdb/", "nlohmann/")):
                errors.append(f"CPU description requires runtime/loader: {current.name} -> {normalized}")
            if resolved:
                pending.append(resolved)

    targets: dict[str, set[str]] = {}
    locations: dict[str, str] = {}
    records = []
    for row in args.targets.read_text(encoding="utf-8").splitlines():
        name, directory, scope, links = row.split("|", 3)
        location = Path(directory).resolve()
        domain = location.relative_to(src).parts if location.is_relative_to(src) else ()
        locations[name] = (domain[0] if domain else "core") if name.startswith("sowilo_") else "external"
        flattened = re.sub(r"\$<[A-Za-z0-9_]+:", "", links)
        dependencies = set(LINK_TOKEN.findall(flattened)) - {"LINK_ONLY", "BUILD_INTERFACE", "INSTALL_INTERFACE",
                                                       "CONFIG", "Debug", "Release", "IF", "BOOL", "TARGET_NAME_IF_EXISTS"}
        targets.setdefault(name, set()).update(dependencies)
        records.append((name, scope, dependencies))
    for name, scope, dependencies in records:
        domain = locations[name]
        for dependency in dependencies:
            dep = locations.get(dependency)
            allowed = LOWER.get(domain)
            if dep and dep != "external" and dep != domain and allowed is not None and dep not in allowed:
                errors.append(f"target {scope} boundary: {name} -> {dependency}")
    for start in sorted(CPU_TARGETS & targets.keys()):
        pending, seen = [(start, [start])], set()
        while pending:
            current, trail = pending.pop()
            if current in seen:
                continue
            seen.add(current)
            if current != start and FORBIDDEN_CPU.search(current):
                errors.append(f"CPU target transitive dependency: {' -> '.join(trail)}")
            pending.extend((dep, trail + [dep]) for dep in targets.get(current, ()))
    independent_targets = {
        "sowilo_sampler": {"sowilo_core", "sowilo_shader"},
        "sowilo_light_sampler": {"sowilo_core", "sowilo_shader"},
        "sowilo_filter_sampler": {"sowilo_core", "sowilo_shader"},
    }
    for start, allowed in independent_targets.items():
        pending, seen = list(targets.get(start, ())), set()
        while pending:
            current = pending.pop()
            if current in seen:
                continue
            seen.add(current)
            if current.startswith("sowilo_") and current not in allowed:
                errors.append(f"sampler target transitive dependency: {start} -> {current}")
            pending.extend(targets.get(current, ()))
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
