# Contributing to Sowilo

Bug reports, fixes, and docs improvements are welcome. For larger changes, open an issue first to talk through the approach; small focused changes can go straight into a pull request.

## Reporting issues

Include a short description, steps to reproduce, expected vs actual behavior, and your Git revision. For build or rendering issues, add your OS, compiler, backend, CMake options, and full error output (plus a minimal scene if possible).

## Local setup

Clone with submodules and build using your platform preset (`windows`, `linux`, or `macos`):

```sh
git clone --recurse-submodules https://github.com/octopusdims/Sowilo.git
cd Sowilo
cmake --preset windows
cmake --build --preset windows
ctest --preset windows
```

`ctest --preset` runs host-only tests. See [Building Sowilo](docs/building.md) for dependencies and presets, and [Testing & limits](docs/testing.md) for GPU/window labels and validation layers.

## Guidelines

- Format changed C++ files with the root `.clang-format`.
- Add or update tests when behavior changes, and keep docs in sync with CLI flags or scene schema changes.
- Keep generic compiler, math, and runtime features in Runes (`src/runes`) and renderer-specific logic in Sowilo. Make sure any updated Runes commit is pushed before bumping the submodule pin in a PR.
- Keep `out/`, `archive/`, and local render logs untracked. Preserve upstream licenses for any imported code or assets in [THIRD_PARTY.md](THIRD_PARTY.md).

Sowilo is a personal toy project licensed under the [MIT License](LICENSE); contributions are assumed to be submitted under the same license.
