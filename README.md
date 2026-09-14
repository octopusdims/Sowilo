# Sowilo

The Vulkan build includes Runes hardware ray queries. Check availability with
`sowilo --device-info --backend vulkan`. Metal ray tracing remains unimplemented.
During local development, the submodule may reference Runes commits that have not
been pushed; publish those dependency commits before publishing Sowilo.

Sowilo is an RGB, FP32 path tracer written with the Runes GPU DSL. It is also
a practical workload for improving Runes's compiler and GPU runtime.

The initial renderer targets Vulkan hardware ray tracing. Metal will implement
the same contract when native hardware validation is available.

## Build

Runes is pinned as the `src/runes` Git submodule. Start with:

```sh
git submodule update --init --recursive
cmake -S . -B build -DSOWILO_ENABLE_VULKAN=ON -DSOWILO_FETCH_DEPENDENCIES=ON
cmake --build build --config Release
ctest --test-dir build -C Release --output-on-failure
```

Use a C++23 compiler and CMake 3.25 or newer. Installed Runes dependencies can
instead be supplied through `CMAKE_PREFIX_PATH`, keeping dependency downloads off.
The CLI supports `--help`, `--version`, `--device-info --backend vulkan`, and
`--validate scenes/cornell.json`. It does not yet render scenes. Cornell and the
complete Shaderball fixture are included; see [scene contracts](docs/scenes.md).
JSON parsing uses nlohmann/json 3.12.0, pinned to an immutable source revision.

## Development

Develop generic GPU capabilities in Runes; implement scene and transport policy
in Sowilo. Commit and verify Runes changes before updating the submodule pointer.
Until a referenced Runes commit is published, its Sowilo checkpoint is only
reproducible where that commit is available locally.

Retain source and license notices for imported assets.
