# Volume internals

[README](../README.md) · [Volume rendering](volumes.md) · [Architecture](architecture.md)

Internal structure of Sowilo's volume tables, BVH aggregates, query cursors, and NanoVDB caching.

## Source map

| Area | Files |
| --- | --- |
| Asset & VDB import | `src/assets/vdb/loaders.hpp`, `src/field/field.cpp`, `src/field/arena_nano_reader.hpp` |
| Field expressions & materials | `src/field/field*.hpp`, `src/medium/*_record.hpp`, `src/medium/material_runtime.hpp`, `src/medium/control_cell.hpp` |
| Packing, upload & BVHs | `src/scene/volume_arena.*`, `src/scene/volume_tables.hpp`, `src/scene/volumes_runtime.cpp`, `src/scene/volume_resources.hpp` |
| Ray queries & caches | `src/scene/query/medium_ray_query.hpp`, `ray_query_state.hpp`, `region_geometry.hpp`, `cache_types.hpp`, `src/field/nano_cache.hpp` |
| Transport & phase mixtures | `src/transport/traversal.hpp`, `prepared_scattering_event.hpp`, `phase_mixture.hpp`, `*_tracking.hpp`, `src/phasefunction/` |
| Test-only reference oracle | `tests/reference/` (`sowilo_volume_reference`, independent HG/dual-HG oracle & pre-arena NanoVDB reader) |

Production headers never include `tests/reference/` or OpenVDB headers.

## Compact `VolumeTables` and startup metrics

`upload_runtime_volumes` (`src/scene/volumes_runtime.cpp`) validates host tables via `pack_volume_tables` and uploads **15 base immutable buffers** (plus up to 3 optional spectral buffers):

- **11 table buffers:** NanoVDB word arena (`ImmutableBufferPolicy::opaque`, <4 GiB uint32 byte addressing), grid descriptors, field programs (≤64 nodes/program evaluated in a `PrivateArray`), field instructions, ramp points, medium programs, control cells, RGB blackbody LUT (empty in spectral mode, which evaluates Planck directly), region records (embedding `MediumInstance`), emitter records, and emission proposal nodes.
- **4 aggregate buffers:** two-buffer physical BVH and two-buffer emitter BVH.
- **Optional spectral buffers:** curve references + knot buffer (for authored spectral curves) and control diameters (for spectral spatial media).

Every cross-reference outside the NanoVDB byte arena is a typed logical record index (`RUNES_STRUCT` layouts owned by Runes). `PathRenderer` compiles with `.immutable_fact_bytes = 0` so compiled volume shaders can be reused across scenes via `RenderPrograms` without re-specializing on buffer contents. When no uploaded region has conservative scattering support, the path integrator omits volume scattering continuation at recording time.

Startup metrics reported in `timing.startup.counts`:
- `volume_regions`, `volume_emitters`, `volume_resource_count`, `volume_aggregate_depth`
- `volume_asset_bytes`, `volume_field_program_bytes`, `volume_cell_bytes`, `volume_emitter_bytes`, `volume_table_bytes`, `volume_aggregate_bytes`, `volume_emitter_aggregate_bytes`, `volume_device_bytes`
- Optional spectral counters: `volume_spectral_coefficient_bytes`, `volume_spectral_curve_bytes`, `volume_spectral_diameter_bytes`.

## Physical and emitter BVHs

- **Physical BVH:** balanced preorder median BVH with escape links for interval/point queries and a bounded private stack for closest-entry queries. Root `0` holds additive finite `volumes`; each boundary-medium ID has its own finite tree + unbounded list. A query visits root `0` plus only the active boundary medium.
- **Conservative broad-phase error envelope:** bounds carry `k * (maxabs(origin) + t * maxabs(direction)) + bias` derived from the FP32 world-to-local matrix and its FP64 inverse, widening along the ray so thin or distant transformed volumes are never falsely culled.
- **Emitter BVH:** separate finite-box aggregate covering all emissive proposals (including finite proposal boxes for unbounded boundary media) so marginal directional PDFs stay consistent across overlapping sources.

## Ray queries, caching, and prepared events

- **`MediumRayQuery` vs `RuntimeRayQueryState`:** `MediumRayQuery` holds immutable ray geometry and resource handles; `RuntimeRayQueryState` owns mutable traversal state (up to **64 cached active regions** sorted by region ID, a certified half-open distance window, 3-level `NanoAccessorState` caches per active slot in a `PrivateArray`, and a sticky numerical failure flag).
- **Overflow streaming:** more than 64 simultaneous overlapping regions (or >128 phase lobes) fall back transparently to complete deterministic streaming with no truncation.
- **`QueryRole::Extinction`:** shadow and pure-absorption cursors skip albedo metadata, phase parameters, thermal grids, and source-only emission fields.
- **`PreparedScatteringEvent`:** prepared once at a real scattering event (not at null-collision candidates) using the exact canonical `RayPoint` (avoiding world-position rounding loss on thin translated volumes). NEE and path continuation share the same prepared mixture and phase closures (`HG`, `dual_hg`, `rayleigh`).
- **Control cells & RRT:** during upload, sparse density octrees (4–128 cells/axis, targeting ~8 voxels/cell) compute conservative `(lower, upper, mean)` bounds across the full trilinear stencil and precompute Novák et al. (2014) §5.1 constant controls:
  `control = clamp(lower + range * expm1(ln(2) / (D * range)), lower, average)`, where `D` is the cell's longest world-space diagonal.

## OpenVDB build notes

CMake enables `/Zc:__cplusplus` for MSVC NanoVDB consumers and generates two small build-directory compatibility shims over the pinned 12.0.1 submodule: making three read-only reduction ranges `const` in `CreateNanoGrid.h` (for oneTBB C++20 constraints) and restoring stream state after short named-grid probes in `GridHandle.h`.
