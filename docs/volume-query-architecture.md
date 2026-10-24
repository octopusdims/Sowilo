# Volume queries and prepared events

Production upload returns `VolumeResources`, which holds one shared immutable runtime
resource with physical support and capacity bounds. Production query,
traversal, phase and emitter interfaces
use those tables directly. Descriptor-based reference algorithms live in
`tests/reference/` and receive `ReferenceVolumes`; they remain independent HG/
dual-HG regression oracles and do not acquire new phase models.

The descriptor structs, uploader, field evaluator and emitter uploader are
compiled only by the `sowilo_volume_reference` test library. Production public
headers do not include that library's headers. The arena owns `VolumeRegionPlan`;
domain encoders borrow `MediumLocalPlan` and their own table cursors, while the
emission planner receives explicit placement. Neither needs legacy resource descriptors.
The reference emitter adapter copies the relevant CPU fields without
changing their arithmetic. Its phase uploader still rejects Rayleigh explicitly.
This describes the source boundary; build and Vulkan validation results are
recorded separately in the validation evidence.

## Source map and dependency direction

The recording entry points are `scene/query/medium_ray_query.hpp`,
`transport/traversal.hpp`, `transport/phase_mixture.hpp`,
`transport/transmittance.hpp` and `light/emitter_sampling.hpp`. Start there for a
rendering operation; use these implementation boundaries for changes:

| Responsibility | Implementation |
| --- | --- |
| Scene fields and CPU preparation | `field/`, `medium/`, `scene/volume_arena*` |
| Registered domain records and device access | `field/field_record.hpp`, `medium/*_record.hpp`, `scene/region_record.hpp`, `scene/volume_tables.hpp` |
| Shared device layout, conversion and immutable facts | Runes registration, typed buffers and lowering |
| NanoVDB binary input access | `field/arena_nano_reader.hpp` |
| Pointwise fields and materials | `field/field_runtime.hpp`, `medium/material_runtime.hpp` |
| Region geometry and aggregate visitors | `scene/query/region_geometry.hpp` |
| Immutable ray description and query role | `scene/query/medium_ray_query.hpp` |
| Active regions, interval certificates and density cache | `scene/query/ray_query_state.hpp` |
| Local cache records | `scene/query/cache_types.hpp`, `field/nano_cache.hpp` |
| Control-cell selection and directional boundary stepping | `medium/control_cell.hpp` |
| Interval construction and coefficient accumulation | `transport/traversal.hpp` |
| Scattering mixture prepared at an event | `transport/prepared_scattering_event.hpp` |
| Collision, transmission and source estimators | `transport/*_tracking.hpp` |

Geometry depends on field evaluation, not on material/phase evaluation. Query
state depends on the immutable descriptor; the descriptor does not include or
own state. Traversal and prepared events include state explicitly and retain
separate lifetimes. Include the state header directly when constructing a
`RuntimeRayQueryState`; including the descriptor alone no longer supplies it.
Control-cell traversal is independent of interval accumulation and query caches.

Keep cache reuse policy separate from a fresh next-entry search. The search
updates both the nearest contributing entry and the geometric certificate: a
source-only region can shorten the latter even when omitted by an extinction
query. Preserve DSL statement ordering, conservative rounding, stable region
ordering and sticky failures when refactoring these operations.

These boundaries apply C++ Core Guidelines
[F.2](https://isocpp.github.io/CppCoreGuidelines/CppCoreGuidelines#Rf-logical)
(single logical operation),
[SF.10](https://isocpp.github.io/CppCoreGuidelines/CppCoreGuidelines#Rs-implicit)
(explicit header dependencies) and
[SF.11](https://isocpp.github.io/CppCoreGuidelines/CppCoreGuidelines#Rs-contained)
(self-contained headers). Runes recording-time C++ branches and device-time
`if_`/`if_else` branches have different semantics; do not replace one with the
other as a style cleanup.

## Geometry, cursors and failures

`MediumRayQuery` is immutable ray geometry and resource identity.
`RuntimeRayQueryState` owns one traversal's active set, interval certificates,
density cache and sticky numerical failure. `MediumTraversalCursor` owns its
state. `transport/TrackingCursor` adds estimator interval construction without
exposing mutable scene query state. Two cursors constructed from one query can
advance or reset independently.
Reset invalidates cached answers but preserves an already detected failure; a
new query/state starts a new lifetime. No mutable cache hides behind a const
query reference.

Transport cursors prepare conservative scattering support and source bounds.
`QueryRole::Extinction` omits both. Connection estimators use this role, so shadow
traversal does not read albedo range metadata, phase parameters, thermal fields,
or independent source properties. Calling the full coefficient interface on an
extinction-only cursor is an API error. Segment endpoints, canonical ray-local
coordinates, stable region order and the complete overflow traversal remain
common to both roles.

## Material requests and events

The material layer exposes separate extinction, transport-coefficient and event
phase queries. Field interpreter scratch belongs to a single call at a single
local point. It does not retain answers across distances or coordinate frames.

`PreparedScatteringEvent` owns a canonical `RayPoint`, medium identity, physical
RGB scattering weights and local phase closures. The event is prepared at a real
scattering event, not at each null-collision candidate. NEE and continuation at
that point share the event. Distance denominators never substitute for angular
PDFs. The event's full overlap mixture is used for angular evaluation and PDF,
including the uncached overflow path.

Each event also owns traversal state for that fixed point. Repeated overflow
consumers reuse its active-set state while still enumerating the complete
physical mixture. They use non-const methods; no cache is hidden in the shared
query descriptor. Events cannot be copied or moved because their state borrows
their own query. Numerical failures remain sticky across event consumers.

Dual HG expands to two HG lobes. A typed `PhaseClosure` holds local model
parameters; central evaluation/sampling dispatch also implements Rayleigh.
Trackers do not branch on phase kind. The proposal exposes an optional
first-moment vector without assuming a general phase can be encoded by HG
anisotropy.
An empty or purely absorbing event has no normalized scattering proposal and
reports an invalid moment. A nonempty Rayleigh proposal has a valid zero moment.

## Compiler-visible records

Validated field, material and region metadata is uploaded through immutable
buffer handles. Runtime predicates carry the physical flags; generic Runes
preparation decides which paths are unreachable. No host opcode/phase/region
summary decides the recorded physics. The unused heterogeneous-extinction scan
has been removed. Physical source-only regions, positive subnormal bounds and
unknown/invalid data retain their existing validation and runtime contracts.

The renderer retains logical field and region capacity bounds and the complete
streaming fallback above 64 overlaps. `PrivateArray<T>` records the exact host
extent; backend lowering chooses its representation. See
[volume-aggregate.md](volume-aggregate.md) for the typed resources and
byte accounting.

Runes `Value<T>` members are immutable snapshots. Mutable accumulators, cursors,
RNGs and loop state use noncopyable `Var<T>`. Assignment writes device state;
explicit `Value` construction captures a snapshot. The region view loads one
`VolumeRegion` value and exposes its nested `MediumInstance`. Whole-record
copies, storage offsets and upload/download conversion are Runes operations.
The ray and NanoVDB caches use `PrivateArray<CachedMediumRay>` and
`PrivateArray<NanoAccessorState>`. Cache invalidation and traversal order remain
domain decisions. Capability branches read `region.has(...)` directly with
`if_` or `if_else`; no forwarding capability adapter is needed.

Short-lived collision and continuation results remain ordinary C++ aggregates
of DSL fields. Registered records are used when whole-value snapshots, calls or
device storage require them. Returning these local aggregates uses normal
construction; algorithm code does not move individual `Var` handles.

Render JSON includes `kernel_preparation`: recorded/expanded/optimized IR
counts, local declarations, copy candidates, stage timings and expansion
sources. `private_array_declared_bytes` is an IR declaration total. It is not a
measurement of register allocation, spills, occupancy or device memory. Backend
wall time includes lowering, native compilation and pipeline specialization or
cache lookup. GPU timing remains in the existing submission records; fewer IR
nodes alone do not establish a rendering speedup.
