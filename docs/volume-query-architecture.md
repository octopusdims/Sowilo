# Volume queries and prepared events

Production upload returns `GpuVolumes`, which contains runtime tables and host
capability summaries. Production query, traversal, phase and emitter interfaces
use those tables directly. Descriptor-based GPU algorithms live in
`tests/reference/` and receive `LegacyGpuVolumes`; they remain independent HG/
dual-HG regression oracles and do not acquire new phase models.

The descriptor structs, uploader, field evaluator and emitter uploader are
compiled only by the `sowilo_volume_reference` test library. Production public
headers do not include that library's headers. The arena and emission importance
planner share CPU-only `VolumeRegionPlan` metadata; neither needs legacy GPU
resources. The reference emitter adapter copies the relevant CPU fields without
changing their arithmetic. Its phase uploader still rejects Rayleigh explicitly.
This describes the source boundary; build and Vulkan validation results are
recorded separately in the validation evidence.

## Geometry, cursors and failures

`RuntimeMediumRayQuery` is immutable ray geometry and resource identity.
`RuntimeRayQueryState` owns one traversal's active set, interval certificates,
density cache and sticky numerical failure. `RuntimeTraversalCursor` owns its
state. Two cursors constructed from one query can advance or reset independently.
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
that point share the event; an independently sampled direct-distance point
creates a distinct event. Distance denominators never substitute for angular
PDFs. The event's full overlap mixture is used for angular evaluation and PDF,
including the uncached overflow path.

Each event also owns traversal state for that fixed point. Repeated overflow
consumers reuse its active-set state while still enumerating the complete
physical mixture. They use non-const methods; no cache is hidden in the shared
query descriptor. Events cannot be copied or moved because their state borrows
their own query. Numerical failures remain sticky across event consumers.

Dual HG expands to two HG lobes. A typed `PhaseClosure` holds local model
parameters; central evaluation/sampling dispatch also implements Rayleigh.
Trackers do not branch on phase kind. The proposal supplies an optional
first-moment vector to affine guiding; absence of a valid moment bypasses the
guide. This is an explicit future extension contract, not an assumption that a
general phase can be encoded by HG anisotropy.
An empty or purely absorbing event has no normalized scattering proposal and
reports an invalid moment. A nonempty Rayleigh proposal has a valid zero moment.

## Recording and cost evidence

Upload derives recording capabilities from the validated final tables. In
particular, heterogeneous extinction can be certified absent only when every
RGB upper bound in every control cell of every grid or varying-extinction
region is exactly zero. Positive subnormals, unknown region flags and manually
assembled resource sets retain the generic path. This certificate does not
remove source-only regions or imply constant scattering or emission.

The functional estimator uses that certificate only to omit its unreachable
heterogeneous fallback; its existing analytic interval, source evaluation,
random streams and prefix accumulation remain unchanged. URM can omit its
stochastic body when optical depth is measured by the same call from certified
tables. A supplied `RayOpticalDepth` has no provenance certificate and always
retains the original path. Geometry and interval checks, sticky failures and
the final weight check remain in both recordings.

Runes `Value<T>` members are immutable snapshots. Mutable accumulators, cursors,
RNGs and loop state use noncopyable `Var<T>` and explicit `load()/store()`.
Aggregate state updates also call `store`; C++ assignment cannot silently
rebind a device state handle inside a recorded branch. See the Runes migration
guide and DSL design notes in the submodule.

Render JSON includes `kernel_preparation`: recorded/expanded/optimized IR
counts, local declarations, copy candidates, stage timings and expansion
sources. `private_array_declared_bytes` is an IR declaration total. It is not a
measurement of register allocation, spills, occupancy or device memory. Backend
wall time includes lowering, native compilation and pipeline specialization or
cache lookup. GPU timing remains in the existing submission records; fewer IR
nodes alone do not establish a rendering speedup.
