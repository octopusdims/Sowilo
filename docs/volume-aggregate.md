# Runtime volume tables and aggregates

The renderer publishes ordinary registered records for assets, fields, medium
programs, control cells, placed regions and emission proposals. `VolumeTables`
owns eleven immutable buffers: NanoVDB words, grid descriptors, field programs,
field instructions, ramp points, medium programs, control cells, the blackbody
LUT, region records, emitter records and emission nodes. The two physical and
two emitter aggregate buffers bring the base resource set to fifteen buffers.
Spectral media with authored curves add one region-indexed curve reference
buffer and one knot buffer. Spectral spatial media add a region-indexed
control diameter buffer. Spectral thermal sources use direct Planck evaluation
and leave the RGB blackbody LUT empty. Instance count changes records, not
descriptors or recorded traversal loops.
The legacy captured-region uploader remains available for low-level contract
tests; renderer preparation uses `upload_compact_volumes`.

Native verification for this rework is limited to Vulkan. Prior test counts
refer to the original implementation and do not certify revised code or speed.
Builds may run in parallel; GPU checks remain sequential.

## Representation and ownership

`pack_volume_tables` validates host input before device allocation. Serialized
FP32 scalar assets retain signed values, background and original transforms.
Repeated bindings share asset bytes; field/material programs share when their
query frame matches. Placement-dependent control cells may require distinct
records for differently scaled instances. Empty tables retain zero logical
elements; Sowilo does not invent dummy field/material/region records. NanoVDB
byte addresses remain uint32, so the word arena must stay below 4 GiB. Every
other cross-reference is a logical typed-record index, not a byte or float4-row
offset. Runes determines alignment, field offsets, matrix layout and stride.

The tables encode the existing six field operations and their verified ranges.
Field programs have at most 64 nodes, evaluated in topological order using a
host-sized `runes::PrivateArray`. This is the existing scene-field limit, not a limit on
scene assets or regions. Density hierarchies and material-composed extinction,
control and signed residual bounds occupy separately addressed cell rows.
Ordinary albedo and phase grids do not require density hierarchies.

Host construction produces the same `RUNES_STRUCT` records that are published
to the device. There is no packed metadata/value interchange table, column
cache or second split-table upload. Region records contain a nested
`MediumInstance`; the independent field/medium consumer does not import scene
directories or Runtime into its CPU descriptions. `TableRegion` borrows resources
and keeps one immutable record snapshot. Domain algorithms read named fields.

Publication uses `create_immutable_buffer` once per resource. NanoVDB words use
`opaque`; the other records use Runes' existing bounded-fact policy. Read-only
shader access alone never promises immutable contents. Runes preserves field
types and row associations, enforces the existing fact budget, and manages
content-dependent cache reuse/invalidation. Host padding is absent from both
uploads and cache identity. No renderer-side opcode, role or phase summary
decides which physical branches exist.

`volume_table_bytes` sums the actual Runes record strides and counts, including
any optional spectral buffers. `volume_device_bytes` adds both aggregates. Allocator
overhead is not included. The removed packed tables and projections contribute
no bytes. These accounting changes are not a performance claim.

The renderer also omits the volume scattering continuation when the uploaded
conservative scattering support is empty. This avoids recording phase and
connection code for purely absorbing media without changing their transport.

All physical coefficients retain inverse-world-metre units. Local field
placement composes the region frame, field frame and original grid transform;
attribute domains never enlarge physical region support. Extinction-only
queries evaluate no albedo, phase or illumination-cache field.

## Physical traversal

The host builds a balanced median BVH in preorder. Runtime traversal uses
escape indices for complete interval/point queries and a bounded private stack
for near-first closest-entry queries. Upload validation checks dense unique
region IDs, root partitions, subtree escapes, two children per branch, bounds
enclosure and actual tree depth before a kernel can use the stack.

Root zero contains additive finite regions. Each boundary-medium identity has
its own finite tree and unbounded list; a query visits root zero plus only the
active boundary identity. Homogeneous boundary media remain physically
unbounded and are clipped by surface crossings. Their finite emission proposal
box does not become a physical clipping box.
Both activation groups use one recorded loop body, retaining additive-first
visit order while avoiding repeated expansion of their material-query callbacks.

Broad-phase bounds carry a nonnegative world error envelope
`k * (maxabs(origin) + t * maxabs(direction)) + bias`. The coefficients derive
from the final FP32 world-to-local query matrix and its FP64 inverse. Signed
halfspace traversal intersects this widening cone without expanding every box
by an arbitrarily large terminal ray distance. Bounds and divisions round
outwards, including native subnormal flushing. An unrepresentable enclosure
uses an uncullable sentinel. This prevents affine cancellation, far origins and
thin transformed regions from being silently rejected by a tighter world box.

The narrow phase preserves the original ray parameterization, local-frame
arithmetic and half-open `[enter, exit)` support. World-point queries retain
closed support. A `RayPoint` selects an original-ray window at its distance;
physical lookup does not reconstruct a lossy world point.

A ray query caches up to 64 active regions, ordered by stable region ID. Its
original next-entry traversal supplies a certificate for a half-open distance
window; the earliest active exit further limits that window. Queries inside it
reuse the region list and transformed rays. A query before the certified begin,
at an entry/exit boundary, or after reset refreshes the list. Extending a query
limit requires a new nearest-entry traversal; shortening a request does not
invalidate an already established larger certificate. Geometry-only point
queries do not eagerly inspect distant regions to obtain a certificate.
Certificates stop at source-only geometry entries even when the tracker skips
their coefficients. While excluded geometry is active, queries retain per-point
coordinate checks instead of reusing a multi-point window, so later overflow
still reaches the numerical failure status without changing transport segments.

Density queries on a transport cursor retain three NanoVDB node/key cache
levels per active slot across candidate points. `NanoAccessorState` holds these
levels as named records in one `PrivateArray`; `CachedMediumRay` similarly holds
the region ID, transformed ray and interval in one array. Runes owns their
layout and whole-value loads/stores. There are no parallel field arrays or
packed `uint4` snapshots. After active-slot sorting or a reset, all levels are
invalidated, so a new region cannot inherit another asset's node offsets.
Array extent uses the exact region count, clamped to the logical range 1..64;
record stride and final backend allocation are separate measurements.
Transport cursors record the cache; event-local phase queries omit it because
they do not reuse density samples. Dead storage elimination belongs to Runes.
This trades private memory for fewer tree walks; counters and GPU measurements
must be inspected separately before claiming an overall speedup.

More than 64 overlaps use complete deterministic streaming, with no truncated
coefficient sum or substitute PDF. Phase events similarly cache up to 128 lobes
from 64 scattering regions and stream the entire mixture on overflow. Sample,
evaluate and PDF consume the same prepared component masses. Recording
bounds select exact private-array extents without changing these logical
capacities or physical support. The compiler may remove unreachable branches
and unused storage; prepared IR alone is not evidence of a device speedup.

Finite inputs that overflow a required transformed frame, slab boundary
subtraction or active local point
set a sticky geometry failure. Traversal exposes a nonfinite interval and
coefficients to the existing numerical checks, and phase results propagate the
failure. Off-ray leaves remain unqueried. A finite generic attribute coordinate
outside NanoVDB's int32 addressing domain legitimately returns its background;
that case is distinct from invalid physical geometry.

## Emission proposals

Source-only regions retain their independent support and zero-extinction
capability. Thermal source evaluation uses local absorption. Typed source
proposal nodes retain their ordered global CDF intervals and octree masses.
Sampling still consumes four independent source-stream draws.
For grid sources with zero local extinction, the fallback collision rate
remains four divided by the sum of the three transformed support-axis lengths.
This source proposal is separate from the longest body diagonal used for
control construction.

The emitter BVH contains finite proposal boxes with dense emitter IDs. Its
marginal direction PDF includes every proposed emitter, including finite
proposals carried by unbounded boundary media. Boundary activation constrains
physical radiance evaluation, not the proposal's global marginal PDF. This
separate aggregate avoids conflating transport support with light sampling.
Nonfinite references/directions and zero directions are checked at the public
marginal-PDF entry before broad-phase pruning, so an invalid query cannot become
an apparently valid zero PDF.

## Cost accounting and validation

The startup report separates asset, field-program, material, region, cell,
physical-aggregate and emitter-aggregate upload bytes. Shared scalar assets
are uploaded once; instance count changes table rows, not resource descriptors.
Kernel IR size, private allocations, used resource captures, compilation time
and GPU time are distinct costs. Fewer instructions or root searches alone do
not prove a faster full renderer.

The original implementation discarded each NanoVDB accessor after one trilinear
query and rebuilt the active list whenever distance changed. The rework's
`query-cache` Vulkan contract compares a persistent query against the same
uploaded data and arithmetic with a cold state at every observation. It checks
raw-bit equality, official NanoVDB interpolation, forward/backward distances,
entry/exit boundaries, independent grids, medium activation and resets. Bounds,
leaf and root-search counters establish which repeated work was removed.
`query-cache-overflow` verifies that all 96 overlapping regions still contribute.
The independent pre-migration NanoVDB reader lives in
`tests/reference/nano_reader.hpp`; production uses the arena reader.

Existing material/thermal/source parity, transformed thin-region, invalid-frame,
phase mixture and transport tests cover the surrounding contracts.
