# Structured data and resource publication

The implementation now puts registration, named values/state, calls, storage
layout, transfer conversion and immutable facts in the embedded Runes library.
Sowilo retains BSDF/texture formulas, random draw order, PDF measures, majorants,
importance distributions and spatial traversal. The public headers are in
`src/runes/include/runes`.

## Design and cleanup

Use registered ordinary data records at storage, callable and whole-value
boundaries. Use simple aggregates of DSL fields for local results that do not
cross those boundaries. This avoids registering a parallel host type for every
temporary. `RayState` and `HitState` remain short aliases, without custom copies.
Surface/BSDF results, material parameter tables, texture programs and
field/medium/region metadata use named records. Runes supplies their field access,
layout and upload conversion. NanoVDB binary offsets remain inside its reader;
the test-only independent reader is in `tests/reference/nano_reader.hpp`.

NanoVDB accessor levels and cached medium rays now use typed private arrays.
The previous packed cache columns, snapshot/restore helpers and borrowed light
sample wrapper are removed. Spatial aggregate encodings and independent test
oracles remain because they describe domain algorithms, not compiler adapters.
Redundant math/traversal forwarders, unused state and stale include dependencies
are removed. Scene depth is checked before narrowing, rejecting values above
1024, including values that previously wrapped to a valid 32-bit depth.

Runes primitive variables support the corresponding arithmetic/bitwise compound
assignments. They use the existing binary-operation and store rules, including
right-hand call effects before reading the destination. Temporary private-array
elements return a valid owned handle. Private-array whole-record writes accept
matching `Var<T>` and preserve the source snapshot. Move construction still
transfers a handle; move assignment still copies the device value. Domain code
uses ordinary assignment/compound assignment rather than explicit `std::move(Var)`.

Declare immutable contents once when publishing a resource. Read-only access is
not evidence of immutable contents. Local callers can use `auto`; resource owners
may name `ImmutableBuffer<T>` when ownership/update constraints matter. Content
specialization remains a separate Runes policy: `opaque` forbids it, budgets stay
bounded, field facts retain row correlation, and semantic cache identity excludes
host padding. See [Runes structs](../src/runes/docs/structs.md).

Camera, light and sampling-table resources are published as immutable.
Image view/mip metadata and the sRGB decode table are immutable;
pixel banks keep bounded asynchronous uploads and ordinary read-only captures.
Metadata publication is included in the existing transient-memory budget.
The application retains `--cpu-threads` and removes the experimental
`--cpu-cache` and `--ir-optimization` switches. Runes library policy controls
and its optimization-on/off contract tests remain available.
