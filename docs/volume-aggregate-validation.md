# Volume aggregate validation

## Original implementation

The implementation at `19f479bc2362d67438db67fb80a3218e8166f1aa` previously
completed a selected Release 48/48 and Debug 69/69 contract suite. Those results
established the tested physical/resource contracts, not a performance gain.
The complete registered suite was not run. The original detailed records and
failure history remain in the preserved pre-rework Git history and ignored
`out/volume-aggregate-validation-2026-10-01` artifacts.

Review found two concrete costs that the earlier completion report missed:

1. Changing distance rebuilt the active region list, transformed local rays and
   insertion ordering, even inside an unchanged active interval.
2. Each density call created a fresh NanoVDB accessor, losing node/key reuse
   between null collisions and connection-estimator samples.

The implementation now retains the certified active interval and density tree
state, with explicit invalidation and complete overflow traversal. Extra private
storage is limited to grid transport cursors and must be included in cost checks.

## Rework validation scope

The focused Vulkan contracts are `volume_runtime query-cache` and
`volume_runtime query-cache-overflow`. They check state reuse and invalidation
against cold queries and official NanoVDB interpolation, not merely against a
second copy of the optimized algorithm. Existing geometry, overlap, material,
phase and integrator regressions remain applicable.

Builds use Clang 22.1.8 and Ninja, with parallelism 2. GPU checks run sequentially
on the NVIDIA GeForce RTX 4060 Laptop GPU. The pinned Runes revision remains
`ef1909d4d1d6c73a13b84f9dd4d9d2813ffc1ef1`. Interpreter and Metal are unverified.
Khronos validation and synchronization validation are unavailable on this host.

Counter reductions prove eliminated queries; they are not elapsed-time speedups.
A full-render performance comparison requires comparable GPU load, independent
scenes, and trustworthy error references.

The first cache-reuse candidate missed a later local-coordinate overflow in an
active source-only region excluded from an extinction query. A new Vulkan
regression failed against that candidate with cached/cold numerical-status
differences. The correction stops cache certificates at every geometric entry
and retains per-point checks while excluded geometry is active; it preserves
the contributing entry returned to transport and sticky failure after reset.

## Verified isolated aggregate revision, 2026-10-02

The renderer and runtime test executable built successfully. Seven Release
Vulkan contracts passed on the aggregate-only revision before replaying any
guiding changes: parity, overflow, constant, large-thin, geometry, query-cache,
and query-cache-overflow. Total CTest wall time was 145.68 seconds, including
kernel compilation; this is not a renderer performance measurement.

The two-medium, sixteen-point query fixture retained bit-exact density,
activation/order and next-entry results. Bounds tests fell from 96 to 32,
leaf visits from 71 to 25, and NanoVDB root searches from 34 to 15. The official
NanoVDB oracle permits at most four ULPs for this nonnegative fixture because
its nested interpolation differs from the GPU reader's eight weighted terms;
cold/cache comparisons and exact zero checks remain strict. The added
source-only entry and finite-to-overflow regression passed after failing with
the first cache-reuse header. All 96 overlapping regions still contributed.

Reproduction logs, the failed control, build outputs and JUnit are retained in
`out/volume-rework-2026-10-02` in the source checkout. No full-suite, Debug,
Interpreter, Metal, validation-layer or frame-speedup result is implied.
