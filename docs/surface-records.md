# Surface and BSDF records

`core/pdf_types.hpp` and `surface/scattering_types.hpp` declare the ordinary
C++ records `Pdf`, `Surface`, `BsdfParameters`, `Evaluation` and `Scatter` in
`sowilo`. They register their fields with Runes and can be included by CPU
consumers without Runtime, scene construction or asset loading.

In `sowilo::dsl`, `Surface`, `BsdfParameters`, `Pdf`, `Evaluation` and `Scatter`
are convenient aliases of `runes::Value<sowilo::Surface>` and the corresponding
domain records. Algorithms can keep signatures such as `Evaluation
evaluate_matte(const BsdfParameters &, const Surface &, V3)`. Qualify names at
CPU/DSL boundaries, and use `runes::Var<sowilo::Surface>` when mutation is needed.
Local results usually use `auto`.

Small temporary values use the same domain names and named fields as records
read from a resource. For example, scaling a contribution keeps its PDF intact:

```cpp
// Inside sowilo::dsl; definitions remain in the Runtime-free data headers.
inline Evaluation scale_contribution(const Evaluation &value, F weight) {
    return Evaluation{value.f * weight, value.pdf};
}

const auto pdf = solid_angle_pdf(probability);
const auto evaluation = Evaluation{contribution, pdf};
runes::Var adjusted{evaluation};
if_(condition, [&] { adjusted.f = evaluation.f * weight; });
const Evaluation result{adjusted};
// evaluation.pdf.value and result.pdf.measure are named immutable fields.
```

There is one field declaration and registration for each domain record.
Aliases do not introduce a second representation or field-copy protocol.
Read named fields directly (`evaluation.f`, `sample.pdf.value`). Keep the PDF
measure with its value; continuous and discrete samples still use different
measures for MIS. Use `runes::Var<T>` only where device control flow changes a
record, and load the complete value at an algorithm boundary:

```cpp
runes::Var mapped{surface_interaction(scene, hit, wo, footprint)};
map_surface(materials, index, mapped);
const Surface surface{mapped};
const auto parameters = material_parameters(materials, index, surface);
const auto result = evaluate_bsdf(materials.features, parameters, surface, wi,
                                  sowilo::dsl::TransportMode::Radiance,
                                  materials.bsdf_candidates);
// result.f and result.pdf are immutable snapshots.
```

Runes handles whole copies, default members, nested PDFs and typed Callable
arguments and results. There is no separate BSDF tuple encoding. Field order
is declared once in `RUNES_STRUCT`; an omitted trailing initializer retains the
C++ member default, including `Scatter::eta == 1` and isotropic `alpha_v == -1`.
An empty `Scatter{}` is the null event. Aggregate construction accepts host
literals alongside DSL fields and keeps omitted defaults, so helpers need not
spell out zero UVs, footprints or optical thickness. `state = value` writes the
complete snapshot without rebinding the variable's storage. Named mutable fields
accept the same assignment syntax; a variable used in a DSL expression reads its
value at that point. `load()` and `store()` remain available when explicit
snapshot timing helps.

`Value` remains immutable. Ordinary `auto saved = state` is rejected for a Var;
write `const Surface saved{state}` or `const auto saved = def(state)` to capture a
value. `path_surface.cpp` keeps separate evaluation and scatter snapshots around
the two coating RNG draws, while mapping updates can read `surface.ns` and assign
`surface.ns = normal` directly. Copying into an independent mutable position is
still explicit, for example `Var normal{def(surface.ns)}`. Ray/Hit state adapters
outside this limited migration retain their existing explicit reads.

The material implementation set is a `DispatchCandidates` registry; an unknown
tag returns a null evaluation or scatter. Capabilities retain their rendering
responsibilities, including derivative reconstruction and optional coating RNG
draws. Fresnel/BSDF formulas, transport corrections, sampling order and PDF
measures remain in Sowilo. Cached Callables contain algorithms and accept
material and surface values as inputs.

Prepared material resources use the same record mechanism. Common optical
coefficients and texture bindings have separate records; anisotropy, mapping,
transmission, coatings and mixtures are uploaded only when the scene uses them.
`surface/material_types.hpp` and `texture/program_types.hpp` contain these plain
CPU types without Runtime dependencies. A `TextureProgram` names its instruction
offset and count. Each `TextureInstruction` keeps its operands and constant
together; checker colors and UV transforms share a `CheckerParameters` record.
The texture VM still owns its operation/channel semantics, while Runes owns
field offsets, alignment, record stride and upload/download conversion.

The upload boundary creates immutable resources once. Resource owners spell out
`ImmutableBuffer<T>` to express that contract; algorithms read named values with
`auto`, for example `const auto layer = materials.layers->read(index)`. Read-only
shader access alone does not imply immutable contents. Runes maintains immutable
facts and cache identity, with its existing budgets and `opaque` policy; no
parallel field caches or special-purpose record encoders are needed in Sowilo.

`sowilo.bsdf`, `sowilo.material`, `sowilo.material_candidates`, the individual
BSDF suites and `sowilo.path_sample_trace` cover the interface on Interpreter
and enabled native backends. The standalone CPU consumer checks data headers
and defaults without Runtime. Paired linear RGB captures use
`1e-6 + 1e-5 * abs(reference)` per component. Material dispatch and optimization
comparisons require exact PDF, sampled direction, measure, flags and state bits
on each backend; there is no native-backend ULP allowance. Passing these checks
does not establish a performance improvement.
