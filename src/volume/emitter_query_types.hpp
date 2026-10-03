#pragma once
#include "core/dsl_math.hpp"
#include "sampling/pdf.hpp"

namespace sowilo::gpu::volume {
inline Float emission_max_abs(V3 v) {
    return maximum(absolute(extract<0>(v)), maximum(absolute(extract<1>(v)), absolute(extract<2>(v))));
}
inline void emitter_child_bounds(UInt child, Var<runes::float3> &lo, Var<runes::float3> &hi) {
    const auto mid = scale(lo.load() + hi.load(), .5f);
    Var<float> lx = extract<0>(lo.load()), ly = extract<1>(lo.load()), lz = extract<2>(lo.load());
    Var<float> hx = extract<0>(hi.load()), hy = extract<1>(hi.load()), hz = extract<2>(hi.load());
    if_else((child & 4u) != 0u, [&] { lx.store(extract<0>(mid)); }, [&] { hx.store(extract<0>(mid)); });
    if_else((child & 2u) != 0u, [&] { ly.store(extract<1>(mid)); }, [&] { hy.store(extract<1>(mid)); });
    if_else((child & 1u) != 0u, [&] { lz.store(extract<2>(mid)); }, [&] { hz.store(extract<2>(mid)); });
    lo.store(make_float3(lx.load(), ly.load(), lz.load()));
    hi.store(make_float3(hx.load(), hy.load(), hz.load()));
}
struct EmissionDirectionSample {
    Var<bool> valid = false;
    Var<runes::float3> wi = runes::float3{};
    PdfState pdf{solid_angle_pdf(Float{0.f})};
};
} // namespace sowilo::gpu::volume
