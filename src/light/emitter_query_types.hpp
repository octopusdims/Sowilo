#pragma once
#include "core/dsl_math.hpp"
#include "core/pdf.hpp"

namespace sowilo::dsl::volume {
inline Float emission_max_abs(V3 v) {
    return maximum(absolute(v.x), maximum(absolute(v.y), absolute(v.z)));
}
inline void emitter_child_bounds(UInt child, Var<runes::float3> &lo, Var<runes::float3> &hi) {
    const auto mid = scale(lo.load() + hi.load(), .5f);
    Var<float> lx = lo.load().x, ly = lo.load().y, lz = lo.load().z;
    Var<float> hx = hi.load().x, hy = hi.load().y, hz = hi.load().z;
    if_else((child & 4u) != 0u, [&] { lx.store(mid.x); }, [&] { hx.store(mid.x); });
    if_else((child & 2u) != 0u, [&] { ly.store(mid.y); }, [&] { hy.store(mid.y); });
    if_else((child & 1u) != 0u, [&] { lz.store(mid.z); }, [&] { hz.store(mid.z); });
    lo.store(make_float3(lx.load(), ly.load(), lz.load()));
    hi.store(make_float3(hx.load(), hy.load(), hz.load()));
}
struct EmissionDirectionSample {
    Var<bool> valid = false;
    Var<runes::float3> wi = runes::float3{};
    PdfState pdf{solid_angle_pdf(Float{0.f})};
};
} // namespace sowilo::dsl::volume
