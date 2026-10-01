#pragma once
#include "core/dsl_math.hpp"
#include "sampling/pdf.hpp"

namespace sowilo::gpu::volume {
inline Float emission_max_abs(V3 v) {
    return maximum(absolute(extract<0>(v)), maximum(absolute(extract<1>(v)), absolute(extract<2>(v))));
}
inline void emitter_child_bounds(UInt child, Float3 &lo, Float3 &hi) {
    const auto mid = scale(lo + hi, .5f);
    Float lx = extract<0>(lo), ly = extract<1>(lo), lz = extract<2>(lo);
    Float hx = extract<0>(hi), hy = extract<1>(hi), hz = extract<2>(hi);
    if_else((child & 4u) != 0u, [&] { lx = extract<0>(mid); }, [&] { hx = extract<0>(mid); });
    if_else((child & 2u) != 0u, [&] { ly = extract<1>(mid); }, [&] { hy = extract<1>(mid); });
    if_else((child & 1u) != 0u, [&] { lz = extract<2>(mid); }, [&] { hz = extract<2>(mid); });
    lo = make_float3(lx, ly, lz);
    hi = make_float3(hx, hy, hz);
}
struct EmissionDirectionSample {
    Bool valid = false;
    Float3 wi = runes::float3{};
    Pdf pdf = solid_angle_pdf(Float{0.f});
};
} // namespace sowilo::gpu::volume
