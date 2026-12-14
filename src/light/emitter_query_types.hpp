#pragma once
#include "core/shader.hpp"
#include "core/dsl_math.hpp"
#include "core/pdf.hpp"

namespace sowilo::dsl::volume {
inline Float emission_max_abs(Float3 v) {
    return max(abs_preserve_negative_zero(v.x), max(abs_preserve_negative_zero(v.y), abs_preserve_negative_zero(v.z)));
}
inline void emitter_child_bounds(UInt child, Var<runes::float3> &lo, Var<runes::float3> &hi) {
    const auto mid = (lo + hi) * .5f;
    Var lx = lo.x, ly = lo.y, lz = lo.z;
    Var hx = hi.x, hy = hi.y, hz = hi.z;
    $if ((child & 4u) != 0u) {
        lx = mid.x;
    } $else {
        hx = mid.x;
    };
    $if ((child & 2u) != 0u) {
        ly = mid.y;
    } $else {
        hy = mid.y;
    };
    $if ((child & 1u) != 0u) {
        lz = mid.z;
    } $else {
        hz = mid.z;
    };
    lo = make_float3(lx, ly, lz);
    hi = make_float3(hx, hy, hz);
}
struct EmissionDirectionSample {
    Var<bool> valid = false;
    Var<runes::float3> wi = runes::float3{};
    PdfState pdf{solid_angle_pdf(0.f)};
};
} // namespace sowilo::dsl::volume
