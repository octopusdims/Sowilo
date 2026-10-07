#pragma once
#include "core/constants.hpp"
#include "core/numerical_checks.hpp"

#include "sampling/pcg.hpp"
#include <runes/dsl.hpp>
#include <runes/math/functions.hpp>
#include <runes/math/floating_point.hpp>

namespace sowilo::gpu {

using namespace runes::dsl;
using F = Value<float>;
using V2 = Value<runes::float2>;
using V3 = Value<runes::float3>;
using V4 = Value<runes::float4>;
using U = Value<std::uint32_t>;
// GPU counterpart of sampling::unit_float; keep the same conversion order.
inline Float unit_float(U raw) { return cast<float>(raw >> 8u) * 0x1p-24f; }
inline Float random(Var<std::uint32_t> &state) { return unit_float(sampling::pcg_step(state)); }
inline constexpr float pi = 3.14159265358979323846f;

inline Float minimum(F a, F b) { return runes::dsl::min(a, b); }
inline Float maximum(F a, F b) { return runes::dsl::max(a, b); }
inline Float minimum(F a, float b) { return runes::dsl::min(a, b); }
inline Float maximum(F a, float b) { return runes::dsl::max(a, b); }
// Preserve the renderer's historical negative-zero result. Runes abs clears its sign.
inline Float absolute(F a) {
    Var<float> result = a;
    if_(a < 0.f, [&] { result.store(-a); });
    return result.load();
}
inline Float clamp(F a, float low, float high) { return runes::dsl::clamp(a, low, high); }
inline Float3 splat(F a) { return runes::dsl::splat<3>(a); }
inline Float3 scale(V3 a, F s) { return runes::dsl::scale(a, s); }
inline Float3 scale(V3 a, float s) { return runes::dsl::scale(a, s); }
inline Float dot3(V3 a, V3 b) { return runes::dsl::dot(a, b); }
inline Float3 cross3(V3 a, V3 b) { return runes::dsl::cross(a, b); }
inline Float3 normalized(V3 a) { return scale(a, 1.f / sqrt(maximum(dot3(a, a), 1e-30f))); }
inline Float3 xyz(V4 a) { return make_float3(extract<0>(a), extract<1>(a), extract<2>(a)); }
inline Float4 pack(V3 a, F w) { return make_float4(extract<0>(a), extract<1>(a), extract<2>(a), w); }
inline Float maximum_component(V3 a) { return maximum(extract<0>(a), maximum(extract<1>(a), extract<2>(a))); }
inline Float luminance(V3 a) { return dot3(a, Float3{runes::float3{.2126f, .7152f, .0722f}}); }
inline Bool finite3(V3 a) { return isfinite(extract<0>(a)) & isfinite(extract<1>(a)) & isfinite(extract<2>(a)); }

struct Frame {
    Var<runes::float3> tangent;
    Var<runes::float3> bitangent;
    Float3 normal;
    explicit Frame(V3 n) : tangent{runes::float3{}}, bitangent{runes::float3{}}, normal{n} {
        if_else(
            absolute(extract<2>(n)) < .9999f,
            [&] { tangent.store(normalized(cross3(Float3{runes::float3{0, 0, 1}}, n))); },
            [&] { tangent.store(normalized(cross3(Float3{runes::float3{0, 1, 0}}, n))); });
        bitangent.store(cross3(n, tangent.load()));
    }
    [[nodiscard]] Float3 local(V3 a) const {
        return make_float3(dot3(a, tangent.load()), dot3(a, bitangent.load()), dot3(a, normal));
    }
    [[nodiscard]] Float3 world(V3 a) const {
        return scale(tangent.load(), extract<0>(a)) + scale(bitangent.load(), extract<1>(a)) +
               scale(normal, extract<2>(a));
    }
};

} // namespace sowilo::gpu
