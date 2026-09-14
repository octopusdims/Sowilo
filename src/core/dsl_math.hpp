#pragma once

#include <runes/dsl.hpp>
#include <runes/math/functions.hpp>
#include <runes/math/floating_point.hpp>

namespace sowilo::gpu {

using namespace runes::dsl;
using F = Expr<float>;
using V2 = Expr<runes::float2>;
using V3 = Expr<runes::float3>;
using V4 = Expr<runes::float4>;
using U = Expr<std::uint32_t>;
inline constexpr float pi = 3.14159265358979323846f;

inline Float minimum(F a, F b) {
    Float result = a;
    if_(b < a, [&] { result = b; });
    return result;
}
inline Float maximum(F a, F b) {
    Float result = a;
    if_(b > a, [&] { result = b; });
    return result;
}
inline Float minimum(F a, float b) { return minimum(a, Float{b}); }
inline Float maximum(F a, float b) { return maximum(a, Float{b}); }
inline Float absolute(F a) {
    Float result = a;
    if_(a < 0.f, [&] { result = -a; });
    return result;
}
inline Float clamp(F a, float low, float high) { return minimum(maximum(a, low), high); }
inline Float3 splat(F a) { return make_float3(a, a, a); }
inline Float3 scale(V3 a, F s) { return a * splat(s); }
inline Float3 scale(V3 a, float s) { return scale(a, Float{s}); }
inline Float dot3(V3 a, V3 b) {
    return extract<0>(a) * extract<0>(b) + extract<1>(a) * extract<1>(b) + extract<2>(a) * extract<2>(b);
}
inline Float3 cross3(V3 a, V3 b) {
    return make_float3(extract<1>(a) * extract<2>(b) - extract<2>(a) * extract<1>(b),
                       extract<2>(a) * extract<0>(b) - extract<0>(a) * extract<2>(b),
                       extract<0>(a) * extract<1>(b) - extract<1>(a) * extract<0>(b));
}
inline Float3 normalized(V3 a) { return scale(a, 1.f / sqrt(maximum(dot3(a, a), 1e-30f))); }
inline Float3 xyz(V4 a) { return make_float3(extract<0>(a), extract<1>(a), extract<2>(a)); }
inline Float4 pack(V3 a, F w) { return make_float4(extract<0>(a), extract<1>(a), extract<2>(a), w); }
inline Float maximum_component(V3 a) { return maximum(extract<0>(a), maximum(extract<1>(a), extract<2>(a))); }
inline Float luminance(V3 a) { return dot3(a, Float3{runes::float3{.2126f, .7152f, .0722f}}); }
inline Bool finite3(V3 a) {
    return isfinite(extract<0>(a)) & isfinite(extract<1>(a)) & isfinite(extract<2>(a));
}

struct Frame {
    Float3 tangent;
    Float3 bitangent;
    Float3 normal;
    explicit Frame(V3 n) : tangent{runes::float3{}}, bitangent{runes::float3{}}, normal{n} {
        if_else(absolute(extract<2>(n)) < .9999f,
            [&] { tangent = normalized(cross3(Float3{runes::float3{0, 0, 1}}, n)); },
            [&] { tangent = normalized(cross3(Float3{runes::float3{0, 1, 0}}, n)); });
        bitangent = cross3(n, tangent);
    }
    [[nodiscard]] Float3 local(V3 a) const { return make_float3(dot3(a, tangent), dot3(a, bitangent), dot3(a, normal)); }
    [[nodiscard]] Float3 world(V3 a) const {
        return scale(tangent, extract<0>(a)) + scale(bitangent, extract<1>(a)) + scale(normal, extract<2>(a));
    }
};

} // namespace sowilo::gpu
