#pragma once
#include "core/constants.hpp"
#include "core/numerical_checks.hpp"

#include "core/pcg.hpp"
#include "core/shader.hpp"
#include <runes/math/functions.hpp>
#include <runes/math/floating_point.hpp>

namespace sowilo::dsl {

using namespace runes::dsl;

// DSL counterpart of sampling::unit_float; keep the same conversion order.
inline Float unit_float(UInt raw) { return cast<float>(raw >> 8u) * 0x1p-24f; }
inline Float random(Var<std::uint32_t> &state) { return unit_float(sampling::pcg_step(state)); }
inline constexpr float pi = 3.14159265358979323846f;

// Preserve the renderer's historical negative-zero result. Runes abs clears its sign.
inline Float abs_preserve_negative_zero(Float a) {
    Var result = a;
    $if (a < 0.f) {
        result = -a;
    };
    return result;
}
inline Float4 pack(Float3 a, Float w) { return make_float4(a.x, a.y, a.z, w); }
inline Float maximum_component(Float3 a) { return max(a.x, max(a.y, a.z)); }
inline Float luminance(Float3 a) { return dot(a, Float3{runes::float3{.2126f, .7152f, .0722f}}); }
inline Bool finite3(Float3 a) { return all(isfinite(a.x), isfinite(a.y), isfinite(a.z)); }

struct Frame {
    Var<runes::float3> tangent;
    Var<runes::float3> bitangent;
    Float3 normal;
    explicit Frame(Float3 n) : tangent{runes::float3{}}, bitangent{runes::float3{}}, normal{n} {
        $if (abs(n.z) < .9999f) {
            tangent = normalize_safe(cross(Float3{runes::float3{0, 0, 1}}, n), 1e-30f);
        } $else {
            tangent = normalize_safe(cross(Float3{runes::float3{0, 1, 0}}, n), 1e-30f);
        };
        bitangent = cross(n, tangent);
    }
    [[nodiscard]] Float3 local(Float3 a) const {
        return make_float3(dot(a, tangent), dot(a, bitangent), dot(a, normal));
    }
    [[nodiscard]] Float3 world(Float3 a) const { return tangent * a.x + bitangent * a.y + normal * a.z; }
};

} // namespace sowilo::dsl
