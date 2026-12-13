#pragma once
#include "core/shader.hpp"

#include "light/environment_distribution.hpp"
#include "light/equal_area.hpp"
#include "core/pdf.hpp"

namespace sowilo::dsl {
namespace environment_detail {
inline Float3 rotate(const std::array<float, 9> &r, Float3 v, bool transpose) {
    const auto x = v.x, y = v.y, z = v.z;
    if (transpose)
        return make_float3(r[0] * x + r[3] * y + r[6] * z, r[1] * x + r[4] * y + r[7] * z,
                           r[2] * x + r[5] * y + r[8] * z);
    return make_float3(r[0] * x + r[1] * y + r[2] * z, r[3] * x + r[4] * y + r[5] * z, r[6] * x + r[7] * y + r[8] * z);
}
inline Float2 image_position(const EnvironmentResources &env, Float3 world) {
    const auto local = normalized(rotate(env.rotation, normalized(world), true));
    if (env.projection == EnvironmentProjection::EqualArea) {
        const auto uv = equal_area_uv(local);
        return make_float2(uv.x * float(env.width), uv.y * float(env.height));
    }
    Var phi = atan2(local.z, local.x);
    $if (phi < 0.f) {
        phi += 2.f * pi;
    };
    return make_float2(phi * (float(env.width) / (2.f * pi)),
                       acos(clamp(local.y, -1.f, 1.f)) * (float(env.height) / pi));
}
inline Float4 lookup(const EnvironmentResources &env, Float3 world) {
    if (!env.enabled) return Float4{runes::float4{}};
    const auto position = image_position(env, world);
    const auto u = position.x, v = position.y;
    const auto column = cast<std::uint32_t>(minimum(u, float(env.width - 1)));
    const auto row = cast<std::uint32_t>(minimum(v, float(env.height - 1)));
    const auto density =
        env.proposal_pdf.empty()
            ? env.radiance_pdf->read(row * env.width + column).w
            : env.proposal_pdf->read((row / env.proposal_stride) * env.proposal_width + column / env.proposal_stride);
    const auto x = u - .5f, y = v - .5f;
    const auto ix = cast<int>(floor(x)), iy = cast<int>(floor(y));
    const auto fx = x - floor(x), fy = y - floor(y);
    auto pixel = [&](Int px, Int py) {
        if (env.projection == EnvironmentProjection::EqualArea)
            return xyz(env.radiance_pdf->read(equal_area_texel(px, py, env.width, env.height)));
        const auto column = cast<std::uint32_t>((px + int(env.width)) % int(env.width));
        const auto row = cast<std::uint32_t>(clamp(cast<float>(py), 0.f, float(env.height) - 1.f));
        return xyz(env.radiance_pdf->read(row * env.width + column));
    };
    const auto top = pixel(ix, iy) * (1.f - fx) + pixel(ix + 1, iy) * fx;
    const auto bottom = pixel(ix, iy + 1) * (1.f - fx) + pixel(ix + 1, iy + 1) * fx;
    return pack(top * (1.f - fy) + bottom * fy, density);
}
} // namespace environment_detail

inline Float3 environment_eval(const EnvironmentResources &env, Float3 world) {
    return xyz(environment_detail::lookup(env, world));
}
inline Pdf environment_pdf(const EnvironmentResources &env, Float3 world) {
    return solid_angle_pdf(environment_detail::lookup(env, world).w);
}
struct EnvironmentSample {
    Float3 wi;
    Float3 radiance;
    Pdf pdf;
};
inline EnvironmentSample environment_sample(const EnvironmentResources &env, Float u_index, Float u_alias_phi,
                                            Float v_cos) {
    if (!env.enabled) return {Float3{runes::float3{}}, Float3{runes::float3{}}, solid_angle_pdf(Float{0.f})};
    const auto position = u_index * static_cast<float>(env.alias_count);
    Var index = cast<std::uint32_t>(minimum(position, static_cast<float>(env.alias_count - 1)));
    const auto threshold = env.alias_probability->read(index);
    Var jitter = 0.f;
    $if (u_alias_phi < threshold) {
        jitter = u_alias_phi / threshold;
    } $else {
        jitter = (u_alias_phi - threshold) / (1.f - threshold);
        index = env.alias->read(index);
    };
    const auto stride = env.proposal_stride;
    const auto x = (index % env.proposal_width) * stride, y = (index / env.proposal_width) * stride;
    const auto columns = minimum(cast<float>(env.width - x), static_cast<float>(stride));
    const auto rows = minimum(cast<float>(env.height - y), static_cast<float>(stride));
    if (env.projection == EnvironmentProjection::EqualArea) {
        const auto local = equal_area_direction(make_float2((cast<float>(x) + jitter * columns) / float(env.width),
                                                            (cast<float>(y) + v_cos * rows) / float(env.height)));
        const auto world = normalized(environment_detail::rotate(env.rotation, local, false));
        const auto value = environment_detail::lookup(env, world);
        return {world, xyz(value), solid_angle_pdf(value.w)};
    }
    const auto phi = (cast<float>(x) + jitter * columns) * (2.f * pi / static_cast<float>(env.width));
    const auto top = cos(cast<float>(y) * (pi / static_cast<float>(env.height)));
    const auto bottom = cos((cast<float>(y) + rows) * (pi / static_cast<float>(env.height)));
    const auto cosine = top + v_cos * (bottom - top);
    const auto sine = sqrt(maximum(1.f - cosine * cosine, 0.f));
    const auto local = make_float3(sine * cos(phi), cosine, sine * sin(phi));
    const auto world = normalized(environment_detail::rotate(env.rotation, local, false));
    const auto value = environment_detail::lookup(env, world);
    return {world, xyz(value), solid_angle_pdf(value.w)};
}
} // namespace sowilo::dsl
