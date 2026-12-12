#pragma once

#include "light/environment_distribution.hpp"
#include "light/equal_area.hpp"
#include "core/pdf.hpp"

namespace sowilo::dsl {
namespace environment_detail {
inline Float3 rotate(const std::array<float, 9> &r, V3 v, bool transpose) {
    const auto x = extract<0>(v), y = extract<1>(v), z = extract<2>(v);
    if (transpose)
        return make_float3(r[0] * x + r[3] * y + r[6] * z, r[1] * x + r[4] * y + r[7] * z,
                           r[2] * x + r[5] * y + r[8] * z);
    return make_float3(r[0] * x + r[1] * y + r[2] * z, r[3] * x + r[4] * y + r[5] * z, r[6] * x + r[7] * y + r[8] * z);
}
inline Float2 image_position(const EnvironmentResources &env, V3 world) {
    const auto local = normalized(rotate(env.rotation, normalized(world), true));
    if (env.projection == EnvironmentProjection::EqualArea) {
        const auto uv = equal_area_uv(local);
        return make_float2(extract<0>(uv) * float(env.width), extract<1>(uv) * float(env.height));
    }
    Var<float> phi = atan2(extract<2>(local), extract<0>(local));
    if_(phi.load() < 0.f, [&] { phi.store(phi.load() + 2.f * pi); });
    return make_float2(phi.load() * (float(env.width) / (2.f * pi)),
                       acos(clamp(extract<1>(local), -1.f, 1.f)) * (float(env.height) / pi));
}
inline Float4 lookup(const EnvironmentResources &env, V3 world) {
    if (!env.enabled) return Float4{runes::float4{}};
    const auto position = image_position(env, world);
    const auto u = extract<0>(position), v = extract<1>(position);
    const auto column = cast<std::uint32_t>(minimum(u, float(env.width - 1)));
    const auto row = cast<std::uint32_t>(minimum(v, float(env.height - 1)));
    const auto density = env.proposal_pdf.empty()
                             ? extract<3>(env.radiance_pdf->read(row * env.width + column))
                             : env.proposal_pdf->read((row / env.proposal_stride) * env.proposal_width +
                                                       column / env.proposal_stride);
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
    const auto top = scale(pixel(ix, iy), 1.f - fx) + scale(pixel(ix + 1, iy), fx);
    const auto bottom = scale(pixel(ix, iy + 1), 1.f - fx) + scale(pixel(ix + 1, iy + 1), fx);
    return pack(scale(top, 1.f - fy) + scale(bottom, fy), density);
}
} // namespace environment_detail

inline Float3 environment_eval(const EnvironmentResources &env, V3 world) {
    return xyz(environment_detail::lookup(env, world));
}
inline Pdf environment_pdf(const EnvironmentResources &env, V3 world) {
    return solid_angle_pdf(extract<3>(environment_detail::lookup(env, world)));
}
struct EnvironmentSample {
    Float3 wi;
    Float3 radiance;
    Pdf pdf;
};
inline EnvironmentSample environment_sample(const EnvironmentResources &env, F u_index, F u_alias_phi, F v_cos) {
    if (!env.enabled) return {Float3{runes::float3{}}, Float3{runes::float3{}}, solid_angle_pdf(Float{0.f})};
    const auto position = u_index * static_cast<float>(env.alias_count);
    Var<std::uint32_t> index = cast<std::uint32_t>(minimum(position, static_cast<float>(env.alias_count - 1)));
    const auto threshold = env.alias_probability->read(index.load());
    Var<float> jitter = 0.f;
    if_else(
        u_alias_phi < threshold, [&] { jitter.store(u_alias_phi / threshold); },
        [&] {
            jitter.store((u_alias_phi - threshold) / (1.f - threshold));
            index.store(env.alias->read(index.load()));
        });
    const auto stride = env.proposal_stride;
    const auto x = (index.load() % env.proposal_width) * stride, y = (index.load() / env.proposal_width) * stride;
    const auto columns = minimum(cast<float>(env.width - x), static_cast<float>(stride));
    const auto rows = minimum(cast<float>(env.height - y), static_cast<float>(stride));
    if (env.projection == EnvironmentProjection::EqualArea) {
        const auto local = equal_area_direction(make_float2((cast<float>(x) + jitter.load() * columns) / float(env.width),
                                                            (cast<float>(y) + v_cos * rows) / float(env.height)));
        const auto world = normalized(environment_detail::rotate(env.rotation, local, false));
        const auto value = environment_detail::lookup(env, world);
        return {world, xyz(value), solid_angle_pdf(extract<3>(value))};
    }
    const auto phi = (cast<float>(x) + jitter.load() * columns) * (2.f * pi / static_cast<float>(env.width));
    const auto top = cos(cast<float>(y) * (pi / static_cast<float>(env.height)));
    const auto bottom = cos((cast<float>(y) + rows) * (pi / static_cast<float>(env.height)));
    const auto cosine = top + v_cos * (bottom - top);
    const auto sine = sqrt(maximum(1.f - cosine * cosine, 0.f));
    const auto local = make_float3(sine * cos(phi), cosine, sine * sin(phi));
    const auto world = normalized(environment_detail::rotate(env.rotation, local, false));
    const auto value = environment_detail::lookup(env, world);
    return {world, xyz(value), solid_angle_pdf(extract<3>(value))};
}
} // namespace sowilo::dsl
