#pragma once

#include "light/environment_distribution.hpp"
#include "light/equal_area.hpp"
#include "sampling/pdf.hpp"

namespace sowilo::gpu {
namespace environment_detail {
inline Float3 rotate(const std::array<float, 9> &r, V3 v, bool transpose) {
    const auto x = extract<0>(v), y = extract<1>(v), z = extract<2>(v);
    if (transpose) return make_float3(r[0] * x + r[3] * y + r[6] * z,
        r[1] * x + r[4] * y + r[7] * z, r[2] * x + r[5] * y + r[8] * z);
    return make_float3(r[0] * x + r[1] * y + r[2] * z,
        r[3] * x + r[4] * y + r[5] * z, r[6] * x + r[7] * y + r[8] * z);
}
inline Float4 lookup(const GpuEnvironment &env, V3 world) {
    if (!env.enabled) return Float4{runes::float4{}};
    const auto local = normalized(rotate(env.rotation, normalized(world), true));
    if (env.projection == EnvironmentProjection::EqualArea) {
        const auto uv = equal_area_uv(local);
        const auto u = extract<0>(uv), v = extract<1>(uv);
        const auto column = cast<std::uint32_t>(minimum(u*float(env.width),float(env.width-1)));
        const auto row = cast<std::uint32_t>(minimum(v*float(env.height),float(env.height-1)));
        const auto density = extract<3>(env.radiance_pdf->read(row*env.width+column));
        const auto x = u*float(env.width)-.5f, y = v*float(env.height)-.5f;
        const auto ix = cast<int>(floor(x)), iy = cast<int>(floor(y));
        const auto fx = x-floor(x), fy = y-floor(y);
        auto pixel = [&](Int px, Int py) { return xyz(env.radiance_pdf->read(equal_area_texel(px,py,env.width,env.height))); };
        const auto top = scale(pixel(ix,iy),1.f-fx)+scale(pixel(ix+1,iy),fx);
        const auto bottom = scale(pixel(ix,iy+1),1.f-fx)+scale(pixel(ix+1,iy+1),fx);
        return pack(scale(top,1.f-fy)+scale(bottom,fy),density);
    }
    Float phi = atan2(extract<2>(local), extract<0>(local));
    if_(phi < 0.f, [&] { phi = phi + 2.f * pi; });
    const auto column = cast<std::uint32_t>(minimum(phi * (static_cast<float>(env.width) / (2.f * pi)), static_cast<float>(env.width - 1)));
    const auto row = cast<std::uint32_t>(minimum(acos(clamp(extract<1>(local), -1.f, 1.f)) * (static_cast<float>(env.height) / pi), static_cast<float>(env.height - 1)));
    const auto density = extract<3>(env.radiance_pdf->read(row * env.width + column));
    const auto x = phi * (float(env.width) / (2.f*pi)) - .5f;
    const auto y = acos(clamp(extract<1>(local), -1.f, 1.f)) * (float(env.height) / pi) - .5f;
    const auto ix = cast<int>(floor(x)), iy = cast<int>(floor(y));
    const auto fx = x-floor(x), fy = y-floor(y);
    auto pixel = [&](Int px, Int py) {
        const auto u = cast<std::uint32_t>((px + int(env.width)) % int(env.width));
        const auto v = cast<std::uint32_t>(clamp(cast<float>(py), 0.f, float(env.height)-1.f));
        return xyz(env.radiance_pdf->read(v*env.width+u));
    };
    const auto top = scale(pixel(ix,iy),1.f-fx)+scale(pixel(ix+1,iy),fx);
    const auto bottom = scale(pixel(ix,iy+1),1.f-fx)+scale(pixel(ix+1,iy+1),fx);
    return pack(scale(top,1.f-fy)+scale(bottom,fy),density);
}
} // namespace environment_detail

inline Float3 environment_eval(const GpuEnvironment &env, V3 world) {
    return xyz(environment_detail::lookup(env, world));
}
inline Pdf environment_pdf(const GpuEnvironment &env, V3 world) {
    return solid_angle_pdf(extract<3>(environment_detail::lookup(env, world)));
}
struct EnvironmentSample { Float3 wi; Float3 radiance; Pdf pdf; };
inline EnvironmentSample environment_sample(const GpuEnvironment &env, F u_index, F u_alias_phi, F v_cos) {
    if (!env.enabled) return {Float3{runes::float3{}}, Float3{runes::float3{}}, solid_angle_pdf(Float{0.f})};
    const auto position = u_index * static_cast<float>(env.alias_count);
    UInt index = cast<std::uint32_t>(minimum(position, static_cast<float>(env.alias_count - 1)));
    const auto threshold = env.alias_probability->read(index);
    Float jitter = 0.f;
    if_else(u_alias_phi < threshold, [&] { jitter = u_alias_phi / threshold; }, [&] {
        jitter = (u_alias_phi - threshold) / (1.f - threshold);
        index = env.alias->read(index);
    });
    const auto x = index % env.width, y = index / env.width;
    if (env.projection == EnvironmentProjection::EqualArea) {
        const auto local = equal_area_direction(make_float2((cast<float>(x)+jitter)/float(env.width),
                                                            (cast<float>(y)+v_cos)/float(env.height)));
        const auto world = normalized(environment_detail::rotate(env.rotation,local,false));
        const auto value = environment_detail::lookup(env,world);
        return {world,xyz(value),solid_angle_pdf(extract<3>(value))};
    }
    const auto phi = (cast<float>(x) + jitter) * (2.f * pi / static_cast<float>(env.width));
    const auto top = cos(cast<float>(y) * (pi / static_cast<float>(env.height)));
    const auto bottom = cos((cast<float>(y) + 1.f) * (pi / static_cast<float>(env.height)));
    const auto cosine = top + v_cos * (bottom - top);
    const auto sine = sqrt(maximum(1.f - cosine * cosine, 0.f));
    const auto local = make_float3(sine * cos(phi), cosine, sine * sin(phi));
    const auto world = normalized(environment_detail::rotate(env.rotation, local, false));
    const auto value = environment_detail::lookup(env, world);
    return {world, xyz(value), solid_angle_pdf(extract<3>(value))};
}
} // namespace sowilo::gpu
