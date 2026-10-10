#pragma once

#include "surface/gpu_materials.hpp"

namespace sowilo::gpu {

// Directional derivatives within a texture's current reconstruction piece.
// Integer addressing, mip selection and clamp branches are held fixed. A
// solver must reject discontinuous piece changes rather than differentiate
// across them. Footprint derivatives include the mip-filter contribution.
struct TextureDifferential {
    Float3 value, derivative;
};

inline Float4 image_level_derivative(const GpuImages &images, U offset, U width, U height, U encoding, F u, F v, F du,
                                     F dv) {
    const auto x = (u - floor(u)) * cast<float>(width) - .5f;
    const auto y = (v - floor(v)) * cast<float>(height) - .5f;
    const auto fx = x - floor(x), fy = y - floor(y);
    const auto x0 = cast<std::uint32_t>(floor(x) + cast<float>(width)) % width;
    const auto y0 = cast<std::uint32_t>(floor(y) + cast<float>(height)) % height;
    const auto x1 = (x0 + 1u) % width, y1 = (y0 + 1u) % height;
    const auto a = image_texel(images, offset + y0 * width + x0, encoding);
    const auto b = image_texel(images, offset + y0 * width + x1, encoding);
    const auto c = image_texel(images, offset + y1 * width + x0, encoding);
    const auto d = image_texel(images, offset + y1 * width + x1, encoding);
    return scale(scale(b - a, 1.f - fy) + scale(d - c, fy), du * cast<float>(width)) +
           scale(scale(c - a, 1.f - fx) + scale(d - b, fx), dv * cast<float>(height));
}

inline Float4 image_derivative(const GpuImages &images, U index, V2 uv, V2 d_uv, F footprint_u, F footprint_v,
                               F d_footprint_u, F d_footprint_v) {
    const auto info = images.info->read(index);
    const auto transform = images.transforms->read(index);
    const auto width = extract<0>(info), height = extract<1>(info), count = extract<3>(info);
    const auto su = extract<0>(transform), sv = extract<1>(transform);
    const auto u = extract<0>(uv) * su + extract<2>(transform);
    const auto v = 1.f - (extract<1>(uv) * sv + extract<3>(transform));
    const auto du = extract<0>(d_uv) * su, dv = -extract<1>(d_uv) * sv;
    const auto ru = footprint_u * absolute(su) * cast<float>(width);
    const auto rv = footprint_v * absolute(sv) * cast<float>(height);
    const auto radius = maximum(maximum(ru, rv), 1.f);
    const auto lod = clamp(log2(radius), 0.f, cast<float>(count - 1u));
    const auto level = floor(lod), t = lod - level;
    Var<float> d_radius = d_footprint_u * absolute(su) * cast<float>(width);
    if_(rv > ru, [&] { d_radius.store(d_footprint_v * absolute(sv) * cast<float>(height)); });
    Var<float> d_lod = 0.f;
    if_((radius > 1.f) & (log2(radius) < cast<float>(count - 1u)),
        [&] { d_lod.store(d_radius.load() / (radius * .6931471805599453f)); });
    const auto a = images.levels->read(extract<2>(info) + cast<std::uint32_t>(level));
    const auto b =
        images.levels->read(extract<2>(info) + cast<std::uint32_t>(minimum(level + 1.f, cast<float>(count - 1u))));
    const auto va = image_level_sample(images, extract<2>(a), extract<0>(a), extract<1>(a), extract<3>(a), u, v);
    const auto vb = image_level_sample(images, extract<2>(b), extract<0>(b), extract<1>(b), extract<3>(b), u, v);
    const auto da =
        image_level_derivative(images, extract<2>(a), extract<0>(a), extract<1>(a), extract<3>(a), u, v, du, dv);
    const auto db =
        image_level_derivative(images, extract<2>(b), extract<0>(b), extract<1>(b), extract<3>(b), u, v, du, dv);
    return scale(da, 1.f - t) + scale(db, t) + scale(vb - va, d_lod.load());
}

inline Float odd_fraction_derivative(F center, F width, F d_center, F d_width) {
    Var<float> result = 0.f;
    if_(width > 1e-7f, [&] {
        const auto a = center + .5f * width, b = center - .5f * width;
        auto slope = [](F x) {
            Var<float> result = 0.f;
            if_(x - 2.f * floor(.5f * x) > 1.f, [&] { result.store(1.f); });
            return result.load();
        };
        const auto value = (square_wave_integral(a) - square_wave_integral(b)) / width;
        if_((value > 0.f) & (value < 1.f), [&] {
            result.store(
                (slope(a) * (d_center + .5f * d_width) - slope(b) * (d_center - .5f * d_width) - value * d_width) /
                width);
        });
    });
    return result.load();
}

inline Float3 checker_derivative(const GpuMaterials &materials, U index, V2 uv, V2 d_uv, F fu, F fv, F d_fu, F d_fv) {
    const auto tr = materials.checker_transforms->read(index);
    const auto su = extract<0>(tr), sv = extract<1>(tr);
    const auto u = extract<0>(uv) * su + extract<2>(tr), v = extract<1>(uv) * sv + extract<3>(tr);
    const auto wu = fu * absolute(su), wv = fv * absolute(sv);
    const auto px = odd_fraction(u, wu), py = odd_fraction(v, wv);
    const auto dx = odd_fraction_derivative(u, wu, extract<0>(d_uv) * su, d_fu * absolute(su));
    const auto dy = odd_fraction_derivative(v, wv, extract<1>(d_uv) * sv, d_fv * absolute(sv));
    return scale(materials.checker_odd->read(index) - materials.checker_even->read(index),
                 dx * (1.f - 2.f * py) + dy * (1.f - 2.f * px));
}

inline TextureDifferential texture_differential(const GpuMaterials &materials, U offset, U count, V2 uv, V2 d_uv, F fu,
                                                F fv, F d_fu, F d_fv) {
    runes::Array<runes::float3, texture_program_capacity> values, derivatives;
    for_(count, [&](UInt slot) {
        const auto node = materials.texture_nodes->read(offset + slot);
        const auto op = extract<0>(node), a = extract<1>(node), b = extract<2>(node), meta = extract<3>(node);
        Var<runes::float3> value = runes::float3{}, derivative = runes::float3{};
        if_(op == static_cast<unsigned>(TextureOperation::Constant),
            [&] { value.store(materials.texture_values->read(offset + slot)); });
        if (has_feature(materials.features, SceneFeature::Images))
            if_(op == static_cast<unsigned>(TextureOperation::Image), [&] {
                const auto sample = image_sample(materials.images, a, uv, fu, fv);
                const auto differential = image_derivative(materials.images, a, uv, d_uv, fu, fv, d_fu, d_fv);
                auto decode = [&](V4 sample) {
                    Var<runes::float3> value = xyz(sample);
                    if_((meta & (1u << texture_meta_scalar_bit)) != 0u, [&] {
                        Var<float> scalar = extract<0>(sample);
                        const auto channel = meta & texture_meta_channel_mask;
                        if_(channel == 1u, [&] { scalar.store(extract<1>(sample)); });
                        if_(channel == 2u, [&] { scalar.store(extract<2>(sample)); });
                        if_(channel == 3u, [&] {
                            scalar.store(.2126f * extract<0>(sample) + .7152f * extract<1>(sample) +
                                         .0722f * extract<2>(sample));
                        });
                        if_(channel == 4u, [&] { scalar.store(extract<3>(sample)); });
                        if_(channel == 5u, [&] {
                            scalar.store((extract<0>(sample) + extract<1>(sample) + extract<2>(sample)) / 3.f);
                        });
                        value.store(splat(scalar.load()));
                    });
                    return value.load();
                };
                value.store(decode(sample));
                derivative.store(decode(differential));
            });
        if (has_feature(materials.features, SceneFeature::Checkers))
            if_(op == static_cast<unsigned>(TextureOperation::Checker), [&] {
                value.store(checker_color(materials, a, uv, fu, fv));
                derivative.store(checker_derivative(materials, a, uv, d_uv, fu, fv, d_fu, d_fv));
            });
        if_(op == static_cast<unsigned>(TextureOperation::Scale), [&] {
            value.store(values.read(a) * values.read(b));
            derivative.store(derivatives.read(a) * values.read(b) + values.read(a) * derivatives.read(b));
        });
        if_(op == static_cast<unsigned>(TextureOperation::Sqrt), [&] {
            const auto root = sqrt(extract<0>(values.read(a)));
            value.store(splat(root));
            if_(root > 0.f, [&] { derivative.store(splat(.5f * extract<0>(derivatives.read(a)) / root)); });
        });
        values.write(slot, value.load());
        derivatives.write(slot, derivative.load());
    });
    return {values.read(count - 1u), derivatives.read(count - 1u)};
}

} // namespace sowilo::gpu
