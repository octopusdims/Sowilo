#pragma once
#include "texture/graph.hpp"
#include "texture/checker_sampling.hpp"
#include "texture/image_resources.hpp"

namespace sowilo {
struct TextureResources {
    runes::Buffer<runes::float3> checker_even, checker_odd;
    runes::Buffer<runes::float4> checker_transforms;
    ImageResources images;
    runes::Buffer<runes::uint4> nodes;
    runes::Buffer<runes::float3> values;
    bool has_checkers{}, has_images{};
};
} // namespace sowilo

namespace sowilo::dsl {
inline Float3 checker_color(const TextureResources &textures, U index, V2 uv, F footprint_u, F footprint_v) {
    const auto transform = textures.checker_transforms->read(index);
    const auto scale_u = extract<0>(transform), scale_v = extract<1>(transform);
    const auto mapped =
        make_float2(extract<0>(uv) * scale_u + extract<2>(transform), extract<1>(uv) * scale_v + extract<3>(transform));
    return checker(mapped, footprint_u * absolute(scale_u), footprint_v * absolute(scale_v),
                   textures.checker_even->read(index), textures.checker_odd->read(index));
}
inline Float3 texture_value(const TextureResources &textures, U offset, U count, V2 uv, F footprint_u, F footprint_v) {
    runes::Array<runes::float3, texture_program_capacity> values;
    for_(0u, count, 1u, [&](UInt slot) {
        const auto instruction = textures.nodes->read(offset + slot);
        const auto op = extract<0>(instruction), a = extract<1>(instruction), b = extract<2>(instruction);
        const auto meta = extract<3>(instruction);
        Var<runes::float3> value{runes::float3{}};
        if_(op == static_cast<std::uint32_t>(TextureOperation::Constant),
            [&] { value.store(textures.values->read(offset + slot)); });
        if (textures.has_images)
            if_(op == static_cast<std::uint32_t>(TextureOperation::Image), [&] {
                const auto sample = image_sample(textures.images, a, uv, footprint_u, footprint_v);
                value.store(xyz(sample));
                if_((meta & (1u << texture_meta_scalar_bit)) != 0u, [&] {
                    Var<float> scalar{extract<0>(sample)};
                    const auto channel = meta & texture_meta_channel_mask;
                    if_(channel == 1u, [&] { scalar.store(extract<1>(sample)); });
                    if_(channel == 2u, [&] { scalar.store(extract<2>(sample)); });
                    if_(channel == 3u, [&] {
                        scalar.store(.2126f * extract<0>(sample) + .7152f * extract<1>(sample) +
                                     .0722f * extract<2>(sample));
                    });
                    if_(channel == 4u, [&] { scalar.store(extract<3>(sample)); });
                    if_(channel == 5u,
                        [&] { scalar.store((extract<0>(sample) + extract<1>(sample) + extract<2>(sample)) / 3.f); });
                    value.store(make_float3(scalar.load(), scalar.load(), scalar.load()));
                });
            });
        if (textures.has_checkers)
            if_(op == static_cast<std::uint32_t>(TextureOperation::Checker),
                [&] { value.store(checker_color(textures, a, uv, footprint_u, footprint_v)); });
        if_(op == static_cast<std::uint32_t>(TextureOperation::Scale),
            [&] { value.store(values.read(a) * values.read(b)); });
        if_(op == static_cast<std::uint32_t>(TextureOperation::Sqrt),
            [&] { value.store(splat(sqrt(extract<0>(values.read(a))))); });
        values.write(slot, value.load());
    });
    return values.read(count - 1u);
}
} // namespace sowilo::dsl
