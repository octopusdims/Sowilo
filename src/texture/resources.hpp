#pragma once
#include "texture/graph.hpp"
#include "texture/checker_sampling.hpp"
#include "texture/image_resources.hpp"
#include "texture/program_types.hpp"

namespace sowilo {
struct TextureResources {
    runes::ImmutableBuffer<CheckerParameters> checkers;
    ImageResources images;
    runes::ImmutableBuffer<TextureInstruction> instructions;
};
} // namespace sowilo

namespace sowilo::dsl {
using TextureProgram = Value<sowilo::TextureProgram>;

inline Float3 checker_color(const TextureResources &textures, U index, V2 uv, F footprint_u, F footprint_v) {
    const auto parameters = textures.checkers->read(index);
    const auto scale_u = extract<0>(parameters.scale), scale_v = extract<1>(parameters.scale);
    const auto mapped = make_float2(extract<0>(uv) * scale_u + extract<0>(parameters.offset),
                                    extract<1>(uv) * scale_v + extract<1>(parameters.offset));
    return checker(mapped, footprint_u * absolute(scale_u), footprint_v * absolute(scale_v), parameters.even,
                   parameters.odd);
}
inline Float3 texture_value(const TextureResources &textures, const TextureProgram &program, V2 uv, F footprint_u,
                            F footprint_v) {
    runes::Array<runes::float3, texture_program_capacity> values;
    for_(0u, program.count, 1u, [&](UInt slot) {
        const auto instruction = textures.instructions->read(program.offset + slot);
        const auto op = instruction.operation, a = instruction.first, b = instruction.second;
        const auto meta = instruction.metadata;
        Var<runes::float3> value{runes::float3{}};
        auto constant = [&] { value.store(instruction.constant); };
        auto image = [&] {
            if (!textures.images.info.empty()) {
                const auto sample = image_sample(textures.images, a, uv, footprint_u, footprint_v);
                value.store(xyz(sample));
                if_((meta & (1u << texture_meta_scalar_bit)) != 0u, [&] {
                    Var<float> scalar{extract<0>(sample)};
                    const auto channel = meta & texture_meta_channel_mask;
                    if_(channel == 1u, [&] { scalar.store(extract<1>(sample)); });
                    if_(channel == 2u, [&] { scalar.store(extract<2>(sample)); });
                    if_(channel == 3u, [&] { scalar.store(luminance(xyz(sample))); });
                    if_(channel == 4u, [&] { scalar.store(extract<3>(sample)); });
                    if_(channel == 5u,
                        [&] { scalar.store((extract<0>(sample) + extract<1>(sample) + extract<2>(sample)) / 3.f); });
                    value.store(make_float3(scalar.load(), scalar.load(), scalar.load()));
                });
            }
        };
        auto checker = [&] {
            if (!textures.checkers.empty()) value.store(checker_color(textures, a, uv, footprint_u, footprint_v));
        };
        dispatch(
            op, [] {}, dispatch_case(unsigned(TextureOperation::Constant), constant),
            dispatch_case(unsigned(TextureOperation::Image), image),
            dispatch_case(unsigned(TextureOperation::Checker), checker),
            dispatch_case(unsigned(TextureOperation::Scale), [&] { value.store(values.read(a) * values.read(b)); }),
            dispatch_case(unsigned(TextureOperation::Add), [&] { value.store(values.read(a) + values.read(b)); }),
            dispatch_case(unsigned(TextureOperation::Mix), [&] {
                const auto w = extract<0>(values.read(instruction.third));
                value.store(scale(values.read(a), 1.f - w) + scale(values.read(b), w));
            }),
            dispatch_case(unsigned(TextureOperation::Power), [&] {
                const auto x = values.read(a), exponent = instruction.constant;
                value.store(make_float3(pow(extract<0>(x), extract<0>(exponent)),
                                        pow(extract<1>(x), extract<1>(exponent)),
                                        pow(extract<2>(x), extract<2>(exponent))));
            }),
            dispatch_case(unsigned(TextureOperation::Channel), [&] {
                const auto x = values.read(a);
                const auto channel = meta & texture_meta_channel_mask;
                Var<float> v = extract<0>(x);
                if_(channel == 1u, [&] { v = extract<1>(x); });
                if_(channel == 2u, [&] { v = extract<2>(x); });
                value.store(splat(v.load()));
            }),
            dispatch_case(unsigned(TextureOperation::Linearize), [&] {
                auto decode = [](F x) {
                    Var<float> v;
                    if_else(x <= .04045f, [&] { v = x / 12.92f; },
                            [&] { v = pow((x + .055f) / 1.055f, 2.4f); });
                    return v.load();
                };
                const auto x = values.read(a);
                value.store(make_float3(decode(extract<0>(x)), decode(extract<1>(x)), decode(extract<2>(x))));
            }),
            dispatch_case(unsigned(TextureOperation::Sqrt),
                          [&] { value.store(splat(sqrt(extract<0>(values.read(a))))); }));
        values.write(slot, value.load());
    });
    return values.read(program.count - 1u);
}
} // namespace sowilo::dsl
