#pragma once
#include "core/shader.hpp"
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

inline Float3 checker_color(const TextureResources &textures, UInt index, Float2 uv, Float footprint_u,
                            Float footprint_v) {
    const auto parameters = textures.checkers->read(index);
    const auto mapped = uv * parameters.scale + parameters.offset;
    const auto scale = abs(parameters.scale);
    return checker(mapped, footprint_u * scale.x, footprint_v * scale.y, parameters.even, parameters.odd);
}
inline Float3 texture_value(const TextureResources &textures, const TextureProgram &program, Float2 uv,
                            Float footprint_u, Float footprint_v, Float3 metric = Float3{0.f}) {
    runes::Array<runes::float3, texture_program_capacity> values;
    $for (slot, program.count) {
        const auto instruction = textures.instructions->read(program.offset + slot);
        const auto op = instruction.operation, a = instruction.first, b = instruction.second;
        const auto meta = instruction.metadata;
        Var value = runes::float3{};
        auto constant = [&] { value = instruction.constant; };
        auto image = [&] {
            if (!textures.images.info.empty()) {
                const auto sample = image_sample(textures.images, a, uv, footprint_u, footprint_v, metric);
                value = sample.xyz();
                $if ((meta & (1u << texture_meta_scalar_bit)) != 0u) {
                    Var scalar = sample.x;
                    const auto channel = meta & texture_meta_channel_mask;
                    $if (channel == 1u) {
                        scalar = sample.y;
                    };
                    $if (channel == 2u) {
                        scalar = sample.z;
                    };
                    $if (channel == 3u) {
                        scalar = luminance(sample.xyz());
                    };
                    $if (channel == 4u) {
                        scalar = sample.w;
                    };
                    $if (channel == 5u) {
                        scalar = (sample.x + sample.y + sample.z) / 3.f;
                    };
                    value = Float3{scalar};
                };
            }
        };
        auto checker = [&] {
            if (!textures.checkers.empty()) value = checker_color(textures, a, uv, footprint_u, footprint_v);
        };
        dispatch(
            op, [] {}, dispatch_case(unsigned(TextureOperation::Constant), constant),
            dispatch_case(unsigned(TextureOperation::Image), image),
            dispatch_case(unsigned(TextureOperation::Checker), checker),
            dispatch_case(unsigned(TextureOperation::Scale), [&] { value = values.read(a) * values.read(b); }),
            dispatch_case(unsigned(TextureOperation::Add), [&] { value = values.read(a) + values.read(b); }),
            dispatch_case(unsigned(TextureOperation::Mix),
                          [&] {
                              const auto w = values.read(instruction.third).x;
                              value = values.read(a) * (1.f - w) + values.read(b) * w;
                          }),
            dispatch_case(unsigned(TextureOperation::Power),
                          [&] {
                              const auto x = values.read(a), exponent = instruction.constant;
                              value = pow(x, exponent);
                          }),
            dispatch_case(unsigned(TextureOperation::Channel),
                          [&] {
                              const auto x = values.read(a);
                              const auto channel = meta & texture_meta_channel_mask;
                              Var v = x.x;
                              $if (channel == 1u) {
                                  v = x.y;
                              };
                              $if (channel == 2u) {
                                  v = x.z;
                              };
                              value = Float3{v};
                          }),
            dispatch_case(unsigned(TextureOperation::Linearize),
                          [&] {
                              auto decode = [](Float x) -> Float {
                                  Var<float> v;
                                  $if (x <= .04045f) {
                                      v = x / 12.92f;
                                  } $else {
                                      v = pow((x + .055f) / 1.055f, 2.4f);
                                  };
                                  return v;
                              };
                              const auto x = values.read(a);
                              value = make_float3(decode(x.x), decode(x.y), decode(x.z));
                          }),
            dispatch_case(unsigned(TextureOperation::Sqrt), [&] { value = Float3{sqrt(values.read(a).x)}; }));
        values.write(slot, value);
    };
    return values.read(program.count - 1u);
}
} // namespace sowilo::dsl
