#pragma once
#include "core/choice.hpp"
namespace sowilo {
enum class LightSamplerKind { Uniform, Power, Bvh };
inline constexpr std::array light_sampler_choices{Choice{"power", LightSamplerKind::Power},
    Choice{"uniform", LightSamplerKind::Uniform}, Choice{"bvh", LightSamplerKind::Bvh}};
inline constexpr std::string_view light_sampler_name(LightSamplerKind kind) {
    return choice_name(kind, light_sampler_choices, "power");
}
} // namespace sowilo
