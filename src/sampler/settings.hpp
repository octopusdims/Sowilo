#pragma once
#include "core/choice.hpp"
#include <string_view>

namespace sowilo {
enum class SamplerKind { Independent, Sobol };
enum class LightSamplerKind { Uniform, Power, Bvh };

inline constexpr std::array sampler_choices{Choice{"independent", SamplerKind::Independent},
                                            Choice{"sobol", SamplerKind::Sobol}};
inline constexpr std::array light_sampler_choices{Choice{"power", LightSamplerKind::Power},
                                                  Choice{"uniform", LightSamplerKind::Uniform},
                                                  Choice{"bvh", LightSamplerKind::Bvh}};

inline constexpr std::string_view sampler_name(SamplerKind kind) {
    return choice_name(kind, sampler_choices, "independent");
}
inline constexpr std::string_view light_sampler_name(LightSamplerKind kind) {
    return choice_name(kind, light_sampler_choices, "power");
}
} // namespace sowilo
