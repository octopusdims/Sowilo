#pragma once
#include "core/choice.hpp"
namespace sowilo {
enum class SamplerKind { Independent, Sobol };
inline constexpr std::array sampler_choices{Choice{"independent", SamplerKind::Independent},
                                            Choice{"sobol", SamplerKind::Sobol}};
inline constexpr std::string_view sampler_name(SamplerKind kind) {
    return choice_name(kind, sampler_choices, "independent");
}
} // namespace sowilo
