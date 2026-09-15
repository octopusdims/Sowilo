#pragma once
#include <cstdint>
#include <string_view>

namespace sowilo {
enum class SamplerKind { Independent, Sobol };
enum class LightSamplerKind { Uniform, Power, Bvh };
inline constexpr std::string_view sampler_name(SamplerKind kind) { return kind == SamplerKind::Sobol ? "sobol" : "independent"; }
inline constexpr std::string_view light_sampler_name(LightSamplerKind kind) {
    return kind == LightSamplerKind::Uniform ? "uniform" : kind == LightSamplerKind::Bvh ? "bvh" : "power";
}
struct RenderSettings {
    std::uint64_t seed{};
    std::uint32_t depth{4};
    SamplerKind sampler{SamplerKind::Independent};
    LightSamplerKind light_sampler{LightSamplerKind::Power};
};
} // namespace sowilo
