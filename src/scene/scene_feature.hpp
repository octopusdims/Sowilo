#pragma once

#include <cstdint>
#include <initializer_list>

namespace sowilo {

// Scene-wide feature bits gate kernel code paths. The mask is a host constant
// captured by value into the kernel, so plain C++ branches on it specialize at
// record time and scenes without a feature keep their exact previous codegen.
enum class SceneFeature : std::uint32_t {
    Plastic = 1u << 0,
    Conductor = 1u << 1,
    Dielectric = 1u << 2,
    CoatedDiffuse = 1u << 3,
    Checkers = 1u << 4,
    Images = 1u << 5,
    TextureGraph = 1u << 6,
    Cutouts = 1u << 7,
    SurfaceMapping = 1u << 8,
    DiffuseTransmission = 1u << 9,
    CoatedConductor = 1u << 10,
    LayerScattering = 1u << 11,
    Interface = 1u << 12,
    Anisotropic = 1u << 13,
    ThinDielectric = 1u << 14,
    Mix = 1u << 15,
};
[[nodiscard]] inline constexpr std::uint32_t mask_of(std::initializer_list<SceneFeature> features) noexcept {
    std::uint32_t mask = 0;
    for (const auto feature : features) mask |= static_cast<std::uint32_t>(feature);
    return mask;
}
[[nodiscard]] inline constexpr bool has_feature(std::uint32_t mask, SceneFeature feature) noexcept {
    return (mask & static_cast<std::uint32_t>(feature)) != 0;
}

} // namespace sowilo
