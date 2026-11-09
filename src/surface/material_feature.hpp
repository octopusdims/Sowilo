#pragma once

#include <cstdint>
#include <initializer_list>

namespace sowilo {

// These capabilities govern optional resources, derivative reconstruction or
// random-number consumption. Material dispatch uses the immutable kind table.
enum class MaterialFeature : std::uint32_t {
    CoatedDiffuse = 1u << 3,
    TextureGraph = 1u << 6,
    Cutouts = 1u << 7,
    SurfaceMapping = 1u << 8,
    DiffuseTransmission = 1u << 9,
    CoatedConductor = 1u << 10,
    LayerScattering = 1u << 11,
    Anisotropic = 1u << 13,
    Layered = 1u << 14,
};
[[nodiscard]] inline constexpr std::uint32_t mask_of(std::initializer_list<MaterialFeature> features) noexcept {
    std::uint32_t mask = 0;
    for (const auto feature : features) mask |= static_cast<std::uint32_t>(feature);
    return mask;
}
[[nodiscard]] inline constexpr bool has_feature(std::uint32_t mask, MaterialFeature feature) noexcept {
    return (mask & static_cast<std::uint32_t>(feature)) != 0;
}

} // namespace sowilo
