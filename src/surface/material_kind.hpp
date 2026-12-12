#pragma once

#include <cstdint>

namespace sowilo {

enum class MaterialKind {
    Matte,
    Plastic,
    Conductor,
    Dielectric,
    CoatedDiffuse,
    DiffuseTransmission,
    CoatedConductor,
    Interface,
    ThinDielectric,
    Mix,
    Layered,
    DielectricDiffuseTransmission,
    Principled
};

constexpr std::uint32_t material_tag(MaterialKind kind) { return static_cast<std::uint32_t>(kind); }

} // namespace sowilo
