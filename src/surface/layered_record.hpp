#pragma once
#include "surface/scattering_types.hpp"

namespace sowilo {
enum class LayerNodeKind : std::uint32_t { Leaf, Mix, Stack };
enum class LayerLeafRole : std::uint32_t { Material, CoatTop, CoatBottom };
inline constexpr std::uint32_t layer_mirrored = 1u;
inline constexpr std::uint32_t layer_has_delta = 2u;
inline constexpr std::uint32_t layer_has_continuous = 4u;
inline constexpr std::uint32_t layer_substrate_reflectance = 8u;

// Graph nodes refer to ordinary material parameters. Synthetic coat leaves
// reuse the original texture bindings without duplicating texture programs.
struct LayerNode {
    std::uint32_t source{}, kind{}, offset{}, count{}, slab_offset{};
    std::uint32_t role{}, flags{};
    float substrate_alpha{};
};
struct LayerMedium {
    float thickness{};
    runes::float3 albedo{};
    float g{};
};
// Private storage is sized from the validated acyclic graph, not path length.
// Repeated internal reflections reuse the same frames.
struct LayerFrame {
    std::uint32_t node_index{}, index{}, flip{};
    float probability{1.f};
    Surface surface{};
    runes::float3 plane{};
};
} // namespace sowilo

RUNES_STRUCT(sowilo::LayerNode, source, kind, offset, count, slab_offset, role, flags, substrate_alpha);
RUNES_STRUCT(sowilo::LayerMedium, thickness, albedo, g);
RUNES_STRUCT(sowilo::LayerFrame, node_index, index, flip, probability, surface, plane);
