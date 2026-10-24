#pragma once
#include <runes/struct.hpp>
namespace sowilo {
struct MediumCell {
    std::uint32_t children{}; // Local octree index; zero denotes a leaf.
    runes::float3 extinction_upper{}, extinction_lower{}, extinction_mean{}, residual_control{};
    float density_upper{}, density_lower{}, density_mean{};
};
} // namespace sowilo
RUNES_STRUCT(sowilo::MediumCell, children, extinction_upper, extinction_lower, extinction_mean, residual_control,
             density_upper, density_lower, density_mean);
