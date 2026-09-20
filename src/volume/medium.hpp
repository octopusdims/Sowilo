#pragma once
#include "volume/density_grid.hpp"

namespace sowilo {
enum class MediumKind { Vacuum, Homogeneous, Grid };
struct Medium {
    std::string name;
    MediumKind kind = MediumKind::Vacuum;
    Vec3 sigma_a{}, sigma_s{}; // inverse world metres, never scaled with the region
    float g{}, density_scale = 1.f;
    std::shared_ptr<const DensityGrid> grid;
};
struct Volume {
    std::string name;
    std::uint32_t medium_index{};
    VolumeBounds bounds; // local coordinates for homogeneous regions
    Mat4 object_to_world{};
};
} // namespace sowilo
