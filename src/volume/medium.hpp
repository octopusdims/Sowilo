#pragma once
#include "volume/bounds.hpp"
#include "volume/field.hpp"
#include <cstdint>
#include <memory>
#include <string>

namespace sowilo {
struct DensityGrid;

enum class MediumKind { Vacuum, Homogeneous, Grid };
// Physical material parameters are independent of density assets and region
// placement. Extinction remains constant in this first material model; albedo
// and HG asymmetry can be independent spatial fields.
struct MediumMaterial {
    std::string name;
    Vec3 extinction{}; // inverse world metres, per unit density
    VolumeFieldRef albedo = field_constant(Vec3{1, 1, 1});
    VolumeFieldRef anisotropy = field_constant(0.f);
};
struct Medium {
    std::string name;
    MediumKind kind = MediumKind::Vacuum;
    Vec3 sigma_a{}, sigma_s{}; // inverse world metres, never scaled with the region
    float g{}, density_scale = 1.f;
    std::shared_ptr<const DensityGrid> grid;
    float ior = 1.f;
    // Boundary-bound grid fields have a scene-space transform, independent of
    // the mesh delimiting the medium. Independent volumes retain their own TRS.
    Mat4 object_to_world{};
    Vec3 emission{}; // Emission coefficient per world metre (per unit density for grids).
    std::shared_ptr<const DensityGrid> emission_grid; // Optional independent scalar modulation.
    std::shared_ptr<const DensityGrid> temperature_grid;
    float temperature_scale = 1.f, temperature_offset{}, emission_scale = 1.f;
    // A null material is the exact legacy coefficient specialization. Keeping
    // sigma_a/sigma_s intact avoids a round trip through extinction and albedo.
    std::shared_ptr<const MediumMaterial> material;
};
inline bool valid_phase_asymmetry(float g) { return std::isfinite(g) && std::abs(g) < 1.f; }
inline bool finite_extinction(const Medium &medium) {
    return finite(medium.material ? medium.material->extinction : medium.sigma_a + medium.sigma_s);
}

struct MediumInterface {
    std::uint32_t interior = ~0u, exterior = ~0u; // ~0u denotes vacuum.
};
struct Volume {
    std::string name;
    std::uint32_t medium_index{};
    // Local homogeneous bounds. For a boundary medium, a finite box is only a
    // light-sampling proposal; physical support is determined by mesh crossings.
    VolumeBounds bounds;
    Mat4 object_to_world{};
    bool boundary_medium{}; // Active only while the ray carries medium_index.
};
} // namespace sowilo
