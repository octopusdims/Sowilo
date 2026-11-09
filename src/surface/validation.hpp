#pragma once
#include "core/math.hpp"
#include "surface/material_graph.hpp"

namespace sowilo {
inline bool reflectance(Vec3 value) {
    return nonnegative(value) && value[0] <= 1.f && value[1] <= 1.f && value[2] <= 1.f;
}

inline void validate_material(const Material &material) {
    auto valid = [](bool condition, const std::string &where, const char *message) {
        if (!condition) throw std::invalid_argument(where + ": " + message);
    };
    const auto where = "material '" + material.name + "'";
    valid(material.kind == MaterialKind::Matte || material.kind == MaterialKind::Plastic ||
              material.kind == MaterialKind::Conductor || material.kind == MaterialKind::Dielectric ||
              material.kind == MaterialKind::CoatedDiffuse || material.kind == MaterialKind::DiffuseTransmission ||
              material.kind == MaterialKind::CoatedConductor || material.kind == MaterialKind::Interface ||
              material.kind == MaterialKind::ThinDielectric || material.kind == MaterialKind::Mix ||
              material.kind == MaterialKind::Layered,
          where, "unsupported material kind");
    for (const auto &slab : material.slabs) {
        valid(std::isfinite(slab.thickness) && slab.thickness >= 0.f, where,
              "slab thickness must be finite and nonnegative");
        valid(reflectance(slab.albedo), where, "slab albedo must be finite and in [0,1]");
        valid(std::isfinite(slab.g) && std::abs(slab.g) <= 1.f, where, "slab phase g must be in [-1,1]");
    }
    const bool conductor = material.kind == MaterialKind::Conductor;
    const bool thin = material.kind == MaterialKind::ThinDielectric;
    const bool dielectric = material.kind == MaterialKind::Dielectric || thin;
    const bool anisotropic =
        material.u_roughness || material.v_roughness || material.u_roughness_texture || material.v_roughness_texture;
    valid(!anisotropic || material.kind == MaterialKind::Plastic || material.kind == MaterialKind::Conductor ||
              material.kind == MaterialKind::Dielectric,
          where, "axis roughness requires plastic, conductor or dielectric");
    for (auto value : {material.u_roughness, material.v_roughness})
        valid(!value || (std::isfinite(*value) && *value >= 0 && *value <= 1), where,
              "axis roughness must be in [0,1]");
    const bool coated_conductor = material.kind == MaterialKind::CoatedConductor;
    const bool metal = conductor || coated_conductor;
    const bool coated = material.kind == MaterialKind::CoatedDiffuse || coated_conductor;
    const bool diffuse_transmission = material.kind == MaterialKind::DiffuseTransmission;
    valid(std::isfinite(material.roughness) && material.roughness >= 0.f && material.roughness <= 1.f, where,
          "roughness must be finite and in [0,1]");
    valid(coated_conductor || !material.conductor_reflectance, where,
          "reflectance parameter requires coated conductor");
    if (coated) {
        valid(reflectance(material.layer_albedo), where, "layer albedo must be finite and in [0,1]");
        valid(std::isfinite(material.phase_g) && std::abs(material.phase_g) <= 1.f, where, "phase g must be in [-1,1]");
        valid(std::isfinite(material.ior) && material.ior > 0.f, where, "IOR must be finite and positive");
        valid(std::isfinite(material.thickness) && material.thickness >= 0.f, where,
              "thickness must be finite and nonnegative");
    }
    if (coated_conductor) {
        valid(std::isfinite(material.substrate_roughness) && material.substrate_roughness > 0.f &&
                  material.substrate_roughness <= 1.f,
              where, "coated conductor requires a rough substrate in (0,1]");
        valid(!material.conductor_reflectance || reflectance(material.color), where,
              "conductor reflectance must stay in [0,1]");
    }
    valid(diffuse_transmission || !material.transmittance_texture, where,
          "transmittance requires diffuse transmission");
    if (diffuse_transmission) {
        valid(reflectance(material.transmittance), where, "transmittance must be finite and in [0,1]");
        valid(std::isfinite(material.diffuse_scale) && material.diffuse_scale >= 0.f, where,
              "diffuse scale must be finite and nonnegative");
    }
    if (metal) {
        valid(finite(material.eta) && material.eta[0] > 0.f && material.eta[1] > 0.f && material.eta[2] > 0.f, where,
              "conductor eta must be finite and positive");
        valid(nonnegative(material.k), where, "conductor k must be finite and nonnegative");
        valid(material.conductor_reflectance || !material.color_texture, where,
              "conductor color textures are unsupported");
    } else if (dielectric) {
        valid(std::isfinite(material.ior) && material.ior > 0.f, where, "IOR must be finite and positive");
        valid(!material.color_texture, where, "dielectric color textures are unsupported");
    } else {
        valid(reflectance(material.color), where, "color must be finite reflectance in [0,1]");
        valid(nonnegative(material.absorption), where, "absorption must be finite and nonnegative");
        valid(std::isfinite(material.ior) && material.ior > 0.f, where, "IOR must be finite and positive");
        valid(std::isfinite(material.thickness) && material.thickness >= 0.f, where,
              "thickness must be finite and nonnegative");
    }
    valid(!(material.normal_texture && material.bump_texture), where, "choose either normal_texture or bump_texture");
}

inline void validate_reflectance(Vec3 value, const std::string &where) {
    if (!reflectance(value)) throw std::invalid_argument(where + " must be in [0,1]");
}
} // namespace sowilo
