#pragma once
#include "core/math.hpp"
#include "surface/material_graph.hpp"

namespace sowilo {
inline bool reflectance(Vec3 value) {
    return nonnegative(value) && value[0] <= 1.f && value[1] <= 1.f && value[2] <= 1.f;
}

inline double dielectric_dispersion_scale(float ior, float abbe_number) {
    constexpr double f_ratio = double(dielectric_d_line_nm) / 486.13;
    constexpr double c_ratio = double(dielectric_d_line_nm) / 656.27;
    return (double(ior) - 1.) / (double(abbe_number) * (f_ratio * f_ratio - c_ratio * c_ratio));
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
              material.kind == MaterialKind::Layered || material.kind == MaterialKind::DielectricDiffuseTransmission ||
              material.kind == MaterialKind::Principled,
          where, "unsupported material kind");
    valid(std::isfinite(material.film_ior) && material.film_ior >= 1.f, where,
          "film_ior must be finite and at least one");
    valid(std::isfinite(material.film_thickness_nm) && material.film_thickness_nm >= 0.f, where,
          "film_thickness_nm must be finite and nonnegative");
    valid(material.kind == MaterialKind::Conductor || material.film_thickness_nm == 0.f, where,
          "thin films require a conductor");
    for (const auto &slab : material.slabs) {
        valid(std::isfinite(slab.thickness) && slab.thickness >= 0.f, where,
              "slab thickness must be finite and nonnegative");
        valid(reflectance(slab.albedo), where, "slab albedo must be finite and in [0,1]");
        valid(std::isfinite(slab.g) && std::abs(slab.g) <= 1.f, where, "slab phase g must be in [-1,1]");
    }
    const bool conductor = material.kind == MaterialKind::Conductor;
    if (material.kind == MaterialKind::Principled) {
        valid(material.remap_roughness, where, "principled uses perceptual roughness");
        valid(std::isfinite(material.ior) && material.ior >= 1.f, where, "principled IOR must be at least one");
        for (std::size_t i = 0; i < principled_scalar_names.size(); ++i) {
            const float value = material.principled.*principled_scalar_members[i];
            valid(std::isfinite(value) && value >= 0.f && value <= (i == 8 ? 2.f : 1.f),
                  where + "/" + principled_scalar_names[i], "principled parameter outside its range");
        }
        valid(material.principled.thin ||
                  (material.principled.diffuse_transmission == 0.f && material.principled.flatness == 0.f &&
                   !material.principled_textures[8] && !material.principled_textures[9]),
              where, "diffuse transmission and flatness require a thin principled surface");
    } else {
        for (const auto &ref : material.principled_textures)
            valid(!ref, where, "principled textures require a principled material");
    }
    const bool thin = material.kind == MaterialKind::ThinDielectric;
    const bool glass_diffuse = material.kind == MaterialKind::DielectricDiffuseTransmission;
    const bool dielectric = material.kind == MaterialKind::Dielectric || thin || glass_diffuse;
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
    const bool uses_reflectance = material.kind == MaterialKind::Matte || material.kind == MaterialKind::Plastic ||
                                  diffuse_transmission || material.kind == MaterialKind::CoatedDiffuse ||
                                  (coated_conductor && material.conductor_reflectance);
    auto validate_curve = [&](const SpectralCurve &curve, const char *parameter) {
        try {
            validate_spectral_curve(curve);
        } catch (const std::invalid_argument &error) {
            throw std::invalid_argument(where + "/" + parameter + ": " + error.what());
        }
    };
    if (material.color_spectrum) {
        const auto *parameter = coated_conductor ? "reflectance" : "color";
        valid(uses_reflectance && !material.color_texture, where,
              "color or reflectance spectrum requires a reflectance parameter without a texture");
        validate_curve(*material.color_spectrum, parameter);
        valid(spectral_curve_maximum(*material.color_spectrum) <= 1.f, where, "reflectance spectrum must be in [0,1]");
    }
    if (material.transmittance_spectrum) {
        valid((diffuse_transmission || glass_diffuse) && !material.transmittance_texture, where,
              "transmittance spectrum requires diffuse transmission without a transmittance texture");
        validate_curve(*material.transmittance_spectrum, "transmittance");
        valid(spectral_curve_maximum(*material.transmittance_spectrum) <= 1.f, where,
              "transmittance spectrum must be in [0,1]");
    }
    if (material.eta_spectrum || material.k_spectrum) {
        valid(metal && !material.conductor_reflectance && material.eta_spectrum && material.k_spectrum, where,
              "conductor eta and k spectra must be supplied together, without reflectance");
        for (const auto *curve : {&*material.eta_spectrum, &*material.k_spectrum}) {
            const bool eta = curve == &*material.eta_spectrum;
            validate_curve(*curve, eta ? "eta" : "k");
            valid(curve->knots.front()[0] == spectral_lambda_min_nm && curve->knots.back()[0] == spectral_lambda_max_nm,
                  where, "conductor eta and k spectra must cover the visible wavelength range");
            if (eta)
                for (const auto &knot : curve->knots)
                    valid(knot[1] > 0.f, where, "conductor eta spectrum must be positive");
        }
    }
    if (material.abbe_number) {
        const auto abbe = *material.abbe_number;
        valid(material.kind == MaterialKind::Dielectric && std::isfinite(abbe) && abbe > 0.f &&
                  std::isfinite(material.ior) && material.ior > 1.f,
              where, "dispersion requires an ordinary dielectric with ior > 1 and a positive finite abbe_number");
        const auto dispersion = float(dielectric_dispersion_scale(material.ior, abbe));
        auto index = [&](float wavelength) {
            const float ratio = dielectric_d_line_nm / wavelength;
            return material.ior + dispersion * (ratio * ratio - 1.f);
        };
        const auto blue = index(spectral_lambda_min_nm);
        valid(dispersion > 0.f && index(spectral_lambda_max_nm) > 1.f && std::isfinite(blue * blue), where,
              "dispersive IOR must stay above 1 and in the finite Snell range across visible wavelengths");
    }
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
    valid(diffuse_transmission || glass_diffuse || !material.transmittance_texture, where,
          "transmittance requires diffuse transmission");
    if (diffuse_transmission || glass_diffuse) {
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
    valid(!material.bump_object_space || material.bump_texture.has_value(), where, "object bump space requires bump_texture");
}

inline void validate_reflectance(Vec3 value, const std::string &where) {
    if (!reflectance(value)) throw std::invalid_argument(where + " must be in [0,1]");
}
} // namespace sowilo
