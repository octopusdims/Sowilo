#pragma once
#include "surface/material.hpp"
#include <limits>

namespace sowilo {
struct MaterialGraph {
    unsigned depth{}, mix_depth{};
    // Null denotes varying ratios, zero denotes opacity, and a positive value is eta_below/eta_above.
    std::vector<std::optional<float>> transmission_eta;
    std::vector<bool> delta, continuous;
};

constexpr bool is_layered_or_mix(MaterialKind kind) {
    return kind == MaterialKind::Layered || kind == MaterialKind::Mix;
}

inline bool matching_ior_ratios(double a, double b) { return std::abs(a - b) / std::max(a, b) <= 1e-5; }

inline void validate_dispersive_boundary(const Material &material) {
    if (material.abbe_number)
        throw std::invalid_argument("material '" + material.name + "': dispersion cannot define a medium boundary");
}

inline MaterialGraph inspect_material_graph(const std::vector<Material> &materials) {
    MaterialGraph result;
    result.transmission_eta.resize(materials.size());
    result.delta.resize(materials.size());
    result.continuous.resize(materials.size());
    std::vector<unsigned> state(materials.size()), depth(materials.size()), mix_depth(materials.size());
    struct Visit {
        std::uint32_t id;
        std::size_t child;
    };
    std::vector<Visit> todo;
    auto children = [](const Material &m) -> std::size_t {
        return m.kind == MaterialKind::Mix ? 2 : m.kind == MaterialKind::Layered ? m.interfaces.size() : 0;
    };
    auto child_at = [](const Material &m, std::size_t i) {
        return m.kind == MaterialKind::Mix ? (i == 0 ? m.first_material : m.second_material) : m.interfaces[i];
    };
    for (std::size_t root = 0; root < materials.size(); ++root) {
        if (state[root] == 2) continue;
        todo.push_back({static_cast<std::uint32_t>(root), 0});
        while (!todo.empty()) {
            auto &v = todo.back();
            const auto &m = materials[v.id];
            const auto fail = [&](const char *message) {
                throw std::invalid_argument("material '" + m.name + "': " + message);
            };
            if (v.child == 0) {
                state[v.id] = 1;
                if (m.kind == MaterialKind::Mix &&
                    (!std::isfinite(m.mix_amount) || m.mix_amount < 0 || m.mix_amount > 1))
                    fail("mix amount must be in [0,1]");
                if (m.kind == MaterialKind::Layered &&
                    (m.interfaces.empty() || m.slabs.size() != m.interfaces.size() - 1))
                    fail("layered requires N interfaces and N-1 slabs (N >= 1)");
            }
            if (v.child < children(m)) {
                const auto child = child_at(m, v.child++);
                if (child >= materials.size()) fail("material reference is out of range");
                if (materials[child].kind == MaterialKind::Interface || materials[child].alpha_texture)
                    fail("children cannot have interface or cutout coverage; put alpha on the root");
                if (materials[child].abbe_number) fail("dispersive dielectrics cannot be children of Mix or Layered");
                if (state[child] == 1) fail("cycle in material graph");
                if (state[child] == 0) todo.push_back({child, 0});
                continue;
            }
            double eta = 0.;
            bool varying_eta = false;
            bool delta = false;
            bool continuous = m.kind == MaterialKind::Matte || m.kind == MaterialKind::Plastic ||
                              m.kind == MaterialKind::DiffuseTransmission;
            const bool glass_diffuse = m.kind == MaterialKind::DielectricDiffuseTransmission;
            if (m.kind == MaterialKind::Dielectric || m.kind == MaterialKind::Conductor || glass_diffuse) {
                if (m.kind != MaterialKind::Conductor) eta = m.ior;
                const bool index_matched = eta == 1.;
                continuous = glass_diffuse || (!index_matched &&
                             (m.roughness > 0.f || m.roughness_texture || m.u_roughness.value_or(0.f) > 0.f ||
                              m.v_roughness.value_or(0.f) > 0.f || m.u_roughness_texture || m.v_roughness_texture));
                delta = index_matched || m.roughness == 0.f || m.roughness_texture.has_value() ||
                        m.u_roughness == 0.f || m.v_roughness == 0.f || m.u_roughness_texture.has_value() ||
                        m.v_roughness_texture.has_value();
            } else if (m.kind == MaterialKind::Principled) {
                continuous = true;
                const bool transmission = m.principled.specular_transmission > 0.f || m.principled_textures[7] ||
                                          m.principled.diffuse_transmission > 0.f || m.principled_textures[8];
                if (transmission) eta = m.principled.thin ? 1.f : m.ior;
                delta = m.roughness == 0.f || m.roughness_texture.has_value() || (transmission && m.ior == 1.f);
            } else if (m.kind == MaterialKind::ThinDielectric) {
                eta = 1.f;
                delta = true;
            } else if (m.kind == MaterialKind::DiffuseTransmission) {
                eta = 1.f;
            } else if (m.kind == MaterialKind::CoatedDiffuse || m.kind == MaterialKind::CoatedConductor) {
                delta = m.ior == 1.f || m.roughness == 0.f || m.roughness_texture.has_value();
                depth[v.id] = 1;
                continuous = true;
            } else if (is_layered_or_mix(m.kind)) {
                const bool layered = m.kind == MaterialKind::Layered;
                if (layered) eta = 1.;
                for (std::size_t i = 0; i < children(m); ++i) {
                    const auto child = child_at(m, i);
                    depth[v.id] = std::max(depth[v.id], depth[child] + 1);
                    delta = delta || result.delta[child];
                    continuous = continuous || result.continuous[child];
                    if (layered) {
                        const auto child_eta = result.transmission_eta[child];
                        if (!child_eta) fail("layered interfaces require a single transmission IOR ratio");
                        eta *= *child_eta;
                    } else {
                        mix_depth[v.id] = std::max(mix_depth[v.id], mix_depth[child] + 1);
                    }
                }
                if (!layered) {
                    const auto a = m.mix_texture || m.mix_amount < 1.f ? result.transmission_eta[m.first_material]
                                                                       : std::optional{0.f};
                    const auto b = m.mix_texture || m.mix_amount > 0.f ? result.transmission_eta[m.second_material]
                                                                       : std::optional{0.f};
                    varying_eta = !a || !b || (*a != 0.f && *b != 0.f && !matching_ior_ratios(*a, *b));
                    if (!varying_eta) eta = *b == 0.f ? *a : *b;
                }
            }
            if (!std::isfinite(eta) || eta < 0. || eta > std::numeric_limits<float>::max() ||
                (eta > 0. && static_cast<float>(eta) == 0.f))
                fail("layered IOR product is not representable");
            if (!varying_eta) result.transmission_eta[v.id] = static_cast<float>(eta);
            result.delta[v.id] = delta;
            for (const auto &slab : m.slabs) continuous = continuous || (slab.thickness > 0.f && positive(slab.albedo));
            result.continuous[v.id] = continuous;
            result.depth = std::max(result.depth, depth[v.id]);
            result.mix_depth = std::max(result.mix_depth, mix_depth[v.id]);
            state[v.id] = 2;
            todo.pop_back();
        }
    }
    return result;
}

inline void validate_layered_boundary(const MaterialGraph &graph, std::uint32_t id, float ratio) {
    const auto eta = graph.transmission_eta[id];
    if (!eta) throw std::invalid_argument("medium boundary requires a single transmission IOR ratio");
    if (*eta != 0.f && !matching_ior_ratios(*eta, ratio))
        throw std::invalid_argument("layered endpoint IOR ratio does not match interior/exterior media");
}
} // namespace sowilo
