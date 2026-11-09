#pragma once
#include "surface/material.hpp"
#include <limits>

namespace sowilo {
struct MaterialGraph {
    unsigned depth{}, mix_depth{};
    // Zero denotes an opaque closure. Otherwise this is eta_below/eta_above.
    std::vector<float> transmission_eta;
    std::vector<bool> delta, continuous;
};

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
            state[v.id] = 1;
            const auto where = "material '" + m.name + "': ";
            if (m.kind == MaterialKind::Mix && (!std::isfinite(m.mix_amount) || m.mix_amount < 0 || m.mix_amount > 1))
                throw std::invalid_argument(where + "mix amount must be in [0,1]");
            if (m.kind == MaterialKind::Layered && (m.interfaces.empty() || m.slabs.size() != m.interfaces.size() - 1))
                throw std::invalid_argument(where + "layered requires N interfaces and N-1 slabs (N >= 1)");
            if (v.child < children(m)) {
                const auto child = child_at(m, v.child++);
                if (child >= materials.size())
                    throw std::invalid_argument(where + "material reference is out of range");
                if (materials[child].kind == MaterialKind::Interface || materials[child].alpha_texture)
                    throw std::invalid_argument(
                        where + "children cannot have interface or cutout coverage; put alpha on the root");
                if (state[child] == 1) throw std::invalid_argument(where + "cycle in material graph");
                if (state[child] == 0) todo.push_back({child, 0});
                continue;
            }
            double eta = 0.;
            bool delta = false;
            bool continuous = m.kind == MaterialKind::Matte || m.kind == MaterialKind::Plastic ||
                              m.kind == MaterialKind::DiffuseTransmission;
            if (m.kind == MaterialKind::Dielectric) {
                eta = m.ior;
                continuous = m.ior != 1.f &&
                             (m.roughness > 0.f || m.roughness_texture || m.u_roughness.value_or(0.f) > 0.f ||
                              m.v_roughness.value_or(0.f) > 0.f || m.u_roughness_texture || m.v_roughness_texture);
                delta = m.ior == 1.f || m.roughness == 0.f || m.roughness_texture.has_value() || m.u_roughness == 0.f ||
                        m.v_roughness == 0.f || m.u_roughness_texture.has_value() || m.v_roughness_texture.has_value();
            } else if (m.kind == MaterialKind::ThinDielectric) {
                eta = 1.f;
                delta = true;
            } else if (m.kind == MaterialKind::DiffuseTransmission) {
                eta = 1.f;
            } else if (m.kind == MaterialKind::Conductor) {
                continuous = m.roughness > 0.f || m.roughness_texture || m.u_roughness.value_or(0.f) > 0.f ||
                             m.v_roughness.value_or(0.f) > 0.f || m.u_roughness_texture || m.v_roughness_texture;
                delta = m.roughness == 0.f || m.roughness_texture.has_value() || m.u_roughness == 0.f ||
                        m.v_roughness == 0.f || m.u_roughness_texture.has_value() || m.v_roughness_texture.has_value();
            } else if (m.kind == MaterialKind::CoatedDiffuse || m.kind == MaterialKind::CoatedConductor) {
                delta = m.ior == 1.f || m.roughness == 0.f || m.roughness_texture.has_value();
                depth[v.id] = 1;
                continuous = true;
            } else if (m.kind == MaterialKind::Mix || m.kind == MaterialKind::Layered) {
                if (m.kind == MaterialKind::Layered) eta = 1.f;
                for (std::size_t i = 0; i < children(m); ++i) {
                    const auto child = child_at(m, i);
                    depth[v.id] = std::max(depth[v.id], depth[child] + 1);
                    if (m.kind == MaterialKind::Mix) mix_depth[v.id] = std::max(mix_depth[v.id], mix_depth[child] + 1);
                    delta = delta || result.delta[child];
                    continuous = continuous || result.continuous[child];
                    const auto e = result.transmission_eta[child];
                    if (m.kind == MaterialKind::Layered)
                        eta *= e;
                    else if (e != 0.f) {
                        if (eta != 0.f && std::abs(eta - e) > 1e-5 * std::max(eta, double(e)))
                            throw std::invalid_argument(where +
                                                        "transmitting mix branches require matching IOR ratios");
                        eta = e;
                    }
                }
            }
            if (!std::isfinite(eta) || eta < 0. || eta > std::numeric_limits<float>::max() ||
                (eta > 0. && static_cast<float>(eta) == 0.f))
                throw std::invalid_argument(where + "layered IOR product is not representable");
            result.transmission_eta[v.id] = static_cast<float>(eta);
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

inline void validate_layered_boundary(const std::vector<Material> &materials, std::uint32_t id, float ratio) {
    const auto kind = materials.at(id).kind;
    if (kind != MaterialKind::Layered && kind != MaterialKind::Mix) return;
    const auto eta = inspect_material_graph(materials).transmission_eta.at(id);
    if (eta != 0.f && std::abs(eta - ratio) > 1e-5f * std::max(eta, ratio))
        throw std::invalid_argument("layered endpoint IOR ratio does not match interior/exterior media");
}
} // namespace sowilo
