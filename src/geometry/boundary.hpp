#pragma once
#include "scene/scene.hpp"
#include <map>

namespace sowilo {
// Weld equal positions for topology only: UV/normal seams are not open edges.
inline std::vector<std::uint32_t> boundary_masks(const HostScene &scene) {
    std::vector<std::vector<std::uint32_t>> meshes;
    for (const auto &mesh : scene.meshes) {
        using Point = std::array<float, 3>;
        using Edge = std::pair<Point, Point>;
        auto edge = [&](unsigned a, unsigned b) {
            const auto p = mesh.vertices[a].position, q = mesh.vertices[b].position;
            Point first{p.x,p.y,p.z}, second{q.x,q.y,q.z};
            if (second < first) std::swap(first, second);
            return Edge{first,second};
        };
        std::map<Edge, unsigned> counts;
        for (const auto &t : mesh.triangles) for (unsigned e = 0; e < 3; ++e) ++counts[edge(t[e],t[(e+1)%3])];
        std::vector<std::uint32_t> masks;
        for (const auto &t : mesh.triangles) {
            std::uint32_t mask = 0;
            for (unsigned e = 0; e < 3; ++e) if (counts.at(edge(t[e],t[(e+1)%3])) == 1) mask |= 1u << e;
            masks.push_back(mask);
        }
        meshes.push_back(std::move(masks));
    }
    std::vector<std::uint32_t> result;
    for (const auto &instance : scene.instances) {
        const auto &masks = meshes.at(instance.mesh_index);
        result.insert(result.end(),masks.begin(),masks.end());
    }
    return result;
}
} // namespace sowilo
