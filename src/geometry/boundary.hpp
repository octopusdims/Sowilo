#pragma once
#include "assets/mesh.hpp"
#include <array>
#include <cstdint>
#include <map>
#include <span>
#include <utility>
#include <vector>

namespace sowilo {
// Weld equal positions for topology only: UV/normal seams are not open edges.
inline std::vector<std::uint32_t> boundary_masks(std::span<const Mesh> meshes) {
    std::vector<std::uint32_t> result;
    for (const auto &mesh : meshes) {
        using Point = std::array<float, 3>;
        using Edge = std::pair<Point, Point>;
        auto edge = [&](unsigned a, unsigned b) {
            const auto p = mesh.vertices[a].position, q = mesh.vertices[b].position;
            Point first{p[0], p[1], p[2]}, second{q[0], q[1], q[2]};
            if (second < first) std::swap(first, second);
            return Edge{first, second};
        };
        std::map<Edge, unsigned> counts;
        for (const auto &t : mesh.triangles)
            for (unsigned e = 0; e < 3; ++e) ++counts[edge(t[e], t[(e + 1) % 3])];
        for (const auto &t : mesh.triangles) {
            std::uint32_t mask = 0;
            for (unsigned e = 0; e < 3; ++e)
                if (counts.at(edge(t[e], t[(e + 1) % 3])) == 1) mask |= 1u << e;
            result.push_back(mask);
        }
    }
    return result;
}
} // namespace sowilo
