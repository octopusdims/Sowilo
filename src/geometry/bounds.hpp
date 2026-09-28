#pragma once
#include "geometry/mesh.hpp"
#include <algorithm>
#include <limits>

namespace sowilo {
struct Bounds {
    Vec3 lower{INFINITY, INFINITY, INFINITY}, upper{-INFINITY, -INFINITY, -INFINITY};
    void extend(Vec3 p) {
        if (!finite(p)) throw std::invalid_argument("bounds require finite positions");
        lower = {std::min(lower.x, p.x), std::min(lower.y, p.y), std::min(lower.z, p.z)};
        upper = {std::max(upper.x, p.x), std::max(upper.y, p.y), std::max(upper.z, p.z)};
    }
    [[nodiscard]] Bounds transformed(const Mat4 &m) const {
        Bounds result;
        for (unsigned i = 0; i < 8; ++i)
            result.extend(
                transform_point(m, {i & 1 ? upper.x : lower.x, i & 2 ? upper.y : lower.y, i & 4 ? upper.z : lower.z}));
        return result;
    }
};
inline Bounds mesh_bounds(const Mesh &mesh) {
    Bounds result;
    for (const auto &v : mesh.vertices) result.extend(v.position);
    return result;
}
} // namespace sowilo
