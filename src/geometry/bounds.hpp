#pragma once
#include "assets/mesh.hpp"
#include <stdexcept>

namespace sowilo {
struct Bounds {
    Vec3 lower{INFINITY, INFINITY, INFINITY}, upper{-INFINITY, -INFINITY, -INFINITY};
    void extend(Vec3 p) {
        if (!finite(p)) throw std::invalid_argument("bounds require finite positions");
        lower = min(lower, p);
        upper = max(upper, p);
    }
    [[nodiscard]] Bounds transformed(const Mat4 &m) const {
        Bounds result;
        for (unsigned i = 0; i < 8; ++i)
            result.extend(
                transform_point(m, {i & 1 ? upper[0] : lower[0], i & 2 ? upper[1] : lower[1], i & 4 ? upper[2] : lower[2]}));
        return result;
    }
};
inline Bounds mesh_bounds(const Mesh &mesh) {
    Bounds result;
    for (const auto &v : mesh.vertices) result.extend(v.position);
    for (const auto &control : mesh.curve_controls) {
        const Vec3 position{control[0], control[1], control[2]};
        const Vec3 radius{control[3], control[3], control[3]};
        result.extend(position - radius);
        result.extend(position + radius);
    }
    return result;
}
} // namespace sowilo
