#pragma once
#include "assets/mesh.hpp"

namespace sowilo {
[[nodiscard]] Mesh make_quad_mesh(Vec3 a, Vec3 b, Vec3 c, Vec3 d);
[[nodiscard]] Mesh make_box_mesh(Vec3 minimum, Vec3 maximum);

} // namespace sowilo
