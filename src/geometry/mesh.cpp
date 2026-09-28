#include "geometry/mesh.hpp"
#include "core/error.hpp"

#include <limits>

namespace sowilo {
namespace {
[[noreturn]] void fail(const std::string &where, const std::string &message) {
    throw SceneError(where + ": " + message);
}
std::uint32_t index(std::size_t size, const std::string &where) {
    if (size >= std::numeric_limits<std::uint32_t>::max()) fail(where, "too many records for uint32 indices");
    return static_cast<std::uint32_t>(size);
}
void quad(Mesh &mesh, Vec3 a, Vec3 b, Vec3 c, Vec3 d, const std::string &where) {
    const Vec3 raw_normal = cross(b - a, c - a);
    const Vec3 other_normal = cross(c - a, d - a);
    const float size = length(raw_normal), other_size = length(other_normal);
    if (!(size > 0.f) || !(other_size > 0.f) || !std::isfinite(size) || !std::isfinite(other_size))
        fail(where, "quad is degenerate or exceeds finite geometry range");
    const Vec3 normal = raw_normal / size;
    if (dot(normal, other_normal / other_size) < .99999f) fail(where, "quad must be planar and consistently wound");
    const std::uint32_t base = index(mesh.vertices.size(), where);
    // Generated quad/box triangles have no explicit source normals or UVs.
    // Preserve that contract: the renderer derives geometric normals and sees zero UVs.
    mesh.vertices.insert(
        mesh.vertices.end(),
        {{a, {}, {}, false, false}, {b, {}, {}, false, false}, {c, {}, {}, false, false}, {d, {}, {}, false, false}});
    mesh.triangles.push_back({base, base + 1, base + 2});
    mesh.triangles.push_back({base, base + 2, base + 3});
}
void box(Mesh &mesh, Vec3 lo, Vec3 hi, const std::string &where) {
    if (!(lo.x < hi.x && lo.y < hi.y && lo.z < hi.z)) fail(where, "box min must be smaller than max on every axis");
    const Vec3 p000{lo.x, lo.y, lo.z}, p001{lo.x, lo.y, hi.z}, p010{lo.x, hi.y, lo.z}, p011{lo.x, hi.y, hi.z};
    const Vec3 p100{hi.x, lo.y, lo.z}, p101{hi.x, lo.y, hi.z}, p110{hi.x, hi.y, lo.z}, p111{hi.x, hi.y, hi.z};
    quad(mesh, p000, p100, p110, p010, where);
    quad(mesh, p101, p001, p011, p111, where);
    quad(mesh, p001, p000, p010, p011, where);
    quad(mesh, p100, p101, p111, p110, where);
    quad(mesh, p010, p110, p111, p011, where);
    quad(mesh, p001, p101, p100, p000, where);
}

} // namespace

Mesh make_quad_mesh(Vec3 a, Vec3 b, Vec3 c, Vec3 d) {
    Mesh mesh;
    quad(mesh, a, b, c, d, "quad");
    return mesh;
}

Mesh make_box_mesh(Vec3 minimum, Vec3 maximum) {
    Mesh mesh;
    box(mesh, minimum, maximum, "box");
    return mesh;
}

} // namespace sowilo
