#include "renderer/programs.hpp"
#include "scene/upload_geometry.hpp"

namespace sowilo {
void RenderBindings::geometry(const GeometryResources &g) {
    resources(g.accel, g.positions, g.normals, g.uvs, g.triangles, g.source_face_ids,
              g.curve_controls, g.curve_normals, g.curve_spans, g.instance_curve_offsets,
              g.transforms, g.inverses, g.traversal_error, g.instance_offsets,
              g.instance_materials, g.instance_flags, g.instance_light_links, g.instance_media, g.velocities);
    specialize(g.has_medium_interfaces, g.has_camera_invisible, g.triangle_count != 0, g.moving.size());
    for (const auto &instance : g.moving) {
        resources(instance.accel);
        specialize(instance.index, instance.velocity[0], instance.velocity[1], instance.velocity[2]);
    }
}
} // namespace sowilo
