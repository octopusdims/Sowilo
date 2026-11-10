#include "core/math.hpp"
#include "scene/build_lights.hpp"
#include "scene/scene.hpp"
#include "scene/region.hpp"
#include "light/prepare_lights.hpp"
#include "medium/spectral_validation.hpp"

namespace sowilo {
HostLightSet make_scene_light_set(const HostScene &scene, const EnvironmentDistribution &environment) {
    LightSetPreparation preparation;
    std::vector<Bounds> bounds;
    for (const auto &mesh : scene.meshes) bounds.push_back(mesh_bounds(mesh));
    for (const auto &instance : scene.instances) {
        const auto &mesh = scene.meshes.at(instance.mesh_index);
        const auto id = preparation.add_instance(mesh, bounds.at(instance.mesh_index), instance.object_to_world,
                                                instance.velocity, scene.camera.shutter_open, scene.camera.shutter_close);
        if (instance.emitter_index)
            preparation.add_area_emitter(id, mesh, instance.object_to_world, instance.velocity,
                                         scene.camera.shutter_open, scene.camera.shutter_close,
                                         scene.emitters.at(*instance.emitter_index));
    }
    for (const auto &v : scene.volumes) {
        const auto &medium = scene.media.at(v.medium_index);
        if (medium.kind == MediumKind::Vacuum) continue;
        auto include = [&](const VolumeBounds &box, const Mat4 &matrix) {
            for (unsigned c = 0; c < 8; ++c) {
                const auto p = transform_point(matrix, volume_corner(box, c));
                preparation.include_volume_corner(p);
            }
        };
        const bool emission = medium_has_ordinary_emission(medium);
        const bool extinction = medium_has_native_extinction(medium) ? native_extinction_envelope(medium) > 0.
                                                                     : maximum_extinction(medium) > 0.f;
        if ((extinction || (emission && !medium.emission_grid)) && has_volume_density(medium))
            include(volume_local_bounds(v, medium), medium.kind == MediumKind::Grid
                                                        ? v.object_to_world * medium.grid->index_to_object
                                                        : v.object_to_world);
        if (emission && medium.emission_grid && !medium.emission_grid->empty())
            include(medium.emission_grid->bounds(), v.object_to_world * medium.emission_grid->index_to_object);
    }
    return std::move(preparation).finish(scene.lights, environment);
}
} // namespace sowilo
