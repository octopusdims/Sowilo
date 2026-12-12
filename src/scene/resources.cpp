#include "core/math.hpp"
#include "scene/build_lights.hpp"
#include "scene/build_materials.hpp"
#include "scene/resources.hpp"
#include "scene/scene.hpp"
#include "scene/spectral_validation.hpp"
#include "geometry/boundary.hpp"
#include "geometry/bounds.hpp"
#include "medium/spectral_validation.hpp"
#include "scene/region.hpp"
#include <set>
#include <stdexcept>

namespace sowilo {
namespace {
Volume prepare_boundary_volume(const HostScene &host, std::uint32_t id, bool spectral) {
    if (id >= host.media.size()) throw std::invalid_argument("boundary/camera medium index out of range");
    Volume region{.name = host.media[id].name,
                  .medium_index = id,
                  .boundary_medium = true};
    bool found = false;
    for (const auto &binding : host.boundary_regions)
        if (binding.medium_index == id) {
            if (found) throw std::invalid_argument("duplicate boundary medium placement");
            found = true;
            region.object_to_world = binding.object_to_world;
        }
    const auto &medium = host.media[id];
    const bool thermal_source = medium.temperature_grid && medium.emission_scale > 0.f &&
                                (spectral ? spectral_absorption_upper(medium) > 0. : medium_absorbs(medium));
    if (medium.kind == MediumKind::Homogeneous && (medium_has_ordinary_emission(medium) || thermal_source)) {
        Bounds proposal;
        bool bounded = false;
        const auto world_to_local = inverse_affine(region.object_to_world);
        for (const auto &instance : host.instances)
            if (instance.medium_interface &&
                (instance.medium_interface->interior == id || instance.medium_interface->exterior == id)) {
                const auto &mesh = host.meshes.at(instance.mesh_index);
                if (mesh.vertices.empty()) continue;
                const auto bounds = mesh_bounds(mesh).transformed(world_to_local * instance.object_to_world);
                proposal.extend(bounds.lower);
                proposal.extend(bounds.upper);
                bounded = true;
            }
        if (bounded) region.bounds = {proposal.lower, proposal.upper};
    }
    return region;
}
}

PreparedSceneResources prepare_scene_resources(const runes::Device &device, const HostScene &host,
                                               bool shadow_boundaries, StartupMetrics *metrics, ColorMode mode) {
    const bool spectral = mode == ColorMode::Spectral;
    if (mode == ColorMode::Rgb)
        validate_rgb_scene_color_mode(host);
    else if (!spectral)
        throw std::invalid_argument("invalid color mode");
    PreparedSceneResources prepared;
    auto &result = prepared.resources;
    auto &lights = prepared.light_selection_input;
    result.materials = upload_scene_materials(device, host, metrics, spectral);
    {
        auto regions = host.volumes;
        std::set<std::uint32_t> boundary_media;
        if (host.camera.medium_index) {
            if (*host.camera.medium_index >= host.media.size())
                throw std::invalid_argument("camera medium index out of range");
            boundary_media.insert(*host.camera.medium_index);
        }
        for (const auto &instance : host.instances)
            if (instance.medium_interface) {
                boundary_media.insert(instance.medium_interface->interior);
                boundary_media.insert(instance.medium_interface->exterior);
            }
        boundary_media.erase(~0u);
        for (const auto id : boundary_media) regions.push_back(prepare_boundary_volume(host, id, spectral));
        if (!regions.empty()) result.volumes = upload_compact_volumes(device, host.media, regions, metrics, mode);
    }
    StartupTimer lighting{metrics, "lighting_prepare"};
    const auto environment =
        host.environment ? make_environment_distribution(*host.environment) : EnvironmentDistribution{};
    lights = make_scene_light_set(host, environment);
    result.lights = upload_light_set(device, lights, environment);
    if (host.camera_environment)
        result.lights.camera_environment = upload_camera_environment(device, *host.camera_environment);
    if (shadow_boundaries && !host.instances.empty())
        result.boundaries = check_runes(device.create_buffer<std::uint32_t>(boundary_masks(host.meshes)));
    return prepared;
}
} // namespace sowilo
