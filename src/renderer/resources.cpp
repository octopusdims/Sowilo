#include "renderer/resources.hpp"
#include "camera/perspective.hpp"
#include "geometry/boundary.hpp"
#include "geometry/bounds.hpp"
#include "volume/region.hpp"
#include <algorithm>
#include <set>

namespace sowilo {
namespace {
Volume prepare_boundary_volume(const HostScene &host, std::uint32_t id) {
    if (id >= host.media.size()) throw std::invalid_argument("boundary/camera medium index out of range");
    Volume region{.name = host.media[id].name,
                  .medium_index = id,
                  .object_to_world = host.media[id].object_to_world,
                  .boundary_medium = true};
    const auto &medium = host.media[id];
    const bool thermal_source = medium.temperature_grid && medium.emission_scale > 0.f && medium_absorbs(medium);
    if (medium.kind == MediumKind::Homogeneous &&
        (std::max({medium.emission.x, medium.emission.y, medium.emission.z}) > 0.f || thermal_source)) {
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

RenderResources prepare_render_resources(const runes::Device &device, const HostScene &host,
                                         const RenderSettings &settings, const PreparationObserver &observer,
                                         StartupMetrics *metrics) {
    PreparationPhase phase{observer, "prepare_render_resources"};
    validate_volume_direct_sampling(settings);
    RenderResources result;
    const auto camera_data = perspective_data(host.camera);
    result.camera = check_gpu(device.create_buffer<runes::float4>(std::span{camera_data}));
    result.camera_settings = host.camera;
    result.thin_lens = host.camera.lens_radius > 0.f;
    result.film = prepare_film_response(host.film);
    result.filter = prepare_filter(device, host.film.filter);
    result.materials = upload_materials(device, host, metrics);
    auto regions = host.volumes;
    std::set<std::uint32_t> boundary_media;
    if (host.camera.medium_index) {
        if (*host.camera.medium_index >= host.media.size())
            throw std::invalid_argument("camera medium index out of range");
        result.camera_medium = *host.camera.medium_index + 1u;
        boundary_media.insert(*host.camera.medium_index);
    }
    for (const auto &instance : host.instances)
        if (instance.medium_interface) {
            boundary_media.insert(instance.medium_interface->interior);
            boundary_media.insert(instance.medium_interface->exterior);
        }
    boundary_media.erase(~0u);
    for (const auto id : boundary_media) regions.push_back(prepare_boundary_volume(host, id));
    if (!regions.empty())
        result.volumes = upload_compact_volumes(device, host.media, regions, metrics, settings.volume_control);
    StartupTimer lighting{metrics, "lighting_and_sampler_prepare"};
    const auto environment =
        host.environment ? make_environment_distribution(*host.environment) : EnvironmentDistribution{};
    const auto lights = make_light_set(host, environment);
    result.lights = upload_light_set(device, lights, environment);
    result.light_sampler = prepare_light_sampler(device, lights, settings.light_sampler);

    result.sampler = prepare_sampler(device, settings.sampler, settings.seed);
    if ((settings.aovs & aov_bit(Aov::Shadow)) && !host.instances.empty())
        result.boundaries = check_gpu(device.create_buffer<std::uint32_t>(boundary_masks(host.meshes)));
    return result;
}

} // namespace sowilo
