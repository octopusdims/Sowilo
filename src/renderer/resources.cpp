#include "renderer/resources.hpp"
#include "camera/perspective.hpp"
#include "geometry/boundary.hpp"
#include "geometry/bounds.hpp"
#include "renderer/volume_direct_strategy.hpp"
#include "volume/guide_domain.hpp"
#include <set>

namespace sowilo {

RenderResources prepare_render_resources(const runes::Device &device, const HostScene &host,
                                         const RenderSettings &settings, const PreparationObserver &observer,
                                         StartupMetrics *metrics) {
    PreparationPhase phase{observer, "prepare_render_resources"};
    validate_volume_direct_sampling(settings);
    validate_volume_direction_guide(settings.volume_direction_guide);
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
    for (auto id : boundary_media) {
        if (id >= host.media.size()) throw std::invalid_argument("boundary/camera medium index out of range");
        Volume region{.name = host.media[id].name,
                      .medium_index = id,
                      .object_to_world = host.media[id].object_to_world,
                      .boundary_medium = true};
        const auto &medium = host.media[id];
        bool absorbing = std::max({medium.sigma_a.x, medium.sigma_a.y, medium.sigma_a.z}) > 0.f;
        if (medium.material) {
            absorbing = false;
            if (medium.material->albedo) {
                const auto st = material_extinction_upper(*medium.material), a = medium.material->albedo->lower;
                // Determine support before multiplying coefficients. A tiny
                // per-unit absorption can remain nonzero after density scaling.
                absorbing = (st.x > 0.f && a.x < 1.f) || (st.y > 0.f && a.y < 1.f) || (st.z > 0.f && a.z < 1.f);
            }
        }
        const bool thermal_source = medium.temperature_grid && medium.emission_scale > 0.f && absorbing;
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
        regions.push_back(region);
    }
    if (!regions.empty())
        result.volumes = upload_compact_volumes(device, host.media, regions, metrics, settings.volume_control);
    StartupTimer lighting{metrics, "lighting_and_sampler_prepare"};
    const auto environment =
        host.environment ? make_environment_distribution(*host.environment) : EnvironmentDistribution{};
    const auto lights = make_light_set(host, environment);
    const auto decision = choose_volume_direct_sampling(settings.volume_direct_sampling, host, lights, regions);
    result.volume_direct_sampling = decision.effective;
    result.volume_direct_sampling_reason = decision.reason;
    result.volume_optical_depth_bound = decision.optical_depth_bound;
    if (settings.volume_direction_guide == VolumeDirectionGuideKind::LightingCache) {
        StartupTimer cache{metrics, "volume_direction_guide_prepare"};
        if (const auto domain = volume_guide_domain(host.media, regions))
            result.volume_direction_guide =
                upload_direction_guide(device, make_direction_guide(lights, environment, *domain));
        if (metrics) {
            metrics->count("volume_direction_guide_enabled", result.volume_direction_guide.enabled ? 1u : 0u);
            metrics->count("volume_direction_guide_bytes", result.volume_direction_guide.upload_bytes);
            if (result.volume_direction_guide.enabled) {
                metrics->count("volume_resource_count", 1u);
                metrics->count("volume_gpu_bytes", result.volume_direction_guide.upload_bytes);
            }
        }
    }
    result.volume_fluence = prepare_volume_fluence(lights);
    result.lights = upload_light_set(device, lights, environment);
    result.light_sampler = prepare_light_sampler(device, lights, settings.light_sampler);
    if (settings.mnee)
        result.manifold_seeds = prepare_manifold_seeds(device, host, settings.manifold_seed_points,
                                                       settings.manifold_method == ManifoldMethod::Sms);
    result.sampler = prepare_sampler(device, settings.sampler, settings.seed);
    if ((settings.aovs & aov_bit(Aov::Shadow)) && !host.instances.empty())
        result.boundaries = check_gpu(device.create_buffer<std::uint32_t>(boundary_masks(host.meshes)));
    return result;
}

} // namespace sowilo
