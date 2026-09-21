#include "renderer/resources.hpp"
#include "camera/perspective.hpp"
#include "geometry/boundary.hpp"

namespace sowilo {

RenderResources prepare_render_resources(const runes::Device &device, const HostScene &host,
    const RenderSettings &settings, const PreparationObserver &observer, StartupMetrics *metrics) {
    PreparationPhase phase{observer, "prepare_render_resources"};
    RenderResources result;
    const auto camera_data = perspective_data(host.camera);
    result.camera = check_gpu(device.create_buffer<runes::float4>(std::span{camera_data}));
    result.thin_lens = host.camera.lens_radius > 0.f;
    result.film = prepare_film_response(host.film);
    result.materials = upload_materials(device, host,metrics);
    if (!host.volumes.empty()) result.volumes = upload_volumes(device, host.media, host.volumes, metrics);
    StartupTimer lighting{metrics,"lighting_and_sampler_prepare"};
    const auto environment = host.environment ? make_environment_distribution(*host.environment) : EnvironmentDistribution{};
    const auto lights = make_light_set(host, environment);
    result.lights = upload_light_set(device, lights, environment);
    result.light_sampler = prepare_light_sampler(device, lights, settings.light_sampler);
    result.sampler = prepare_sampler(device, settings.sampler, settings.seed);
    if ((settings.aovs & aov_bit(Aov::Shadow)) && !host.instances.empty())
        result.boundaries = check_gpu(device.create_buffer<std::uint32_t>(boundary_masks(host)));
    return result;
}

} // namespace sowilo
