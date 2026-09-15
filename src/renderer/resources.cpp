#include "renderer/resources.hpp"
#include "camera/perspective.hpp"

namespace sowilo {

RenderResources prepare_render_resources(const runes::Device &device, const HostScene &host,
    const RenderSettings &settings) {
    RenderResources result;
    const auto camera_data = perspective_data(host.camera);
    result.camera = check_gpu(device.create_buffer<runes::float4>(std::span{camera_data}));
    result.materials = upload_materials(device, host);
    const auto environment = host.environment ? make_environment_distribution(*host.environment) : EnvironmentDistribution{};
    const auto lights = make_light_set(host, environment);
    result.lights = upload_light_set(device, lights, environment);
    result.light_sampler = prepare_light_sampler(device, lights, settings.light_sampler);
    result.sampler = prepare_sampler(device, settings.sampler, settings.seed);
    return result;
}

} // namespace sowilo
