#include "scene/scene.hpp"
#include "renderer/resources.hpp"
#include "camera/perspective.hpp"
#include "scene/resources.hpp"

namespace sowilo {
RenderResources prepare_render_resources(const runes::Device &device, const HostScene &host,
                                         const RenderSettings &settings, const PreparationObserver &observer,
                                         StartupMetrics *metrics) {
    PreparationPhase phase{observer, "prepare_render_resources"};
    validate_volume_direct_sampling(settings);
    RenderResources result;
    const auto camera_data = perspective_data(host.camera);
    result.camera = check_runes(device.create_immutable_buffer<runes::float4>(std::span{camera_data}));
    result.camera_settings = host.camera;
    result.thin_lens = host.camera.lens_radius > 0.f;
    result.film = prepare_film_response(host.film);
    result.filter = prepare_filter(device, host.film.filter);
    if (host.camera.medium_index) result.camera_medium = *host.camera.medium_index + 1u;
    auto scene = prepare_scene_resources(device, host, settings.volume_control,
                                         (settings.aovs & aov_bit(Aov::Shadow)) != 0, metrics);
    static_cast<SceneResources &>(result) = std::move(scene.resources);
    StartupTimer lighting{metrics, "sampler_prepare"};
    result.light_sampler = prepare_light_sampler(device, scene.light_selection_input, settings.light_sampler);

    result.sampler = prepare_sampler(device, settings.sampler, settings.seed);
    return result;
}

} // namespace sowilo
