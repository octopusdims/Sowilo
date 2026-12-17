#include "scene/scene.hpp"
#include "renderer/resources.hpp"
#include "camera/perspective.hpp"
#include "scene/resources.hpp"

namespace sowilo {
RenderResources prepare_render_resources(const runes::Device &device, const HostScene &host,
                                         const RenderSettings &settings, const PreparationObserver &observer,
                                         StartupMetrics *metrics) {
    PreparationPhase phase{observer, "prepare_render_resources"};
    RenderResources result;
    const auto camera_data = perspective_data(host.camera);
    result.camera = check_runes(device.create_immutable_buffer<runes::float4>(std::span{camera_data}));
    result.camera_settings = host.camera;
    result.thin_lens = host.camera.lens_radius > 0.f;
    result.film = prepare_film_response(host.film);
    result.filter = prepare_filter(device, host.film.filter);
    if (host.camera.medium_index) result.camera_medium = *host.camera.medium_index + 1u;
    auto scene = prepare_scene_resources(device, host, (settings.aovs & aov_bit(Aov::Shadow)) != 0, metrics,
                                         settings.color_mode);
    static_cast<SceneResources &>(result) = std::move(scene.resources);
    if (settings.color_mode == ColorMode::Spectral) {
        result.spectral = prepare_spectral_resources(device);
        if (metrics) {
            constexpr auto resolution = spectral_rgb_table_resolution;
            metrics->count("spectral_rgb_table_bytes",
                           3ull * resolution * resolution * resolution * sizeof(runes::float3) +
                               resolution * sizeof(float));
        }
    }
    StartupTimer lighting{metrics, "sampler_prepare"};
    result.light_sampler = prepare_light_sampler(device, scene.light_selection_input, settings.light_sampler);

    if (settings.integrator == IntegratorKind::Sppm) {
        result.scene_lower = scene.light_selection_input.scene_lower;
        result.scene_upper = scene.light_selection_input.scene_upper;
        result.emission_sampler =
            settings.light_sampler == LightSamplerKind::Power
                ? result.light_sampler
                : prepare_light_sampler(device, scene.light_selection_input, LightSamplerKind::Power);
    }
    result.sampler = prepare_sampler(device, settings.sampler, settings.seed);
    return result;
}

} // namespace sowilo
