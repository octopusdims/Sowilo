#include "manifold_test_scene.hpp"
namespace {
using namespace sowilo::test::manifold_fixture;
Vec3 render(Device &device, const HostScene &host, bool sms, unsigned spp) {
    const auto scene = upload_scene(device, host);
    const RenderSettings settings{
        .seed = 71531, .depth = 2, .mnee = sms, .manifold_method = ManifoldMethod::Sms, .sms_trial_batch = 8u};
    const auto resources = prepare_render_resources(device, host, settings);
    MegaPathIntegrator integrator(device, scene, resources, 8, 8, settings);
    (void)integrator.render_batch(spp);
    check(integrator.numerical_failure_pixels() == 0u, "endpoint render has no numerical failures");
    const auto film = integrator.film();
    Vec3 sum{};
    for (std::size_t i = 0; i < film.sums().size(); ++i) sum = sum + film.average(i);
    return sum / static_cast<float>(film.sums().size());
}
HostScene analytic(AnalyticLightKind kind) {
    auto host = two_mirrors();
    host.instances.pop_back();
    host.emitters.clear();
    host.lights.push_back({.name = "analytic",
                           .kind = kind,
                           .position = {0, 0, 2},
                           .direction = kind == AnalyticLightKind::Directional ? Vec3{-1, 0, -1} : Vec3{0, 0, -1},
                           .intensity = emission,
                           .inner_angle = 30.f,
                           .outer_angle = 60.f});
    return host;
}
Vec3 expected(AnalyticLightKind kind) {
    const auto ci = 1. / std::sqrt(2.);
    std::array<double, 3> integral{};
    for (unsigned c = 0; c < 3; ++c) {
        if (kind == AnalyticLightKind::Directional)
            integral[c] = ci * fresnel(ci, c);
        else {
            const auto t = (ci - .5) / (std::sqrt(3.) / 2. - .5);
            const auto falloff = kind == AnalyticLightKind::Spot ? std::pow(t, 4.) : 1.;
            integral[c] = .25 + 2. * ci / 8. * fresnel(ci, c) * falloff;
        }
    }
    return radiance(integral);
}
} // namespace
int main(int argc, char **argv) {
    try {
        auto device = sowilo::test::device(argc > 1 ? argv[1] : "vulkan");
        for (const auto kind : {AnalyticLightKind::Point, AnalyticLightKind::Spot, AnalyticLightKind::Directional}) {
            const auto value = render(device, analytic(kind), true, 128u), reference = expected(kind);
            std::cout << "endpoint=" << unsigned(kind) << " mean=" << value.x << ',' << value.y << ',' << value.z
                      << " reference=" << reference.x << ',' << reference.y << ',' << reference.z << std::endl;
            radiance_near(value, reference, "analytic endpoint with mirror caustic", .07);
        }
        auto absorbing = analytic(AnalyticLightKind::Point);
        absorbing.media.push_back(
            {.name = "absorbing medium", .kind = MediumKind::Homogeneous, .sigma_a = {.1f, .2f, .3f}});
        absorbing.camera.medium_index = 0u;
        std::array<double, 3> attenuated{};
        for (unsigned c = 0; c < 3; ++c) {
            const auto sigma = .1 * (c + 1u), ci = 1. / std::sqrt(2.);
            attenuated[c] =
                (.25 * std::exp(-2. * sigma) + 2. * ci / 8. * fresnel(ci, c) * std::exp(-std::sqrt(8.) * sigma)) *
                std::exp(-.2 * sigma);
        }
        radiance_near(render(device, absorbing, true, 128u), radiance(attenuated),
                      "SMS point paths preserve Beer attenuation and reflected medium", .07);
        auto host = analytic(AnalyticLightKind::Point);
        host.lights.clear();
        host.environment = Environment{.image = ImageRgb{1, 1, {emission}}};
        const auto pt = render(device, host, false, 4096u), sms = render(device, host, true, 256u);
        std::cout << "environment SMS=" << sms.x << ',' << sms.y << ',' << sms.z << " PT=" << pt.x << ',' << pt.y << ','
                  << pt.z << std::endl;
        radiance_near(sms, pt, "environment complementary path allocation", .05);
        std::cout << "SMS endpoint tests passed\n";
        return 0;
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
