#include "geometry/mesh.hpp"
#include "integrator/light_sampling.hpp"
#include "renderer/path_renderer.hpp"
#include "renderer/resources.hpp"
#include "scene/scene.hpp"
#include "test_device.hpp"
#include <bit>
#include <iostream>
#include <numbers>

namespace {
using namespace sowilo;
using Triple = std::array<double, 3>;

void require(bool ok, const char *message) {
    if (!ok) throw std::runtime_error(message);
}

HostScene plane() {
    HostScene host;
    host.camera = {{0, 0, 2}, {0, 0, 0}, {0, 1, 0}, 10.f};
    host.meshes.push_back(make_quad_mesh({-10, -10, 0}, {10, -10, 0}, {10, 10, 0}, {-10, 10, 0}));
    host.materials.push_back(Material{.kind = MaterialKind::Matte, .color = {.5f, .5f, .5f}});
    host.instances.push_back(Instance{});
    return host;
}

Environment white_environment(EnvironmentProjection projection = EnvironmentProjection::LatLong) {
    Environment env;
    env.image = {2, 2, std::vector<Vec3>(4, {2, 2, 2})};
    env.projection = projection;
    return env;
}

// Integrate this fixture's piecewise-linear triangle against the observer using
// two-point Gaussian quadrature on each CIE interval. The band knots lie on that grid.
Triple band_reference(double scale) {
    Triple xyz{};
    double y_integral = 0.;
    for (std::size_t i = 0; i + 1 < cie.size(); ++i) {
        y_integral += 2.5 * (cie[i][1] + cie[i + 1][1]);
        for (double t : {.5 - .5 / std::sqrt(3.), .5 + .5 / std::sqrt(3.)}) {
            const double nm = 360. + 5. * (double(i) + t);
            const double band = std::max(0., 1. - std::abs(nm - 455.) / 20.);
            for (unsigned c = 0; c != 3; ++c) xyz[c] += 2.5 * band * std::lerp(cie[i][c], cie[i + 1][c], t);
        }
    }
    const auto [x, y, z] = xyz;
    return {(3.24096994 * x - 1.53738318 * y - .49861076 * z) * scale / y_integral,
            (-.96924364 * x + 1.87596750 * y + .04155506 * z) * scale / y_integral,
            (.05563008 * x - .20397696 * y + 1.05697151 * z) * scale / y_integral};
}

void check_mean(const Film &film, Triple expected, const char *name) {
    const auto size = film.sums().size();
    Triple mean{}, m2{};
    for (std::size_t i = 0; i < size; ++i) {
        const auto p = film.average(i);
        for (unsigned c = 0; c != 3; ++c) {
            const double delta = p[c] - mean[c];
            mean[c] += delta / double(i + 1);
            m2[c] += delta * (p[c] - mean[c]);
        }
    }
    std::cout << name << " mean " << mean[0] << ", " << mean[1] << ", " << mean[2] << '\n';
    for (unsigned c = 0; c != 3; ++c) {
        const double se = std::sqrt(m2[c] / double(size * (size - 1)));
        require(std::abs(mean[c] - expected[c]) <= 6. * se + 1e-4 * std::max(1., std::abs(expected[c])), name);
    }
}

void same_sums(const Film &a, const Film &b) {
    require(a.samples_per_pixel() == b.samples_per_pixel() && a.sums().size() == b.sums().size(), "film shape");
    for (std::size_t i = 0; i < a.sums().size(); ++i)
        for (unsigned c = 0; c != 3; ++c) {
            const auto bits = [](float value) { return std::bit_cast<std::uint32_t>(value); };
            require(bits(a.sums()[i][c]) == bits(b.sums()[i][c]) && bits(a.residual(i)[c]) == bits(b.residual(i)[c]),
                    "spectral batch split or AOV changed the film");
        }
}

void check_batching(const runes::Device &device) {
    auto host = plane();
    host.environment = white_environment();
    const GeometryResources geometry{};
    for (const auto sampler : {SamplerKind::Independent, SamplerKind::Sobol}) {
        RenderSettings settings{.seed = 53, .depth = 0, .sampler = sampler, .color_mode = ColorMode::Spectral};
        const auto resources = prepare_render_resources(device, host, settings);
        PathRenderer whole{device, geometry, resources, 4, 4, settings};
        settings.aovs = aov_bit(Aov::Ng);
        PathRenderer split{device, geometry, resources, 4, 4, settings};
        (void)whole.render_batch(19);
        (void)split.render_batch(7);
        (void)split.render_batch(12);
        same_sums(whole.film(), split.film());
    }
}

void check_area_sampling(const runes::Device &device, const HostScene &host, const RenderSettings &settings) {
    using namespace sowilo::dsl;
    const auto geometry = upload_geometry(device, host);
    const auto resources = prepare_render_resources(device, host, settings);
    const auto output = device.create_buffer<runes::float4>(2);
    const Kernel1D kernel = [geometry, resources](BufferWrite<runes::float4> out) {
        const auto index = dispatch_id().x;
        Var<float> nm = 455.f;
        if_(index != 0u, [&] { nm.store(500.f); });
        const SpectralContext spectral{resources.spectral, Wavelength{nm.load()}};
        Var<std::uint32_t> invalid = 0u;
        const auto position = Float3{runes::float3{0, 0, 2}};
        const auto reference = volume_light_reference(position);
        const auto light = sample_light(resources.lights, resources.light_sampler, geometry, reference, UInt{0u},
                                        Float{.25f}, Float{.25f}, Float{.5f}, invalid, nullptr, &spectral);
        const auto hit_value =
            surface_radiance(resources.lights, geometry, light.endpoint.load(), -light.wi.load(), nullptr, &spectral);
        Var<float> supported = 0.f;
        if_(light.valid.load() & light.source_support->load() & (invalid.load() == 0u), [&] { supported.store(1.f); });
        out.write(index, make_float4(extract<0>(light.radiance.load()), extract<0>(hit_value), light.pdf.value.load(),
                                     supported.load()));
    };
    const auto pipeline = test::require(device.compile(kernel, {.fast_math = false}));
    runes::CommandEncoder commands;
    test::require(commands.dispatch(pipeline(output), 2));
    test::require(test::require(device.submit(std::move(commands))).wait());
    const auto values = test::require(output.download());
    require(values[0][0] == 1.f && values[0][1] == 1.f && values[1][0] == 0.f && values[1][1] == 0.f,
            "spectral area light NEE and hit evaluation disagree");
    require(values[0][2] > 0.f && values[0][2] == values[1][2] && values[0][3] == 1.f && values[1][3] == 1.f,
            "area light proposal support depends on wavelength");
}

void check_native(const runes::Device &device) {
    auto host = plane();
    const SpectralCurve band{{{435, 0}, {455, 1}, {475, 0}}};
    host.emitters.push_back(AreaEmitter{.name = "blue band", .radiance_spectrum = band});
    host.instances.front().emitter_index = 0u;
    RenderSettings settings{.seed = 17, .depth = 0, .color_mode = ColorMode::Spectral};
    check_area_sampling(device, host, settings);
    const auto render = [&] {
        const auto geometry = upload_scene(device, host);
        const auto resources = prepare_render_resources(device, host, settings);
        PathRenderer renderer{device, geometry, resources, 16, 16, settings};
        (void)renderer.render_batch(256);
        renderer.validate();
        return renderer.film();
    };
    check_mean(render(), band_reference(1.), "narrow-band area emission");
    host.instances.front().emitter_index.reset();
    host.emitters.clear();
    host.lights.push_back(AnalyticLight{.name = "blue directional",
                                        .kind = AnalyticLightKind::Directional,
                                        .direction = {0, 0, -1},
                                        .intensity_spectrum = band});
    settings.depth = 1;
    check_mean(render(), band_reference(.5 / std::numbers::pi), "narrow-band analytic NEE");
    host.lights.clear();
    for (const auto projection : {EnvironmentProjection::LatLong, EnvironmentProjection::EqualArea}) {
        host.environment = white_environment(projection);
        check_mean(render(), {1., 1., 1.}, "constant D65 Lambert environment MIS");
    }
}
} // namespace

int main(int argc, char **argv) {
    try {
        const std::string_view backend = argc > 1 ? argv[1] : "interpreter";
        const auto device = sowilo::test::device(backend);
        check_batching(device);
        if (backend != "interpreter") check_native(device);
        return 0;
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
