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

const SpectralCurve blue_band{{{435, 0}, {455, 1}, {475, 0}}};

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
    host.emitters.push_back(AreaEmitter{.name = "blue band", .radiance_spectrum = blue_band});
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
                                        .intensity_spectrum = blue_band});
    settings.depth = 1;
    check_mean(render(), band_reference(.5 / std::numbers::pi), "narrow-band analytic NEE");
    host.lights.clear();
    for (const auto projection : {EnvironmentProjection::LatLong, EnvironmentProjection::EqualArea}) {
        host.environment = white_environment(projection);
        check_mean(render(), {1., 1., 1.}, "constant D65 Lambert environment MIS");
    }
}

void orthographic(HostScene &host) {
    host.camera.kind = CameraKind::Orthographic;
    host.camera.orthographic_scale = .001f;
}

void check_volume_primary(const runes::Device &device) {
    HostScene host;
    host.camera.target = {0, 0, 1};
    orthographic(host);
    host.media.push_back({.kind = MediumKind::Homogeneous, .sigma_a = {.25f, .25f, .25f},
                          .emission_spectrum = blue_band});
    host.volumes.push_back({.bounds = {{-1, -1, 1}, {1, 1, 2}}});
    const GeometryResources geometry{};
    for (const auto sampler : {SamplerKind::Independent, SamplerKind::Sobol}) {
        const RenderSettings settings{.seed = 53, .depth = 0, .sampler = sampler, .color_mode = ColorMode::Spectral};
        const auto resources = prepare_render_resources(device, host, settings);
        PathRenderer whole{device, geometry, resources, 8, 8, settings};
        PathRenderer split{device, geometry, resources, 8, 8, settings};
        (void)whole.render_batch(96);
        (void)split.render_batch(37);
        (void)split.render_batch(59);
        whole.validate();
        split.validate();
        same_sums(whole.film(), split.film());
        check_mean(whole.film(), band_reference(-std::expm1(-.25) / .25), "camera-ray narrow-band volume emission");
    }
}

Film render_native_volume(const runes::Device &device, const HostScene &host, unsigned depth) {
    const RenderSettings settings{.seed = 37, .depth = depth, .sampler = SamplerKind::Sobol,
                                  .color_mode = ColorMode::Spectral};
    const auto geometry = upload_scene(device, host);
    const auto resources = prepare_render_resources(device, host, settings);
    PathRenderer renderer{device, geometry, resources, 12, 12, settings};
    (void)renderer.render_batch(256);
    renderer.validate();
    return renderer.film();
}

void check_volume_boundary(const runes::Device &device) {
    HostScene host;
    host.camera.position = {0, 0, 1};
    host.camera.target = {0, 0, 2};
    host.camera.medium_index = 0u;
    orthographic(host);
    const SpectralCurve boundary_absorption{{{435, .25f}, {475, .25f}}};
    host.media.push_back({.kind = MediumKind::Homogeneous, .sigma_a_spectrum = boundary_absorption});
    host.media.push_back({.kind = MediumKind::Homogeneous, .sigma_a = {.4f, .4f, .4f}});
    host.volumes.push_back({.medium_index = 1, .bounds = {{-2, -2, 2}, {2, 2, 4}}});
    host.materials.push_back({.kind = MaterialKind::Interface});
    host.materials.push_back({.kind = MaterialKind::Matte});
    host.meshes.push_back(make_box_mesh({-4, -4, 0}, {4, 4, 3}));
    host.meshes.push_back(make_quad_mesh({-5, -5, 5}, {-5, 5, 5}, {5, 5, 5}, {5, -5, 5}));
    host.instances.push_back({.reverse_orientation = true, .medium_interface = MediumInterface{0u, ~0u}});
    host.instances.push_back({.mesh_index = 1, .material_index = 1, .emitter_index = 0u});
    host.emitters.push_back({.name = "blue band", .radiance_spectrum = blue_band});
    check_mean(render_native_volume(device, host, 0), band_reference(std::exp(-2. * .25 - 2. * .4)),
               "camera inside a boundary medium overlapping an additive medium");
}

void check_volume_surface_mis(const runes::Device &device) {
    auto host = plane();
    orthographic(host);
    host.media.push_back({.kind = MediumKind::Homogeneous, .emission_spectrum = blue_band});
    host.volumes.push_back({.bounds = {{-2, -2, 3}, {2, 2, 4}}});

    // Lambert response integrated over the volume from the receiver at the origin.
    constexpr unsigned bins = 48;
    constexpr double dx = 4. / bins, dz = 1. / bins;
    double irradiance = 0.;
    for (unsigned z = 0; z < bins; ++z)
        for (unsigned y = 0; y < bins; ++y)
            for (unsigned x = 0; x < bins; ++x) {
                const double px = -2. + (x + .5) * dx, py = -2. + (y + .5) * dx;
                const double pz = 3. + (z + .5) * dz;
                const double r2 = px * px + py * py + pz * pz;
                irradiance += dx * dx * dz * pz / (r2 * std::sqrt(r2));
            }
    check_mean(render_native_volume(device, host, 1), band_reference(.5 * irradiance / std::numbers::pi),
               "volume emission MIS at a Lambert surface");

    const SpectralCurve shadow_absorption{{{435, .4f}, {475, .4f}}};
    host.media[0] = {.kind = MediumKind::Homogeneous, .sigma_a_spectrum = shadow_absorption};
    host.lights.push_back({.kind = AnalyticLightKind::Directional, .direction = {0, 0, -1},
                           .intensity_spectrum = blue_band});
    check_mean(render_native_volume(device, host, 1), band_reference(.5 * std::exp(-.4) / std::numbers::pi),
               "narrow-band analytic light through a spectral shadow slab");
}

void check_volume_phase_mis(const runes::Device &device) {
    HostScene host;
    host.camera.target = {0, 0, -1};
    orthographic(host);
    host.media.push_back({.kind = MediumKind::Homogeneous, .sigma_a = {.4f, .4f, .4f},
                          .sigma_s = {.7f, .7f, .7f}});
    host.media.push_back({.kind = MediumKind::Homogeneous, .emission_spectrum = blue_band});
    host.volumes.push_back({.bounds = {{-3, -3, -2}, {3, 3, -1}}});
    host.volumes.push_back({.medium_index = 1, .bounds = {{-1, -1, 1}, {1, 1, 2}}});

    // Integrate over primary scatter depth and emitting volume. The segment to
    // the source exits the scattering slab through its front face at z = -1.
    constexpr unsigned bins = 28;
    constexpr double dx = 2. / bins, dz = 1. / bins;
    double single_scatter = 0.;
    for (unsigned d = 0; d < bins; ++d)
        for (unsigned z = 0; z < bins; ++z)
            for (unsigned y = 0; y < bins; ++y)
                for (unsigned x = 0; x < bins; ++x) {
                    const double depth = 1. + (d + .5) * dz;
                    const double px = -1. + (x + .5) * dx, py = -1. + (y + .5) * dx;
                    const double delta_z = depth + 1. + (z + .5) * dz;
                    const double r2 = px * px + py * py + delta_z * delta_z;
                    const double slab_distance = (depth - 1.) * (1. + std::sqrt(r2) / delta_z);
                    single_scatter += dx * dx * dz * dz * .7 * std::exp(-1.1 * slab_distance) /
                                      (4. * std::numbers::pi * r2);
                }
    check_mean(render_native_volume(device, host, 1), band_reference(single_scatter),
               "volume emission MIS at an isotropic scattering event");
}
} // namespace

int main(int argc, char **argv) {
    try {
        const std::string_view backend = argc > 1 ? argv[1] : "interpreter";
        const auto device = sowilo::test::device(backend);
        check_batching(device);
        check_volume_primary(device);
        if (backend != "interpreter") {
            check_native(device);
            check_volume_boundary(device);
            check_volume_surface_mis(device);
            check_volume_phase_mis(device);
        }
        return 0;
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
