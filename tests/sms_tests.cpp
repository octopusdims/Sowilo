#include "integrator/manifold_lighting.hpp"
#include "integrator/mega_path.hpp"
#include "renderer/resources.hpp"
#include "surface/conductor.hpp"
#include "surface/dielectric.hpp"
#include "test_device.hpp"

#include <array>
#include <bit>
#include <cmath>
#include <complex>
#include <cstdint>
#include <iostream>
#include <numbers>
#include <string>
#include <vector>

namespace {
using namespace sowilo;
using namespace runes;
using sowilo::test::require;
namespace gpu = sowilo::gpu;

constexpr Vec3 albedo{.6f, .8f, 1.f}, emission{2.f, 1.f, .5f};
constexpr std::array<double, 3> metal_eta{.2, .8, 1.4}, metal_k{3.5, 2.3, 1.7};

void check(bool condition, const std::string &message) {
    if (!condition) throw std::runtime_error(message);
}

void near(double actual, double expected, const std::string &message, double tolerance) {
    check(std::isfinite(actual) && std::abs(actual - expected) <= tolerance * std::abs(expected),
          message + ": actual=" + std::to_string(actual) + ", expected=" + std::to_string(expected));
}

void radiance_near(Vec3 actual, Vec3 expected, const std::string &message, double tolerance) {
    near(actual.x, expected.x, message + "/red", tolerance);
    near(actual.y, expected.y, message + "/green", tolerance);
    near(actual.z, expected.z, message + "/blue", tolerance);
}

HostScene two_mirrors() {
    HostScene host;
    host.camera = {{0, 0, .2f}, {0, 0, 0}, {0, 1, 0}};
    host.camera.kind = CameraKind::Orthographic;
    host.camera.orthographic_scale = 1e-4f;
    host.materials.push_back({.name = "metal",
                              .kind = MaterialKind::Conductor,
                              .eta = {.2f, .8f, 1.4f},
                              .k = {3.5f, 2.3f, 1.7f},
                              .roughness = 0.f});
    host.materials.push_back({.name = "receiver", .kind = MaterialKind::Matte, .color = albedo});
    host.materials.push_back({.name = "black", .kind = MaterialKind::Matte, .color = {}});
    host.meshes.push_back(make_quad_mesh({-1, -1, .1f}, {-1, 1, .1f}, {-1, 1, 1.9f}, {-1, -1, 1.9f}));
    host.meshes.push_back(make_quad_mesh({1, 1, .1f}, {1, -1, .1f}, {1, -1, 1.9f}, {1, 1, 1.9f}));
    host.instances.push_back({.name = "left mirror"});
    host.instances.push_back({.name = "right mirror", .mesh_index = 1u});
    host.meshes.push_back(make_quad_mesh({-2, -2, 0}, {2, -2, 0}, {2, 2, 0}, {-2, 2, 0}));
    host.instances.push_back({.name = "receiver", .mesh_index = 2u, .material_index = 1u});
    host.meshes.push_back(make_quad_mesh({-.2f, -.2f, 2}, {-.2f, .2f, 2}, {.2f, .2f, 2}, {.2f, -.2f, 2}));
    host.emitters.push_back({"area", emission, false});
    host.instances.push_back({.name = "area", .mesh_index = 3u, .material_index = 2u, .emitter_index = 0u});
    return host;
}

// Independent complex-amplitude Fresnel equations, with no renderer BSDF calls.
double fresnel(double cosine, unsigned channel) {
    const std::complex<double> n{metal_eta[channel], metal_k[channel]};
    const auto ct = std::sqrt(1. - (1. - cosine * cosine) / (n * n));
    const auto rs = (cosine - n * ct) / (cosine + n * ct);
    const auto rp = (n * cosine - ct) / (n * cosine + ct);
    return .5 * (std::norm(rs) + std::norm(rp));
}

std::array<double, 3> mirror_integrand(double x, double y, bool glass = false) {
    std::array<double, 3> result{};
    for (double plane : {-1., 1.}) {
        // Unfold the reflection: the source's virtual image lies behind x=plane.
        const double image_x = 2. * plane - x;
        const double distance2 = image_x * image_x + y * y + 4.;
        const double distance = std::sqrt(distance2), t = plane / image_x;
        check(t > 0. && t < 1. && std::abs(t * y) < 1. && 2. * t > .1 && 2. * t < 1.9,
              "analytic reflected ray lies inside its finite mirror patch");
        const double receiver_cosine = 2. / distance;
        const double area_geometry = 2. / (distance2 * distance);
        for (unsigned channel = 0; channel < 3; ++channel) {
            const double ci = std::abs(image_x) / distance;
            const double ct = std::sqrt(1. - (1. - ci * ci) / 2.25);
            const double rs = (ci - 1.5 * ct) / (ci + 1.5 * ct);
            const double rp = (1.5 * ci - ct) / (1.5 * ci + ct);
            const double reflectance = glass ? .5 * (rs * rs + rp * rp) : fresnel(ci, channel);
            result[channel] += receiver_cosine * area_geometry * reflectance;
        }
    }
    return result;
}

Vec3 radiance(const std::array<double, 3> &integral) {
    return {static_cast<float>(integral[0] * albedo.x * emission.x / std::numbers::pi),
            static_cast<float>(integral[1] * albedo.y * emission.y / std::numbers::pi),
            static_cast<float>(integral[2] * albedo.z * emission.z / std::numbers::pi)};
}

Vec3 quadrature() {
    constexpr unsigned resolution = 192;
    std::array<double, 3> integral{};
    for (unsigned y = 0; y < resolution; ++y)
        for (unsigned x = 0; x < resolution; ++x) {
            const double u = -.2 + .4 * (x + .5) / resolution, v = -.2 + .4 * (y + .5) / resolution;
            const auto reflected = mirror_integrand(u, v);
            const double direct = 4. / std::pow(u * u + v * v + 4., 2);
            for (unsigned channel = 0; channel < 3; ++channel) integral[channel] += direct + reflected[channel];
        }
    for (auto &value : integral) value *= .16 / (resolution * resolution);
    return radiance(integral);
}

std::vector<Vec3> render(Device &device, const HostScene &host, unsigned trials, unsigned spp) {
    const auto scene = upload_scene(device, host);
    const RenderSettings settings{
        .seed = 92717, .depth = 2, .mnee = true, .manifold_method = ManifoldMethod::Sms, .sms_trial_batch = trials};
    const auto resources = prepare_render_resources(device, host, settings);
    MegaPathIntegrator integrator(device, scene, resources, 8, 8, settings);
    integrator.submit_batch(1u);
    check(integrator.completed_spp() == 0u, "pending samples remain unpublished");
    check(integrator.cancel_pending_batch(), "SMS batch cancellation drains one dispatch");
    check(integrator.completed_spp() == 0u, "cancellation does not publish the candidate film");
    const auto stats = integrator.render_batch(spp);
    check(integrator.completed_spp() == spp, "all samples complete after queue drain");
    check(integrator.numerical_failure_pixels() == 0u, "SMS render has no numerical failure");
    const auto queue = integrator.sms_statistics();
    check(queue.dispatches > 2u && queue.inverse_jobs > 0u && queue.maximum_trials > trials,
          "production inverse estimation actually resumes over dispatch boundaries");
    std::cout << "dispatches=" << queue.dispatches << " jobs=" << queue.inverse_jobs
              << " mean_trials=" << double(queue.inverse_trials) / queue.inverse_jobs
              << " max_trials=" << queue.maximum_trials << std::endl;
    const auto film = integrator.film();
    Vec3 sum{};
    std::vector<Vec3> values;
    for (std::size_t i = 0; i < film.sums().size(); ++i) {
        values.push_back(film.average(i));
        sum = sum + values.back();
    }
    const auto mean = sum / static_cast<float>(values.size());
    std::cout << "trials=" << trials << " mean=" << mean.x << ',' << mean.y << ',' << mean.z << std::endl;
    radiance_near(mean, quadrature(), "production SMS energy against virtual-image quadrature", .06);
    return values;
}
} // namespace
int main(int argc, char **argv) {
    try {
        auto device = sowilo::test::device(argc > 1 ? argv[1] : "vulkan");
        check(device.capabilities().ray_tracing, "SMS tests require ray queries");
        const auto host = two_mirrors();
        const auto a = render(device, host, 1u, 32u);
        const auto b = render(device, host, 8u, 32u);
        for (std::size_t i = 0; i < a.size(); ++i)
            check(a[i].x == b[i].x && a[i].y == b[i].y && a[i].z == b[i].z,
                  "queue batching preserves every completed pixel bit for bit");
        std::cout << "production SMS tests passed\n";
        return 0;
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
