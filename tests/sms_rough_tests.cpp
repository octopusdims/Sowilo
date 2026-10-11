#include "manifold_mapped_scene.hpp"

namespace {
using namespace sowilo::test::manifold_fixture;

HostScene fixture(bool transmission, bool point) {
    auto host = two_mirrors();
    auto &material = host.materials[0];
    material.roughness = .2f;
    material.u_roughness = .15f;
    material.v_roughness = .3f;
    material.remap_roughness = false;
    if (transmission) {
        material.kind = MaterialKind::Dielectric;
        material.ior = 1.5f;
        host.meshes[0] = make_quad_mesh({-2, -2, 1}, {-2, 2, 1}, {2, 2, 1}, {2, -2, 1});
        host.instances.erase(host.instances.begin() + 1);
    } else {
        host.meshes.push_back(make_quad_mesh({-.3f, -.3f, 1}, {.3f, -.3f, 1}, {.3f, .3f, 1}, {-.3f, .3f, 1}));
        host.instances.push_back({.name = "direct blocker", .mesh_index = 4u, .material_index = 2u});
    }
    if (point) {
        std::erase_if(host.instances, [](const auto &instance) { return instance.emitter_index.has_value(); });
        host.emitters.clear();
        host.lights.push_back(
            {.name = "point", .kind = AnalyticLightKind::Point, .position = {0, 0, 2}, .intensity = emission});
    }
    return host;
}

Vec3 render(Device &device, const HostScene &host, bool enabled, unsigned spp, unsigned trials = 16u,
            std::vector<Vec3> *pixels = nullptr) {
    const auto scene = upload_scene(device, host);
    const RenderSettings settings{.seed = enabled ? 481631u : 792731u,
                                  .depth = 2u,
                                  .mnee = enabled,
                                  .manifold_method = ManifoldMethod::Sms,
                                  .sms_trial_batch = trials};
    const auto resources = prepare_render_resources(device, host, settings);
    if (enabled) check(resources.manifold_seeds.rough, "rough materials enable the conditional SMS path");
    MegaPathIntegrator integrator(device, scene, resources, 8, 8, settings);
    if (enabled && resources.manifold_seeds.mapped)
        std::cout << "mapped SMS compiled in " << integrator.compile_ms() << " ms" << std::endl;
    std::uint64_t inverse_jobs = 0u;
    for (unsigned first = 0; first < spp; first += 32u) {
        (void)integrator.render_batch(std::min(32u, spp - first));
        // This fixture fits in one tile. A final batch may contain no gated
        // root; require actual inverse jobs over the complete render instead.
        if (enabled) inverse_jobs += integrator.sms_statistics().inverse_jobs;
    }
    check(integrator.numerical_failure_pixels() == 0u, "rough SMS has no numerical failures");
    const auto film = integrator.film();
    Vec3 mean{};
    for (std::size_t i = 0; i < film.sums().size(); ++i) {
        mean = mean + film.average(i);
        if (pixels) pixels->push_back(film.average(i));
    }
    if (enabled) {
        std::cout << "completed inverse jobs=" << inverse_jobs << std::endl;
        check(inverse_jobs > 0u, "rough rendering actually completes production inverse estimates");
    }
    return mean / float(film.sums().size());
}
} // namespace

int main(int argc, char **argv) {
    try {
        auto device = sowilo::test::device(argc > 1 ? argv[1] : "vulkan");
        if (argc > 2 && std::string_view{argv[2]} == "mapped") {
            const unsigned first = argc > 3 ? unsigned(std::stoul(argv[3])) : 0u;
            const unsigned end = argc > 3 ? first + 1u : 7u;
            for (unsigned variant = first; variant < end; ++variant) {
                const auto host = mapped_glass_scene(variant);
                const auto reference = render(device, host, false, 16384u);
                if (variant == 6u) {
                    auto black = host;
                    black.materials[0] = {.name = "black caster", .kind = MaterialKind::Matte, .color = {}};
                    const auto direct = render(device, black, false, 1u);
                    check(reference.x > 0.f && direct.x == 0.f && direct.y == 0.f && direct.z == 0.f,
                          "mapped reflection fixture removes direct illumination and has a nonzero reference");
                }
                std::cout << "mapped variant=" << variant << " PT=" << reference.x << ',' << reference.y << ','
                          << reference.z << std::endl;
                const auto value = render(device, host, true, argc > 4 ? unsigned(std::stoul(argv[4])) : 1024u);
                std::cout << "SMS=" << value.x << ',' << value.y << ',' << value.z << std::endl;
                radiance_near(value, reference, "mapped conditional SMS preserves PT energy", .08);
            }
            std::cout << "production mapped SMS tests passed\n";
            return 0;
        }
        if (argc > 2 && std::string_view{argv[2]} == "queue") {
            const auto host = fixture(false, false);
            std::vector<Vec3> a, b;
            (void)render(device, host, true, 32u, 1u, &a);
            (void)render(device, host, true, 32u, 16u, &b);
            for (std::size_t i = 0; i < a.size(); ++i)
                check(a[i].x == b[i].x && a[i].y == b[i].y && a[i].z == b[i].z,
                      "conditional normals and inverse RNG survive queue boundaries bit for bit");
            std::cout << "rough SMS queue tests passed\n";
            return 0;
        }
        for (unsigned variant = 0; variant < 3; ++variant) {
            const bool transmission = variant == 1u;
            auto host = fixture(transmission, transmission);
            if (variant == 2u) {
                host.materials[0].kind = MaterialKind::Dielectric;
                host.materials[0].ior = 1.5f;
            }
            const auto reference = render(device, host, false, 16384u);
            std::cout << "rough variant=" << variant << " PT=" << reference.x << ',' << reference.y << ','
                      << reference.z << std::endl;
            const auto value = render(device, host, true, 1024u);
            std::cout << "SMS=" << value.x << ',' << value.y << ',' << value.z << std::endl;
            radiance_near(value, reference, "conditional GGX and complementary PT allocation preserve energy", .08);
        }
        std::cout << "production rough SMS tests passed\n";
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
