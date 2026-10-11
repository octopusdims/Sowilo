#include "manifold_test_scene.hpp"

namespace {
using namespace sowilo::test::manifold_fixture;

HostScene fixture(bool rough, unsigned texture) {
    auto host = two_mirrors();
    auto &m = host.materials[0];
    m.roughness = rough ? .2f : 0.f;
    m.remap_roughness = false;
    auto &color = host.materials[1];
    color.color = texture ? Vec3{.9f, .9f, .9f} : Vec3{.5f, .5f, .5f};
    host.camera.orthographic_scale = .25f;
    const std::array<Vec2, 4> uv{{{0, 0}, {1, 0}, {1, 1}, {0, 1}}};
    for (unsigned i = 0u; i < 4u; ++i) {
        host.meshes[2].vertices[i].uv = uv[i];
        host.meshes[2].vertices[i].has_uv = true;
    }
    // Remove the direct term so agreement cannot hide broken caster throughput.
    host.meshes.push_back(make_quad_mesh({-.3f, -.3f, 1}, {.3f, -.3f, 1}, {.3f, .3f, 1}, {-.3f, .3f, 1}));
    host.instances.push_back({.name = "direct blocker", .mesh_index = 4u, .material_index = 2u});
    if (texture == 1u) {
        host.checkers.push_back({.name = "fine color",
                                 .even = {.25f, .25f, .25f},
                                 .odd = {.75f, .75f, .75f},
                                 .uv_scale = {65536.f, 65536.f}});
        color.checker_index = 0u;
    } else if (texture >= 2u) {
        ImageTexture image;
        image.name = "fine color";
        image.image.width = image.image.height = 16u;
        image.uv_scale = {128.f, 128.f};
        for (unsigned y = 0u; y < 16u; ++y)
            for (unsigned x = 0u; x < 16u; ++x) {
                const auto c = ((x + y) & 1u) ? .75f : .25f;
                image.image.pixels.push_back({c, c, c});
            }
        host.images.push_back(image);
        if (texture == 2u)
            color.image_index = 0u;
        else {
            host.textures.push_back({.operation = TextureOperation::Image, .first = 0u});
            color.color_texture = ColorTextureRef{0u};
        }
    }
    return host;
}

void invalid_caster_colors(Device &device) {
    for (const auto kind : {MaterialKind::Conductor, MaterialKind::Dielectric})
        for (unsigned texture = 1u; texture <= 3u; ++texture) {
            auto host = fixture(false, texture);
            auto &caster = host.materials[0];
            const auto &receiver = host.materials[1];
            caster.kind = kind;
            caster.checker_index = receiver.checker_index;
            caster.image_index = receiver.image_index;
            caster.color_texture = receiver.color_texture;
            bool rejected = false;
            try {
                (void)upload_materials(device, host);
            } catch (const std::invalid_argument &e) {
                rejected = std::string_view{e.what()}.find("color textures are unsupported") != std::string_view::npos;
            }
            check(rejected, "normal upload rejects unsupported caster color textures");
        }
    auto host = fixture(true, 3u);
    host.materials[1].kind = MaterialKind::CoatedConductor;
    host.materials[1].conductor_reflectance = true;
    host.materials[1].substrate_roughness = .2f;
    (void)upload_materials(device, host);
    const auto seeds = prepare_manifold_seeds(device, host, 16u, true);
    check(seeds.caster_count == 2u && seeds.rough && !seeds.mapped,
          "legal coated-conductor color does not qualify as a caster or select mapped SMS");
}

struct Result {
    std::vector<Vec3> pixels;
    SmsStatistics queue;
};
Result render(Device &device, const HostScene &host, unsigned trials, bool sms = true) {
    const RenderSettings settings{
        .seed = 92717u, .depth = 2u, .mnee = sms, .manifold_method = ManifoldMethod::Sms, .sms_trial_batch = trials};
    const auto scene = upload_scene(device, host);
    const auto resources = prepare_render_resources(device, host, settings);
    if (sms) {
        check(!resources.manifold_seeds.mapped, "color-only scene uses the two-dimensional solver");
        check(resources.manifold_seeds.rough == (host.materials[0].roughness > 0.f),
              "color-only scene preserves the offset stream policy");
    }
    MegaPathIntegrator integrator(device, scene, resources, 8u, 8u, settings);
    (void)integrator.render_batch(32u);
    check(integrator.numerical_failure_pixels() == 0u, "color-only render has no numerical failure");
    Result result;
    result.queue = integrator.sms_statistics();
    if (sms) check(result.queue.session_inverse_jobs > 0u, "textured receiver retains real caster inverse jobs");
    const auto film = integrator.film();
    double energy = 0.;
    for (std::size_t i = 0; i < film.sums().size(); ++i) {
        result.pixels.push_back(film.average(i));
        energy += film.average(i).x;
    }
    check(energy > 0., "blocked-direct fixture retains nonzero reflected energy");
    std::cout << "jobs=" << result.queue.session_inverse_jobs << " energy=" << energy
              << " compile_ms=" << integrator.compile_ms() << std::endl;
    return result;
}

void compare(const Result &actual, const Result &reference, bool sms) {
    if (sms)
        check(actual.queue.session_inverse_jobs == reference.queue.session_inverse_jobs &&
                  actual.queue.session_inverse_trials == reference.queue.session_inverse_trials,
              "color does not change root acceptance or inverse waiting");
    for (std::size_t i = 0; i < actual.pixels.size(); ++i) {
        const auto a = actual.pixels[i], b = reference.pixels[i];
        check(std::abs(a.x - b.x) <= 1e-6f + 2e-4f * std::abs(b.x) &&
                  std::abs(a.y - b.y) <= 1e-6f + 2e-4f * std::abs(b.y) &&
                  std::abs(a.z - b.z) <= 1e-6f + 2e-4f * std::abs(b.z),
              "filtered color agrees pixelwise with its constant mean");
    }
}
} // namespace

int main(int argc, char **argv) {
    try {
        auto device = sowilo::test::device(argc > 1 ? argv[1] : "vulkan");
        invalid_caster_colors(device);
        for (bool rough : {false, true}) {
            std::cout << "rough=" << rough << std::endl;
            const auto baseline = render(device, fixture(rough, 0u), 16u);
            const auto pt = render(device, fixture(rough, 0u), 16u, false);
            for (unsigned texture = 1u; texture <= 3u; ++texture) {
                std::cout << "texture=" << texture << std::endl;
                const auto host = fixture(rough, texture);
                compare(render(device, host, 16u), baseline, true);
                compare(render(device, host, 16u, false), pt, false);
            }
            const auto resumed = render(device, fixture(rough, 3u), 1u);
            compare(resumed, baseline, true);
            check(resumed.queue.inverse_resume_dispatches > 0u, "color-only inverse estimates resume across batches");
        }
        std::cout << "production color-only SMS tests passed\n";
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
