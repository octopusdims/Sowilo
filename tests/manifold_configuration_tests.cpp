#include "manifold_test_scene.hpp"
#include "integrator/manifold_configuration.hpp"
#include <map>

namespace {
using namespace sowilo::test::manifold_fixture;
void seed_eligibility(Device &device) {
    const auto original = two_mirrors();
    for (bool rough : {false, true})
        for (unsigned map = 0u; map < 8u; ++map) {
            auto host = original;
            auto &material = host.materials[0];
            material.roughness = rough ? .2f : 0.f;
            switch (map) {
            case 0:
                material.color_texture = ColorTextureRef{0u};
                break;
            case 1:
                material.checker_index = 0u;
                break;
            case 2:
                material.image_index = 0u;
                break;
            case 3:
                material.normal_texture = ColorTextureRef{0u};
                break;
            case 4:
                material.bump_texture = FloatTextureRef{0u};
                break;
            case 5:
                material.roughness_texture = FloatTextureRef{0u};
                break;
            case 6:
                material.u_roughness_texture = FloatTextureRef{0u};
                break;
            case 7:
                material.v_roughness_texture = FloatTextureRef{0u};
                break;
            }
            // Deliberately synthetic inputs: upload rejects caster colors today.
            // Seed classification must still distinguish colors from constraints.
            // Production upload and legal textured receivers are tested separately.
            const auto seeds = prepare_manifold_seeds(device, host, 16u, true);
            check(seeds.caster_count == 2u, "color and constraint maps retain eligible casters");
            check(seeds.mapped == (map >= 3u), "only scattering constraint maps select the mapped backend");
            check(seeds.rough == (rough || map >= 3u), "color alone does not enable offset-normal sampling");
            const auto finite = prepare_manifold_seeds(device, host, 16u, false);
            check((finite.count > 0u) == (!rough && map < 3u), "finite MNEE retains smooth color-only casters");
        }
}

void configurations(Device &device) {
    auto host = two_mirrors();
    const auto material = unsigned(host.materials.size());
    host.materials.push_back({.name = "glass", .kind = MaterialKind::Dielectric, .roughness = 0.f, .ior = 1.5f});
    host.instances[1].material_index = material;
    const auto scene = upload_geometry(device, host);
    const auto materials = upload_materials(device, host);
    const auto seeds = prepare_manifold_seeds(device, host, 16u, true);
    check(seeds.caster_count == 2u, "outer proposal contains unique eligible instances");
    const auto ranges = require(seeds.caster_triangles.download());
    const auto cdf = require(seeds.caster_triangle_cdf.download());
    check(ranges.size() == 2u && ranges[0][0] == 0u && ranges[0][1] == 2u && ranges[1][0] == 2u && ranges[1][1] == 4u &&
              cdf.size() == 4u && cdf[0] == .5f && cdf[1] == 1.f && cdf[2] == .5f && cdf[3] == 1.f,
          "conditional surface proposals normalize separately for each caster");
    constexpr unsigned count = 65536u;
    auto output = device.create_buffer<float4>(count * 2u);
    Kernel1D kernel = [=](BufferWrite<float4> out) {
        using namespace gpu;
        const auto id = dispatch_id().x;
        const auto seed = id * 747796405u + 2891336453u;
        const auto c = sms::sample_configuration(scene, materials, seeds, UInt{2u}, seed);
        Var<std::uint32_t> second = 0u;
        if_(c.count.load() == 2u, [&] { second.store(c.instances.read(UInt{1u})); });
        out.write(id * 2u, make_float4(cast<float>(c.count.load()), cast<float>(c.instances.read(UInt{0u})),
                                       cast<float>(second.load()), cast<float>(c.events.load())));
        Var<std::uint32_t> rng = seed, once = seed;
        (void)sampling::pcg_step(once);
        const auto large = sms::uniform_index(rng, UInt{0x80000001u});
        out.write(id * 2u + 1u, make_float4(c.probability.load(), cast<float>(large) / 2147483648.f,
                                            cast<float>(rng.load() != once.load()), cast<float>(large < 0x80000001u)));
    };
    const auto pipeline = require(device.compile(kernel));
    CommandEncoder commands;
    require(commands.dispatch(pipeline(output), count));
    require(require(device.submit(std::move(commands))).wait());
    const auto values = require(output.download());
    auto key = [](unsigned n, unsigned a, unsigned b, unsigned events) { return n * 16u + a * 8u + b * 4u + events; };
    std::map<unsigned, double> expected;
    for (unsigned n = 1; n <= 2; ++n)
        for (unsigned a = 0; a < 2; ++a)
            for (unsigned b = 0; b < (n == 2 ? 2u : 1u); ++b)
                for (unsigned events = 0; events < (1u << n); ++events) {
                    if ((a == 0u && !(events & 1u)) || (n == 2u && b == 0u && !(events & 2u))) continue;
                    auto p = .5 * .5 * (a == 1u ? .5 : 1.);
                    if (n == 2u) p *= .5 * (b == 1u ? .5 : 1.);
                    expected[key(n, a, b, events)] = p;
                }
    check(expected.size() == 12u, "enumeration includes every legal outer configuration");
    double total = 0., inverse = 0., mean_large = 0., rejections = 0.;
    std::map<unsigned, unsigned> hits;
    for (const auto &[_, p] : expected) total += p;
    check(total == 1., "enumerated outer probabilities normalize");
    for (unsigned i = 0; i < count; ++i) {
        const auto &c = values[i * 2u], &p = values[i * 2u + 1u];
        const auto index = key(unsigned(c[0]), unsigned(c[1]), unsigned(c[2]), unsigned(c[3]));
        check(expected.contains(index), "sampled configuration has legal topology and events");
        check(p[0] == expected.at(index), "outer density matches the actual nonuniform event law");
        ++hits[index];
        inverse += 1. / p[0];
        mean_large += p[1];
        rejections += p[2];
        check(p[3] == 1.f, "rejection draw stays inside its requested range");
    }
    for (const auto &[index, p] : expected)
        check(std::abs(double(hits[index]) / count - p) < 6. * std::sqrt(p * (1. - p) / count),
              "configuration frequency agrees with its exact probability");
    check(std::abs(inverse / count - 12.) < .2, "outer inverse weights recover the enumerated integral");
    check(std::abs(mean_large / count - .5) < .01, "large non-power-of-two draw is uniform");
    check(rejections / count > .45 && rejections / count < .55, "rejection loop is actually exercised");
}
} // namespace

int main(int argc, char **argv) {
    try {
        auto device = sowilo::test::device(argc > 1 ? argv[1] : "interpreter");
        seed_eligibility(device);
        configurations(device);
        std::cout << "production configuration sampler tests passed\n";
        return 0;
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
