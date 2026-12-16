#include "scene/build_materials.hpp"
#include "scene/scene.hpp"
#include "surface/material_scattering.hpp"
#include "bsdf_test_support.hpp"

namespace {
using namespace sowilo;

double fresnel(double c, double eta) {
    const auto st2 = (1. - c * c) / (eta * eta);
    if (st2 >= 1.) return 1.;
    const auto ct = std::sqrt(1. - st2);
    const auto a = (eta * c - ct) / (eta * c + ct);
    const auto b = (c - eta * ct) / (c + eta * ct);
    return .5 * (a * a + b * b);
}

// Lambertian reflection erases direction memory at each substrate visit.
double smooth_layer(double rho, double eta, double depth, double co, double ci) {
    constexpr unsigned n = 100000;
    double reflected = 0.;
    for (unsigned i = 0; i < n; ++i) {
        const auto c = (i + .5) / n;
        reflected += 2. * c * fresnel(c, 1. / eta) * std::exp(-2. * depth / c) / n;
    }
    const auto ct_o = std::sqrt(1. - (1. - co * co) / (eta * eta));
    const auto ct_i = std::sqrt(1. - (1. - ci * ci) / (eta * eta));
    const auto first = rho / pi * (1. - fresnel(co, eta)) * (1. - fresnel(ci, eta)) / (eta * eta) *
                       std::exp(-depth * (1. / ct_o + 1. / ct_i));
    return first / (1. - rho * reflected);
}

void diffuse_coat_limits(Device &device) {
    constexpr unsigned count = 4096;
    const std::array scenarios{float3{1.f, .5f, .2f}, float3{1.5f, 0.f, .01f}, float3{1.5f, .001f, .01f},
                               float3{std::nextafter(1.f, 2.f), .25f, 0.f}, float3{1.00001f, .25f, 0.f}};
    constexpr Vec3 reflectance{.2f, .5f, .8f};
    HostScene scene;
    for (auto settings : scenarios)
        scene.materials.push_back(Material{.kind = MaterialKind::CoatedDiffuse,
                                           .color = reflectance,
                                           .thickness = settings[2],
                                           .roughness = settings[1],
                                           .ior = settings[0],
                                           .remap_roughness = false});
    const auto resources = upload_scene_materials(device, scene);
    Kernel1D kernel = [resources, count](BufferRead<float4>, BufferWrite<float4> out) {
        using namespace sowilo::dsl;
        const auto i = dispatch_id().x, root = i / count;
        const auto seed = sampling::pcg_hash(i % count + 31841u);
        Var<sowilo::Surface> surface{float3{}, float3{0, 0, 1}, float3{0, 0, 1}, float3{.6f, 0, .8f}};
        surface.scattering_seed = seed;
        Var<std::uint32_t> invalid = 0u;
        const auto material = material_parameters(resources, root, surface.load());
        const auto eval =
            evaluate_material(resources, root, material, surface.load(), Float3{float3{-.8f, 0, .6f}}, invalid);
        out.write(i * 2u, sowilo::dsl::pack(eval.f, eval.pdf.value));
        surface.wo = float3{0, 0, 1};
        const Float draw{.5f};
        const auto sample = sample_material(resources, root, material, surface.load(), draw, draw, draw, invalid);
        out.write(i * 2u + 1u, make_float4(extract<2>(sample.weight), sample.eta, cast<float>(is_delta(sample)),
                                           cast<float>(invalid.load())));
    };
    const auto values = run(device, kernel, {{}}, count * unsigned(scenarios.size()), 2);
    std::array<SampleMoments, scenarios.size()> energy{};
    for (unsigned j = 0; j < scenarios.size(); ++j) {
        std::array<SampleMoments, 3> f{};
        unsigned delta = 0;
        for (unsigned i = 0; i < count; ++i) {
            const auto e = values[(j * count + i) * 2], s = values[(j * count + i) * 2 + 1];
            check(e[3] == 0.f && s[3] == 0.f && s[1] == 1.f, "coating PDF, diagnostics and external IOR");
            check(std::isfinite(s[0]) && s[0] >= 0.f, "finite coating throughput");
            for (unsigned channel = 0; channel < 3; ++channel) {
                check(std::isfinite(e[channel]) && e[channel] >= 0.f, "finite coating evaluation");
                f[channel].add(e[channel]);
            }
            energy[j].add(s[0]);
            delta += s[2] == 1.f;
        }
        if (j < 3)
            for (unsigned channel = 0; channel < 3; ++channel)
                near(f[channel].mean(), smooth_layer(reflectance[channel], scenarios[j][0], scenarios[j][2], .8, .6),
                     "coated diffuse matches the smooth internal reflection series", 0.,
                     6. * f[channel].error() + 1e-4);
        if (j == 1) {
            constexpr double probability = .04;
            near(double(delta) / count, probability, "smooth coat retains its discrete Fresnel peak", 0.,
                 6. * std::sqrt(probability * (1. - probability) / count));
        }
    }
    near(energy[3].mean(), energy[4].mean(), "near-matched rough coatings retain transmitted throughput", 0., .004);
}
} // namespace

int main(int argc, char **argv) {
    try {
        auto device = sowilo::test::device(argc > 1 ? argv[1] : "interpreter");
        diffuse_coat_limits(device);
        std::cout << checks << " coated diffuse checks passed\n";
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
