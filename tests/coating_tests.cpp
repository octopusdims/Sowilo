#include "scene/build_materials.hpp"
#include "scene/scene.hpp"
#include "surface/material_scattering.hpp"
#include "bsdf_test_support.hpp"

namespace {
using namespace sowilo;

void coated_scattering(Device &device) {
    constexpr unsigned count = 4096;
    constexpr float thickness = .7f, albedo = .002f;
    constexpr std::array anisotropy{-.5f, 0.f, .5f};
    HostScene scene;
    for (float g : anisotropy)
        scene.materials.push_back(Material{.kind = MaterialKind::CoatedDiffuse,
                                           .color = {0, 0, 0},
                                           .thickness = thickness,
                                           .roughness = 0,
                                           .ior = 1,
                                           .layer_albedo = {albedo, albedo, albedo},
                                           .phase_g = g});
    scene.materials.push_back(Material{.kind = MaterialKind::CoatedConductor,
                                       .eta = {.3f, .6f, .9f},
                                       .k = {3, 4, 5},
                                       .thickness = 0,
                                       .roughness = .3f,
                                       .ior = 1,
                                       .remap_roughness = false,
                                       .substrate_roughness = .4f});
    scene.materials.push_back(Material{.kind = MaterialKind::Conductor,
                                       .eta = {.3f, .6f, .9f},
                                       .k = {3, 4, 5},
                                       .roughness = .4f,
                                       .remap_roughness = false});
    const auto resources = upload_scene_materials(device, scene);

    Kernel1D kernel = [resources, count](BufferRead<float4>, BufferWrite<float4> out) {
        using namespace sowilo::dsl;
        const auto i = dispatch_id().x, root = i / count;
        Var<sowilo::Surface> surface{float3{}, float3{0, 0, 1}, float3{0, 0, 1}, float3{.6f, 0, .8f}};
        surface.scattering_seed = sampling::pcg_hash(i + 9211u);
        Var<std::uint32_t> invalid = 0u;
        const auto s = surface.load();
        const auto material = material_parameters(resources, root, s);
        const Float3 wi = float3{0, .8f, .6f};
        const auto evaluation = evaluate_material(resources, root, material, s, wi, invalid);
        out.write(i, sowilo::dsl::pack(evaluation.f, cast<float>(invalid.load())));
    };
    const auto values = run(device, kernel, {{}}, count * unsigned(scene.materials.size()), 1);
    for (unsigned j = 0; j < anisotropy.size(); ++j) {
        SampleMoments value;
        for (unsigned i = 0; i < count; ++i) {
            const auto v = values[j * count + i];
            check(v[3] == 0.f && v[0] >= 0.f && std::isfinite(v[0]), "finite scattering coat evaluation");
            value.add(v[0]);
        }
        const double g = anisotropy[j];
        const double d = 1. + g * g + 2. * g * .48;
        const double phase = (1. - g * g) / (4. * pi * d * std::sqrt(d));
        const double first = albedo * phase * (1. - std::exp(-thickness * (1. / .8 + 1. / .6))) / 1.4;
        near(value.mean(), first, "weakly scattering coat approaches the single-collision integral", 0.,
             6. * value.error() + 1e-6);
    }
    // With matched IOR and no slab, the conductor has exactly one scattering interface.
    const auto coated = values[anisotropy.size() * count];
    const auto bare = values[(anisotropy.size() + 1u) * count];
    check(coated[3] == 0.f && bare[3] == 0.f && bare[0] > 0.f, "matched opaque metal contributes");
    for (unsigned channel = 0; channel < 3; ++channel)
        near(coated[channel], bare[channel], "matched zero-thickness coat recovers bare metal");
}
} // namespace

int main(int argc, char **argv) {
    try {
        auto device = sowilo::test::device(argc > 1 ? argv[1] : "interpreter");
        coated_scattering(device);
        std::cout << checks << " layered coating checks passed\n";
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
