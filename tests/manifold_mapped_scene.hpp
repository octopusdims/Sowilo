#pragma once
#include "manifold_test_scene.hpp"

namespace sowilo::test::manifold_fixture {
inline HostScene mapped_glass_scene(unsigned variant) {
    auto host = two_mirrors();
    auto &material = host.materials[0];
    material.kind = MaterialKind::Dielectric;
    material.ior = 1.5f;
    material.roughness = .2f;
    material.u_roughness = .15f;
    material.v_roughness = .3f;
    material.remap_roughness = false;
    host.meshes[0] = make_quad_mesh({-2, -2, 1}, {-2, 2, 1}, {2, 2, 1}, {2, -2, 1});
    if (variant == 3u) {
        // Keep the high-frequency normal field inside the diffuse cone's
        // passband; at unit separation it collapses to the coarsest mip.
        for (auto &vertex : host.meshes[0].vertices) vertex.position.z = .01f;
        host.camera.position.z = .005f;
    }
    host.instances.erase(host.instances.begin() + 1);
    std::erase_if(host.instances, [](const auto &instance) { return instance.emitter_index.has_value(); });
    host.emitters.clear();
    host.lights.push_back(
        {.name = "point", .kind = AnalyticLightKind::Point, .position = {0, 0, 2}, .intensity = emission});
    if (variant == 6u) {
        host.lights.back().position = {1.f, 0.f, .5f};
        // Block receiver-to-light NEE while leaving the reflected connection
        // above the receiver visible, so this checks mapped reflection energy.
        const auto mesh = unsigned(host.meshes.size());
        host.meshes.push_back(make_quad_mesh({.4f, -.1f, .25f}, {.6f, -.1f, .25f}, {.6f, .1f, .25f}, {.4f, .1f, .25f}));
        host.instances.push_back({.name = "direct-light blocker", .mesh_index = mesh, .material_index = 2u});
    }
    ImageTexture image;
    image.name = "filtered mapped caster";
    image.image.width = image.image.height = 16u;
    image.uv_scale = variant == 3u ? Vec2{32.f, 24.f} : Vec2{1.f, 1.f};
    for (unsigned y = 0; y < 16u; ++y)
        for (unsigned x = 0; x < 16u; ++x) {
            const auto u = std::sin(2.f * std::numbers::pi_v<float> * x / 16.f);
            const auto v = std::cos(2.f * std::numbers::pi_v<float> * y / 16.f);
            image.image.pixels.push_back(variant == 1u ? Vec3{.02f + .015f * u * v, 0.f, 0.f}
                                                       : Vec3{.5f + .04f * u, .5f + .04f * v, 1.f});
        }
    host.images.push_back(image);
    host.textures.push_back({.operation = TextureOperation::Image, .first = 0u});
    host.textures.push_back(
        {.value_type = TextureValue::Float, .operation = TextureOperation::Image, .first = 0u, .channel = 0u});
    if (variant == 1u)
        host.materials[0].bump_texture = FloatTextureRef{1u};
    else if (variant == 2u) {
        host.materials[0].u_roughness_texture = FloatTextureRef{1u};
        host.materials[0].v_roughness = .25f;
    } else
        host.materials[0].normal_texture = ColorTextureRef{0u};
    if (variant == 4u) {
        host.materials[0].u_roughness_texture = FloatTextureRef{1u};
        host.materials[0].v_roughness = .25f;
    }
    if (variant == 5u) {
        auto bump = host.materials[0];
        bump.normal_texture.reset();
        bump.bump_texture = FloatTextureRef{1u};
        const auto material = unsigned(host.materials.size());
        host.materials.push_back(bump);
        host.meshes[0] = make_quad_mesh({-2, -2, 1}, {-2, 2, 1}, {0, 2, 1}, {0, -2, 1});
        const auto mesh = unsigned(host.meshes.size());
        host.meshes.push_back(make_quad_mesh({0, -2, 1}, {0, 2, 1}, {2, 2, 1}, {2, -2, 1}));
        host.instances.push_back({.name = "bump caster", .mesh_index = mesh, .material_index = material});
    }
    // Generated quads deliberately have no UVs. Author them for every mapped
    // caster so these fixtures exercise spatial variation and filtering.
    for (const auto &instance : host.instances) {
        const auto &m = host.materials[instance.material_index];
        if (m.kind != MaterialKind::Dielectric) continue;
        for (auto &vertex : host.meshes[instance.mesh_index].vertices) {
            vertex.uv = {(vertex.position.x + 2.f) * .25f, (vertex.position.y + 2.f) * .25f};
            vertex.has_uv = true;
        }
    }
    return host;
}

} // namespace sowilo::test::manifold_fixture
