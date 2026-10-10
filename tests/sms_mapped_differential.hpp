#pragma once

#include "integrator/sms_mapped_solver.hpp"

namespace {
void mapped_pieces(Device &device) {
    using namespace sowilo;
    HostScene host;
    host.checkers.push_back({.even = {.5f, .5f, .9f}, .odd = {.6f, .5f, .9f}, .uv_scale = {2.f, -3.f}});
    host.checkers.push_back({.even = {.2f, .2f, .2f}, .odd = {.8f, .8f, .8f}, .uv_scale = {2.f, -3.f}});
    host.textures.push_back({.operation = TextureOperation::Checker, .first = 0u});
    host.textures.push_back({.value_type = TextureValue::Float, .operation = TextureOperation::Checker, .first = 1u});
    host.materials.push_back({.normal_texture = ColorTextureRef{0u}});
    host.materials.push_back({.bump_texture = FloatTextureRef{1u}});
    const auto materials = upload_materials(device, host);
    const std::vector<float4> input{{.2f, .2f, 0.f, 0.f},    {.3f, .2f, 0.f, 0.f},   {.2f, .2f, 0.f, 0.f},
                                    {.7f, .2f, 0.f, 0.f},    {.2f, .2f, 0.f, 0.f},   {1.2f, .2f, 0.f, 0.f},
                                    {-.2f, .2f, 0.f, 0.f},   {.2f, .2f, 0.f, 0.f},   {.2f, .2f, .5f, .5f},
                                    {32.f, .2f, .5f, .5f},   {.2f, .2f, 0.f, 0.f},   {.2f, .2f, .5f, .5f},
                                    {.4994f, .2f, 0.f, 0.f}, {.4998f, .2f, 0.f, 0.f}};
    Kernel1D kernel = [=](BufferRead<float4> input, BufferWrite<float4> output) {
        using namespace gpu;
        const auto id = dispatch_id().x;
        Var<std::uint32_t> material = 0u;
        if_(id == 6u, [&] { material.store(1u); });
        const auto same = same_mapping_piece(materials, material.load(), input.read(id * 2u), input.read(id * 2u + 1u));
        output.write(id, make_float4(cast<float>(same), Float{0.f}, Float{0.f}, Float{0.f}));
    };
    const auto result = run(device, kernel, input, 7u, 1u);
    for (unsigned i = 0; i < 7u; ++i)
        check(result[i][0] == ((i == 0u || i == 4u) ? 1.f : 0.f),
              "mapping piece rejects discontinuous crossings " + std::to_string(i));
}

void mapped_constraints(Device &device, bool transfer = false) {
    mapped_pieces(device);
    using namespace sowilo;
    HostScene host;
    ImageTexture image;
    image.image.width = image.image.height = 8u;
    for (unsigned y = 0; y < 8; ++y)
        for (unsigned x = 0; x < 8; ++x) image.image.pixels.push_back({.42f + .01f * x, .48f + .015f * y, .9f});
    host.images.push_back(image);
    host.textures.push_back({.operation = TextureOperation::Image, .first = 0u});
    host.textures.push_back(
        {.value_type = TextureValue::Float, .operation = TextureOperation::Image, .first = 0u, .channel = 0u});
    Mesh mesh;
    mesh.preserve_normal_magnitude = true;
    mesh.vertices = {{{0, 0, 0}, {.1f, -.1f, 1.f}, {0, 0}, true, true},
                     {{2, 0, 0}, {.4f, .1f, 1.2f}, {1, 0}, true, true},
                     {{.2f, 3, 0}, {-.1f, .3f, .9f}, {0, 1}, true, true}};
    mesh.triangles = {{0, 1, 2}};
    host.meshes.push_back(mesh);
    for (unsigned i = 0; i < 4; ++i) {
        Material m{.name = "mapped constraint",
                   .kind = i < 2 ? MaterialKind::Conductor : MaterialKind::Dielectric,
                   .roughness = i == 2 ? 0.f : .2f,
                   .ior = 1.5f};
        m.eta = {.2f, .8f, 1.4f};
        m.k = {3.5f, 2.3f, 1.7f};
        if (i == 1) {
            m.u_roughness_texture = FloatTextureRef{1u};
            m.v_roughness = .3f;
        }
        if (i == 3)
            m.bump_texture = FloatTextureRef{1u};
        else
            m.normal_texture = ColorTextureRef{0u};
        host.materials.push_back(m);
        host.instances.push_back({.mesh_index = 0u, .material_index = i});
    }
    const auto scene = upload_geometry(device, host);
    const auto materials = upload_materials(device, host);
    auto output = device.create_buffer<float4>(4u * 12u * 3u);
    Kernel1D kernel = [=](BufferWrite<float4> out) {
        using namespace gpu;
        namespace ms = sms_mapped_solver;
        const auto id = dispatch_id().x, material = id / 12u, coordinate = id % 12u;
        Surface receiver{Float3{float3{0, 0, 4}},
                         Float3{float3{0, 0, -1}},
                         Float3{float3{0, 0, -1}},
                         Float3{float3{0, 0, -1}},
                         Float2{float2{}},
                         Float{0.f},
                         Float{0.f}};
        const manifold::Target target{Float3{float3{1, 2, 4}}, Float3{float3{0, 0, -1}}};
        manifold::Chain chain;
        chain.rough = true;
        chain.mapped = true;
        chain.count.store(3u);
        chain.rough_mask.store(7u);
        if_(material == 2u, [&] { chain.rough_mask.store(0u); });
        for_(3u, [&](UInt i) {
            Var<std::uint32_t> event = static_cast<unsigned>(manifold::Event::Reflection);
            if_(material >= 2u, [&] { event.store(static_cast<unsigned>(manifold::Event::Transmission)); });
            chain.vertices.write(i, make_uint2(material, event.load()));
            chain.offsets.values.write(i, normalized(Float3{float3{.08f, -.13f, 1.f}}));
        });
        auto state = [&](F epsilon) {
            ms::Vertices vertices;
            for_(3u, [&](UInt i) {
                const Hit hit{Bool{true}, Float{0.f}, material, UInt{0u}, Float2{float2{.31f, .29f}}};
                vertices.write(scene, i, hit);
                vertices.cones.write(i, float2{.17f, .04f});
            });
            vertices.positions.write(UInt{0u}, float3{.2f, .1f, 2.f});
            Var<runes::float3> after = float3{1.1f, 1.3f, 3.f};
            if_(material >= 2u, [&] { after.store(float3{1.1f, 1.3f, -3.f}); });
            vertices.positions.write(UInt{2u}, after.load());
            const auto which = coordinate / 4u, axis = coordinate % 4u;
            if_else(
                axis < 2u,
                [&] {
                    const gpu::Frame frame{vertices.normals.read(which)};
                    Var<runes::float3> direction = frame.tangent.load();
                    if_(axis == 1u, [&] { direction.store(frame.bitangent.load()); });
                    const auto delta = scale(direction.load(), epsilon);
                    vertices.positions.write(which, vertices.positions.read(which) + delta);
                    if_(which == 1u, [&] {
                        const manifold::SmoothNormalDifferential differential{scene, vertices.hit(which),
                                                                              Float3{float3{0, 0, 1}}};
                        vertices.bary.write(which, vertices.bary.read(which) +
                                                       make_float2(dot3(differential.grad_u.load(), delta),
                                                                   dot3(differential.grad_v.load(), delta)));
                    });
                },
                [&] {
                    const auto cone = vertices.cones.read(which);
                    Var<float> width = extract<0>(cone), spread = extract<1>(cone);
                    if_(axis == 2u, [&] { width.store(width.load() + epsilon); });
                    if_(axis == 3u, [&] { spread.store(spread.load() + epsilon); });
                    vertices.cones.write(which, make_float2(width.load(), spread.load()));
                });
            return vertices;
        };
        const auto base = state(Float{0.f});
        const auto delta = base.positions.read(UInt{0u}) - base.positions.read(UInt{1u});
        const auto vtx = manifold::interaction(scene, materials, base.hit(UInt{1u}), -normalized(delta), true, true,
                                               .17f + sqrt(dot3(delta, delta)) * .04f);
        chain.pieces.write(UInt{1u}, make_uint2(UInt{0u}, manifold::mapping_frame_piece(vtx.surface, vtx.material)));
        chain.mapping_points.write(UInt{1u}, mapping_point(vtx.surface));
        const auto c = ms::constraint(scene, materials, receiver, target, chain, base, UInt{1u}, Float{2.f});
        manifold::blocks::Matrix selected;
        selected.store(c.lower);
        if_(coordinate / 4u == 1u, [&] { selected.store(c.diagonal); });
        if_(coordinate / 4u == 2u, [&] { selected.store(c.upper); });
        const auto col = coordinate % 4u;
        out.write(id * 3u, make_float4(manifold::blocks::component(selected.rows.read(UInt{0u}), col),
                                       manifold::blocks::component(selected.rows.read(UInt{1u}), col),
                                       manifold::blocks::component(selected.rows.read(UInt{2u}), col),
                                       manifold::blocks::component(selected.rows.read(UInt{3u}), col)));
        for (unsigned pass = 0; pass < 2; ++pass) {
            const float h = pass ? .0005f : .001f;
            const auto a =
                ms::constraint(scene, materials, receiver, target, chain, state(Float{h}), UInt{1u}, Float{2.f}, false);
            const auto b = ms::constraint(scene, materials, receiver, target, chain, state(Float{-h}), UInt{1u},
                                          Float{2.f}, false);
            out.write(id * 3u + 1u + pass, scale(a.residual.load() - b.residual.load(), 1.f / (2.f * h)));
        }
    };
    const auto pipeline = require(device.compile(kernel));
    CommandEncoder commands;
    require(commands.dispatch(pipeline(output), 48u));
    require(require(device.submit(std::move(commands))).wait());
    const auto values = require(output.download());
    for (unsigned i = 0; i < 48; ++i)
        for (unsigned row = 0; row < 4; ++row)
            for (unsigned pass = 0; pass < 2; ++pass)
                near(values[i * 3u][row], values[i * 3u + 1u + pass][row],
                     "mapped constraint block " + std::to_string(i / 12u) + "/" + std::to_string(i % 12u) + "/" +
                         std::to_string(row),
                     .015, .0006);
    if (!transfer) return;
    host.meshes.clear();
    host.instances.clear();
    for (unsigned material = 0; material < 4; ++material)
        for (unsigned layer = 0; layer < 2; ++layer) {
            auto shifted = mesh;
            for (auto &v : shifted.vertices) v.position = v.position + Vec3{8.f * material, 0.f, -float(layer)};
            const auto index = unsigned(host.meshes.size());
            host.meshes.push_back(shifted);
            host.instances.push_back(
                {.mesh_index = index, .material_index = material, .reverse_orientation = layer != 0u});
        }
    const auto traced_scene = upload_scene(device, host);
    auto traced_output = device.create_buffer<float4>(4u * 6u);
    Kernel1D walk_kernel = [=](BufferWrite<float4> out) {
        using namespace gpu;
        const auto material = dispatch_id().x;
        Surface receiver{make_float3(8.f * cast<float>(material) + .75f, Float{.8f}, Float{2.f}),
                         Float3{float3{0, 0, -1}},
                         Float3{float3{0, 0, -1}},
                         Float3{float3{0, 0, -1}},
                         Float2{float2{}},
                         Float{0.f},
                         Float{0.f}};
        receiver.manifold_width.store(.07f);
        receiver.manifold_spread.store(.035f);
        Var<runes::float3> target_position = receiver.position.load() + Float3{float3{0, 0, 2}};
        if_(material >= 2u, [&] { target_position.store(receiver.position.load() - Float3{float3{0, 0, 5}}); });
        const manifold::Target target{target_position.load(), Float3{float3{0, 0, 1}}};
        const auto seed = normalized(Float3{float3{-.02f, .03f, -1.f}});
        manifold::Chain chain;
        chain.rough = true;
        chain.mapped = true;
        for_(manifold::max_chain_vertices,
             [&](UInt i) { chain.offsets.values.write(i, normalized(Float3{float3{.02f, -.015f, 1.f}})); });
        Var<std::uint32_t> events = 3u;
        if_(material >= 2u, [&] { events.store(0u); });
        manifold::trace_chain(traced_scene, materials, receiver, seed, UInt{2u}, chain, events.load());
        const auto base = manifold::walk(traced_scene, materials, receiver, target, seed, chain,
                                         [](V3, V3, V3, const Hit &, bool) {});
        out.write(material * 6u, gpu::pack(base.dpdu.load(), cast<float>(base.valid.load())));
        out.write(material * 6u + 1u, gpu::pack(base.dpdv.load(), cast<float>(base.vertices.load())));
        const gpu::Frame basis{seed};
        for_(2u, [&](UInt axis) {
            Var<runes::float3> tangent = basis.tangent.load();
            if_(axis == 1u, [&] { tangent.store(basis.bitangent.load()); });
            for (unsigned pass = 0; pass < 2; ++pass) {
                const auto h = pass ? .00025f : .0005f;
                const auto plus = manifold::walk<false>(traced_scene, materials, receiver, target,
                                                        normalized(seed + scale(tangent.load(), h)), chain,
                                                        [](V3, V3, V3, const Hit &, bool) {});
                const auto minus = manifold::walk<false>(traced_scene, materials, receiver, target,
                                                         normalized(seed - scale(tangent.load(), h)), chain,
                                                         [](V3, V3, V3, const Hit &, bool) {});
                out.write(material * 6u + 2u + axis * 2u + pass,
                          gpu::pack(scale(plus.position.load() - minus.position.load(), 1.f / (2.f * h)),
                                    cast<float>(plus.valid.load() & minus.valid.load())));
            }
        });
    };
    const auto walk_pipeline = require(device.compile(walk_kernel));
    CommandEncoder walk_commands;
    require(walk_commands.dispatch(walk_pipeline(traced_output), 4u));
    require(require(device.submit(std::move(walk_commands))).wait());
    const auto traced_values = require(traced_output.download());
    for (unsigned material = 0; material < 4; ++material) {
        check(traced_values[material * 6u][3] == 1.f, "mapped transfer path is valid " + std::to_string(material));
        check(traced_values[material * 6u + 1u][3] == (material < 2 ? 1.f : 2.f), "mapped transfer event count");
        for (unsigned axis = 0; axis < 2; ++axis)
            for (unsigned pass = 0; pass < 2; ++pass) {
                const auto &fd = traced_values[material * 6u + 2u + axis * 2u + pass];
                check(fd[3] == 1.f, "perturbed transfer path stays on its piece");
                for (unsigned component = 0; component < 3; ++component)
                    near(traced_values[material * 6u + axis][component], fd[component],
                         "mapped transfer Jacobian " + std::to_string(material) + "/" + std::to_string(axis), .01,
                         .004);
            }
    }
}
} // namespace
