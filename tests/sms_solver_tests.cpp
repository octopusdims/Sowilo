#include "manifold_test_scene.hpp"
#include "integrator/sms_solver.hpp"
#include "integrator/sms_mapped_solver.hpp"
#include "integrator/sms.hpp"
#include "manifold_curved_scene.hpp"
#include "manifold_mapped_scene.hpp"
namespace {
using namespace sowilo::test::manifold_fixture;
void zero_connection_filter(Device &device) {
    const auto host = curved_glass();
    const auto scene = upload_scene(device, host);
    const auto resources = prepare_render_resources(
        device, host, RenderSettings{.depth = 3u, .mnee = true, .manifold_method = ManifoldMethod::Sms});
    constexpr unsigned count = 256u;
    auto output = device.create_buffer<float4>(count);
    Kernel1D kernel = [=](BufferWrite<float4> out) {
        using namespace gpu;
        const auto id = dispatch_id().x;
        const Surface receiver{make_float3((cast<float>(id % 16u) - 7.5f) * .02f, Float{.03f}, Float{.1f}),
                               Float3{float3{0, 0, 1}},
                               Float3{float3{0, 0, 1}},
                               Float3{float3{0, 0, 1}},
                               Float2{float2{}},
                               Float{0.f},
                               Float{0.f}};
        manifold::LightConnection connection;
        connection.light.store(sample_area(resources.lights.area, scene, UInt{0u}, Float{.43f}, Float{.63f}));
        const manifold::Target target{connection.light.position.load(), connection.light.normal.load()};
        manifold::Configuration configuration;
        configuration.count.store(1u + id % 2u);
        for_(2u, [&](UInt i) { configuration.instances.write(i, UInt{0u}); });
        Var<std::uint32_t> rng = sampling::pcg_hash(id + 4637u), invalid = 0u;
        connection.path.store(sms::sample_root(scene, resources.materials, resources.manifold_seeds, receiver, target,
                                               UInt{2u}, rng, nullptr, &configuration));
        Var<bool> visible = false;
        Var<float> value = 0.f;
        if_(connection.path.valid.load(), [&] {
            visible.store(sms::unoccluded_connection(scene, resources.materials, receiver, connection));
            const auto radiance = manifold::incident_radiance(
                scene, resources.materials, resources.volumes, receiver, connection, Var<std::uint32_t>{0u},
                Var<std::uint32_t>{17u}, invalid, volume::TransmittanceMethod{TransmittanceKind::Ratio},
                volume::TransmittanceOptions{});
            value.store(maximum_component(radiance));
        });
        out.write(id, make_float4(cast<float>(connection.path.valid.load()), cast<float>(visible.load()), value.load(),
                                  cast<float>(invalid.load())));
    };
    const auto pipeline = require(device.compile(kernel));
    CommandEncoder commands;
    require(commands.dispatch(pipeline(output), DispatchSize::one(count), {64, 1, 1}));
    require(require(device.submit(std::move(commands))).wait());
    unsigned occluded = 0u, clear = 0u;
    for (const auto v : require(output.download())) {
        check(v[3] == 0.f && std::isfinite(v[2]), "visibility comparison has finite transport");
        if (v[0] == 0.f) continue;
        if (v[1] == 0.f) {
            ++occluded;
            check(v[2] == 0.f, "early visibility only rejects exact-zero ordinary incident radiance");
        } else if (v[2] > 0.f)
            ++clear;
    }
    check(occluded > 0u && clear > 0u, "visibility comparison exercises omitted exits and clear double refraction");
    std::cout << "zero connections=" << occluded << " clear=" << clear << std::endl;
}
void allocation_topology_filter(Device &device, bool mapped) {
    const auto host = mapped ? mapped_glass_scene(0u) : curved_glass();
    const auto scene = upload_scene(device, host);
    const auto resources = prepare_render_resources(
        device, host, RenderSettings{.depth = 3u, .mnee = true, .manifold_method = ManifoldMethod::Sms});
    constexpr unsigned count = 512u;
    auto output = device.create_buffer<float4>(count);
    Kernel1D kernel = [=](BufferWrite<float4> out) {
        using namespace gpu;
        const auto id = dispatch_id().x;
        const Surface receiver{
            make_float3((cast<float>(id % 16u) - 7.5f) * .025f, Float{.04f}, Float{mapped ? 0.f : .1f}),
            Float3{float3{0, 0, 1}},
            Float3{float3{0, 0, 1}},
            Float3{float3{0, 0, 1}},
            Float2{float2{}},
            Float{0.f},
            Float{0.f}};
        const manifold::Target target{Float3{float3{0, 0, mapped ? 2.f : 3.f}}, Float3{float3{0, 0, -1}}};
        manifold::Chain required;
        required.valid.store(true);
        required.count.store(mapped ? 1u : 2u);
        for_(required.count.load(), [&](UInt i) { required.vertices.write(i, uint2{0u, 0u}); });
        manifold::OffsetNormals offsets;
        if (mapped)
            for_(manifold::max_chain_vertices,
                 [&](UInt i) { offsets.values.write(i, normalized(Float3{float3{.08f, -.1f, 1.f}})); });
        Var<std::uint32_t> a_rng = sampling::pcg_hash(id + 7919u), b_rng = a_rng.load();
        const auto a = sms::sample_root(scene, resources.materials, resources.manifold_seeds, receiver, target,
                                        UInt{2u}, a_rng, mapped ? &offsets : nullptr);
        const auto b = sms::sample_root(scene, resources.materials, resources.manifold_seeds, receiver, target,
                                        UInt{2u}, b_rng, mapped ? &offsets : nullptr, nullptr, UInt{3u}, &required);
        const auto expected = a.valid.load() & manifold::same_topology(a.chain, required);
        Var<float> error = 0.f;
        if_(expected & b.valid.load(), [&] {
            const auto d = a.direction.load() - b.direction.load();
            error.store(dot3(d, d) + absolute(a.geometry.load() - b.geometry.load()) / a.geometry.load());
        });
        out.write(id, make_float4(cast<float>(expected), cast<float>(b.valid.load()), error.load(),
                                  cast<float>(a_rng.load() == b_rng.load())));
    };
    const auto pipeline = require(device.compile(kernel));
    CommandEncoder commands;
    require(commands.dispatch(pipeline(output), DispatchSize::one(count), {64, 1, 1}));
    require(require(device.submit(std::move(commands))).wait());
    unsigned successes = 0u, failures = 0u;
    for (const auto v : require(output.download())) {
        check(v[0] == v[1] && std::isfinite(v[2]) && v[2] < 1e-5f && v[3] == 1.f,
              "topology rejection preserves matching roots, transfer Jacobians and proposal RNG");
        v[0] != 0.f ? ++successes : ++failures;
    }
    check(successes > 0u && failures > 0u, "topology comparison exercises matching roots and failed proposals");
    std::cout << "allocation filter mapped=" << mapped << " matches=" << successes << '/' << count << std::endl;
}
void geometric_event_domain(Device &device) {
    auto output = device.create_buffer<std::uint32_t>(8u);
    Kernel1D kernel = [=](BufferWrite<std::uint32_t> out) {
        using namespace gpu;
        const auto id = dispatch_id().x;
        const Surface receiver{Float3{float3{}},
                               Float3{float3{0, 0, 1}},
                               Float3{float3{0, 0, 1}},
                               Float3{float3{0, 0, 1}},
                               Float2{float2{}},
                               Float{0.f},
                               Float{0.f}};
        Var<float> side = -1.f, normal_sign = 1.f;
        if_((id & 2u) != 0u, [&] { side.store(1.f); });
        if_((id & 4u) != 0u, [&] { normal_sign.store(-1.f); });
        const auto direction = make_float3(Float{0.f}, Float{0.f}, side.load());
        Var<runes::float3> endpoint = Float3{float3{0, 0, 1}} + direction;
        if_((id & 4u) != 0u, [&] { endpoint.store(Float3{float3{0, 0, 1}} - direction); });
        const manifold::Target target{endpoint.load(), direction, (id & 4u) != 0u};
        manifold::Chain chain;
        chain.count.store(1u);
        chain.vertices.write(UInt{0u}, make_uint2(UInt{0u}, id & 1u));
        sms_mapped_solver::Vertices vertices;
        vertices.positions.write(UInt{0u}, Float3{float3{0, 0, 1}});
        vertices.normals.write(UInt{0u}, make_float3(Float{0.f}, Float{0.f}, normal_sign.load()));
        out.write(id,
                  cast<std::uint32_t>(sms_mapped_solver::feasible_event(receiver, target, chain, vertices, UInt{0u})));
    };
    const auto pipeline = require(device.compile(kernel));
    CommandEncoder commands;
    require(commands.dispatch(pipeline(output), DispatchSize::one(8u), {1, 1, 1}));
    require(require(device.submit(std::move(commands))).wait());
    const auto values = require(output.download());
    for (unsigned i = 0; i < values.size(); ++i)
        check(values[i] == (((i & 3u) == 1u || (i & 3u) == 2u) ? 1u : 0u),
              "fixed event geometric domain agrees for finite/directional endpoints and reversed normals");
}
void fixed_topology_endpoints(Device &device) {
    auto host = two_mirrors();
    host.materials[0].kind = MaterialKind::Dielectric;
    host.materials[0].ior = 1.5f;
    for (unsigned i = 0; i < 2; ++i) {
        const auto z = 1.f + 2.f * i;
        host.meshes[i] = make_quad_mesh({-2, -2, z}, {-2, 2, z}, {2, 2, z}, {2, -2, z});
    }
    std::erase_if(host.instances, [](const auto &instance) { return instance.emitter_index.has_value(); });
    host.emitters.clear();
    const auto scene = upload_scene(device, host);
    const auto materials = upload_materials(device, host);
    auto output = device.create_buffer<float4>(6u);
    Kernel1D kernel = [=](BufferWrite<float4> out) {
        using namespace gpu;
        const auto id = dispatch_id().x;
        const Surface receiver{Float3{float3{}},
                               Float3{float3{0, 0, 1}},
                               Float3{float3{0, 0, 1}},
                               Float3{float3{0, 0, 1}},
                               Float2{float2{}},
                               Float{0.f},
                               Float{0.f}};
        const manifold::Target target{Float3{float3{0, 0, 2}}, Float3{float3{0, 0, -1}}};
        manifold::Configuration configuration;
        configuration.count.store(1u);
        configuration.instances.write(UInt{0u}, UInt{0u});
        configuration.instances.write(UInt{1u}, UInt{1u});
        configuration.events.store(0u);
        if_(id == 1u, [&] { configuration.instances.write(UInt{0u}, UInt{1u}); });
        if_((id == 2u) | (id == 3u), [&] {
            configuration.count.store(2u);
            configuration.events.store(2u);
        });
        if_(id == 4u, [&] { configuration.enabled.store(false); });
        Var<std::uint32_t> budget = 1u;
        if_(id == 2u, [&] { budget.store(2u); });
        if_(id == 5u, [&] {
            budget.store(0u);
            configuration.count.store(0u);
        });
        Var<std::uint32_t> exploratory_events = configuration.events.load() ^ 1u;
        if_(id == 4u, [&] { exploratory_events.store(0u); });
        const auto connection = sms_solver::solve(scene, materials, receiver, target, budget.load(),
                                                  normalized(Float3{float3{.1f, .05f, 1.f}}), exploratory_events.load(),
                                                  nullptr, &configuration);
        out.write(id, make_float4(cast<float>(connection.valid.load()), cast<float>(connection.chain.count.load()),
                                  extract<0>(connection.direction.load()), extract<1>(connection.direction.load())));
    };
    const auto pipeline = require(device.compile(kernel));
    CommandEncoder commands;
    require(commands.dispatch(pipeline(output), 6u));
    require(require(device.submit(std::move(commands))).wait());
    const auto values = require(output.download());
    for (unsigned i = 0; i < 6u; ++i) {
        const bool valid = i == 0u || i == 2u;
        check(values[i][0] == float(valid), "fixed configuration endpoint, mismatch and depth support");
        if (valid) {
            check(values[i][1] == (i == 0u ? 1.f : 2.f), "fixed configuration retains its exact event count");
            check(std::abs(values[i][2]) < 1e-5f && std::abs(values[i][3]) < 1e-5f,
                  "fixed configuration converges to the analytic normal-incidence path");
        }
    }
}

void differential(Device &device, bool curved, bool transmission, bool rough) {
    auto host = two_mirrors();
    if (transmission) {
        host.materials[0].kind = MaterialKind::Dielectric;
        host.materials[0].ior = 1.5f;
    }
    if (rough) {
        host.materials[0].u_roughness = .2f;
        host.materials[0].v_roughness = .35f;
        host.materials[0].remap_roughness = false;
    }
    if (curved)
        for (unsigned m = 0; m < 2; ++m)
            for (auto &v : host.meshes[m].vertices) {
                v.normal = normalize(Vec3{m ? -1.f : 1.f, .1f * v.position.y, .15f * v.position.z});
                v.has_normal = true;
            }
    const auto scene = upload_scene(device, host);
    const auto resources = prepare_render_resources(device, host, RenderSettings{.mnee = true});
    auto output = device.create_buffer<float4>(8u);
    Kernel1D kernel = [=](BufferWrite<float4> output) {
        using namespace gpu;
        manifold::Chain chain;
        chain.rough = rough;
        if (rough)
            for_(manifold::max_chain_vertices,
                 [&](UInt i) { chain.offsets.values.write(i, normalized(Float3{float3{.1f, .05f, 1.f}})); });
        chain.count.store(2u);
        chain.valid.store(true);
        for_(2u, [&](UInt i) { chain.vertices.write(i, make_uint2(i, UInt{transmission ? 0u : 1u})); });
        const Surface receiver{Float3{float3{}},
                               Float3{float3{0, 0, 1}},
                               Float3{float3{0, 0, 1}},
                               Float3{float3{0, 0, 1}},
                               Float2{float2{}},
                               Float{0.f},
                               Float{0.f}};
        const manifold::Target target{Float3{float3{0, 0, 2}}, Float3{float3{0, 0, -1}}};
        sms_solver::Vertices vertices;
        vertices.write(scene, UInt{0u}, Hit{Bool{true}, Float{1.f}, UInt{0u}, UInt{0u}, Float2{float2{.28f, .22f}}});
        vertices.write(scene, UInt{1u}, Hit{Bool{true}, Float{1.f}, UInt{1u}, UInt{1u}, Float2{float2{.5f, .28f}}});
        for_(2u, [&](UInt i) {
            const auto block = sms_solver::constraint(scene, resources.materials, receiver, target, chain, vertices, i);
            for_(2u, [&](UInt j) {
                Var<float4> matrix = block.diagonal;
                if_(j < i, [&] { matrix.store(block.lower); });
                if_(j > i, [&] { matrix.store(block.upper); });
                const auto hit = vertices.hit(j);
                const manifold::SmoothNormalDifferential gradient{scene, hit, vertices.normals.read(j)};
                const Frame tangent{vertices.normals.read(j)};
                for_(2u, [&](UInt axis) {
                    Var<float3> direction = tangent.tangent.load();
                    if_(axis == 1u, [&] { direction.store(tangent.bitangent.load()); });
                    const auto shift = make_float2(dot3(gradient.grad_u.load(), direction.load()) * .001f,
                                                   dot3(gradient.grad_v.load(), direction.load()) * .001f);
                    sms_solver::Vertices plus, minus;
                    plus.store(vertices, UInt{2u});
                    minus.store(vertices, UInt{2u});
                    plus.write(scene, j,
                               Hit{hit.hit, hit.t, hit.instance_index, hit.primitive_index, hit.barycentrics + shift});
                    minus.write(scene, j,
                                Hit{hit.hit, hit.t, hit.instance_index, hit.primitive_index, hit.barycentrics - shift});
                    const auto a =
                        sms_solver::constraint(scene, resources.materials, receiver, target, chain, plus, i).residual;
                    const auto b =
                        sms_solver::constraint(scene, resources.materials, receiver, target, chain, minus, i).residual;
                    const auto fd =
                        make_float2((extract<0>(a) - extract<0>(b)) / .002f, (extract<1>(a) - extract<1>(b)) / .002f);
                    Var<float2> analytic = make_float2(extract<0>(matrix.load()), extract<2>(matrix.load()));
                    if_(axis == 1u,
                        [&] { analytic.store(make_float2(extract<1>(matrix.load()), extract<3>(matrix.load()))); });
                    output.write((i * 2u + j) * 2u + axis,
                                 make_float4(extract<0>(analytic.load()), extract<1>(analytic.load()), extract<0>(fd),
                                             extract<1>(fd)));
                });
            });
        });
    };
    const auto pipeline = require(device.compile(kernel));
    CommandEncoder commands;
    require(commands.dispatch(pipeline(output), 1u));
    require(require(device.submit(std::move(commands))).wait());
    const auto values = require(output.download());
    for (const auto &v : values)
        for (unsigned c = 0; c < 2; ++c)
            check(std::isfinite(v[c]) && std::abs(v[c] - v[c + 2]) < 5e-4f * (1.f + std::abs(v[c + 2])),
                  "block constraint differential agrees with independently perturbed barycentric residuals");
}
} // namespace
int main(int argc, char **argv) {
    try {
        auto device = sowilo::test::device(argc > 1 ? argv[1] : "vulkan");
        for (bool rough : {false, true})
            for (bool curved : {false, true})
                for (bool transmission : {false, true}) differential(device, curved, transmission, rough);
        fixed_topology_endpoints(device);
        geometric_event_domain(device);
        allocation_topology_filter(device, false);
        allocation_topology_filter(device, true);
        zero_connection_filter(device);
        std::cout << "SMS block differential tests passed\n";
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
