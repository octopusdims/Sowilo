#include "manifold_curved_scene.hpp"
#include "integrator/sms_solver.hpp"
#include "integrator/sms.hpp"
namespace {
using namespace sowilo::test::manifold_fixture;
gpu::Surface receiver() {
    using namespace gpu;
    return {Float3{float3{}},
            Float3{float3{0, 0, 1}},
            Float3{float3{0, 0, 1}},
            Float3{float3{0, 0, 1}},
            Float2{float2{}},
            Float{0.f},
            Float{0.f}};
}

void seed_multiplicity(Device &device, const HostScene &host, bool glass = false) {
    const auto scene = upload_scene(device, host);
    const auto resources = prepare_render_resources(device, host, RenderSettings{.mnee = true});
    const auto seeds = resources.manifold_seeds.count + 1u;
    const auto count = seeds * (glass ? 2u : 1u);
    std::vector<std::uint32_t> words(count);
    for (unsigned i = 0; i < count; ++i)
        words[i] = static_cast<std::uint32_t>(((2ull * (i % seeds) + 1ull) << 31u) / seeds);
    const auto input = require(device.create_buffer<std::uint32_t>(words));
    auto output = device.create_buffer<float4>(count * 2u);
    auto status = device.create_buffer<uint2>(count);
    Kernel1D kernel = [=](BufferRead<std::uint32_t> input, BufferWrite<float4> output, BufferWrite<uint2> status) {
        const auto i = dispatch_id().x;
        const auto surface = receiver();
        const auto connection = gpu::manifold::sample(
            scene, resources.materials, resources.lights, resources.light_sampler, resources.manifold_seeds, surface,
            UInt{1u}, UInt{1234567u}, Float{.37f}, Float{.61f}, input.read(i), i / seeds);
        Var<runes::float3> value = float3{};
        Var<std::uint32_t> invalid = 0u, mirror = ~0u;
        if_(connection.path.valid.load(), [&] {
            const auto incoming =
                gpu::manifold::incident_radiance(scene, resources.materials, resources.volumes, surface, connection,
                                                 UInt{~0u}, UInt{891u}, invalid, {}, {});
            value.store(gpu::scale(incoming * Float3{to_runes(albedo)},
                                   extract<2>(connection.path.direction.load()) / float(std::numbers::pi)));
            mirror.store(extract<0>(connection.path.chain.vertices.read(0u)));
        });
        output.write(i * 2u, gpu::pack(value.load(), connection.root_pmf.load()));
        output.write(i * 2u + 1u, gpu::pack(connection.light.position.load(), connection.light.pdf.value.load()));
        status.write(i, make_uint2(mirror.load(), invalid.load()));
    };
    const auto pipeline = require(device.compile(kernel));
    CommandEncoder commands;
    require(commands.dispatch(pipeline(input, output, status), count));
    require(require(device.submit(std::move(commands))).wait());
    const auto values = require(output.download());
    const auto flags = require(status.download());
    std::array<unsigned, 2> multiplicity{};
    Vec3 sum{};
    for (unsigned i = 0; i < count; ++i) {
        check(flags[i][1] == 0u, "seed-bank visibility has no numerical failure");
        if (flags[i][0] != ~0u) {
            check(flags[i][0] < 2u, "every manifold root belongs to a mirror");
            ++multiplicity[flags[i][0]];
        }
        sum = sum + Vec3{values[i * 2u][0], values[i * 2u][1], values[i * 2u][2]};
    }
    check(multiplicity[0] > 1u && multiplicity[1] > 1u, "both roots have duplicate seeds");
    check(multiplicity[0] + multiplicity[1] < count, "failed direct seed retains probability mass");
    for (unsigned i = 0; i < count; ++i)
        if (flags[i][0] != ~0u)
            near(values[i * 2u][3], double(multiplicity[flags[i][0]]) / count,
                 "root PMF equals independently enumerated seed multiplicity", 1e-6);
    const auto point = values[1];
    auto expected = mirror_integrand(point[0], point[1], glass);
    for (auto &value : expected) value /= point[3];
    radiance_near(sum / static_cast<float>(count), radiance(expected),
                  "N/k weighting sums both unique reflection roots exactly once", .001);
}

void path_ownership(Device &device, const HostScene &host, bool glass = false) {
    const auto scene = upload_scene(device, host);
    const auto resources = prepare_render_resources(device, host, RenderSettings{.mnee = true});
    auto output = device.create_buffer<uint2>(4u);
    Kernel1D kernel = [=](BufferWrite<uint2> output) {
        const auto i = dispatch_id().x;
        auto surface = receiver();
        Var<float> side = -1.f;
        if_(i == 1u, [&] { side.store(1.f); });
        const auto direction = gpu::normalized(make_float3(side.load(), Float{0.f}, Float{1.f}));
        const auto origin = gpu::offset_ray_origin(surface.position.load(), surface.ng.load(), direction,
                                                   surface.position_error.load());
        const auto hit = gpu::trace_scene(scene, gpu::Ray{origin, direction, Float{0.f}, Float{10.f}});
        const auto vertex = gpu::manifold::interaction(scene, resources.materials, hit, direction);
        const auto scattered =
            glass ? gpu::sample_smooth_dielectric(vertex.material, vertex.surface, Float{0.f},
                                                  gpu::TransportMode::Radiance)
                  : gpu::sample_conductor(vertex.material, vertex.surface, Float{.5f}, Float{.5f}, Float{.5f});
        gpu::manifold::PathState state;
        state.start(surface, direction, UInt{1u});
        state.scatter(scene, resources.materials, hit, vertex.surface, vertex.material, scattered, UInt{0u});
        auto emitter = receiver();
        emitter.position.store(float3{0, 0, 2});
        emitter.ng.store(float3{0, 0, -1});
        emitter.ns.store(float3{0, 0, -1});
        const auto owns = state.owns(scene, resources.materials, resources.manifold_seeds, emitter);
        const auto event = static_cast<unsigned>(gpu::manifold::Event::Reflection);
        state.chain.vertices.write(0u, make_uint2(1u - i, UInt{event}));
        const auto wrong_instance = state.owns(scene, resources.materials, resources.manifold_seeds, emitter);
        state.chain.vertices.write(0u, make_uint2(i, UInt{static_cast<unsigned>(gpu::manifold::Event::Transmission)}));
        const auto wrong_event = state.owns(scene, resources.materials, resources.manifold_seeds, emitter);
        output.write(i * 2u, make_uint2(cast<unsigned>(owns), state.chain.count.load()));
        output.write(i * 2u + 1u, make_uint2(cast<unsigned>(wrong_instance), cast<unsigned>(wrong_event)));
    };
    const auto pipeline = require(device.compile(kernel));
    CommandEncoder commands;
    require(commands.dispatch(pipeline(output), 2u));
    require(require(device.submit(std::move(commands))).wait());
    const auto values = require(output.download());
    for (unsigned i = 0; i < 2; ++i) {
        check(values[i * 2u][0] == 1u && values[i * 2u][1] == 1u, "PT replay owns each real mirror connection");
        check(values[i * 2u + 1u][0] == 0u, "identical direction/count with another instance is not the same root");
        check(values[i * 2u + 1u][1] == 0u, "identical direction/instance with another event is not the same root");
    }
}

void mixed_chain(Device &device) {
    HostScene host;
    host.camera = {{0, 0, .2f}, {0, 0, 0}, {0, 1, 0}};
    host.materials.push_back({.name = "glass", .kind = MaterialKind::Dielectric, .roughness = 0.f, .ior = 1.5f});
    host.materials.push_back({.name = "mirror",
                              .kind = MaterialKind::Conductor,
                              .eta = {.2f, .8f, 1.4f},
                              .k = {3.5f, 2.3f, 1.7f},
                              .roughness = 0.f});
    host.media.push_back({.name = "clear glass", .kind = MediumKind::Vacuum, .ior = 1.5f});
    host.media.push_back({.name = "behind mirror", .kind = MediumKind::Homogeneous, .sigma_a = {100, 100, 100}});
    host.meshes.push_back(make_box_mesh({-10, -10, .5f}, {10, 10, 1}));
    host.instances.push_back(
        {.name = "glass slab", .reverse_orientation = true, .medium_interface = MediumInterface{0u, ~0u}});
    host.meshes.push_back(make_quad_mesh({-10, -10, 2}, {-10, 10, 2}, {10, 10, 2}, {10, -10, 2}));
    host.instances.push_back(
        {.name = "mirror", .mesh_index = 1u, .material_index = 1u, .medium_interface = MediumInterface{1u, ~0u}});
    const auto scene = upload_scene(device, host);
    const auto resources = prepare_render_resources(device, host, RenderSettings{.mnee = true});
    auto output = device.create_buffer<float4>(8u);
    auto status = device.create_buffer<uint2>(2u);
    Kernel1D kernel = [=](BufferWrite<float4> output, BufferWrite<uint2> status) {
        const auto i = dispatch_id().x;
        const auto surface = receiver();
        gpu::manifold::LightConnection connection;
        connection.light.position.store(float3{.8f, 0, 0});
        connection.light.normal.store(float3{0, 0, 1});
        connection.light.radiance.store(to_runes(emission));
        connection.light.pdf.store(gpu::area_pdf(Float{1.f}));
        connection.path.store(gpu::manifold::solve(
            scene, resources.materials, surface,
            gpu::manifold::Target{connection.light.position.load(), connection.light.normal.load()}, 4u + i,
            Float3{float3{0, 0, 1}}));
        Var<std::uint32_t> invalid = 0u;
        Var<runes::float3> incident = float3{};
        if_(connection.path.valid.load(), [&] {
            incident.store(gpu::manifold::incident_radiance(scene, resources.materials, resources.volumes, surface,
                                                            connection, UInt{0u}, UInt{731u}, invalid, {}, {}));
        });
        output.write(i * 4u, gpu::pack(connection.path.direction.load(), connection.path.geometry.load()));
        output.write(i * 4u + 1u,
                     gpu::pack(connection.path.last_direction.load(), cast<float>(connection.path.vertices.load())));
        output.write(i * 4u + 2u, gpu::pack(connection.path.weight.load(), Float{0.f}));
        output.write(i * 4u + 3u, gpu::pack(incident.load(), Float{0.f}));
        status.write(i, make_uint2(cast<unsigned>(connection.path.valid.load()), invalid.load()));
    };
    const auto pipeline = require(device.compile(kernel));
    CommandEncoder commands;
    require(commands.dispatch(pipeline(output, status), 2u));
    require(require(device.submit(std::move(commands))).wait());
    const auto values = require(output.download());
    const auto flags = require(status.download());
    check(flags[0][0] == 0u,
          "four events cannot complete transmission/transmission/reflection/transmission/transmission");
    check(flags[1][0] == 1u && flags[1][1] == 0u && values[5][3] == 5.f,
          "five events complete the mixed glass/mirror chain without numerical failure");

    // Unfold the mirror to z=4. The optical path then crosses one metre of
    // glass and three metres of air, reducing Snell's law to a scalar equation.
    double lo = 0., hi = std::numbers::pi / 2.;
    for (unsigned iteration = 0; iteration < 90; ++iteration) {
        const double theta = .5 * (lo + hi), glass_theta = std::asin(std::sin(theta) / 1.5);
        if (3. * std::tan(theta) + std::tan(glass_theta) < .8)
            lo = theta;
        else
            hi = theta;
    }
    const double theta = .5 * (lo + hi), sine = std::sin(theta), cosine = std::cos(theta);
    const double glass_cosine = std::sqrt(1. - sine * sine / (1.5 * 1.5));
    const double radial_derivative = 3. / (cosine * cosine) + cosine / (1.5 * std::pow(glass_cosine, 3));
    const double geometry = sine / (.8 * radial_derivative);
    const double rs = (cosine - 1.5 * glass_cosine) / (cosine + 1.5 * glass_cosine);
    const double rp = (1.5 * cosine - glass_cosine) / (1.5 * cosine + glass_cosine);
    const double transmission = std::pow(1. - .5 * (rs * rs + rp * rp), 4);
    near(values[4][0], sine, "mixed chain initial Snell direction", .0005);
    near(values[4][2], cosine, "mixed chain initial cosine", .0005);
    near(values[5][0], sine, "mixed chain preserves tangential direction", .0005);
    near(values[5][2], -cosine, "mixed chain returns to the receiver plane", .0005);
    near(values[4][3], geometry, "mixed chain unfolded endpoint Jacobian", .0005);
    for (unsigned channel = 0; channel < 3; ++channel) {
        const double weight = transmission * fresnel(cosine, channel);
        near(values[6][channel], weight, "four glass Fresnel factors and RGB mirror factor", .0005);
        const std::array<double, 3> source{emission.x, emission.y, emission.z};
        near(values[7][channel], source[channel] * weight * geometry,
             "reflection stays outside the absorbing medium behind the mirror", .001);
    }
}

// An independent double-precision ray tracer locates the physical roots. It
// uses neither the GPU intersection nor its normal/BSDF/manifold helpers.
Double3 glass_endpoint64(const Mesh &sphere, Double3 origin, Double3 direction) {
    for (unsigned interface = 0; interface < 2; ++interface) {
        double nearest = 100.;
        Double3 normal{};
        for (const auto &triangle : sphere.triangles) {
            const auto &a = sphere.vertices[triangle[0]], &b = sphere.vertices[triangle[1]],
                       &c = sphere.vertices[triangle[2]];
            const auto e1 = double3(b.position) - double3(a.position), e2 = double3(c.position) - double3(a.position),
                       p = cross64(direction, e2);
            const auto determinant = dot64(e1, p);
            if (std::abs(determinant) < 1e-15) continue;
            const auto t = origin - double3(a.position), q = cross64(t, e1);
            const auto u = dot64(t, p) / determinant, v = dot64(direction, q) / determinant;
            const auto distance = dot64(e2, q) / determinant;
            if (u < 0. || v < 0. || u + v > 1. || distance <= 1e-8 || distance >= nearest) continue;
            nearest = distance;
            normal = normalize64(double3(a.normal) * (1. - u - v) + double3(b.normal) * u + double3(c.normal) * v);
        }
        check(nearest < 100., "independent curved-glass path intersects both interfaces");
        origin = origin + direction * nearest;
        if (dot64(normal, direction) > 0.) normal = normal * -1.;
        const double mu = interface == 0u ? 1. / 1.5 : 1.5, ci = -dot64(normal, direction);
        const double ct2 = 1. - mu * mu * (1. - ci * ci);
        check(ct2 > 0., "independent curved-glass root has no total internal reflection");
        direction = normalize64(direction * mu + normal * (mu * ci - std::sqrt(ct2)));
    }
    return origin + direction * ((3. - origin.z) / direction.z);
}

Vec3 glass_root64(const Mesh &sphere, double lo, double hi) {
    const auto evaluate = [&](double theta) {
        return glass_endpoint64(sphere, {.01, 0, .1}, {std::sin(theta), 0, std::cos(theta)}).x;
    };
    double sign = evaluate(lo);
    check(sign * evaluate(hi) < 0., "independent root bracket changes sign");
    for (unsigned iteration = 0; iteration < 60; ++iteration) {
        const double middle = .5 * (lo + hi), value = evaluate(middle);
        if ((sign < 0.) == (value < 0.)) {
            lo = middle;
            sign = value;
        } else
            hi = middle;
    }
    const double theta = .5 * (lo + hi);
    const Double3 direction{std::sin(theta), 0, std::cos(theta)};
    const auto endpoint = glass_endpoint64(sphere, {.01, 0, .1}, direction);
    check(std::hypot(endpoint.x, endpoint.y) < 1e-9, "FP64 curved-glass root reaches the emitter centre");
    return single3(direction);
}

void local_curved_roots(Device &device) {
    const auto host = curved_glass();
    const auto &sphere = host.meshes.front();
    const std::vector<float3> reference{to_runes(glass_root64(sphere, -.32, -.26)),
                                        to_runes(glass_root64(sphere, .025, .08)),
                                        to_runes(glass_root64(sphere, .19, .25))};
    const auto input = require(device.create_buffer<float3>(reference));
    const auto scene = upload_scene(device, host);
    const auto resources = prepare_render_resources(device, host, RenderSettings{.mnee = true});
    auto output = device.create_buffer<float4>(9u);
    Kernel1D kernel = [=](BufferRead<float3> input, BufferWrite<float4> output) {
        const auto i = dispatch_id().x;
        if_(i >= 9u, [&] { return_(); });
        const auto floor = gpu::trace_scene(
            scene, gpu::Ray{Float3{float3{.01f, 0, .15f}}, Float3{float3{0, 0, -1}}, Float{0.f}, Float{.1f}});
        const auto receiver = gpu::surface_interaction(scene, floor, Float3{float3{0, 0, 1}}, Float{0.f});
        const gpu::manifold::Target target{Float3{float3{0, 0, 3}}, Float3{float3{0, 0, -1}}};
        const auto exact = input.read(i / 3u);
        const auto perturb = make_float3((cast<float>(i % 3u) - 1.f) * .0002f, Float{0.f}, Float{0.f});
        const auto local = gpu::sms_solver::solve(scene, resources.materials, receiver, target, UInt{2u},
                                                  gpu::normalized(exact + perturb), UInt{0u});
        const auto polish =
            gpu::manifold::solve(scene, resources.materials, receiver, target, UInt{2u}, exact, UInt{0u});
        const auto delta = local.direction.load() - polish.direction.load();
        output.write(i, make_float4(cast<float>(local.valid.load() & polish.valid.load()),
                                    cast<float>(local.reversed.load() == polish.reversed.load()),
                                    gpu::dot3(delta, delta), local.geometry.load() / polish.geometry.load()));
    };
    const auto pipeline = require(device.compile(kernel));
    CommandEncoder commands;
    require(commands.dispatch(pipeline(input, output), 9u));
    require(require(device.submit(std::move(commands))).wait());
    for (const auto &v : require(output.download())) {
        check(v[0] > 0.f && v[1] > 0.f, "local solver recovers all three curved glass roots and their orientations");
        check(v[2] < 1e-8f && std::abs(v[3] - 1.f) < .005f,
              "local glass roots preserve direction and transfer Jacobian");
    }
}

void random_curved_roots(Device &device) {
    const auto host = curved_glass();
    const std::array reference{glass_root64(host.meshes.front(), -.32, -.26),
                               glass_root64(host.meshes.front(), .025, .08),
                               glass_root64(host.meshes.front(), .19, .25)};
    const auto scene = upload_scene(device, host);
    const auto resources =
        prepare_render_resources(device, host, RenderSettings{.mnee = true, .manifold_method = ManifoldMethod::Sms});
    constexpr unsigned trials = 8192;
    auto output = device.create_buffer<float4>(trials);
    auto status = device.create_buffer<uint2>(trials);
    Kernel1D kernel = [=](BufferWrite<float4> output, BufferWrite<uint2> status) {
        const auto i = dispatch_id().x;
        if_(i >= trials, [&] { return_(); });
        const auto floor = gpu::trace_scene(
            scene, gpu::Ray{Float3{float3{.01f, 0, .15f}}, Float3{float3{0, 0, -1}}, Float{0.f}, Float{.1f}});
        const auto surface = gpu::surface_interaction(scene, floor, Float3{float3{0, 0, 1}}, Float{0.f});
        const gpu::manifold::Target target{Float3{float3{0, 0, 3}}, Float3{float3{0, 0, -1}}};
        Var<std::uint32_t> rng = i * 747796405u + 2891336453u;
        const auto candidate =
            gpu::sms::sample_root(scene, resources.materials, resources.manifold_seeds, surface, target, UInt{2u}, rng);
        output.write(i, gpu::pack(candidate.direction.load(), cast<float>(candidate.valid.load())));
        status.write(i, make_uint2(candidate.failure.load(), gpu::manifold::event_mask(candidate.chain)));
    };
    const auto pipeline = require(device.compile(kernel));
    CommandEncoder commands;
    require(commands.dispatch(pipeline(output, status), trials));
    require(require(device.submit(std::move(commands))).wait());
    const auto values = require(output.download());
    const auto flags = require(status.download());
    std::array<unsigned, 3> roots{};
    std::array<unsigned, 6> failures{};
    for (unsigned i = 0; i < trials; ++i) {
        check(flags[i][0] < failures.size(), "random root trial returns a defined failure classification");
        ++failures[flags[i][0]];
        if (values[i][3] > 0.f && flags[i][1] == 0u)
            for (unsigned root = 0; root < roots.size(); ++root) {
                const auto d = Vec3{values[i][0], values[i][1], values[i][2]} - reference[root];
                if (dot(d, d) < 1e-8f) ++roots[root];
            }
    }
    std::cout << "random curved root counts=" << roots[0] << ',' << roots[1] << ',' << roots[2] << " of " << trials
              << "; failure classes=";
    for (const auto n : failures) std::cout << n << ',';
    std::cout << std::endl;
    for (const auto n : roots)
        check(n > 0u, "global area/sphere initialization reaches every independently known root");
}

void root_orientation(Device &device) {
    auto output = device.create_buffer<uint2>(1u);
    Kernel1D kernel = [=](BufferWrite<uint2> output) {
        gpu::manifold::Connection candidate;
        candidate.valid.store(true);
        candidate.direction.store(float3{0, 0, 1});
        candidate.chain.valid.store(true);
        candidate.chain.count.store(1u);
        candidate.chain.vertices.write(
            0u, make_uint2(UInt{7u}, UInt{static_cast<unsigned>(gpu::manifold::Event::Transmission)}));
        const auto nearby = gpu::normalized(Float3{float3{5e-5f, 0, 1}});
        const auto same = gpu::manifold::same_root(candidate, candidate.chain, nearby, Bool{false});
        const auto opposite = gpu::manifold::same_root(candidate, candidate.chain, nearby, Bool{true});
        output.write(0u, make_uint2(cast<unsigned>(same), cast<unsigned>(opposite)));
    };
    const auto pipeline = require(device.compile(kernel));
    CommandEncoder commands;
    require(commands.dispatch(pipeline(output), 1u));
    require(require(device.submit(std::move(commands))).wait());
    const auto values = require(output.download());
    check(values[0][0] == 1u, "nearby numerical copies with one orientation share their root");
    check(values[0][1] == 0u, "opposite fold orientations remain distinct inside the angular tolerance");
}

void curved_path_ownership(Device &device) {
    const auto host = curved_glass();
    const auto &sphere = host.meshes.front();
    const std::vector<float3> reference{to_runes(glass_root64(sphere, -.32, -.26)),
                                        to_runes(glass_root64(sphere, .025, .08)),
                                        to_runes(glass_root64(sphere, .19, .25))};
    const auto input = require(device.create_buffer<float3>(reference));
    const auto scene = upload_scene(device, host);
    const auto resources = prepare_render_resources(device, host, RenderSettings{.mnee = true});
    auto centre_seeds = resources.manifold_seeds;
    centre_seeds.count = 1u;
    const unsigned bank_size = resources.manifold_seeds.count + 1u, count = 3u + bank_size;
    auto output = device.create_buffer<float4>(count);
    auto status = device.create_buffer<uint2>(count * 3u);
    Kernel1D kernel = [=](BufferRead<float3> input, BufferWrite<float4> output, BufferWrite<uint2> status) {
        const auto i = dispatch_id().x;
        Var<float> x = .01f;
        if_(i >= 3u, [&] { x.store(.018f); });
        const auto floor = gpu::trace_scene(scene, gpu::Ray{make_float3(x.load(), Float{0.f}, Float{.15f}),
                                                            Float3{float3{0, 0, -1}}, Float{0.f}, Float{.1f}});
        const auto surface = gpu::surface_interaction(scene, floor, Float3{float3{0, 0, 1}}, Float{0.f});
        const gpu::manifold::Target target{Float3{float3{0, 0, 3}}, Float3{float3{0, 0, -1}}};
        Var<runes::float3> direction = float3{};
        Var<bool> solved = true;
        if_else(
            i < 3u, [&] { direction.store(input.read(i)); },
            [&] {
                const auto connection = gpu::manifold::solve(
                    scene, resources.materials, surface, target, UInt{2u},
                    gpu::manifold::seed_direction(resources.manifold_seeds, scene, surface.position.load(),
                                                  target.position, i - 3u));
                direction.store(connection.direction.load());
                solved.store(connection.valid.load());
            });
        Var<std::uint32_t> full = 0u, centre = 0u, interfaces = 0u;
        Var<bool> reached = false;
        Var<float> error = 0.f;
        if_(solved.load(), [&] {
            direction.store(gpu::scale(direction.load(), 1.f / sqrt(gpu::dot3(direction.load(), direction.load()))));
            output.write(i, gpu::pack(direction.load(), Float{0.f}));
            gpu::manifold::PathState state;
            state.start(surface, direction.load(), UInt{2u});
            Var<runes::float3> origin = gpu::offset_ray_origin(surface.position.load(), surface.ng.load(),
                                                               direction.load(), surface.position_error.load());
            for_(0u, 3u, 1u, [&](UInt bounce) {
                const auto hit =
                    gpu::trace_scene(scene, gpu::Ray{origin.load(), direction.load(), Float{0.f}, Float{100.f}});
                if_(!hit.hit, [&] { break_(); });
                const auto vertex = gpu::manifold::interaction(scene, resources.materials, hit, direction.load());
                if_(hit.instance_index == 2u, [&] {
                    reached.store(true);
                    interfaces.store(state.chain.count.load());
                    const auto delta = vertex.surface.position.load() - target.position;
                    error.store(sqrt(gpu::dot3(delta, delta)));
                    full.store(cast<unsigned>(
                        state.owns(scene, resources.materials, resources.manifold_seeds, vertex.surface)));
                    centre.store(cast<unsigned>(state.owns(scene, resources.materials, centre_seeds, vertex.surface)));
                    break_();
                });
                const auto scattered = gpu::sample_smooth_dielectric(vertex.material, vertex.surface, Float{1.f},
                                                                     gpu::TransportMode::Radiance);
                if_(!gpu::valid_scatter_pdf(scattered), [&] { break_(); });
                state.scatter(scene, resources.materials, hit, vertex.surface, vertex.material, scattered, 1u - bounce);
                direction.store(
                    gpu::scale(scattered.wi.load(), 1.f / sqrt(gpu::dot3(scattered.wi.load(), scattered.wi.load()))));
                origin.store(gpu::offset_ray_origin(vertex.surface.position.load(), vertex.surface.ng.load(),
                                                    direction.load(), vertex.surface.position_error.load()));
            });
        });
        status.write(i * 3u, make_uint2(cast<unsigned>(solved.load()), cast<unsigned>(reached.load())));
        status.write(i * 3u + 1u, make_uint2(full.load(), centre.load()));
        status.write(i * 3u + 2u, make_uint2(interfaces.load(), bitcast<unsigned>(error.load())));
    };
    const auto pipeline = require(device.compile(kernel));
    CommandEncoder commands;
    require(commands.dispatch(pipeline(input, output, status), count));
    require(require(device.submit(std::move(commands))).wait());
    const auto flags = require(status.download());
    const auto values = require(output.download());
    unsigned covered = 0u;
    for (unsigned i = 0; i < count; ++i) {
        if (!flags[i * 3u][0]) continue;
        check(flags[i * 3u][1] == 1u && flags[i * 3u + 2u][0] == 2u,
              "curved PT path reaches the area light through two dielectric events");
        check(std::bit_cast<float>(flags[i * 3u + 2u][1]) < 2e-5f,
              "actual curved-glass PT endpoint agrees with the independent target");
        if (i < 3u) {
            check(flags[i * 3u + 1u][1] == (i == 1u ? 1u : 0u),
                  "centre seed owns its root and preserves both uncovered roots of the same dielectric chain");
        } else {
            ++covered;
            check(flags[i * 3u + 1u][0] == 1u,
                  "near-fold MNEE root remains owned after actual PT scattering and ray offsets");
            check(values[i][2] > .9f, "near-fold root points toward the caster");
        }
    }
    check(covered >= 3u, "near-fold regression exercises multiple deterministic seeds");
}

Vec3 render_mean(Device &device, const HostScene &host, bool mnee, SamplerKind sampler, unsigned spp) {
    const auto scene = upload_scene(device, host);
    const RenderSettings settings{.seed = 92717, .depth = 2, .sampler = sampler, .mnee = mnee};
    const auto resources = prepare_render_resources(device, host, settings);
    MegaPathIntegrator integrator(device, scene, resources, 8, 8, settings);
    (void)integrator.render_batch(spp);
    check(integrator.numerical_failure_pixels() == 0u, "two-mirror render has no numerical failure");
    const auto film = integrator.film();
    Vec3 sum{};
    for (std::size_t i = 0; i < film.sums().size(); ++i) sum = sum + film.average(i);
    return sum / static_cast<float>(film.sums().size());
}
} // namespace

int main(int argc, char **argv) {
    try {
        auto device = sowilo::test::device(argc > 1 ? argv[1] : "vulkan");
        check(device.capabilities().ray_tracing, "manifold root tests require ray queries");
        if (argc > 2 && std::string_view{argv[2]} == "local") {
            local_curved_roots(device);
            random_curved_roots(device);
            std::cout << "local curved root tests passed\n";
            return 0;
        }
        const auto host = two_mirrors();
        std::cout << "checking conductor root probabilities" << std::endl;
        seed_multiplicity(device, host);
        auto glass = two_mirrors();
        glass.materials[0].kind = MaterialKind::Dielectric;
        glass.materials[0].ior = 1.5f;
        glass.media.push_back({.name = "absorber behind glass",
                               .kind = MediumKind::Homogeneous,
                               .sigma_a = {4.f, 8.f, 12.f},
                               .ior = 1.5f});
        glass.instances[0].medium_interface = MediumInterface{0u, ~0u};
        glass.instances[1].medium_interface = MediumInterface{0u, ~0u};
        std::cout << "checking dielectric root probabilities and absorbing boundary" << std::endl;
        seed_multiplicity(device, glass, true);
        std::cout << "checking conductor PT ownership" << std::endl;
        path_ownership(device, host);
        std::cout << "checking dielectric PT ownership" << std::endl;
        path_ownership(device, glass, true);
        std::cout << "checking mixed chain" << std::endl;
        mixed_chain(device);
        std::cout << "checking root orientation" << std::endl;
        root_orientation(device);
        std::cout << "checking curved ownership" << std::endl;
        curved_path_ownership(device);
        std::cout << "checking rendered energy" << std::endl;
        const auto expected = quadrature();
        const auto ordinary = render_mean(device, host, false, SamplerKind::Independent, 8192u);
        radiance_near(ordinary, expected, "ordinary PT agrees with direct plus two virtual-image integrals", .03);
        for (const auto sampler : {SamplerKind::Independent, SamplerKind::Sobol}) {
            const auto manifold = render_mean(device, host, true, sampler, 1024u);
            const auto label = std::string{sampler_name(sampler)} + " multi-root MNEE";
            radiance_near(manifold, expected, label + " preserves both roots and direct lighting", .012);
            radiance_near(manifold, ordinary, label + " agrees with ordinary PT", .04);
        }
        std::cout << "manifold multi-root tests passed\n";
        return 0;
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
