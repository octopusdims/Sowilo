#include "integrator/manifold.hpp"
#include "integrator/manifold_lighting.hpp"
#include "integrator/mega_path.hpp"
#include "renderer/resources.hpp"
#include "scene/gpu_scene.hpp"
#include "surface/gpu_materials.hpp"
#include "test_device.hpp"
#include "volume/phase.hpp"
#include "volume/guided_phase.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <complex>
#include <iostream>
#include <numbers>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace {
using namespace sowilo;
using namespace runes;
using sowilo::test::require;
namespace gpu = sowilo::gpu;

void check(bool value, const std::string &message) {
    if (!value) throw std::runtime_error(message);
}
void near(double actual, double expected, const std::string &message, double tolerance = 3e-4) {
    check(std::isfinite(actual) && std::abs(actual - expected) <= tolerance * (1. + std::abs(expected)),
          message + ": actual=" + std::to_string(actual) + ", expected=" + std::to_string(expected));
}

HostScene slab() {
    HostScene host;
    host.materials.push_back({.name = "glass", .kind = MaterialKind::Dielectric, .roughness = 0.f, .ior = 1.5f});
    host.meshes.push_back(make_box_mesh({-10, -10, 1}, {10, 10, 2}));
    // Room boxes are wound inward; this instance represents a solid slab.
    host.instances.push_back({.name = "slab", .reverse_orientation = true});
    return host;
}

struct Result {
    bool valid;
    unsigned vertices;
    Vec3 direction, last_direction, weight;
    float geometry;
};

std::vector<Result> connections(Device &device, const HostScene &host, std::span<const float4> queries,
                                Vec3 target_normal = {0, 0, -1}, std::optional<Vec3> seed = {}) {
    const auto scene = upload_scene(device, host);
    const auto materials = upload_materials(device, host);
    const auto input = require(device.create_buffer<float4>(queries));
    auto output = device.create_buffer<float4>(queries.size() * 3);
    auto status = device.create_buffer<uint2>(queries.size());
    Kernel1D kernel = [=](BufferRead<float4> input, BufferWrite<float4> output, BufferWrite<uint2> status) {
        const auto i = dispatch_id().x;
        const auto query = input.read(i);
        gpu::Surface receiver{gpu::Float3{runes::float3{}},
                              gpu::Float3{runes::float3{}},
                              gpu::Float3{runes::float3{}},
                              gpu::Float3{runes::float3{}},
                              gpu::Float2{runes::float2{}},
                              gpu::Float{0.f},
                              gpu::Float{0.f}};
        receiver.position.store(float3{0, 0, 0});
        receiver.ng.store(float3{0, 0, 1});
        receiver.ns.store(float3{0, 0, 1});
        receiver.wo.store(float3{0, 0, 1});
        receiver.uv.store(float2{});
        receiver.footprint_u.store(0.f);
        receiver.footprint_v.store(0.f);
        const gpu::manifold::Target target{make_float3(extract<0>(query), extract<1>(query), extract<2>(query)),
                                           Float3{to_runes(target_normal)}};
        const auto result =
            seed ? gpu::manifold::solve(scene, materials, receiver, target, cast<unsigned>(extract<3>(query)),
                                        gpu::normalized(Float3{to_runes(*seed)}))
                 : gpu::manifold::solve(scene, materials, receiver, target, cast<unsigned>(extract<3>(query)));
        output.write(i * 3u, gpu::pack(result.direction.load(), result.geometry.load()));
        output.write(i * 3u + 1u, gpu::pack(result.last_direction.load(), Float{0.f}));
        output.write(i * 3u + 2u, gpu::pack(result.weight.load(), Float{0.f}));
        status.write(i, make_uint2(cast<unsigned>(result.valid.load()), result.vertices.load()));
    };
    const auto pipeline = require(device.compile(kernel));
    CommandEncoder commands;
    require(commands.dispatch(pipeline(input, output, status), static_cast<unsigned>(queries.size())));
    require(require(device.submit(std::move(commands))).wait());
    const auto values = require(output.download());
    const auto flags = require(status.download());
    std::vector<Result> result;
    for (std::size_t i = 0; i < queries.size(); ++i) {
        const auto &a = values[i * 3], &b = values[i * 3 + 1], &c = values[i * 3 + 2];
        result.push_back(
            {flags[i][0] != 0, flags[i][1], {a[0], a[1], a[2]}, {b[0], b[1], b[2]}, {c[0], c[1], c[2]}, a[3]});
    }
    return result;
}

struct SlabReference {
    double sine, cosine, geometry, transmission;
};
SlabReference slab_reference(double offset, double eta) {
    // Snell's law reduces a parallel slab to a scalar radial mapping. Its
    // analytic derivative converts annular receiver solid angle to target area.
    const double radius = std::abs(offset);
    double lo = 0., hi = std::numbers::pi / 2.;
    for (unsigned i = 0; i < 80; ++i) {
        const double theta = (lo + hi) * .5;
        const double theta_glass = std::asin(std::sin(theta) / eta);
        if (2. * std::tan(theta) + std::tan(theta_glass) < radius)
            lo = theta;
        else
            hi = theta;
    }
    const double theta = (lo + hi) * .5;
    const double sine = std::sin(theta), cosine = std::cos(theta);
    const double cosine_glass = std::sqrt(1. - sine * sine / (eta * eta));
    const double derivative = 2. / (cosine * cosine) + cosine / (eta * std::pow(cosine_glass, 3));
    const double geometry = radius == 0 ? 1. / std::pow(2. + 1. / eta, 2) : sine / (radius * derivative);
    const double rs = (cosine - eta * cosine_glass) / (cosine + eta * cosine_glass);
    const double rp = (eta * cosine - cosine_glass) / (eta * cosine + cosine_glass);
    const double fresnel = .5 * (rs * rs + rp * rp);
    return {std::copysign(sine, offset), cosine, geometry, (1. - fresnel) * (1. - fresnel)};
}

void check_slab(const Result &actual, double offset, double eta, const std::string &label) {
    const auto expected = slab_reference(offset, eta);
    check(actual.valid, label + " has a refracted connection");
    check(actual.vertices == 2u, label + " crosses both slab interfaces");
    near(actual.direction.x, expected.sine, label + " initial Snell direction");
    near(actual.direction.y, 0., label + " radial plane");
    near(actual.direction.z, expected.cosine, label + " initial direction cosine");
    near(actual.last_direction.x, expected.sine, label + " parallel outgoing direction");
    near(actual.last_direction.z, expected.cosine, label + " outgoing direction cosine");
    near(actual.geometry, expected.geometry, label + " solid-angle/area Jacobian");
    near(actual.weight.x, expected.transmission, label + " Fresnel and reciprocal eta factors");
    near(actual.geometry * actual.weight.x, expected.geometry * expected.transmission,
         label + " transmitted irradiance per unit source radiance and area");
}

void planar_connections(Device &device) {
    auto host = slab();
    const std::vector<float4> queries{{0, 0, 3, 2},    {.25f, 0, 3, 2}, {.8f, 0, 3, 2}, {1.5f, 0, 3, 2},
                                      {-1.f, 0, 3, 2}, {0, 0, 3, 0},    {0, 0, 3, 1}};
    const auto result = connections(device, host, queries);
    for (unsigned i = 0; i < 5; ++i) check_slab(result[i], queries[i][0], 1.5, "slab " + std::to_string(i));
    check(!result[5].valid && !result[6].valid, "insufficient path depth cannot connect through both interfaces");

    host.materials[0].roughness = .1f;
    check(!connections(device, host, std::span{queries}.first(1))[0].valid,
          "rough dielectric is outside the smooth manifold strategy");
}

void boundary_orientation(Device &device) {
    auto host = slab();
    host.materials[0].ior = 2.f;
    host.media.push_back({.name = "glass", .kind = MediumKind::Vacuum, .ior = 1.5f});
    host.instances[0].medium_interface = MediumInterface{0u, ~0u};
    host.instances[0].object_to_world(0, 0) = -1.f;
    host.instances[0].source_orientation = true;
    const std::vector<float4> queries{{0, 0, 3, 2}, {.8f, 0, 3, 2}};
    const auto result = connections(device, host, queries);
    for (unsigned i = 0; i < queries.size(); ++i)
        check_slab(result[i], queries[i][0], 1.5, "mirrored medium boundary " + std::to_string(i));
}

struct Layer {
    double length, index;
};
struct LayerReference {
    Vec3 first, last;
    double geometry, weight;
};
LayerReference layer_reference(std::span<const Layer> layers, double offset) {
    // All interfaces are parallel. Tangential optical momentum p=n*sin(theta)
    // is conserved, reducing the independent oracle to one scalar equation.
    double lo = 0., hi = layers.front().index;
    for (const auto layer : layers) hi = std::min(hi, layer.index);
    const double radius = std::abs(offset);
    for (unsigned iteration = 0; iteration < 90; ++iteration) {
        const double p = (lo + hi) * .5;
        double r = 0.;
        for (const auto layer : layers) r += layer.length * p / std::sqrt(layer.index * layer.index - p * p);
        if (r < radius)
            lo = p;
        else
            hi = p;
    }
    const double p = (lo + hi) * .5;
    double derivative = 0., optical_length = 0., weight = 1.;
    for (std::size_t i = 0; i < layers.size(); ++i) {
        const auto [distance, n] = layers[i];
        derivative += distance * n * n / std::pow(n * n - p * p, 1.5);
        optical_length += distance / n;
        if (i + 1 == layers.size()) continue;
        const double next = layers[i + 1].index;
        const double ci = std::sqrt(1. - p * p / (n * n)), ct = std::sqrt(1. - p * p / (next * next));
        const double rs = (n * ci - next * ct) / (n * ci + next * ct), rp = (next * ci - n * ct) / (next * ci + n * ct);
        weight *= (1. - .5 * (rs * rs + rp * rp)) * (n * n) / (next * next);
    }
    const double n0 = layers.front().index, nl = layers.back().index;
    const double c0 = std::sqrt(1. - p * p / (n0 * n0)), cl = std::sqrt(1. - p * p / (nl * nl));
    const double geometry =
        radius == 0. ? 1. / std::pow(n0 * optical_length, 2) : p / (n0 * n0 * c0 * radius * derivative);
    return {{static_cast<float>(std::copysign(p / n0, offset)), 0, static_cast<float>(c0)},
            {static_cast<float>(std::copysign(p / nl, offset)), 0, static_cast<float>(cl)},
            geometry,
            weight};
}

void check_layers(const Result &actual, const LayerReference &expected, unsigned vertices, const std::string &label) {
    check(actual.valid && actual.vertices == vertices,
          label + " visits the expected interfaces: valid=" + std::to_string(actual.valid) +
              ", vertices=" + std::to_string(actual.vertices) + ", expected=" + std::to_string(vertices));
    near(actual.direction.x, expected.first.x, label + " entry direction");
    near(actual.direction.z, expected.first.z, label + " entry cosine");
    near(actual.last_direction.x, expected.last.x, label + " exit direction");
    near(actual.last_direction.z, expected.last.z, label + " exit cosine");
    // A relative tolerance keeps the small near-critical Jacobian meaningful.
    check(std::isfinite(actual.geometry) && std::abs(actual.geometry - expected.geometry) <= .005 * expected.geometry,
          label + " endpoint Jacobian: actual=" + std::to_string(actual.geometry) +
              ", expected=" + std::to_string(expected.geometry));
    for (const float weight : {actual.weight.x, actual.weight.y, actual.weight.z})
        near(weight, expected.weight, label + " Fresnel and radiance eta weight");
}

void nested_media(Device &device) {
    HostScene host;
    host.materials.push_back({.name = "glass", .kind = MaterialKind::Dielectric, .roughness = 0.f, .ior = 2.f});
    host.media.push_back({.name = "water", .kind = MediumKind::Vacuum, .ior = 4.f / 3.f});
    host.media.push_back({.name = "glass", .kind = MediumKind::Vacuum, .ior = 1.5f});
    host.media.push_back({.name = "air", .kind = MediumKind::Vacuum, .ior = 1.f});
    host.meshes.push_back(make_box_mesh({-10, -10, .5f}, {10, 10, 2.5f}));
    host.meshes.push_back(make_box_mesh({-9, -9, 1}, {9, 9, 2}));
    host.instances.push_back(
        {.name = "outer glass", .reverse_orientation = true, .medium_interface = MediumInterface{1u, 0u}});
    host.instances.push_back({.name = "air cavity",
                              .mesh_index = 1u,
                              .reverse_orientation = true,
                              .medium_interface = MediumInterface{2u, 1u}});
    const std::vector<Layer> layers{{.5, 4. / 3.}, {.5, 1.5}, {1., 1.}, {.5, 1.5}, {.5, 4. / 3.}};
    const std::vector<float4> queries{{0, 0, 3, 4}, {.8f, 0, 3, 4}, {2, 0, 3, 4}, {.8f, 0, 3, 3}};
    const auto result = connections(device, host, queries);
    for (unsigned i = 0; i < 3; ++i)
        check_layers(result[i], layer_reference(layers, queries[i][0]), 4u, "nested medium " + std::to_string(i));
    check(!result[3].valid, "four nested refractions require four available events");
}

void critical_angle(Device &device) {
    HostScene host;
    host.materials.push_back({.name = "glass", .kind = MaterialKind::Dielectric, .roughness = 0.f, .ior = 2.f});
    host.media.push_back({.name = "glass", .kind = MediumKind::Vacuum, .ior = 1.5f});
    host.meshes.push_back(make_box_mesh({-100, -100, -10}, {100, 100, 1}));
    host.instances.push_back(
        {.name = "glass exit", .reverse_orientation = true, .medium_interface = MediumInterface{0u, ~0u}});
    const double critical = std::asin(1. / 1.5), step = .1 * std::numbers::pi / 180.;
    const double angle = critical - step, transmitted = std::asin(1.5 * std::sin(angle));
    const float offset = static_cast<float>(std::tan(angle) + std::tan(transmitted));
    const std::vector<float4> target{{offset, 0, 2, 1}};
    const std::vector<Layer> layers{{1., 1.5}, {1., 1.}};
    const Vec3 seed{0, 0, 1};
    const auto actual = connections(device, host, target, {0, 0, -1}, seed)[0];
    const auto expected = layer_reference(layers, offset);
    check_layers(actual, expected, 1u, "connection below the critical angle");
    near(actual.direction.x, expected.first.x, "critical-angle direction accuracy", 5e-7);
    near(actual.direction.z, expected.first.z, "critical-angle cosine accuracy", 5e-7);
    near(actual.geometry / expected.geometry, 1., "critical-angle relative Jacobian", .001);

    const auto scene = upload_scene(device, host);
    const auto materials = upload_materials(device, host);
    auto status = device.create_buffer<uint4>(2);
    Kernel1D kernel = [=](BufferWrite<uint4> status) {
        const auto i = dispatch_id().x;
        Var<float> angle = static_cast<float>(critical - step);
        if_(i == 1u, [&] { angle.store(static_cast<float>(critical + step)); });
        gpu::Surface receiver{Float3{float3{}},
                              Float3{float3{0, 0, 1}},
                              Float3{float3{0, 0, 1}},
                              Float3{float3{0, 0, 1}},
                              Float2{float2{}},
                              Float{0.f},
                              Float{0.f}};
        const auto path = gpu::manifold::walk(scene, materials, receiver,
                                              gpu::manifold::Target{Float3{float3{0, 0, 2}}, Float3{float3{0, 0, -1}}},
                                              make_float3(sin(angle.load()), Float{0.f}, cos(angle.load())), UInt{1u},
                                              [](gpu::V3, gpu::V3, gpu::V3, const gpu::Hit &, bool) {});
        gpu::manifold::Chain reflected_chain;
        reflected_chain.valid.store(true);
        reflected_chain.count.store(1u);
        reflected_chain.vertices.write(
            0u, make_uint2(UInt{0u}, UInt{static_cast<unsigned>(gpu::manifold::Event::Reflection)}));
        const auto reflected = gpu::manifold::walk(
            scene, materials, receiver,
            gpu::manifold::Target{make_float3(2.f * sin(angle.load()) / cos(angle.load()), Float{0.f}, Float{0.f}),
                                  Float3{float3{0, 0, 1}}},
            make_float3(sin(angle.load()), Float{0.f}, cos(angle.load())), reflected_chain,
            [](gpu::V3, gpu::V3, gpu::V3, const gpu::Hit &, bool) {});
        status.write(i, make_uint4(cast<unsigned>(path.valid.load()), path.vertices.load(),
                                   cast<unsigned>(reflected.valid.load()),
                                   cast<unsigned>(extract<0>(reflected.weight.load()) > .99999f)));
    };
    const auto pipeline = require(device.compile(kernel));
    CommandEncoder commands;
    require(commands.dispatch(pipeline(status), 2u));
    require(require(device.submit(std::move(commands))).wait());
    const auto values = require(status.download());
    check(values[0][0] != 0u && values[0][1] == 1u, "subcritical Snell ray transmits");
    check(values[1][0] == 0u, "total internal reflection cannot become a transmission connection");
    check(values[0][2] == 1u && values[1][2] == 1u,
          "explicit dielectric reflection works on both sides of critical angle");
    check(values[1][3] == 1u, "total internal reflection retains unit physical Fresnel weight");
}

void conductor_reflection(Device &device) {
    HostScene host;
    host.materials.push_back({.name = "mirror",
                              .kind = MaterialKind::Conductor,
                              .eta = {.2f, .8f, 1.4f},
                              .k = {3.5f, 2.3f, 1.7f},
                              .roughness = 0.f});
    host.meshes.push_back(make_quad_mesh({-10, -10, 1}, {10, -10, 1}, {10, 10, 1}, {-10, 10, 1}));
    host.instances.push_back({.name = "mirror"});
    const std::vector<float4> targets{{1, .4f, 0, 1}};
    const auto result = connections(device, host, targets, {0, 0, 1}, Vec3{.6f, .1f, 1.f})[0];
    check(result.valid && result.vertices == 1u, "planar mirror connects the virtual image of the light");
    const double distance = std::sqrt(5.16), cosine = 2. / distance;
    near(result.direction.x, 1. / distance, "mirror image initial direction");
    near(result.direction.z, cosine, "mirror image initial cosine");
    near(result.last_direction.z, -cosine, "mirror image outgoing cosine");
    near(result.geometry, 2. / std::pow(distance, 3), "mirror image solid-angle/area Jacobian");
    const auto fresnel = [=](double eta, double k) {
        const std::complex<double> n{eta, k};
        const auto ct = std::sqrt(1. - (1. - cosine * cosine) / (n * n));
        const auto rs = (cosine - n * ct) / (cosine + n * ct), rp = (n * cosine - ct) / (n * cosine + ct);
        return .5 * (std::norm(rs) + std::norm(rp));
    };
    near(result.weight.x, fresnel(.2, 3.5), "complex Fresnel reflection/red");
    near(result.weight.y, fresnel(.8, 2.3), "complex Fresnel reflection/green");
    near(result.weight.z, fresnel(1.4, 1.7), "complex Fresnel reflection/blue");
}

void curved_derivatives(Device &device) {
    HostScene host;
    host.materials.push_back({.name = "glass", .kind = MaterialKind::Dielectric, .roughness = 0.f, .ior = 1.5f});
    Mesh mesh;
    const auto triangle = [&](auto &&self, Vec3 a, Vec3 b, Vec3 c, unsigned depth) -> void {
        if (depth) {
            const auto ab = normalize(a + b), bc = normalize(b + c), ca = normalize(c + a);
            self(self, a, ab, ca, depth - 1);
            self(self, ab, b, bc, depth - 1);
            self(self, ca, bc, c, depth - 1);
            self(self, ab, bc, ca, depth - 1);
            return;
        }
        const auto base = static_cast<unsigned>(mesh.vertices.size());
        for (const auto n : {a, b, c})
            mesh.vertices.push_back({.position = Vec3{0, 0, 1.5f} + n * .45f, .normal = n, .has_normal = true});
        mesh.triangles.push_back({base, base + 1u, base + 2u});
    };
    for (float x : {-1.f, 1.f})
        for (float y : {-1.f, 1.f})
            for (float z : {-1.f, 1.f}) {
                const Vec3 a{x, 0, 0}, b{0, y, 0}, c{0, 0, z};
                if (dot(cross(b - a, c - a), a) > 0.f)
                    triangle(triangle, a, b, c, 3);
                else
                    triangle(triangle, a, c, b, 3);
            }
    host.meshes.push_back(std::move(mesh));
    host.instances.push_back({.name = "smooth sphere"});
    const auto scene = upload_scene(device, host);
    const auto materials = upload_materials(device, host);
    auto output = device.create_buffer<float4>(27);
    auto status = device.create_buffer<uint2>(9);
    Kernel1D kernel = [=](BufferWrite<float4> output, BufferWrite<uint2> status) {
        const auto i = dispatch_id().x;
        gpu::Surface receiver{Float3{float3{}},
                              Float3{float3{0, 0, 1}},
                              Float3{float3{0, 0, 1}},
                              Float3{float3{0, 0, 1}},
                              Float2{float2{}},
                              Float{0.f},
                              Float{0.f}};
        const auto central = gpu::normalized(Float3{float3{.079f, .041f, 1.f}});
        const gpu::Frame frame{central};
        Var<runes::float3> direction = central;
        if_(i > 0u, [&] {
            Var<float> h = .001f;
            if_(i > 4u, [&] { h.store(.0005f); });
            const auto axis = (i - 1u) % 4u;
            Var<runes::float3> tangent = frame.tangent.load();
            if_(axis >= 2u, [&] { tangent.store(frame.bitangent.load()); });
            if_((axis % 2u) == 1u, [&] { h.store(-h.load()); });
            direction.store(gpu::normalized(central + gpu::scale(tangent.load(), h.load())));
        });
        const auto path = gpu::manifold::walk(
            scene, materials, receiver, gpu::manifold::Target{Float3{float3{0, 0, 3}}, Float3{float3{0, 0, -1}}},
            direction.load(), UInt{2u}, [](gpu::V3, gpu::V3, gpu::V3, const gpu::Hit &, bool) {});
        output.write(i * 3u, gpu::pack(path.position.load(), Float{0.f}));
        output.write(i * 3u + 1u, gpu::pack(path.dpdu.load(), Float{0.f}));
        output.write(i * 3u + 2u, gpu::pack(path.dpdv.load(), Float{0.f}));
        status.write(i, make_uint2(cast<unsigned>(path.valid.load()), path.vertices.load()));
    };
    const auto pipeline = require(device.compile(kernel));
    CommandEncoder commands;
    require(commands.dispatch(pipeline(output, status), 9u));
    require(require(device.submit(std::move(commands))).wait());
    const auto values = require(output.download());
    for (const auto flag : require(status.download()))
        check(flag[0] != 0u && flag[1] == 2u, "curved finite-difference rays cross both sphere surfaces");
    // Central differences use only traced positions, independently of the
    // propagated normal and ray derivatives under test. Two scales expose
    // both a missing curvature term and an unstable finite-difference probe.
    for (unsigned scale = 0; scale < 2; ++scale)
        for (unsigned axis = 0; axis < 2; ++axis) {
            const unsigned plus = 1u + 4u * scale + 2u * axis, minus = plus + 1u;
            const double h = scale == 0 ? .001 : .0005;
            for (unsigned component = 0; component < 3; ++component) {
                const double difference = (values[plus * 3u][component] - values[minus * 3u][component]) / (2. * h);
                near(values[axis + 1u][component], difference,
                     "curved endpoint derivative " + std::to_string(scale) + "/" + std::to_string(axis) + "/" +
                         std::to_string(component),
                     .002);
            }
        }
}

HostScene lit_slab(float eta) {
    auto host = slab();
    host.materials[0].ior = eta;
    host.camera = {{0, 0, .5f}, {0, 0, 0}, {0, 1, 0}};
    host.camera.kind = CameraKind::Orthographic;
    host.camera.orthographic_scale = 1e-4f;
    host.materials.push_back({.name = "receiver", .kind = MaterialKind::Matte, .color = {.6f, .8f, 1.f}});
    host.materials.push_back({.name = "black", .kind = MaterialKind::Matte, .color = {}});
    host.meshes.push_back(make_quad_mesh({-10, -10, 0}, {10, -10, 0}, {10, 10, 0}, {-10, 10, 0}));
    host.instances.push_back({.name = "receiver", .mesh_index = 1u, .material_index = 1u});
    host.meshes.push_back(make_quad_mesh({-.2f, -1, 3}, {-.2f, 1, 3}, {1.8f, 1, 3}, {1.8f, -1, 3}));
    host.emitters.push_back({"area", {2.f, 1.f, .5f}, false});
    host.instances.push_back({.name = "area", .mesh_index = 2u, .material_index = 2u, .emitter_index = 0u});
    return host;
}

Vec3 render_mean(Device &device, const HostScene &host, bool mnee, unsigned spp) {
    const auto scene = upload_scene(device, host);
    const RenderSettings settings{.seed = 6719, .depth = 3, .mnee = mnee};
    const auto resources = prepare_render_resources(device, host, settings);
    MegaPathIntegrator integrator(device, scene, resources, 8, 8, settings);
    (void)integrator.render_batch(spp);
    check(integrator.numerical_failure_pixels() == 0, "manifold render has no numerical failures");
    const auto film = integrator.film();
    Vec3 sum{};
    for (std::size_t i = 0; i < film.sums().size(); ++i) sum = sum + film.average(i);
    return sum / static_cast<float>(film.sums().size());
}

Vec3 area_reference(double eta, Vec3 absorption = {}) {
    constexpr unsigned resolution = 128;
    double red = 0., green = 0., blue = 0.;
    for (unsigned y = 0; y < resolution; ++y)
        for (unsigned x = 0; x < resolution; ++x) {
            const double u = -.2 + 2. * (x + .5) / resolution, v = -1. + 2. * (y + .5) / resolution;
            const auto path = slab_reference(std::hypot(u, v), eta);
            const double glass_distance = 1. / std::sqrt(1. - path.sine * path.sine / (eta * eta));
            const double weight = path.geometry * path.transmission * path.cosine;
            red += weight * std::exp(-absorption.x * glass_distance);
            green += weight * std::exp(-absorption.y * glass_distance);
            blue += weight * std::exp(-absorption.z * glass_distance);
        }
    const double scale = 4. / (resolution * resolution * std::numbers::pi);
    // Source radiance times Lambertian reflectance, before the shared 1/pi.
    return {static_cast<float>(red * scale * 1.2), static_cast<float>(green * scale * .8),
            static_cast<float>(blue * scale * .5)};
}

void radiance_near(Vec3 actual, Vec3 expected, const std::string &label, double relative_tolerance) {
    const auto channel = [&](double a, double e, const char *name) {
        check(std::isfinite(a) && std::abs(a - e) <= relative_tolerance * e,
              label + "/" + name + ": actual=" + std::to_string(a) + ", expected=" + std::to_string(e));
    };
    channel(actual.x, expected.x, "red");
    channel(actual.y, expected.y, "green");
    channel(actual.z, expected.z, "blue");
}

void lighting(Device &device) {
    // Three scattering events admit diffuse -> transmission -> transmission
    // and exclude the extra events needed for reflected slab contributions.
    auto host = lit_slab(1.5f);
    radiance_near(render_mean(device, host, true, 512), area_reference(1.5),
                  "refracted area lighting agrees with independent quadrature", .012);

    host = lit_slab(1.f);
    const auto expected = area_reference(1.);
    const auto manifold = render_mean(device, host, true, 512);
    const auto ordinary = render_mean(device, host, false, 4096);
    radiance_near(manifold, expected, "index-matched MNEE does not double-count emitter hits", .012);
    radiance_near(ordinary, expected, "index-matched ordinary paths preserve energy", .025);
    radiance_near(manifold, ordinary, "MNEE and ordinary path estimates agree", .035);

    host = lit_slab(1.5f);
    host.meshes.push_back(make_quad_mesh({-10, -10, 2.5f}, {10, -10, 2.5f}, {10, 10, 2.5f}, {-10, 10, 2.5f}));
    host.instances.push_back({.name = "occluder", .mesh_index = 3u, .material_index = 2u});
    const auto blocked = render_mean(device, host, true, 8);
    near(blocked.x, 0., "opaque final segment blocks red", 1e-7);
    near(blocked.y, 0., "opaque final segment blocks green", 1e-7);
    near(blocked.z, 0., "opaque final segment blocks blue", 1e-7);

    host = lit_slab(1.5f);
    const Vec3 absorption{.15f, .3f, .45f};
    host.media.push_back(
        {.name = "absorbing glass", .kind = MediumKind::Homogeneous, .sigma_a = absorption, .ior = 1.5f});
    host.instances[0].medium_interface = MediumInterface{0u, ~0u};
    radiance_near(render_mean(device, host, true, 512), area_reference(1.5, absorption),
                  "bent segments obey Beer-Lambert absorption inside glass", .012);
}

void volume_receiver(Device &device) {
    auto host = lit_slab(1.5f);
    host.instances.erase(host.instances.begin() + 1); // The scattering vertex has no receiver surface.
    host.media.push_back({.name = "fog", .kind = MediumKind::Homogeneous, .sigma_s = {.2f, .2f, .2f}, .g = .6f});
    host.media.push_back({.name = "glass", .kind = MediumKind::Vacuum, .ior = 1.5f});
    host.instances[0].medium_interface = MediumInterface{1u, 0u};
    host.camera.medium_index = 0u;
    const auto scene = upload_scene(device, host);
    const auto resources = prepare_render_resources(device, host, RenderSettings{.mnee = true});
    constexpr unsigned count = 16384;
    auto output = device.create_buffer<float3>(count);
    auto status = device.create_buffer<std::uint32_t>(count);
    Kernel1D kernel = [=](BufferWrite<float3> output, BufferWrite<std::uint32_t> status) {
        const auto i = dispatch_id().x;
        Var<std::uint32_t> state = sampling::pcg_hash(i + 379u), invalid = 0u;
        gpu::Surface receiver{Float3{float3{}}, Float3{float3{}}, Float3{float3{}}, Float3{float3{0, 0, 1}},
                              Float2{float2{}}, Float{0.f},       Float{0.f}};
        const auto selection = sampling::pcg_step(state);
        const auto u = gpu::random(state), v = gpu::random(state);
        const auto seed_selection = sampling::pcg_step(state);
        const auto connection = gpu::manifold::sample(
            scene, resources.materials, resources.lights, resources.light_sampler, resources.manifold_seeds, receiver,
            UInt{2u}, selection, u, v, seed_selection, sampling::pcg_step(state));
        Var<runes::float3> radiance = float3{};
        if_(connection.path.valid.load(), [&] {
            const auto incident = gpu::manifold::incident_radiance(
                scene, resources.materials, resources.volumes, receiver, connection, UInt{1u},
                sampling::pcg_step(state), invalid, gpu::volume::TransmittanceMethod{}, {});
            gpu::volume::PhaseMixture phase(resources.volumes, receiver.position.load(), UInt{1u});
            radiance.store(incident * phase.evaluate(Float3{float3{0, 0, 1}}, connection.path.direction.load()).value);
        });
        output.write(i, radiance.load());
        status.write(i, invalid.load());
    };
    const auto pipeline = require(device.compile(kernel));
    CommandEncoder commands;
    require(commands.dispatch(pipeline(output, status), count));
    require(require(device.submit(std::move(commands))).wait());
    double red = 0., green = 0., blue = 0.;
    for (const auto value : require(output.download())) {
        red += value[0];
        green += value[1];
        blue += value[2];
    }
    for (const auto flag : require(status.download())) check(flag == 0u, "fixed volume connections remain finite");

    constexpr unsigned resolution = 128;
    constexpr double g = .6;
    double reference = 0.;
    for (unsigned y = 0; y < resolution; ++y)
        for (unsigned x = 0; x < resolution; ++x) {
            const double u = -.2 + 2. * (x + .5) / resolution, v = -1. + 2. * (y + .5) / resolution;
            const auto path = slab_reference(std::hypot(u, v), 1.5);
            const double phase =
                (1. - g * g) / (4. * std::numbers::pi * std::pow(1. + g * g - 2. * g * path.cosine, 1.5));
            reference += path.geometry * path.transmission * phase * std::exp(-.2 * 2. / path.cosine);
        }
    reference *= 4. / (resolution * resolution);
    // Conditional on a real scattering vertex: its collision weight already
    // contains sigma_s, so the source connection includes only normalized phase.
    radiance_near(
        {static_cast<float>(red / count), static_cast<float>(green / count), static_cast<float>(blue / count)},
        {static_cast<float>(2. * reference), static_cast<float>(reference), static_cast<float>(.5 * reference)},
        "fixed fog receiver phase and bent air-segment extinction", .025);
}
// This is conditional on a real scattering vertex, just like the production
// volume MNEE callback. Its collision weight already contains sigma_s; the
// connection contributes normalized physical phase, not phase/proposal density.
void volume_guiding_receiver(Device &device) {
    auto host = lit_slab(1.5f);
    host.instances.erase(host.instances.begin() + 1);
    constexpr Vec3 extinction{.2f, .3f, .4f};
    constexpr float asymmetry = .6f;
    host.media.push_back({.name = "RGB boundary and finite fog",
                          .kind = MediumKind::Homogeneous,
                          .sigma_s = extinction,
                          .g = asymmetry});
    host.media.push_back({.name = "glass", .kind = MediumKind::Vacuum, .ior = 1.5f});
    host.instances[0].medium_interface = MediumInterface{1u, 0u};
    host.camera.medium_index = 0u;
    // Preserve the boundary fog and vacuum glass. Two finite fog regions
    // provide a cache domain whose union box contains the receiver. Their
    // x intervals lie outside every referenced slab path [-.2, 1.8], so
    // they never add extinction or scattering to this conditional connection.
    host.volumes.push_back(
        {.name = "off-path left finite fog", .medium_index = 0u, .bounds = {{-3, -3, -.5f}, {-2, 3, 3.5f}}});
    host.volumes.push_back(
        {.name = "off-path right finite fog", .medium_index = 0u, .bounds = {{2, -3, -.5f}, {3, 3, 3.5f}}});
    // Snell's tangential direction has the target x sign in all three
    // positive-length parallel layers. Each x coordinate is therefore between
    // receiver.x=0 and target.x; the whole source rectangle fits in this gap.
    const double left_limit = host.volumes[0].bounds.max.x, right_limit = host.volumes[1].bounds.min.x;
    const auto &emitter_mesh = host.meshes[host.instances[1].mesh_index];
    check(left_limit < 0. && right_limit > 0. && !emitter_mesh.vertices.empty(),
          "off-path supports do not leave the receiver in the physical gap");
    for (const auto &vertex : emitter_mesh.vertices)
        check(vertex.position.x > left_limit && vertex.position.x < right_limit,
              "the area source extends into an extra finite fog region");
    RenderSettings settings;
    settings.mnee = true;
    settings.volume_direction_guide = VolumeDirectionGuideKind::LightingCache;
    const auto scene = upload_scene(device, host);
    const auto resources = prepare_render_resources(device, host, settings);
    check(settings.mnee && resources.volume_direction_guide.enabled &&
              !resources.volume_direction_guide.table.empty() && resources.volume_direction_guide.upload_bytes > 0,
          "finite volume MNEE fixture did not prepare a real lighting cache");
    check(resources.volumes.scattering && bool(resources.volumes.runtime),
          "cached volume MNEE fixture did not prepare physical compact scattering");
    check(resources.volume_direct_sampling == VolumeDirectSamplingKind::Collision,
          "fixture changed its explicit collision direct strategy");

    // Read the actual uploaded affine illumination proxy. The physical radiance oracle
    // below is an independent FP64 Snell/Fresnel/HG/Beer-Lambert quadrature.
    HostDirectionGuide actual_cache;
    actual_cache.enabled = true;
    actual_cache.angular_enabled = resources.volume_direction_guide.angular_enabled;
    actual_cache.table = require(resources.volume_direction_guide.table.download());
    check(actual_cache.table.size() >= direction_guide_header_rows, "cache header is missing");
    const auto &low = actual_cache.table[0], &high = actual_cache.table[1], &inverse = actual_cache.table[2];
    actual_cache.bounds = {{low[0], low[1], low[2]}, {high[0], high[1], high[2]}};
    actual_cache.resolution = {static_cast<unsigned>(low[3]), static_cast<unsigned>(high[3]),
                               static_cast<unsigned>(inverse[3])};
    actual_cache.cell_count = static_cast<unsigned>(actual_cache.table[3][1]);
    check(actual_cache.resolution == std::array<unsigned, 3>{8, 8, 8} && actual_cache.cell_count == 512u &&
              actual_cache.table.size() == direction_guide_header_rows + std::size_t(actual_cache.cell_count) &&
              resources.volume_direction_guide.upload_bytes == actual_cache.bytes() &&
              direction_guide_valid_at(actual_cache, {}),
          "actual cache dimensions, upload size or receiver support are incorrect");

    const double g = asymmetry;
    // The glass is still vacuum; only the two exterior air segments carry
    // RGB fog extinction. Every path has x in [-.2, 1.8], so the two finite
    // regions are disjoint from it. No light was added for the proposal:
    // the only emitter is still the independently referenced area source.
    constexpr unsigned resolution = 128;
    const std::array<double, 3> coefficient{extinction.x, extinction.y, extinction.z};
    const std::array<double, 3> source_radiance{2., 1., .5};
    std::array<double, 3> reference{};
    for (unsigned y = 0; y < resolution; ++y)
        for (unsigned x = 0; x < resolution; ++x) {
            const double u = -.2 + 2. * (x + .5) / resolution, v = -1. + 2. * (y + .5) / resolution;
            const double radius = std::hypot(u, v);
            const auto path = slab_reference(radius, 1.5);
            const double cosine_glass = std::sqrt(1. - path.sine * path.sine / (1.5 * 1.5));
            const double radial_x = radius > 0. ? u / radius : 0.;
            const double entry_x = radial_x * path.sine / path.cosine;
            const double exit_x = entry_x + radial_x * path.sine / (1.5 * cosine_glass);
            const double low_x = std::min({0., entry_x, exit_x, u});
            const double high_x = std::max({0., entry_x, exit_x, u});
            check(path.cosine > 0. && cosine_glass > 0. && low_x > left_limit && high_x < right_limit,
                  "a refracted reference path intersects an extra finite fog support");
            // All three straight segments interpolate their checked endpoints;
            // the exterior two alone carry the active boundary fog.
            const double distance = 2. / path.cosine;
            const double hg = (1. - g * g) / (4. * std::numbers::pi * std::pow(1. + g * g - 2. * g * path.cosine, 1.5));
            for (unsigned channel = 0; channel < 3; ++channel)
                reference[channel] +=
                    path.geometry * path.transmission * hg * std::exp(-coefficient[channel] * distance);
        }
    const double area_per_sample = 4. / (resolution * resolution);
    const Vec3 expected{static_cast<float>(reference[0] * area_per_sample * source_radiance[0]),
                        static_cast<float>(reference[1] * area_per_sample * source_radiance[1]),
                        static_cast<float>(reference[2] * area_per_sample * source_radiance[2])};

    constexpr unsigned count = 16384;
    auto output = device.create_buffer<float4>(count * 3u);
    auto status = device.create_buffer<uint4>(count);
    Kernel1D kernel = [=](BufferWrite<float4> out, BufferWrite<uint4> errors) {
        const auto i = dispatch_id().x;
        Var<std::uint32_t> state = sampling::pcg_hash(i + 379u), invalid = 0u;
        gpu::Surface receiver{Float3{float3{}}, Float3{float3{}}, Float3{float3{}}, Float3{float3{0, 0, 1}},
                              Float2{float2{}}, Float{0.f},       Float{0.f}};
        const gpu::volume::RayPoint point{Float3{float3{0, 0, -.5f}}, Float3{float3{0, 0, 1}}, Float{.5f}, Float{3.5f}};
        gpu::volume::GuidedPhaseMixture phase(resources.volumes, point, resources.volume_direction_guide, UInt{1u});
        const auto selection = sampling::pcg_step(state);
        const auto u = gpu::random(state), v = gpu::random(state);
        const auto seed_selection = sampling::pcg_step(state);
        const auto connection = gpu::manifold::sample(
            scene, resources.materials, resources.lights, resources.light_sampler, resources.manifold_seeds, receiver,
            UInt{2u}, selection, u, v, seed_selection, sampling::pcg_step(state));
        Var<runes::float3> radiance = float3{}, value = float3{};
        Var<float> density = 0.f;
        Var<std::uint32_t> measure = static_cast<unsigned>(gpu::PdfMeasure::None);
        if_(connection.path.valid.load(), [&] {
            const auto evaluation = phase.evaluate(Float3{float3{0, 0, 1}}, connection.path.direction.load());
            const auto incident = gpu::manifold::incident_radiance(
                scene, resources.materials, resources.volumes, receiver, connection, UInt{1u},
                sampling::pcg_step(state), invalid, gpu::volume::TransmittanceMethod{}, {});
            // Same value-only contribution as MegaPath's volume manifold
            // callback. Dividing by the mixed directional PDF would be wrong.
            radiance.store(evaluation.value * incident);
            value.store(evaluation.value);
            density.store(evaluation.pdf.value);
            measure.store(evaluation.pdf.measure);
        });
        out.write(i * 3u, gpu::pack(radiance.load(), density.load()));
        out.write(i * 3u + 1u, gpu::pack(connection.path.direction.load(), Float{0.f}));
        out.write(i * 3u + 2u, gpu::pack(value.load(), cast<float>(phase.guide_active())));
        errors.write(i, make_uint4(invalid.load(), cast<unsigned>(connection.path.valid.load()), measure.load(),
                                   connection.path.vertices.load()));
    };
    check(!kernel.build_error(), "cached volume MNEE kernel recording failed");
    std::cout << "cached volume MNEE compiling IR_nodes=" << kernel.ir_function().nodes.size() << std::endl;
    const auto begin = std::chrono::steady_clock::now();
    const auto pipeline = require(device.compile(kernel, {.fast_math = false, .initial_threadgroup = {64, 1, 1}}));
    std::cout << "cached volume MNEE compiled host_ms="
              << std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - begin).count()
              << std::endl;
    CommandEncoder commands;
    require(commands.dispatch(pipeline(output, status), count, 64u));
    require(require(device.submit(std::move(commands))).wait());
    const auto values = require(output.download());
    const auto flags = require(status.download());
    std::array<double, 3> sum{};
    unsigned connected = 0u, changed_pdf = 0u;
    for (unsigned i = 0; i < count; ++i) {
        const auto &radiance = values[i * 3u], &direction = values[i * 3u + 1u], &physical = values[i * 3u + 2u];
        check(flags[i][0] == 0u && physical[3] == 1.f, "cached MNEE lost actual guide support or numerical status");
        for (unsigned channel = 0; channel < 3; ++channel) {
            check(std::isfinite(radiance[channel]), "cached MNEE radiance is nonfinite");
            sum[channel] += radiance[channel];
        }
        if (!flags[i][1]) {
            check(radiance[0] == 0.f && radiance[1] == 0.f && radiance[2] == 0.f && radiance[3] == 0.f,
                  "failed manifold connection contributed radiance or a PDF");
            continue;
        }
        ++connected;
        check(flags[i][3] == 2u && flags[i][2] == static_cast<unsigned>(gpu::PdfMeasure::SolidAngle),
              "cached MNEE connection lost either refraction or its angular PDF measure");
        const Vec3 wi{direction[0], direction[1], direction[2]};
        near(length(wi), 1., "cached manifold root direction is normalized", 3e-6);
        const double physical_phase =
            (1. - g * g) / (4. * std::numbers::pi * std::pow(1. + g * g - 2. * g * direction[2], 1.5));
        for (unsigned channel = 0; channel < 3; ++channel)
            near(physical[channel], physical_phase, "cache changed physical HG at manifold root", 3e-5);
        const auto slope = direction_guide_slope(actual_cache, {});
        const double projection = double(slope.x) * wi.x + double(slope.y) * wi.y + double(slope.z) * wi.z;
        const double maximum = 1. + std::hypot(double(slope.x), double(slope.y), double(slope.z));
        const double cache_pdf = direction_guide_pdf(actual_cache, {}, wi);
        const double mixed_pdf = physical_phase * (1. + (projection - g * slope.z) / maximum);
        check(std::isfinite(cache_pdf) && cache_pdf >= 0. && std::isfinite(radiance[3]) && radiance[3] > 0.f,
              "actual cache or mixed manifold-direction proposal is invalid");
        near(radiance[3], mixed_pdf, "manifold root evaluation omitted a mixed proposal component", 3e-5);
        if (std::abs(radiance[3] - physical_phase) > 1e-4 * (1. + physical_phase)) ++changed_pdf;
    }
    check(connected > 0u && changed_pdf > 0u,
          "cached MNEE fixture did not observe a real root with a nontrivial lighting proposal");

    radiance_near(
        {static_cast<float>(sum[0] / count), static_cast<float>(sum[1] / count), static_cast<float>(sum[2] / count)},
        expected, "actual cached volume MNEE agrees with independent FP64 physical quadrature", .025);
    std::cout << "cached volume MNEE independent RGB reference passed: roots=" << connected
              << " changed_PDF=" << changed_pdf << " cache_bytes=" << actual_cache.bytes() << std::endl;
}
} // namespace

int main(int argc, char **argv) {
    try {
        const std::string_view backend = argc > 1 ? argv[1] : "vulkan";
        const std::string_view selection = argc > 2 ? argv[2] : "all";
        check(argc <= 3 && (selection == "all" || selection == "volume-guiding"),
              "manifold selection must be all or volume-guiding");
        auto device = sowilo::test::device(backend);
        check(device.capabilities().ray_tracing, "manifold tests require hardware ray queries");
        if (selection == "volume-guiding") {
            check(backend == "vulkan" || backend == "metal" || backend == "cpu",
                  "cached volume manifold requires a native backend");
            volume_guiding_receiver(device);
            return 0;
        }
        planar_connections(device);
        boundary_orientation(device);
        nested_media(device);
        critical_angle(device);
        conductor_reflection(device);
        curved_derivatives(device);
        lighting(device);
        volume_receiver(device);
        std::cout << "manifold connection tests passed\n";
        return 0;
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
