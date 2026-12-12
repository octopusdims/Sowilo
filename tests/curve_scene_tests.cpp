#include "scene/scene.hpp"
#include "scene/upload_geometry.hpp"
#include "geometry/ray_query.hpp"
#include "surface/surface_interaction.hpp"
#include "test_device.hpp"
#include <array>
#include <iostream>
#include <stdexcept>

namespace {
using namespace sowilo;
using namespace runes;
using sowilo::test::require;

void check(bool condition, const char *message) {
    if (!condition)
        throw std::runtime_error(message);
}
void near(float value, float expected, const char *message) {
    check(std::isfinite(value) && std::abs(value - expected) < 2e-5f, message);
}

HostScene fixture() {
    HostScene scene;
    scene.materials.resize(5);
    Mesh round;
    round.name = "round";
    for (unsigned i = 0; i < 5; ++i)
        round.curve_controls.push_back({0.f, float(i) - 1.f, 0.f, .25f});
    round.curve_spans = {0, 1};
    scene.meshes.push_back(round);
    auto ribbon = round;
    ribbon.name = "ribbon";
    ribbon.curve_normals.assign(5, {0.f, 0.f, 1.f});
    scene.meshes.push_back(ribbon);
    Mesh triangle;
    triangle.name = "triangle";
    triangle.vertices = {{.position = {-1, -1, 0}}, {.position = {1, -1, 0}}, {.position = {-1, 3, 0}}};
    triangle.triangles = {{0, 1, 2}};
    triangle.triangle_uvs = true;
    scene.meshes.push_back(triangle);
    for (unsigned i = 0; i < 5; ++i) {
        Instance instance{.mesh_index = i < 2 ? 0u : i == 2 ? 1u : 2u, .material_index = i};
        instance.object_to_world(0, 3) = i == 4 ? 0.f : float(i) * 3.f;
        if (i == 1) {
            instance.object_to_world(0, 0) = 2.f;
            instance.object_to_world(2, 2) = .5f;
            instance.reverse_orientation = true;
        }
        scene.instances.push_back(instance);
    }
    return scene;
}

void mixed_scene(const Device &device, bool consume) {
    auto host = fixture();
    const auto geometry = consume ? upload_scene_consuming_geometry(device, host) : upload_scene(device, host);
    if (consume)
        check(host.meshes.empty() && host.instances.empty(), "consuming upload retained host geometry");
    check(geometry.curve_controls.size() == 10 && geometry.curve_spans.size() == 4,
          "curve instances must share the source control and segment buffers");
    const std::array origins{float3{0.f, .5f, 3.f},    float3{0.f, 1.5f, 3.f},   float3{3.f, .5f, 3.f},
                             float3{6.125f, .5f, 3.f}, float3{9.25f, .25f, 3.f}, float3{100.f, .5f, 3.f}};
    const auto rays = require(device.create_buffer<float3>(std::span{origins}));
    auto output = device.create_buffer<float4>(origins.size() * 4);
    runes::dsl::Kernel1D kernel = [&](runes::dsl::BufferRead<float3> origins, runes::dsl::BufferWrite<float4> out) {
        using namespace sowilo::dsl;
        const auto i = dispatch_id().x;
        const Ray ray{origins.read(i), Float3{float3{0, 0, -1}}, Float{0.f}, Float{5.f}};
        const auto hit = trace_scene(geometry, ray);
        out.write(i * 4u, make_float4(hit.t, cast<float>(hit.instance_index), cast<float>(hit.primitive_index),
                                      cast<float>(hit.hit)));
        if_(hit.hit, [&] {
            const auto surface = surface_interaction(geometry, hit, ray, Float{.01f}, true);
            out.write(i * 4u + 1u, pack(surface.position, extract<0>(surface.uv)));
            out.write(i * 4u + 2u,
                      pack(surface.ng, cast<float>(geometry.instance_materials->read(hit.instance_index))));
            out.write(i * 4u + 3u, make_float4(surface.footprint_u, surface.footprint_v,
                                               cast<float>(hit_native_curve(geometry, hit)),
                                               cast<float>(occluded_scene(geometry, ray))));
        });
    };
    const auto pipeline = require(device.compile(kernel));
    CommandEncoder commands;
    require(commands.dispatch(pipeline(rays, output), unsigned(origins.size()), 1u));
    require(require(device.submit(std::move(commands))).wait());
    const auto values = require(output.download());
    const std::array instances{0u, 0u, 1u, 2u, 3u};
    const std::array distances{2.75f, 2.75f, 2.875f, 3.f, 3.f};
    for (unsigned i = 0; i < instances.size(); ++i) {
        const auto h = values[i * 4], p = values[i * 4 + 1], n = values[i * 4 + 2], f = values[i * 4 + 3];
        near(h[3], 1.f, "mixed scene lost a hit");
        near(h[0], distances[i], "nearest curve or triangle distance");
        near(h[1], float(instances[i]), "global curve or triangle instance");
        near(h[2], i == 1 ? 1.f : 0.f, "mesh-local segment or triangle");
        near(p[0], origins[i][0], "hit position X");
        near(p[1], origins[i][1], "hit position Y");
        near(p[2], 3.f - distances[i], "hit position Z");
        if (i < 4)
            near(p[3], .5f, "B-spline parameter reaches surface shading");
        near(n[0], 0.f, "surface normal X");
        near(n[1], 0.f, "surface normal Y");
        near(n[2], i == 2 ? -1.f : 1.f, "source normal and reverse orientation");
        near(n[3], float(instances[i]), "material identity survives mixed geometry upload");
        check(std::isfinite(f[0]) && std::isfinite(f[1]) && f[0] > 0.f && f[1] > 0.f,
              "surface footprints must remain finite and positive");
        near(f[2], i < 4 ? 1.f : 0.f, "curve shading selected for the wrong primitive");
        near(f[3], 1.f, "mixed scene occlusion");
    }
    near(values[5 * 4][3], 0.f, "mixed scene miss");
}

void surface_derivatives(const Device &device) {
    HostScene host;
    host.materials.resize(1);
    for (unsigned kind = 0; kind != 3; ++kind) {
        Mesh mesh;
        for (unsigned i = 0; i != 4; ++i) {
            const float y = float(i) - 1.f;
            mesh.curve_controls.push_back({kind == 1 ? .5f * y * y : 0.f, y, 0.f, kind == 2 ? .25f : .25f + .1f * y});
            if (kind == 2)
                mesh.curve_normals.push_back({.5f * y, 0.f, 1.f});
        }
        mesh.curve_spans = {0};
        host.meshes.push_back(mesh);
        for (unsigned transformed = 0; transformed != 2; ++transformed) {
            Instance instance{.mesh_index = kind};
            instance.object_to_world(0, 3) = 4.f * float(host.instances.size());
            if (transformed) {
                instance.object_to_world(0, 0) = 1.7f;
                instance.object_to_world(1, 1) = .8f;
                instance.object_to_world(2, 2) = .6f;
                instance.object_to_world(0, 2) = .2f;
            }
            host.instances.push_back(instance);
        }
    }
    auto point = [](unsigned kind, float u, float v) {
        if (kind < 2) {
            const Vec3 center{kind == 1 ? .5f * (u * u + 1.f / 3.f) : 0.f, u, 0.f};
            const auto side = checked_normalize(Vec3{-1.f, kind == 1 ? u : 0.f, 0.f});
            return center + (side * std::cos(v) + Vec3{0, 0, std::sin(v)}) * (.25f + .1f * u);
        }
        // Closed-form endpoint Hermite data for N(y)=(y/2,0,1), P(y)=(0,y,0).
        // Compare the shader normal to finite differences of the actual surface.
        const float length = std::sqrt(1.25f);
        const Vec3 p0{-.25f, 0, 0}, p1{-.25f / length, 0, .125f / length};
        const Vec3 d0{0, 0, .125f}, d1{.0625f / (1.25f * length), 0, .125f / (1.25f * length)};
        const auto width = p0 * (2 * u * u * u - 3 * u * u + 1) + d0 * (u * u * u - 2 * u * u + u) +
                           p1 * (-2 * u * u * u + 3 * u * u) + d1 * (u * u * u - u * u);
        return Vec3{0, u, 0} + width * v;
    };
    std::vector<float3> origins, directions, positions, normals;
    std::vector<float> parameters;
    for (const auto &instance : host.instances)
        for (float u : {.2f, .5f, .8f})
            for (float side : {-.6f, .4f}) {
                const auto kind = instance.mesh_index;
                const auto v = kind == 2 ? side : 1.f + .4f * side;
                const auto p = point(kind, u, v);
                constexpr float step = .001f;
                const auto du = point(kind, u + step, v) - point(kind, u - step, v);
                const auto dv = point(kind, u, v + step) - point(kind, u, v - step);
                const auto n = kind == 2 ? cross(du, dv) : cross(dv, du);
                origins.push_back(transform_point(instance.object_to_world, {p[0], p[1], 3.f}));
                directions.push_back(checked_normalize(transform_vector(instance.object_to_world, {0, 0, -1})));
                positions.push_back(transform_point(instance.object_to_world, p));
                normals.push_back(transform_normal(inverse_affine(instance.object_to_world), n));
                parameters.push_back(u);
            }
    const auto geometry = upload_scene(device, host);
    const auto origin_buffer = require(device.create_buffer<float3>(origins));
    const auto direction_buffer = require(device.create_buffer<float3>(directions));
    auto output = device.create_buffer<float4>(origins.size() * 3);
    Kernel1D kernel = [&](BufferRead<float3> origins, BufferRead<float3> directions, BufferWrite<float4> output) {
        using namespace sowilo::dsl;
        const auto i = dispatch_id().x;
        const Ray ray{origins.read(i), directions.read(i), Float{0.f}, Float{10.f}};
        const auto hit = trace_scene(geometry, ray);
        if_(hit.hit, [&] {
            const auto surface = surface_interaction(geometry, hit, ray, Float{.01f}, true);
            output.write(i * 3u, pack(surface.ng, extract<0>(hit.barycentrics)));
            output.write(i * 3u + 1u, pack(surface.position, cast<float>(hit.instance_index)));
            output.write(i * 3u + 2u, pack(surface.dpdu, dot3(surface.ns, surface.dpdu)));
        });
    };
    const auto pipeline = require(device.compile(kernel));
    CommandEncoder commands;
    require(commands.dispatch(pipeline(origin_buffer, direction_buffer, output), unsigned(origins.size()), 1u));
    require(require(device.submit(std::move(commands))).wait());
    const auto actual = require(output.download());
    for (unsigned i = 0; i < origins.size(); ++i) {
        const auto n = actual[i * 3], p = actual[i * 3 + 1], tangent = actual[i * 3 + 2];
        check(length(Vec3{n[0], n[1], n[2]} - normals[i]) < 3e-4f,
              "curve normal differs from surface finite differences");
        check(length(Vec3{p[0], p[1], p[2]} - positions[i]) < 3e-5f,
              "native hit differs from the analytic curve surface");
        near(n[3], parameters[i], "analytic curve parameter");
        near(p[3], float(i / 6), "analytic curve instance");
        near(tangent[3], 0.f, "curve tangent must lie in its shading plane");
    }
}
} // namespace

int main(int argc, char **argv) {
    try {
        if (argc != 2)
            throw std::invalid_argument("expected a native backend name");
        const auto device = test::device(argv[1]);
        check(device.capabilities().ray_tracing, "curve scene checks require native ray tracing");
        mixed_scene(device, false);
        mixed_scene(device, true);
        surface_derivatives(device);
        std::cout << "curve, ribbon, triangle and consuming upload checks passed\n";
        return 0;
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
