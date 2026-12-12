#include "geometry/ray_query.hpp"
#include "scene/build_lights.hpp"
#include "scene/upload_geometry.hpp"
#include "scene/scene.hpp"
#include "geometry/interaction.hpp"
#include "surface/surface_interaction.hpp"
#include "geometry/boundary.hpp"
#include "integrator/light_sampling.hpp"
#include "test_device.hpp"
#include <iostream>

namespace {
using namespace sowilo;
using namespace runes;
using namespace sowilo::dsl;
using sowilo::test::require;
unsigned checks{};
void check(bool ok, const char *message) {
    ++checks;
    if (!ok) throw std::runtime_error(message);
}
void near(float a, float b, const char *message) { check(std::isfinite(a) && std::abs(a - b) < 2e-5f, message); }

void many_instances(const Device &device) {
    HostScene host;
    host.materials.emplace_back();
    Mesh mesh;
    mesh.vertices = {{.position = {0, 0, 0}, .uv = {0, 0}, .has_uv = true},
                     {.position = {2, 0, 0}, .uv = {1, 0}, .has_uv = true},
                     {.position = {0, 3, 0}, .uv = {0, 1}, .has_uv = true}};
    mesh.triangles.assign(65536, {0, 1, 2});
    mesh.source_face_ids.assign(mesh.triangles.size(), 271u);
    host.meshes.push_back(mesh);
    host.instances.resize(65537);
    for (unsigned i = 0; i < host.instances.size(); ++i) host.instances[i].object_to_world(0, 3) = float(i % 100);
    // An emitting instance uses another mesh and must retain its own area and
    // hit identity despite the billions of implicit nonemitting triangles.
    mesh.triangles.resize(1);
    mesh.source_face_ids.clear();
    host.meshes.push_back(mesh);
    host.emitters.push_back({"light", {2, 3, 4}, true});
    host.instances.push_back({.mesh_index = 1u, .emitter_index = 0u});
    const auto geometry = upload_geometry(device, host);
    check(std::uint64_t(65536) * 65537 > UINT32_MAX, "fixture exceeds flattened triangle addressing");
    check(geometry.positions.size() == 6 && geometry.normals.size() == 6 && geometry.uvs.size() == 6,
          "vertices are shared between all instances");
    check(geometry.triangles.size() == 65537 && geometry.triangle_count == 65537,
          "triangle storage counts only mesh definitions");
    const auto face_ids = require(geometry.source_face_ids.download());
    const auto offsets = require(geometry.instance_offsets.download());
    check(face_ids.size() == geometry.triangle_count && face_ids[offsets[0] + 65535] == 271 &&
              face_ids[offsets[65536] + 65535] == 271 && face_ids[offsets[65537]] == 0,
          "face IDs use shared triangle offsets and unlabeled meshes use local primitive IDs");
    check(geometry.transforms.size() == host.instances.size() * 3 &&
              geometry.traversal_error.size() == host.instances.size(),
          "transforms and traversal bounds scale only with instance count");
    const auto boundaries = boundary_masks(host.meshes);
    check(boundaries.size() == 65537 && boundaries.back() == 7, "boundary masks share mesh indexing");
    const auto set = make_scene_light_set(host, {});
    check(set.lights.size() == 1 && set.area_triangles.size() == 1 && set.triangle_lights.size() == 1 &&
              set.triangle_emission.size() == 1 && set.triangle_inverse_area.size() == 1,
          "light tables exclude nonemitting geometry");
    check(set.area_triangles[0][0] == 65537 && set.area_triangles[0][1] == 0,
          "area records preserve instance and primitive");
    near(set.scene_lower[0], 0, "scene lower bound");
    near(set.scene_upper[0], 101, "scene upper bound includes all instances");
    const auto lights = upload_light_set(device, set, {});
    auto output = device.create_buffer<float4>(12);
    Kernel1D kernel = [&](BufferWrite<float4> out) {
        const auto i = dispatch_id().x;
        Var<std::uint32_t> instance = 0u, primitive = 65535u;
        if_(i == 1u, [&] { instance.store(65536u); });
        if_(i == 2u, [&] {
            instance.store(65537u);
            primitive.store(0u);
        });
        const Hit hit{Bool{true}, Float{1.f}, instance.load(), primitive.load(), Float2{float2{.25f, .5f}}};
        const auto surface = triangle_surface(geometry, hit, Float3{float3{0, 0, 1}}, Float{.01f}, true);
        out.write(i * 4u, pack(surface.position, surface.footprint_u));
        out.write(i * 4u + 1u, pack(surface.ng, surface.footprint_v));
        out.write(i * 4u + 2u, pack(surface_radiance(lights, geometry, hit, surface.wo),
                                    cast<float>(area_id(lights.area, hit) == ~0u)));
        out.write(i * 4u + 3u, make_float4(extract<0>(surface.uv), extract<1>(surface.uv), extract<0>(surface.dpdu),
                                           extract<1>(surface.dpdv)));
    };
    const auto pipeline = require(device.compile(kernel));
    CommandEncoder commands;
    require(commands.dispatch(pipeline(output), 3u, 1u));
    require(require(device.submit(std::move(commands))).wait());
    const auto values = require(output.download());
    for (unsigned i = 0; i < 3; ++i) {
        near(values[i * 4][0], i == 1 ? 36.5f : .5f, "instance world position X");
        near(values[i * 4][1], 1.5f, "barycentric position Y");
        near(values[i * 4][3], .005f, "U footprint");
        near(values[i * 4 + 1][2], 1, "geometric normal");
        near(values[i * 4 + 1][3], .01f / 3, "V footprint");
        for (unsigned axis = 0; axis < 3; ++axis)
            near(values[i * 4 + 2][axis], i == 2 ? float(axis + 2) : 0, "hit emitter lookup");
        near(values[i * 4 + 2][3], i == 2 ? 0 : 1, "nonemitting hit has no area record");
        near(values[i * 4 + 3][0], .25f, "interpolated U");
        near(values[i * 4 + 3][1], .5f, "interpolated V");
        near(values[i * 4 + 3][2], 2, "world tangent");
        near(values[i * 4 + 3][3], 2, "orthogonal shading bitangent");
    }
}

void invalid_geometry(const Device &device) {
    HostScene source;
    source.materials.emplace_back();
    source.instances.emplace_back();
    Mesh mesh;
    mesh.vertices = {{.position = {0, 0, 0}}, {.position = {1, 0, 0}}, {.position = {0, 1, 0}}};
    mesh.triangles = {{0, 1, 2}};
    source.meshes.push_back(mesh);
    auto rejects = [&](HostScene bad) {
        bool rejected = false;
        try {
            (void)upload_geometry(device, bad);
        } catch (const std::invalid_argument &) {
            rejected = true;
        }
        check(rejected, "malformed geometry must fail before device upload");
    };
    auto bad = source;
    bad.meshes[0].triangles[0][2] = 3;
    rejects(bad);
    bad = source;
    bad.meshes[0].vertices[2].position = {2, 0, 0};
    rejects(bad);
    bad = source;
    bad.instances[0].mesh_index = 1;
    rejects(bad);
    bad = source;
    bad.instances[0].object_to_world(0, 0) = 0;
    rejects(bad);
    bad = source;
    bad.instances[0].object_to_world(0, 0) = 1e30f;
    rejects(bad);
    bad = source;
    bad.instances[0].object_to_world(0, 3) = INFINITY;
    rejects(bad);
    bad = source;
    bad.meshes[0].source_face_ids = {1, 2};
    rejects(bad);
    bad.meshes[0] = {};
    auto &curve = bad.meshes[0];
    curve.curve_controls.assign(4, {0, 0, 0, .25f});
    rejects(bad);
    curve.curve_spans = {1};
    rejects(bad);
    curve.curve_spans = {0};
    curve.curve_controls[0][3] = -1.f;
    rejects(bad);
    curve.curve_controls[0][3] = .25f;
    curve.curve_normals.assign(4, {});
    rejects(bad);
}

void source_orientation(const Device &device) {
    HostScene host;
    host.materials.emplace_back();
    host.emitters.push_back({"light", {2, 3, 4}, false});
    for (unsigned kind = 0; kind < 4; ++kind) {
        Mesh mesh;
        mesh.preserve_normal_magnitude = true;
        mesh.triangle_uvs = kind != 3;
        mesh.vertices = {{.position = {0, 0, 0}}, {.position = {2, 0, 0}}, {.position = {0, 3, 0}}};
        mesh.triangles = {{0, 1, 2}};
        for (unsigned v = 0; v < 3; ++v) {
            mesh.vertices[v].has_normal = kind == 0 || kind == 2;
            mesh.vertices[v].normal = kind == 0 ? Vec3{0, .8f, -1.2f} * float(v + 1) : Vec3{};
            mesh.vertices[v].has_uv = kind == 0;
            mesh.vertices[v].uv = {v == 1 ? 2.f : 0.f, v == 2 ? 3.f : 0.f};
        }
        host.meshes.push_back(mesh);
        for (unsigned bits = 0; bits < 8; ++bits) {
            Instance instance{.mesh_index = kind, .emitter_index = 0};
            instance.source_orientation = (bits & 1) != 0;
            instance.reverse_orientation = (bits & 2) != 0;
            instance.object_to_world(0, 0) = bits & 4 ? -2.f : 2.f;
            instance.object_to_world(1, 1) = 3;
            instance.object_to_world(2, 2) = .5f;
            host.instances.push_back(instance);
        }
    }
    const auto geometry = upload_geometry(device, host);
    const auto lights = upload_light_set(device, make_scene_light_set(host, {}), {});
    auto output = device.create_buffer<float4>(32 * 5);
    Kernel1D kernel = [&](BufferWrite<float4> out) {
        const auto i = dispatch_id().x;
        const Hit hit{Bool{true}, Float{1.f}, i, UInt{0u}, Float2{float2{.25f, .5f}}};
        const auto surface = triangle_surface(geometry, hit, Float3{float3{0, 0, 1}}, Float{1.f}, true);
        const auto data = triangle_hit_data(geometry, hit, true);
        const auto light = sample_area(lights.area, geometry, i, Float{.5625f}, Float{2.f / 3.f});
        out.write(i * 5u, pack(surface.ng, extract<0>(surface.uv)));
        out.write(i * 5u + 1u, pack(surface.ns, extract<1>(surface.uv)));
        out.write(i * 5u + 2u,
                  pack(light.normal.load(), extract<0>(area_emission(lights.area, geometry, hit, surface.wo))));
        out.write(i * 5u + 3u, pack(data.grad_u, surface.footprint_u));
        out.write(i * 5u + 4u, pack(data.grad_v, surface.footprint_v));
    };
    const auto pipeline = require(device.compile(kernel));
    CommandEncoder commands;
    require(commands.dispatch(pipeline(output), 32u, 1u));
    require(require(device.submit(std::move(commands))).wait());
    const auto values = require(output.download());
    for (unsigned i = 0; i < 32; ++i) {
        const auto kind = i / 8, bits = i % 8;
        const bool source = bits & 1, reverse = bits & 2, mirror = bits & 4;
        const float sign = reverse ? -1.f : 1.f, winding = mirror ? -1.f : 1.f;
        const float nz = sign * (source ? (kind == 0 ? -1.f : 1.f) : winding);
        Vec3 ns{0, 0, nz};
        if (kind == 0) {
            ns = checked_normalize(Vec3{0, .8f / 3, -2.4f}) * sign;
            if (ns[2] * nz < 0) ns = -ns;
        }
        near(values[i * 5][2], nz, "geometric orientation preserves source/mirror/reverse semantics");
        near(values[i * 5 + 1][1], ns[1], "weighted authored shading normal Y");
        near(values[i * 5 + 1][2], ns[2], "weighted authored shading normal Z");
        near(values[i * 5 + 2][2], nz, "sampled emitter uses the same orientation as hit");
        near(values[i * 5 + 2][3], nz > 0 ? 2.f : 0.f, "one-sided emitter follows source orientation");
        near(values[i * 5][3], kind == 0 ? .5f : kind == 3 ? 0.f : .75f, "missing UV fallback preserves authored U");
        near(values[i * 5 + 1][3],
             kind == 0   ? 1.5f
             : kind == 3 ? 0.f
                         : .5f,
             "missing UV fallback preserves authored V");
        const float gx = winding * (kind == 0 ? .5f : kind == 3 ? 0.f : .25f);
        const float gy = kind == 0 || kind == 3 ? 0.f : 1.f / 9.f;
        const float vy = kind == 0 ? 1.f / 3.f : kind == 3 ? 0.f : 1.f / 9.f;
        near(values[i * 5 + 3][0], gx, "U gradient follows raw edges regardless of normal orientation");
        near(values[i * 5 + 3][1], gy, "canonical triangle U gradient Y");
        near(values[i * 5 + 4][1], vy, "V gradient unaffected by normal orientation");
        near(values[i * 5 + 3][3], std::hypot(gx, gy), "source U footprint");
        near(values[i * 5 + 4][3], vy, "source V footprint");
    }
}

void mesh_build_inputs(const Device &device) {
    if (!device.capabilities().ray_tracing) return;
    HostScene host;
    host.materials.resize(2);
    Mesh mesh;
    mesh.vertices = {
        {.position = {0, 0, 0}}, {.position = {2, 0, 0}}, {.position = {0, 2, 0}}, {.position = {2, 2, 0}}};
    mesh.triangles = {{0, 1, 2}, {2, 1, 3}};
    host.meshes.push_back(mesh);
    for (auto &vertex : mesh.vertices) {
        vertex.normal = {0, 1, 1};
        vertex.uv = {.4f, .6f};
        vertex.has_normal = vertex.has_uv = true;
    }
    host.meshes.push_back(mesh);
    std::swap(mesh.triangles[0], mesh.triangles[1]);
    host.meshes.push_back(mesh);
    std::swap(mesh.triangles[0], mesh.triangles[1]);
    for (auto &vertex : mesh.vertices) vertex.position[2] = 1.f;
    host.meshes.push_back(mesh);
    for (auto &vertex : mesh.vertices) vertex.position[2] = 0.f;
    mesh.triangles.resize(1);
    host.meshes.push_back(mesh);
    for (unsigned i = 0; i < 6; ++i) {
        Instance instance{.mesh_index = i == 5 ? 0u : i, .material_index = i == 1 ? 1u : 0u};
        instance.object_to_world(0, 3) = float(i * 10);
        host.instances.push_back(instance);
    }
    const auto geometry = upload_scene(device, host);
    check(geometry.meshes[0].state() == geometry.meshes[1].state(),
          "identical geometry with different shading attributes did not share its build");
    for (unsigned i = 2; i < geometry.meshes.size(); ++i)
        check(geometry.meshes[i].state() != geometry.meshes[0].state(),
              "different vertex positions or primitive order shared an incompatible build");
    check(geometry.positions.size() == 20 && geometry.triangles.size() == 9,
          "native geometry reuse changed the shading layout");
    const auto materials = require(geometry.instance_materials.download());
    check(materials[1] == 1u && materials[5] == 0u, "shared geometry changed instance materials");
    std::array<float3, 6> origins;
    for (unsigned i = 0; i < origins.size(); ++i) origins[i] = {float(i * 10) + .25f, .5f, 3.f};
    const auto rays = require(device.create_buffer<float3>(std::span{origins}));
    auto output = device.create_buffer<float4>(18);
    Kernel1D kernel = [&](BufferRead<float3> origins, BufferWrite<float4> out) {
        const auto i = dispatch_id().x;
        const Ray ray{origins.read(i), Float3{float3{0, 0, -1}}, Float{0.f}, Float{10.f}};
        const auto hit = trace_scene(geometry, ray);
        const auto surface = surface_interaction(geometry, hit, ray, Float{.01f}, true);
        out.write(i * 3u, make_float4(hit.t, cast<float>(hit.instance_index), cast<float>(hit.primitive_index),
                                      cast<float>(hit.hit & occluded_scene(geometry, ray))));
        out.write(i * 3u + 1u, pack(surface.position, extract<0>(surface.uv)));
        out.write(i * 3u + 2u, pack(surface.ns, extract<1>(surface.uv)));
    };
    const auto pipeline = require(device.compile(kernel));
    CommandEncoder commands;
    require(commands.dispatch(pipeline(rays, output), 6u, 1u));
    require(require(device.submit(std::move(commands))).wait());
    const auto values = require(output.download());
    for (unsigned i = 0; i < origins.size(); ++i) {
        near(values[i * 3][0], i == 3 ? 2.f : 3.f, "mesh-local vertices changed hit distance");
        near(values[i * 3][1], float(i), "shared build changed instance identity");
        near(values[i * 3][2], i == 2 ? 1.f : 0.f, "mesh-local indices changed primitive order");
        near(values[i * 3][3], 1.f, "mesh-local build lost closest-hit or occlusion");
        for (unsigned axis = 0; axis < 3; ++axis)
            near(values[i * 3 + 1][axis], axis == 2 ? (i == 3 ? 1.f : 0.f) : origins[i][axis],
                 "shared build selected another mesh's shading vertices");
        near(values[i * 3 + 1][3], i == 0 || i == 5 ? 0.f : .4f, "shared build changed authored U");
        near(values[i * 3 + 2][3], i == 0 || i == 5 ? 0.f : .6f, "shared build changed authored V");
        near(values[i * 3 + 2][2], i == 0 || i == 5 ? 1.f : std::sqrt(.5f), "shared build changed authored normals");
    }
}
void batched_uploads(const Device &device) {
    constexpr std::uint32_t count = (1u << 18) + 1u;
    HostScene host;
    host.materials.emplace_back();
    Mesh mesh;
    const std::array<Vec3, 3> positions{{{0, 0, 0}, {2, 0, 0}, {0, 3, 0}}};
    mesh.vertices.resize(count);
    for (std::uint32_t i = 0; i < count; ++i) mesh.vertices[i].position = positions[i % 3];
    mesh.triangles.assign(count, {0, 1, 2});
    mesh.source_face_ids.resize(count);
    for (std::uint32_t i = 0; i < count; ++i) mesh.source_face_ids[i] = i;
    mesh.triangle_uvs = true;
    host.meshes.push_back(std::move(mesh));
    Mesh tail;
    for (const auto position : positions) tail.vertices.push_back({.position = position});
    tail.triangles.push_back({0, 1, 2});
    host.meshes.push_back(std::move(tail));
    host.instances.push_back({});
    host.instances.push_back({.mesh_index = 1});
    const auto geometry = upload_geometry(device, host);
    check(geometry.uvs.empty(), "untextured geometry does not allocate unused UV storage");
    check(host.meshes[0].vertices.size() == count && host.instances.size() == 2,
          "bounded uploads preserve caller-owned source geometry");
    const auto uploaded = require(geometry.positions.download());
    const auto indices = require(geometry.triangles.download());
    const auto ids = require(geometry.source_face_ids.download());
    check(uploaded.size() == count + 3 && indices.size() == count + 1 && ids.size() == count + 1,
          "partial final batches retain all vertices and faces");
    for (const auto i : {0u, count - 2, count - 1}) {
        check(uploaded[i] == positions[i % 3], "vertex packing boundary preserves values");
        check(indices[i] == uint3{0, 1, 2} && ids[i] == i, "triangle packing boundary preserves indices and face IDs");
    }
    check(indices.back() == uint3{count, count + 1, count + 2} && ids.back() == 0,
          "mesh boundary applies global vertex offsets and local fallback face IDs");
    auto output = device.create_buffer<float2>(1);
    Kernel1D kernel = [&](BufferWrite<float2> out) {
        const Hit hit{Bool{true}, Float{1}, U{0u}, U{0u}, Float2{float2{.25f, .5f}}};
        const auto surface = triangle_surface(geometry, hit, Float3{float3{0, 0, 1}}, Float{.01f}, true);
        out.write(0u, surface.uv);
    };
    const auto pipeline = require(device.compile(kernel));
    CommandEncoder commands;
    require(commands.dispatch(pipeline(output), 1u, 1u));
    require(require(device.submit(std::move(commands))).wait());
    const auto uv = require(output.download()).front();
    near(uv[0], .75f, "missing UV buffer retains canonical triangle U");
    near(uv[1], .5f, "missing UV buffer retains canonical triangle V");
}

} // namespace
int main(int argc, char **argv) {
    try {
        const auto device = sowilo::test::device(argc > 1 ? argv[1] : "interpreter");
        many_instances(device);
        batched_uploads(device);
        invalid_geometry(device);
        source_orientation(device);
        mesh_build_inputs(device);
        std::cout << checks << " shared geometry checks passed\n";
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
