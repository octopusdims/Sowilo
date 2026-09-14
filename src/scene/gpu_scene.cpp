#include "scene/gpu_scene.hpp"

#include <chrono>
#include <limits>
#include <stdexcept>
#include <string>

namespace sowilo {
namespace {
template<typename T> T require(std::expected<T, runes::Error> result, const std::string &operation) {
    if (!result) throw std::runtime_error(operation + ": " + result.error().describe());
    return std::move(*result);
}
template<typename T> runes::Buffer<T> upload(const runes::Device &device, const std::vector<T> &values,
    const std::string &name, runes::BufferUsage usage = runes::BufferUsage::ordinary) {
    return require(device.create_buffer<T>(std::span<const T>{values}, usage), "upload " + name);
}
runes::float3 gpu(Vec3 value) { return {value.x, value.y, value.z}; }
void valid(bool condition, const std::string &message) {
    if (!condition) throw std::invalid_argument("GPU scene: " + message);
}
} // namespace

GpuScene upload_scene(const runes::Device &device, const HostScene &scene) {
    const auto start = std::chrono::steady_clock::now();
    valid(!scene.meshes.empty() && !scene.instances.empty(), "meshes and instances must be nonempty");
    auto rt = require(runes::raytracing::create_device(device), "create native ray tracing extension");
    std::uint64_t triangle_count = 0;
    for (const auto &instance : scene.instances) {
        valid(instance.mesh_index < scene.meshes.size(), "instance mesh index is out of range");
        valid(instance.material_index < scene.materials.size(), "instance material index is out of range");
        valid(!instance.emitter_index || *instance.emitter_index < scene.emitters.size(), "instance emitter index is out of range");
        triangle_count += scene.meshes[instance.mesh_index].triangles.size();
        valid(triangle_count <= std::numeric_limits<std::uint32_t>::max(), "triangle count exceeds uint32 addressing");
    }
    valid(triangle_count != 0, "scene has no triangles");

    // Validate buffer contents on the host before passing them to the Runes build
    // API, whose contract deliberately avoids reading GPU input buffers back.
    for (const auto &mesh : scene.meshes) {
        valid(!mesh.vertices.empty() && !mesh.triangles.empty(), "mesh '" + mesh.name + "' is empty");
        for (const auto &vertex : mesh.vertices) {
            valid(finite(vertex.position), "mesh '" + mesh.name + "' contains a non-finite position");
            valid(!vertex.has_normal || (finite(vertex.normal) && length(vertex.normal) > 0.f),
                  "mesh '" + mesh.name + "' contains an invalid normal");
            valid(!vertex.has_uv || (std::isfinite(vertex.uv.x) && std::isfinite(vertex.uv.y)),
                  "mesh '" + mesh.name + "' contains a non-finite UV");
        }
        for (const auto &triangle : mesh.triangles)
            for (const auto index : triangle)
                valid(index < mesh.vertices.size(), "mesh '" + mesh.name + "' triangle index is out of range");
    }

    std::vector<runes::float3> p0, p1, p2, n0, n1, n2;
    std::vector<runes::float4> uv01;
    std::vector<runes::float2> uv2;
    std::vector<std::uint32_t> offsets, materials, emitters;
    for (auto *values : {&p0, &p1, &p2, &n0, &n1, &n2}) values->reserve(triangle_count);
    uv01.reserve(triangle_count); uv2.reserve(triangle_count); emitters.reserve(triangle_count);
    offsets.reserve(scene.instances.size()); materials.reserve(scene.instances.size());
    for (const auto &instance : scene.instances) {
        // Recompute the inverse so programmatically authored HostScenes cannot
        // accidentally upload normals using a stale cached inverse.
        const Mat4 inverse = inverse_affine(instance.object_to_world);
        const auto &mesh = scene.meshes[instance.mesh_index];
        offsets.push_back(static_cast<std::uint32_t>(p0.size()));
        materials.push_back(instance.material_index);
        for (const auto &triangle : mesh.triangles) {
            const auto &a = mesh.vertices[triangle[0]], &b = mesh.vertices[triangle[1]], &c = mesh.vertices[triangle[2]];
            const Vec3 p = transform_point(instance.object_to_world, a.position);
            const Vec3 q = transform_point(instance.object_to_world, b.position);
            const Vec3 r = transform_point(instance.object_to_world, c.position);
            valid(finite(p) && finite(q) && finite(r), "instance '" + instance.name + "' exceeds finite world position range");
            const Vec3 area_vector = cross(q - p, r - p);
            const float area_twice = length(area_vector);
            valid(finite(area_vector) && std::isfinite(area_twice),
                  "instance '" + instance.name + "' exceeds finite world area range");
            valid(area_twice > 0.f, "instance '" + instance.name + "' contains a degenerate triangle or unrepresentable world area");
            const Vec3 geometric_normal = area_vector / area_twice;
            auto normal = [&](const Vertex &vertex) {
                return gpu(vertex.has_normal ? transform_normal(inverse, vertex.normal) : geometric_normal);
            };
            const Vec2 ua = a.has_uv ? a.uv : Vec2{}, ub = b.has_uv ? b.uv : Vec2{}, uc = c.has_uv ? c.uv : Vec2{};
            p0.push_back(gpu(p)); p1.push_back(gpu(q)); p2.push_back(gpu(r));
            n0.push_back(normal(a)); n1.push_back(normal(b)); n2.push_back(normal(c));
            uv01.push_back({ua.x, ua.y, ub.x, ub.y}); uv2.push_back({uc.x, uc.y});
            emitters.push_back(instance.emitter_index.value_or(~std::uint32_t{0}));
        }
    }

    GpuScene result;
    result.triangle_count = static_cast<std::uint32_t>(triangle_count);
    result.meshes.reserve(scene.meshes.size());
    for (const auto &mesh : scene.meshes) {
        std::vector<runes::float3> vertices;
        std::vector<std::uint32_t> indices;
        vertices.reserve(mesh.vertices.size()); indices.reserve(mesh.triangles.size() * 3);
        for (const auto &vertex : mesh.vertices) vertices.push_back(gpu(vertex.position));
        for (const auto &triangle : mesh.triangles) indices.insert(indices.end(), triangle.begin(), triangle.end());
        const auto v = upload(device, vertices, mesh.name + " vertices", runes::BufferUsage::acceleration_build_input);
        const auto i = upload(device, indices, mesh.name + " indices", runes::BufferUsage::acceleration_build_input);
        result.meshes.push_back(require(rt.create_mesh(v, i), "build mesh '" + mesh.name + "'"));
    }
    std::vector<runes::raytracing::Instance> instances;
    instances.reserve(scene.instances.size());
    for (const auto &source : scene.instances) {
        runes::raytracing::Instance instance{.mesh = result.meshes[source.mesh_index]};
        for (unsigned row = 0; row != 4; ++row) for (unsigned column = 0; column != 4; ++column)
            instance.object_to_world.columns[column][row] = source.object_to_world(row, column);
        instances.push_back(std::move(instance));
    }
    result.accel = require(rt.create_accel(instances), "build scene instances");
    result.p0 = upload(device, p0, "triangle p0"); result.p1 = upload(device, p1, "triangle p1");
    result.p2 = upload(device, p2, "triangle p2"); result.n0 = upload(device, n0, "triangle n0");
    result.n1 = upload(device, n1, "triangle n1"); result.n2 = upload(device, n2, "triangle n2");
    result.uv01 = upload(device, uv01, "triangle UV 0/1"); result.uv2 = upload(device, uv2, "triangle UV 2");
    result.instance_offsets = upload(device, offsets, "instance triangle offsets");
    result.instance_materials = upload(device, materials, "instance materials");
    result.triangle_emitters = upload(device, emitters, "triangle emitters");
    result.upload_build_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    return result;
}

} // namespace sowilo
