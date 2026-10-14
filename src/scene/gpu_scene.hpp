#pragma once

#include "scene/scene.hpp"
#include <runes/raytracing.hpp>
#include <memory>
#include "core/dsl_math.hpp"
#include "geometry/ray_state.hpp"

namespace sowilo {

enum GeometryFlag : std::uint32_t {
    WeightedNormals = 1u,
    SourceOrientation = 2u,
    ReverseOrientation = 4u,
    SwapsHandedness = 8u,
    TriangleUVs = 16u
};
// Stored affine rows per instance. Row buffers and the instance-count limit use this stride.
inline constexpr unsigned affine_rows = 3;
// Integer stored in GpuScene::normals.w. Bit 0 is an authored normal; bit 1 is an authored UV.
inline constexpr unsigned authored_normal_bit = 1u;
inline constexpr unsigned authored_uv_bit = 2u;

struct GpuScene {
    runes::raytracing::Accel accel;
    std::vector<runes::raytracing::TriangleMesh> meshes;
    // Each mesh contributes its local vertices and indices exactly once.
    runes::Buffer<runes::float3> positions;
    runes::Buffer<runes::float4> normals; // XYZ normal; W holds authored_normal_bit and authored_uv_bit.
    runes::Buffer<runes::float2> uvs;
    runes::Buffer<runes::uint3> triangles;
    // affine_rows per instance; inverses are recomputed on upload.
    runes::Buffer<runes::float4> transforms, inverses;
    runes::Buffer<runes::float3> traversal_error;
    runes::Buffer<std::uint32_t> instance_offsets, instance_materials, instance_flags;
    // Interior/exterior IDs (host index + 1; zero vacuum), eta bits, flags.
    runes::Buffer<runes::uint4> instance_media;
    bool has_medium_interfaces{};
    std::uint32_t triangle_count{};
    double upload_build_ms{}; // Preparation, transfers and synchronous native builds.
    double as_build_ms{};     // CPU time inside the synchronous BLAS/TLAS factories.
    struct MovingInstance {
        runes::raytracing::Accel accel;
        std::uint32_t index;
        Vec3 velocity;
    };
    std::vector<MovingInstance> moving;
    runes::Buffer<runes::float3> velocities;
    // Populated only while recording a sample. The uploaded scene remains immutable.
    std::shared_ptr<const runes::Float> time;
};

// Builds static native structures and uploads shading data using only Runes.
// Throws a descriptive exception on unsupported RT, malformed input or GPU failure.
[[nodiscard]] GpuScene upload_scene(const runes::Device &, const HostScene &, StartupMetrics * = nullptr);
// Upload the same shading representation without building native acceleration
// structures, for compute-only consumers and interpreter validation.
[[nodiscard]] GpuScene upload_geometry(const runes::Device &, const HostScene &, StartupMetrics * = nullptr);

} // namespace sowilo

namespace sowilo::gpu {
inline Hit trace_scene(const GpuScene &scene, const Ray &ray) {
    if (!scene.accel.valid()) return {Bool{false}, Float{ray.t_max}, UInt{~0u}, UInt{~0u}, Float2{runes::float2{}}};
    HitState result{scene.accel->trace_closest(ray)};
    for (const auto &moving : scene.moving) {
        Var<float> time = 0.f;
        if (scene.time) time.store(*scene.time);
        Var<float> limit = ray.t_max;
        if_(result.hit.load(), [&] { limit.store(result.t.load()); });
        const auto offset =
            scale(Float3{runes::float3{moving.velocity.x, moving.velocity.y, moving.velocity.z}}, time.load());
        const auto hit = moving.accel->trace_closest(Ray{ray.origin - offset, ray.direction, ray.t_min, limit.load()});
        if_(hit.hit, [&] {
            result.store(hit);
            result.instance_index.store(moving.index);
        });
    }
    return result.load();
}
inline Bool occluded_scene(const GpuScene &scene, const Ray &ray) {
    if (!scene.accel.valid()) return Bool{false};
    if (scene.moving.empty()) {
        return scene.accel->occluded(ray);
    }
    return trace_scene(scene, ray).hit;
}
} // namespace sowilo::gpu
