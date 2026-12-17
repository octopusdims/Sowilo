#pragma once

#include "core/math.hpp"
#include <vector>
#include <runes/raytracing.hpp>

namespace sowilo {

enum GeometryFlag : std::uint32_t {
    WeightedNormals = 1u,
    SourceOrientation = 2u,
    ReverseOrientation = 4u,
    SwapsHandedness = 8u,
    TriangleUVs = 16u,
    NativeCurves = 32u,
    CameraInvisible = 64u,
    ManifoldCaster = 128u
};
// Stored affine rows per instance. Row buffers and the instance-count limit use this stride.
inline constexpr unsigned affine_rows = 3;
// Integer stored in GeometryResources::normals.w. Bit 0 is an authored normal; bit 1 is an authored UV.
inline constexpr unsigned authored_normal_bit = 1u;
inline constexpr unsigned authored_uv_bit = 2u;

// Geometry resources owned by the selected Runes device.
struct GeometryResources {
    runes::raytracing::Accel accel;
    std::vector<runes::raytracing::TriangleMesh> meshes;
    // Each mesh contributes its local vertices and indices exactly once.
    runes::Buffer<runes::float3> positions;
    runes::Buffer<runes::float4> normals; // XYZ normal; W holds authored_normal_bit and authored_uv_bit.
    runes::Buffer<runes::float2> uvs;
    runes::Buffer<runes::uint3> triangles;
    // Parallel to triangles when present; unlabeled meshes use their local primitive IDs.
    runes::Buffer<std::uint32_t> source_face_ids;
    runes::Buffer<runes::float4> curve_controls, curve_normals;
    runes::Buffer<std::uint32_t> curve_spans, instance_curve_offsets;
    // affine_rows per instance; inverses are recomputed on upload.
    runes::Buffer<runes::float4> transforms, inverses;
    runes::Buffer<runes::float3> traversal_error;
    runes::Buffer<std::uint32_t> instance_offsets, instance_materials, instance_flags;
    runes::Buffer<std::uint32_t> instance_light_links;
    // Interior/exterior IDs (host index + 1; zero vacuum), eta bits, flags.
    runes::Buffer<runes::uint4> instance_media;
    // Marked triangle instances and primitive counts, in instance order.
    std::vector<runes::uint2> manifold_casters;
    bool has_mapped_casters{};
    bool has_medium_interfaces{};
    bool has_camera_invisible{};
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
};

} // namespace sowilo
