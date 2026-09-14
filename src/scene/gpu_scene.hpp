#pragma once

#include "scene/scene.hpp"
#include <runes/raytracing.hpp>

namespace sowilo {

struct GpuScene {
    runes::raytracing::Accel accel;
    std::vector<runes::raytracing::TriangleMesh> meshes;
    // World-space shading data, contiguous per source instance. Global triangle
    // index = instance_offsets[hit.instance_index] + hit.primitive_index.
    runes::Buffer<runes::float3> p0, p1, p2, n0, n1, n2;
    // World-space reconstruction/intersection error plus the coefficient of
    // max(abs(ray origin)) in native world-to-object traversal error.
    runes::Buffer<runes::float3> position_error, traversal_error;
    runes::Buffer<runes::float4> uv01; // (u0, v0, u1, v1)
    runes::Buffer<runes::float2> uv2;
    runes::Buffer<std::uint32_t> instance_offsets, instance_materials;
    runes::Buffer<std::uint32_t> triangle_emitters; // HostScene emitter index, or ~0u.
    std::uint32_t triangle_count{};
    double upload_build_ms{}; // Host flattening, transfers and synchronous native builds.
    double as_build_ms{}; // CPU time inside the synchronous BLAS/TLAS factories.
};

// Builds static native structures and uploads shading data using only Runes.
// Throws a descriptive exception on unsupported RT, malformed input or GPU failure.
[[nodiscard]] GpuScene upload_scene(const runes::Device &, const HostScene &);

} // namespace sowilo
