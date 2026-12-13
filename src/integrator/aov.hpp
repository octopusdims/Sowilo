#pragma once
#include "core/shader.hpp"
#include "camera/camera.hpp"
#include "geometry/ray_query.hpp"
#include "camera/perspective.hpp"
#include "core/runes.hpp"
#include "geometry/interaction.hpp"
#include "surface/surface_interaction.hpp"
#include <runes/compute.hpp>
#include <runes/raytracing/trace.hpp>

namespace sowilo {
inline auto record_primary_aov_kernel(const GeometryResources &scene, CameraKind kind, bool clipping) {
    using namespace sowilo::dsl;
    return Kernel2D{
        [&scene, kind, clipping](BufferRead<runes::float4> camera, Float3 offset, Float time,
                                 BufferWrite<runes::float4> positions, BufferWrite<runes::float3> geometric_normals,
                                 BufferWrite<runes::float3> shading_normals, BufferWrite<runes::float2> texcoords,
                                 BufferWrite<runes::uint2> identifiers) {
            set_block_size(8, 8);
            const auto id = dispatch_id(), size = dispatch_size();
            const auto index = id.y * size.x + id.x;
            const Float *shutter = scene.moving.empty() ? nullptr : &time;
            const auto sample = camera_ray(kind, camera, id.x, id.y, size.x, size.y, Float{.5f}, Float{.5f});
            const auto bounds = clipping ? clip_camera_ray(sample.ray, kind, camera) : sample.ray;
            const Ray ray{bounds.origin + offset, bounds.direction, bounds.t_min, bounds.t_max};
            const auto hit = trace_camera_scene(scene, ray, shutter);
            positions.write(index, pack(Float3{runes::float3{}}, hit.t));
            geometric_normals.write(index, runes::float3{});
            shading_normals.write(index, runes::float3{});
            texcoords.write(index, runes::float2{});
            identifiers.write(index, make_uint2(hit.instance_index, hit.primitive_index));
            $if (hit.hit) {
                const auto surface = surface_interaction(scene, hit, ray, Float{0.f}, false, shutter);
                positions.write(index, pack(surface.position, hit.t));
                geometric_normals.write(index, surface.ng);
                shading_normals.write(index, surface.ns);
                texcoords.write(index, surface.uv);
            };
        }};
}
} // namespace sowilo
