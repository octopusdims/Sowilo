#pragma once
#include "camera/camera.hpp"
#include "geometry/ray_query.hpp"
#include "camera/perspective.hpp"
#include "core/runes.hpp"
#include "geometry/interaction.hpp"
#include "surface/surface_interaction.hpp"
#include <runes/compute.hpp>
#include <runes/raytracing/trace.hpp>
#include <limits>
#include <optional>

namespace sowilo {
inline auto record_primary_aov_kernel(const GeometryResources &scene,
                                      const runes::ImmutableBuffer<runes::float4> &camera_buffer,
                                      const Camera &settings, std::uint32_t width, std::uint32_t height) {
    using namespace sowilo::dsl;
    return Kernel1D{[scene_template = scene, camera_buffer, settings, width,
                     height](BufferWrite<runes::float4> positions, BufferWrite<runes::float3> geometric_normals,
                             BufferWrite<runes::float3> shading_normals, BufferWrite<runes::float2> texcoords,
                             BufferWrite<runes::uint2> identifiers) {
        const auto index = dispatch_id().x;
        const float time = settings.shutter_open + (settings.shutter_close - settings.shutter_open) * .5f;
        std::optional<Float> shutter_value;
        const Float *shutter = nullptr;
        if (!scene_template.moving.empty()) {
            shutter_value.emplace(time);
            shutter = &*shutter_value;
        }
        auto sample = camera_ray(settings.kind, camera_buffer, index % width, index / width, UInt{width}, UInt{height},
                                 Float{.5f}, Float{.5f});
        const auto bounds = settings.clipping_range ? clip_camera_ray(sample.ray, settings.kind, camera_buffer)
                                                    : sample.ray;
        const Ray ray{bounds.origin + Float3{(settings.velocity * time)}, bounds.direction, bounds.t_min, bounds.t_max};
        const auto hit = trace_scene(scene_template, ray, shutter);
        positions.write(index, pack(Float3{runes::float3{}}, hit.t));
        geometric_normals.write(index, runes::float3{});
        shading_normals.write(index, runes::float3{});
        texcoords.write(index, runes::float2{});
        identifiers.write(index, make_uint2(hit.instance_index, hit.primitive_index));
        if_(hit.hit, [&] {
            const auto surface = surface_interaction(scene_template, hit, -ray.direction, Float{0.f}, false, shutter);
            positions.write(index, pack(surface.position, hit.t));
            geometric_normals.write(index, surface.ng);
            shading_normals.write(index, surface.ns);
            texcoords.write(index, surface.uv);
        });
    }};
}
} // namespace sowilo
