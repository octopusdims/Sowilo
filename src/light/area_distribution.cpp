#include "light/area_distribution.hpp"
#include "core/runes.hpp"
#include <limits>

namespace sowilo {
LightSourceSelection make_light_source_selection(std::uint32_t area_count, bool environment_enabled) {
    const auto count = static_cast<std::uint64_t>(area_count) + environment_enabled;
    if (count > (1u << 24)) throw std::invalid_argument("light source count exceeds supported selection range");
    return {static_cast<std::uint32_t>(count), count ? 1.f / static_cast<float>(count) : 0.f};
}

GpuAreaLights upload_area_lights(const runes::Device &device, const HostScene &scene) {
    std::vector<std::uint32_t> triangles;
    std::vector<runes::float4> emission;
    std::vector<float> inverse_area;
    for (const auto &instance : scene.instances) {
        const auto &mesh = scene.meshes.at(instance.mesh_index);
        for (const auto &triangle : mesh.triangles) {
            if (emission.size() >= std::numeric_limits<std::uint32_t>::max())
                throw std::invalid_argument("too many triangles for area-light addressing");
            runes::float4 value{};
            float reciprocal = 0.f;
            if (instance.emitter_index) {
                const auto &emitter = scene.emitters.at(*instance.emitter_index);
                const auto p = transform_point(instance.object_to_world, mesh.vertices.at(triangle[0]).position);
                const auto q = transform_point(instance.object_to_world, mesh.vertices.at(triangle[1]).position);
                const auto r = transform_point(instance.object_to_world, mesh.vertices.at(triangle[2]).position);
                const float area = .5f * length(cross(q - p, r - p));
                if (!(area > 0.f) || !std::isfinite(area) || !std::isfinite(1.f / area))
                    throw std::invalid_argument("area emitter has invalid world-space area");
                if (!finite(emitter.radiance) || emitter.radiance.x < 0 || emitter.radiance.y < 0 || emitter.radiance.z < 0)
                    throw std::invalid_argument("area emitter radiance must be finite and nonnegative");
                value = {emitter.radiance.x, emitter.radiance.y, emitter.radiance.z, emitter.double_sided ? 1.f : 0.f};
                reciprocal = 1.f / area;
                if (emitter.radiance.x > 0 || emitter.radiance.y > 0 || emitter.radiance.z > 0)
                    triangles.push_back(static_cast<std::uint32_t>(emission.size()));
            }
            emission.push_back(value); inverse_area.push_back(reciprocal);
        }
    }
    GpuAreaLights lights;
    lights.count = static_cast<std::uint32_t>(triangles.size());
    if (lights.count) {
        lights.triangles = check_gpu(device.create_buffer<std::uint32_t>(triangles));
        lights.emission = check_gpu(device.create_buffer<runes::float4>(emission));
        lights.inverse_area = check_gpu(device.create_buffer<float>(inverse_area));
    }
    return lights;
}
} // namespace sowilo
