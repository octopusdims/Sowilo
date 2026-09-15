#include "light/light_set.hpp"
#include "core/runes.hpp"
#include <algorithm>
#include <limits>
#include <numbers>

namespace sowilo {
namespace {
Vec3 lower(Vec3 a, Vec3 b) { return {std::min(a.x,b.x), std::min(a.y,b.y), std::min(a.z,b.z)}; }
Vec3 upper(Vec3 a, Vec3 b) { return {std::max(a.x,b.x), std::max(a.y,b.y), std::max(a.z,b.z)}; }
}
HostLightSet make_light_set(const HostScene &scene, const EnvironmentDistribution &environment) {
    HostLightSet result;
    const auto inf = std::numeric_limits<float>::infinity();
    result.scene_lower = {inf,inf,inf}; result.scene_upper = {-inf,-inf,-inf};
    for (const auto &instance : scene.instances) {
        const auto &mesh = scene.meshes.at(instance.mesh_index);
        for (const auto &triangle : mesh.triangles) {
            if (result.triangle_lights.size() >= std::numeric_limits<std::uint32_t>::max())
                throw std::invalid_argument("too many triangles for light addressing");
            const auto a = transform_point(instance.object_to_world, mesh.vertices.at(triangle[0]).position);
            const auto b = transform_point(instance.object_to_world, mesh.vertices.at(triangle[1]).position);
            const auto c = transform_point(instance.object_to_world, mesh.vertices.at(triangle[2]).position);
            if (!finite(a) || !finite(b) || !finite(c))
                throw std::invalid_argument("light bounds require finite world-space positions");
            const auto lo = lower(a,lower(b,c)), hi = upper(a,upper(b,c));
            result.scene_lower = lower(result.scene_lower,lo); result.scene_upper = upper(result.scene_upper,hi);
            runes::float4 emission{};
            float inverse_area = 0.f;
            std::uint32_t light_id = invalid_light_id;
            if (instance.emitter_index) {
                const auto &emitter = scene.emitters.at(*instance.emitter_index);
                const float area = .5f * length(cross(b-a,c-a));
                if (!(area > 0.f) || !std::isfinite(area) || !std::isfinite(1.f/area))
                    throw std::invalid_argument("area emitter has invalid world-space area");
                if (!finite(emitter.radiance) || emitter.radiance.x < 0 || emitter.radiance.y < 0 || emitter.radiance.z < 0)
                    throw std::invalid_argument("area emitter radiance must be finite and nonnegative");
                emission = {emitter.radiance.x,emitter.radiance.y,emitter.radiance.z,emitter.double_sided ? 1.f : 0.f};
                inverse_area = 1.f/area;
                const double luminance = .2126*emitter.radiance.x + .7152*emitter.radiance.y + .0722*emitter.radiance.z;
                if (luminance > 0.) {
                    light_id = static_cast<std::uint32_t>(result.lights.size());
                    const auto area_index = static_cast<std::uint32_t>(result.area_triangles.size());
                    result.area_triangles.push_back(static_cast<std::uint32_t>(result.triangle_lights.size()));
                    result.lights.push_back({LightKind::Area,area_index,lo,hi,
                        area*std::numbers::pi*luminance*(emitter.double_sided ? 2. : 1.)});
                }
            }
            result.triangle_lights.push_back(light_id);
            result.triangle_emission.push_back(emission);
            result.triangle_inverse_area.push_back(inverse_area);
        }
    }
    if (result.triangle_lights.empty()) { result.scene_lower = {-1,-1,-1}; result.scene_upper = {1,1,1}; }
    if (environment.enabled) {
        const double dx = static_cast<double>(result.scene_upper.x)-result.scene_lower.x;
        const double dy = static_cast<double>(result.scene_upper.y)-result.scene_lower.y;
        const double dz = static_cast<double>(result.scene_upper.z)-result.scene_lower.z;
        const double radius2 = std::max((dx*dx+dy*dy+dz*dz)*.25,1e-12);
        result.environment_id = static_cast<std::uint32_t>(result.lights.size());
        result.lights.push_back({LightKind::Environment,0u,result.scene_lower,result.scene_upper,
            environment.integral*std::numbers::pi*radius2});
    }
    if (result.lights.size() > (1u << 24))
        throw std::invalid_argument("light count exceeds supported selection range");
    return result;
}

GpuLightSet upload_light_set(const runes::Device &device, const HostLightSet &host,
    const EnvironmentDistribution &environment) {
    if (environment.enabled != (host.environment_id != invalid_light_id))
        throw std::invalid_argument("environment does not match prepared light set");
    GpuLightSet result;
    result.count = static_cast<std::uint32_t>(host.lights.size());
    result.environment_id = host.environment_id;
    result.environment = upload_environment(device,environment);
    result.area.count = static_cast<std::uint32_t>(host.area_triangles.size());
    if (result.area.count) {
        result.area.triangles = check_gpu(device.create_buffer<std::uint32_t>(host.area_triangles));
        result.area.emission = check_gpu(device.create_buffer<runes::float4>(host.triangle_emission));
        result.area.inverse_area = check_gpu(device.create_buffer<float>(host.triangle_inverse_area));
    }
    if (result.count) {
        std::vector<runes::uint2> references;
        references.reserve(host.lights.size());
        for (const auto &light : host.lights) references.push_back({static_cast<std::uint32_t>(light.kind),light.index});
        result.references = check_gpu(device.create_buffer<runes::uint2>(references));
    }
    if (!host.triangle_lights.empty())
        result.triangle_lights = check_gpu(device.create_buffer<std::uint32_t>(host.triangle_lights));
    return result;
}
} // namespace sowilo
