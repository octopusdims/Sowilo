#include "light/light_set.hpp"
#include "core/runes.hpp"
#include "geometry/bounds.hpp"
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
    std::vector<Bounds> bounds;
    for (const auto &mesh : scene.meshes) bounds.push_back(mesh_bounds(mesh));
    bool has_bounds = false;
    for (std::uint32_t instance_id = 0; instance_id < scene.instances.size(); ++instance_id) {
        const auto &instance = scene.instances[instance_id];
        const auto &mesh = scene.meshes.at(instance.mesh_index);
        result.instance_offsets.push_back(invalid_light_id);
        if (!mesh.vertices.empty()) {
            const auto world = bounds.at(instance.mesh_index).transformed(instance.object_to_world);
            if (!finite(world.lower) || !finite(world.upper))
                throw std::invalid_argument("light bounds require finite world-space positions");
            result.scene_lower = lower(result.scene_lower,world.lower);
            result.scene_upper = upper(result.scene_upper,world.upper);
            has_bounds = true;
        }
        if (!instance.emitter_index) continue;
        const auto &emitter = scene.emitters.at(*instance.emitter_index);
        if (!finite(emitter.radiance) || emitter.radiance.x < 0 || emitter.radiance.y < 0 || emitter.radiance.z < 0)
            throw std::invalid_argument("area emitter radiance must be finite and nonnegative");
        const double luminance = .2126*emitter.radiance.x + .7152*emitter.radiance.y + .0722*emitter.radiance.z;
        if (luminance == 0) continue;
        if (mesh.triangles.size() > (1u<<24)-result.lights.size())
            throw std::invalid_argument("light count exceeds supported selection range");
        result.instance_offsets.back() = static_cast<std::uint32_t>(result.area_triangles.size());
        for (std::uint32_t primitive = 0; primitive < mesh.triangles.size(); ++primitive) {
            const auto &triangle = mesh.triangles[primitive];
            const auto a = mesh.vertices.at(triangle[0]).position;
            const auto b = mesh.vertices.at(triangle[1]).position;
            const auto c = mesh.vertices.at(triangle[2]).position;
            const auto &m = instance.object_to_world;
            const float area = .5f*length(cross(transform_vector(m,b-a),transform_vector(m,c-a)));
            if (!(area > 0.f) || !std::isfinite(area) || !std::isfinite(1.f/area))
                throw std::invalid_argument("area emitter has invalid world-space area");
            const auto p = transform_point(m,a), q = transform_point(m,b), r = transform_point(m,c);
            const auto lo = lower(p,lower(q,r)), hi = upper(p,upper(q,r));
            const auto light_id = static_cast<std::uint32_t>(result.lights.size());
            const auto area_index = static_cast<std::uint32_t>(result.area_triangles.size());
            result.area_triangles.push_back({instance_id,primitive});
            result.lights.push_back({LightKind::Area,area_index,lo,hi,
                area*std::numbers::pi*luminance*(emitter.double_sided ? 2. : 1.)});
            result.triangle_lights.push_back(light_id);
            result.triangle_emission.push_back({emitter.radiance.x,emitter.radiance.y,emitter.radiance.z,
                emitter.double_sided ? 1.f : 0.f});
            result.triangle_inverse_area.push_back(1.f/area);
        }
    }
    for (const auto &v : scene.volumes) {
        const auto &medium = scene.media.at(v.medium_index);
        if (medium.kind == MediumKind::Vacuum) continue;
        const auto extinction = medium.sigma_a + medium.sigma_s;
        if (std::max({extinction.x,extinction.y,extinction.z}) == 0.f) continue;
        auto box = v.bounds; auto matrix = v.object_to_world;
        if (medium.kind == MediumKind::Grid) {
            if (!medium.grid || medium.grid->empty() || medium.density_scale == 0.f) continue;
            box = medium.grid->bounds; matrix = matrix * medium.grid->index_to_object;
        }
        for (unsigned c=0;c<8;++c) {
            const auto p = transform_point(matrix,{(c&4)?box.max.x:box.min.x,(c&2)?box.max.y:box.min.y,(c&1)?box.max.z:box.min.z});
            if (!finite(p)) throw std::invalid_argument("volume light bounds exceed finite world coordinates");
            result.scene_lower = lower(result.scene_lower,p); result.scene_upper = upper(result.scene_upper,p);
        }
        has_bounds = true;
    }
    if (!has_bounds) { result.scene_lower = {-1,-1,-1}; result.scene_upper = {1,1,1}; }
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
        result.area.instance_offsets = check_gpu(device.create_buffer<std::uint32_t>(host.instance_offsets));
        result.area.triangles = check_gpu(device.create_buffer<runes::uint2>(host.area_triangles));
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
