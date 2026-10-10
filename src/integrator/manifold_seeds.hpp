#pragma once

#include "core/runes.hpp"
#include "geometry/bounds.hpp"
#include "geometry/triangle.hpp"

namespace sowilo {

struct ManifoldSeeds {
    runes::Buffer<runes::float3> positions;
    runes::Buffer<std::uint32_t> instances;
    std::uint32_t count{};
    runes::Buffer<runes::uint2> triangles;
    runes::Buffer<float> triangle_cdf;
    std::uint32_t triangle_count{};
    runes::Buffer<std::uint32_t> casters;
    runes::Buffer<runes::uint2> caster_triangles;
    runes::Buffer<float> caster_triangle_cdf;
    std::uint32_t caster_count{};
    bool rough{}, dielectric{}, mapped{};
};

inline ManifoldSeeds prepare_manifold_seeds(const runes::Device &device, const HostScene &host,
                                            std::uint32_t surface_points = 16u, bool stochastic = false) {
    if (surface_points == 0u || surface_points > 4096u)
        throw std::invalid_argument("manifold seed points must be in 1..4096");
    std::vector<runes::float3> positions;
    std::vector<std::uint32_t> instances;
    std::vector<runes::uint2> triangles;
    std::vector<std::uint32_t> casters;
    std::vector<runes::uint2> caster_triangles;
    std::vector<float> caster_triangle_cdf;
    std::vector<double> areas;
    double area_sum = 0.;
    bool rough = false, dielectric = false, mapped = false;
    for (std::uint32_t instance_id = 0; instance_id < host.instances.size(); ++instance_id) {
        const auto &instance = host.instances[instance_id];
        const auto &material = host.materials[instance.material_index];
        if (material.kind != MaterialKind::Conductor && material.kind != MaterialKind::Dielectric) continue;
        const bool continuous = material.u_roughness.value_or(material.roughness) != 0.f ||
                                material.v_roughness.value_or(material.roughness) != 0.f;
        const bool textured = material.normal_texture || material.bump_texture || material.roughness_texture ||
                              material.u_roughness_texture || material.v_roughness_texture || material.color_texture ||
                              material.checker_index || material.image_index;
        if (!stochastic && (continuous || material.normal_texture || material.bump_texture ||
                            material.roughness_texture || material.u_roughness_texture || material.v_roughness_texture))
            continue;
        mapped |= stochastic && textured;
        rough |= continuous || (stochastic && textured);
        const auto &mesh = host.meshes[instance.mesh_index];
        if (mesh.triangles.empty()) continue;

        std::vector<double> cumulative_area;
        cumulative_area.reserve(mesh.triangles.size());
        const auto first_triangle = static_cast<std::uint32_t>(triangles.size());
        std::vector<double> local_areas;
        double total_area = 0.;
        for (const auto &triangle : mesh.triangles) {
            const auto a = mesh.vertices[triangle[0]].position, b = mesh.vertices[triangle[1]].position,
                       c = mesh.vertices[triangle[2]].position;
            const auto e1 = transform_vector(instance.object_to_world, b - a),
                       e2 = transform_vector(instance.object_to_world, c - a);
            total_area +=
                std::hypot(double(e1.y) * e2.z - double(e1.z) * e2.y, double(e1.z) * e2.x - double(e1.x) * e2.z,
                           double(e1.x) * e2.y - double(e1.y) * e2.x);
            cumulative_area.push_back(total_area);
            if (stochastic) {
                const double area =
                    total_area - (cumulative_area.size() > 1u ? cumulative_area[cumulative_area.size() - 2u] : 0.);
                if (area > 0.) {
                    area_sum += area;
                    triangles.push_back({instance_id, static_cast<std::uint32_t>(cumulative_area.size() - 1u)});
                    areas.push_back(area_sum);
                    local_areas.push_back(total_area);
                }
            }
        }
        if (total_area == 0.) continue;
        dielectric |= material.kind == MaterialKind::Dielectric;
        if (stochastic) {
            casters.push_back(instance_id);
            caster_triangles.push_back({first_triangle, static_cast<std::uint32_t>(triangles.size())});
            for (const auto area : local_areas) caster_triangle_cdf.push_back(static_cast<float>(area / total_area));
        }

        auto append = [&](Vec3 point) {
            positions.push_back(to_runes(point));
            instances.push_back(instance_id);
        };
        const auto bounds = mesh_bounds(mesh);
        append(bounds.lower * .5f + bounds.upper * .5f);
        for (unsigned stratum = 0; stratum < surface_points; ++stratum) {
            const auto quantile = total_area * (stratum + .5) / surface_points;
            const auto selected = std::lower_bound(cumulative_area.begin(), cumulative_area.end(), quantile);
            const auto &triangle = mesh.triangles[selected - cumulative_area.begin()];
            // Distinct points even when many area strata select the same face.
            // Base-two radical inverse and a stratified coordinate give a
            // deterministic area-preserving triangle parameterization.
            double v = 0., bit = .5;
            for (auto word = stratum + 1u; word; word >>= 1u, bit *= .5) v += (word & 1u) * bit;
            const auto root = static_cast<float>(std::sqrt((stratum + .5) / surface_points));
            append(mesh.vertices[triangle[0]].position * (1.f - root) +
                   mesh.vertices[triangle[1]].position * (root * static_cast<float>(1. - v)) +
                   mesh.vertices[triangle[2]].position * (root * static_cast<float>(v)));
        }
    }
    ManifoldSeeds result;
    result.rough = rough;
    result.dielectric = dielectric;
    result.mapped = mapped;
    result.caster_count = static_cast<std::uint32_t>(casters.size());
    if (result.caster_count) {
        result.casters = check_gpu(device.create_buffer<std::uint32_t>(casters));
        result.caster_triangles = check_gpu(device.create_buffer<runes::uint2>(caster_triangles));
        result.caster_triangle_cdf = check_gpu(device.create_buffer<float>(caster_triangle_cdf));
    }
    if (!triangles.empty()) {
        std::vector<float> cdf;
        for (const auto area : areas) cdf.push_back(static_cast<float>(area / area_sum));
        result.triangle_count = static_cast<std::uint32_t>(triangles.size());
        result.triangles = check_gpu(device.create_buffer<runes::uint2>(triangles));
        result.triangle_cdf = check_gpu(device.create_buffer<float>(cdf));
    }
    result.count = static_cast<std::uint32_t>(positions.size());
    if (result.count) {
        result.positions = check_gpu(device.create_buffer<runes::float3>(positions));
        result.instances = check_gpu(device.create_buffer<std::uint32_t>(instances));
    }
    return result;
}

namespace gpu::manifold {

inline Float3 seed_direction(const ManifoldSeeds &seeds, const GpuScene &scene, V3 receiver_position,
                             V3 target_position, U index) {
    Var<runes::float3> delta = target_position - receiver_position;
    if (seeds.count)
        if_(index > 0u, [&] {
            const auto instance = seeds.instances->read(index - 1u);
            Var<runes::float3> position = affine(scene.transforms, instance).point(seeds.positions->read(index - 1u));
            if (!scene.velocities.empty() && scene.time)
                position.store(position.load() + scale(scene.velocities->read(instance), *scene.time));
            const auto candidate = position.load() - receiver_position;
            if_(absolute_max(candidate) > 0.f, [&] { delta.store(candidate); });
        });
    Var<runes::float3> direction = runes::float3{};
    const auto magnitude = absolute_max(delta.load());
    if_(magnitude > 0.f, [&] {
        direction.store(
            normalized(make_float3(extract<0>(delta.load()) / magnitude, extract<1>(delta.load()) / magnitude,
                                   extract<2>(delta.load()) / magnitude)));
    });
    return direction.load();
}

} // namespace gpu::manifold
} // namespace sowilo
