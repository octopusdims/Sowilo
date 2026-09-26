#pragma once

#include "integrator/manifold.hpp"
#include "light/light_sampling.hpp"

namespace sowilo::gpu::manifold {

struct LightConnection {
    AreaSample light{Float3{runes::float3{}}, Float3{runes::float3{}}, Float3{runes::float3{}},
        area_pdf(Float{0.f}), Bool{false}};
    Connection path;
};

inline LightConnection sample(const GpuScene &scene, const GpuMaterials &materials,
    const GpuLightSet &lights, const GpuLightSampler &sampler, const Surface &receiver,
    U max_vertices, U selection, F u, F v) {
    LightConnection result;
    if (!lights.area.count) return result;
    const auto selected = sample_light_source(sampler, receiver.position, selection);
    const auto source = lights.references->read(selected.id);
    if_(extract<0>(source) == static_cast<unsigned>(LightKind::Area), [&] {
        result.light = sample_area(lights.area, scene, extract<1>(source), u, v);
        result.light.pdf = area_pdf(result.light.pdf.value * selected.pmf);
        result.path = solve(scene, materials, receiver,
            Target{result.light.position, result.light.normal}, max_vertices);
        result.path.valid = result.path.valid &
            (result.light.double_sided | (dot3(result.light.normal, -result.path.last_direction) > 0.f));
    });
    return result;
}

inline Float3 incident_radiance(const GpuScene &scene, const GpuMaterials &materials,
    const GpuVolumes &volumes, const Surface &receiver, const LightConnection &connection,
    U max_vertices, UInt medium, UInt volume_seed,
    UInt &invalid, volume::TransmittanceMethod method, const volume::TransmittanceOptions &options) {
    Float3 tr = runes::float3{1,1,1};
    Float3 normal = receiver.ng, error = receiver.position_error;
    const auto &light = connection.light;
    const Target target{light.position, light.normal};
    walk(scene, materials, receiver, target, connection.path.direction, max_vertices,
        [&](V3 from, V3 to, V3 direction, const Hit &hit, bool boundary) {
            Float3 end_normal = light.normal, end_error = light.position_error,
                traversal_error = light.traversal_error;
            if (boundary) {
                const auto surface = surface_interaction(scene, hit, -direction, Float{0.f});
                end_normal = surface.ng; end_error = surface.position_error;
                traversal_error = surface.traversal_error;
                if (scene.has_medium_interfaces) {
                    const auto flags = extract<3>(scene.instance_media->read(hit.instance_index));
                    if_((flags & 1u) != 0u, [&] { end_normal = boundary_normal(scene, hit); });
                }
            }
            const auto shadow = area_shadow_ray(from, normal, to, end_normal, direction,
                error, end_error, traversal_error);
            tr = tr * connection_transmittance(scene, materials, volumes, shadow, Float{0.f}, Float{0.f},
                UInt{0u}, sampling::pcg_step(volume_seed), medium, invalid, method, options);
            if (boundary) medium = medium_on_side(scene, hit, end_normal, direction, medium);
            normal = end_normal; error = end_error;
        });
    return scale(tr * light.radiance, connection.path.transmission *
        connection.path.geometry / light.pdf.value);
}

// MNEE owns its deterministically selected root. Ordinary path tracing retains
// every other root and every failed/unsupported connection. Only the terminal
// emitter term is partitioned; neither throughput nor volume emission is removed.
struct PathState {
    Surface receiver{Float3{runes::float3{}}, Float3{runes::float3{}}, Float3{runes::float3{}},
        Float3{runes::float3{}}, Float2{runes::float2{}}, Float{0.f}, Float{0.f}};
    Float3 direction = runes::float3{};
    UInt budget{0u}, vertices{0u};
    Bool active{false};

    void start(const Surface &surface, V3 wi, U remaining) {
        receiver = surface; direction = wi; budget = remaining; vertices = 0u; active = true;
    }
    void scatter(const GpuScene &scene, const GpuMaterials &materials, const Hit &hit,
                 const Surface &surface, const BsdfParameters &material, const Scatter &sample, U remaining) {
        if_else(has_measure(sample.pdf, PdfMeasure::SolidAngle), [&] {
            start(surface, sample.wi, remaining);
        }, [&] {
            if_else(transmits(sample) & supported(scene, materials, hit, material), [&] {
                vertices += 1u;
            }, [&] { active = false; });
        });
    }
    Bool owns(const GpuScene &scene, const GpuMaterials &materials, const Surface &emitter) const {
        Bool result = false;
        if_(active & (vertices > 0u), [&] {
            const auto path = solve(scene, materials, receiver, Target{emitter.position, emitter.ng}, budget);
            const auto difference = path.direction - direction;
            result = path.valid & (path.vertices == vertices) &
                (dot3(difference, difference) < 4.f * angular_tolerance * angular_tolerance);
        });
        return result;
    }
};

} // namespace sowilo::gpu::manifold
