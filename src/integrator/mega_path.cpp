#include "integrator/mega_path.hpp"
#include "volume/guided_phase.hpp"
#include "volume/guided_fluence.hpp"
#include "integrator/shadow_diagnostic.hpp"
#include "geometry/ray_offset.hpp"
#include "camera/perspective.hpp"
#include "film/response_sampling.hpp"
#include "film/accumulation_sampling.hpp"
#include "core/runes.hpp"
#include "geometry/interaction.hpp"
#include "light/light_sampling.hpp"
#include "integrator/path_samples.hpp"
#include "integrator/ray_cone.hpp"
#include "integrator/visibility.hpp"
#include "integrator/medium_boundary.hpp"
#include "integrator/volume_lighting.hpp"
#include "integrator/manifold_lighting.hpp"
#include "renderer/resources.hpp"
#include "surface/gpu_materials.hpp"
#include "surface/mapping.hpp"
#include "volume/direct_sampling.hpp"
#include "volume/transmittance.hpp"
#include "volume/phase.hpp"

#include <algorithm>
#include <chrono>
#include <limits>
#include <stdexcept>
#include <tuple>

namespace sowilo {
namespace {
using namespace gpu;
using Dimension = path_sampling::BounceDimension;
constexpr unsigned dimension(Dimension d) { return static_cast<unsigned>(d); }

Float scattering_broadening(std::uint32_t features, const BsdfParameters &material) {
    Float result = 1.f;
    Float alpha = material.alpha;
    if (has_feature(features, SceneFeature::Anisotropic)) alpha = maximum(alpha, alpha_y(material));
    if (has_feature(features, SceneFeature::Plastic)) if_(material.kind == 1u, [&] { result = 2.f * sqrt(alpha); });
    if (has_feature(features, SceneFeature::Conductor)) if_(material.kind == 2u, [&] { result = 2.f * sqrt(alpha); });
    return result;
}

Float broadened_spread(std::uint32_t features, const BsdfParameters &material, F cone_spread) {
    // Opaque visibility does not evaluate coverage and needs no cone broadening.
    Float result = cone_spread;
    if (has_feature(features, SceneFeature::Cutouts))
        result = minimum(cone_spread + scattering_broadening(features, material), 2.f);
    return result;
}

Float roulette_survival(V3 throughput, F eta_scale) {
    return clamp(volume::absolute_max_component(scale(throughput, eta_scale)), roulette_min_survival,
                 roulette_max_survival);
}

// Callbacks retain the different phase/BSDF support, origin and medium rules.
// Sampling stays inside the caller's original host and DSL conditions.
template <typename Connect>
void connect_volume_emitters(const GpuVolumes &volumes, V3 position, Sampler &sampler, UInt &invalid, Connect connect) {
    UInt source_state = sampler.next_raw();
    const auto light = volume::sample_emission_direction(volumes, position, source_state, invalid);
    if_(light.valid, [&] { connect(light, source_state); });
}

template <typename Connect>
void connect_manifold(const GpuScene &scene, const GpuMaterials &materials, const GpuLightSet &lights,
                      const GpuLightSampler &light_sampler, const ManifoldSeeds &seeds, const Surface &receiver,
                      U remaining, const path_sampling::BounceSamples &random, Sampler &sampler, Connect connect) {
    const auto connection = manifold::sample(scene, materials, lights, light_sampler, seeds, receiver, remaining,
                                             random.selection_raw, random[dimension(Dimension::light_u)],
                                             random[dimension(Dimension::light_v)], sampler.next_raw());
    if_(connection.path.valid, [&] { connect(connection); });
}

void direct_contribution(const GpuScene &scene, const GpuMaterials &materials, const Surface &surface, V3 throughput,
                         const Evaluation &bsdf, V3 wi, V3 emitted, const Pdf &light_pdf, const Ray &shadow,
                         F cone_width, F cone_spread, UInt cutout_seed, Float3 &radiance, UInt &invalid,
                         ShadowDiagnostic &debug, const GpuVolumes &volumes, UInt volume_seed, UInt medium,
                         volume::TransmittanceMethod method, const volume::TransmittanceOptions &options) {
    const auto valid =
        finite3(shadow.origin) & finite3(shadow.direction) & (dot3(shadow.direction, shadow.direction) > 0.f);
    if_else(
        valid,
        [&] {
            const auto supported =
                has_measure(light_pdf, PdfMeasure::SolidAngle) | has_measure(light_pdf, PdfMeasure::Discrete);
            if_(supported & (maximum_component(emitted) > 0.f), [&] { record_shadow(scene, surface, shadow, debug); });
            if_(supported & (maximum_component(bsdf.f) > 0.f) & (maximum_component(emitted) > 0.f), [&] {
                const auto tr = connection_transmittance(scene, materials, volumes, shadow, cone_width, cone_spread,
                                                         cutout_seed, volume_seed, medium, invalid, method, options);
                if_(volume::absolute_max_component(tr) > 0.f, [&] {
                    const auto weight = power_heuristic(light_pdf, bsdf.pdf);
                    const auto cosine = absolute(dot3(surface.ns, wi));
                    Float3 connection = throughput * tr;
                    const auto contribution = scale(connection * bsdf.f * emitted, cosine * weight / light_pdf.value);
                    radiance = radiance + contribution;
                });
            });
        },
        [&] { invalid = failure_bit(NumericalFailure::PathArithmetic); });
}

struct PathContext {
    GpuScene scene_template;
    RenderResources resources;
    RenderSettings settings;
    std::uint32_t width, height;
    bool mnee;
    std::array<runes::Buffer<runes::float3>, 4> aovs, prior_aovs;
    std::array<runes::Buffer<runes::float3>, 4> aov_residuals, prior_aov_residuals;
    runes::Buffer<runes::float3> residuals, prior_residuals;
    runes::Buffer<runes::uint3> counts, prior_counts, direct_counts, prior_direct_counts;
    runes::Buffer<std::uint32_t> invalid_pixels, prior_invalid;
};

void trace_paths(const PathContext &context, BufferRead<runes::float3> prior_sums, BufferWrite<runes::float3> sums,
                 Uniform<runes::uint3> batch, BufferReadWrite<runes::float3> samples_scratch,
                 BufferReadWrite<runes::float3> means_scratch, BufferReadWrite<std::uint32_t> required) {
    const auto &camera = context.resources.camera;
    const auto &camera_settings = context.resources.camera_settings;
    const auto &camera_medium = context.resources.camera_medium;
    const auto &thin_lens = context.resources.thin_lens;
    const auto &filter = context.resources.filter;
    const auto &materials = context.resources.materials;
    const auto &volumes = context.resources.volumes;
    const auto &lights = context.resources.lights;
    const auto &light_sampler = context.resources.light_sampler;
    const auto &boundaries = context.resources.boundaries;
    const auto &manifold_seeds = context.resources.manifold_seeds;
    const auto &response = context.resources.film;
    const auto &prepared_sampler = context.resources.sampler;
    const auto &direction_guide = context.resources.volume_direction_guide;
    const volume::GuidedFluence fluence(context.resources.volume_fluence,direction_guide,
        context.settings.volume_direction_guide==VolumeDirectionGuideKind::LightingCache);
    const auto &max_depth = context.settings.depth;
    const auto &mask = context.settings.aovs;
    const auto &estimator = context.settings.transmittance;
    const auto &volume_sampling = context.settings.volume_sampling;
    const auto effective_direct=context.settings.volume_direct_sampling==VolumeDirectSamplingKind::Auto?
        context.resources.volume_direct_sampling:context.settings.volume_direct_sampling;
    const bool direct_mis = effective_direct == VolumeDirectSamplingKind::DistanceEquiangularMis;
    const auto &functional = context.settings.functional;
    const auto &ray_steps = context.settings.ray_marching_steps;
    const auto &series_order = context.settings.series_order;
    const auto &scene_template = context.scene_template;
    const auto &width = context.width;
    const auto &height = context.height;
    const auto &mnee = context.mnee;
    const auto &aovs = context.aovs;
    const auto &prior_aovs = context.prior_aovs;
    const auto &counts = context.counts;
    const auto &prior_counts = context.prior_counts;
    const auto &direct_counts = context.direct_counts;
    const auto &invalid_pixels = context.invalid_pixels;
    const auto &prior_invalid = context.prior_invalid;

    const auto x = dispatch_id().x, y = dispatch_id().y;
    const auto pixel = y * width + x;
    const auto bounds = batch.value();
    const auto first_sample = extract<0>(bounds), sample_count = extract<1>(bounds), capacity = extract<2>(bounds);
    if (estimator == TransmittanceKind::UnbiasedRayMarching) required.write(pixel, 0u);
    volume::UrmWorkspace workspace{samples_scratch, means_scratch, required, pixel, capacity};
    FilmSum sum{prior_sums.read(pixel), context.prior_residuals->read(pixel)};
    UInt numerical_status = prior_invalid->read(pixel);
    volume::TrackingStatistics statistics;
    auto *stats = counts.empty() ? nullptr : &statistics;
    const auto method = estimator == TransmittanceKind::UnbiasedRayMarching ? volume::TransmittanceMethod{workspace}
                                                                            : volume::TransmittanceMethod{estimator};
    const volume::TransmittanceOptions options{
        .statistics = stats, .ray_marching_steps = ray_steps, .series_order = series_order};
    if (stats) {
        const auto prior = prior_counts->read(pixel);
        stats->extinction_queries = extract<0>(prior);
        stats->emission_queries = extract<1>(prior);
        stats->intervals = extract<2>(prior);
        if (!context.prior_direct_counts.empty()) {
            const auto prior_direct = context.prior_direct_counts->read(pixel);
            stats->direct_attempts = extract<0>(prior_direct);
            stats->direct_tracking_events = extract<1>(prior_direct);
            stats->direct_connections = extract<2>(prior_direct);
        }
    }
    std::array<FilmSum, 4> diagnostic_sums;
    for (unsigned i = 0; i < 4; ++i)
        if (mask & (1u << i)) {
            diagnostic_sums[i].sum = prior_aovs[i]->read(pixel);
            diagnostic_sums[i].residual = context.prior_aov_residuals[i]->read(pixel);
        }
    for_(0u, sample_count, 1u, [&](UInt offset) {
        UInt invalid = 0u;
        auto sampler = prepared_sampler.create(UInt{pixel}, UInt{first_sample + offset});
        auto scene = scene_template;
        Float time = camera_settings.shutter_open;
        if (camera_settings.shutter_close > camera_settings.shutter_open)
            time = time + sampler.next_1d() * (camera_settings.shutter_close - camera_settings.shutter_open);
        if (!scene.moving.empty()) scene.time = time;
        const auto jitter = sampler.next_2d();
        const auto filter_x = sample_filter(filter, extract<0>(jitter)),
                   filter_y = sample_filter(filter, extract<1>(jitter));
        const auto jitter_x = filter_x.offset, jitter_y = filter_y.offset;
        const auto filter_weight = filter_x.weight * filter_y.weight;
        Float2 lens = runes::float2{.5f, .5f};
        if (thin_lens) lens = sampler.next_2d();
        const auto primary = camera_ray(camera_settings.kind, camera, x, y, UInt{width}, UInt{height}, jitter_x,
                                        jitter_y, thin_lens, extract<0>(lens), extract<1>(lens));
        Float3 origin = primary.ray.origin, direction = primary.ray.direction;
        const auto velocity = camera_settings.velocity;
        if (!is_zero(velocity)) origin = origin + scale(Float3{to_runes(velocity)}, time);
        Float3 radiance = runes::float3{}, throughput = runes::float3{1, 1, 1};
        Float3 volume_guide = runes::float3{1, 1, 1};
        Float eta_scale = 1.f;
        UInt medium = camera_medium;
        Float cone_width = primary.cone_width, cone_spread = primary.cone_spread;
        Float3 previous_position = runes::float3{};
        Float3 finite_selection_reference = runes::float3{};
        Pdf previous_pdf = solid_angle_pdf(Float{0.f});
        // Angular MIS applies to the entire source integral until the next
        // real scattering event. Null interfaces preserve this weight.
        Float emission_mis_weight = 1.f;
        manifold::PathState manifold_path;
        ShadowDiagnostic debug;
        debug.enabled = (mask & aov_bit(Aov::Shadow)) != 0 && scene.accel.valid();
        debug.boundaries = boundaries;
        // max_depth counts real surface and volume scattering events. The additional terminal
        // ray still evaluates emission/environment, completing both MIS strategies.
        UInt bounce = 0u;
        while_(
            [&] { return bounce <= max_depth; },
            [&] {
                const auto random =
                    path_sampling::sample_bounce(sampler, has_feature(materials.features, SceneFeature::Cutouts));
                const auto hit = trace_accepted(scene, materials, Ray{origin, direction, Float{0.f}, Float{ray_max}},
                                                cone_width, cone_spread, random.cutout_raw);
                UInt volume_shadow_seed = 0u;
                if (!volumes.empty()) {
                    const auto volume_seed = sampler.next_raw();
                    volume_shadow_seed = sampler.next_raw();
                    Float distance = ray_max;
                    if_(hit.hit, [&] { distance = hit.t; });
                    Float3 segment_emission = runes::float3{};
                    volume::Collision collision;
                    const auto segment_origin = Float3{origin};
                    FiniteLightEndpoint endpoint;
                    if (direct_mis && lights.count && volumes.scattering)
                        endpoint = sample_finite_light_endpoint(
                            lights, light_sampler, scene, origin, random.selection_raw,
                            random[dimension(Dimension::light_u)], random[dimension(Dimension::light_v)]);
                    if (!volumes.scattering && !volumes.emissive)
                        throughput = throughput * volume::transmittance(volumes, origin, direction, distance,
                                                                        volume_seed, invalid, medium, method, options);
                    else if (direct_mis) {
                        const auto segment = volume::sample_direct_segment(
                            volumes, origin, direction, distance, throughput, volume_seed, invalid, medium,
                            endpoint.position, endpoint.valid, Bool{bounce < max_depth}, stats);
                        throughput = segment.continuation.throughput;
                        collision = segment.continuation.collision;
                        segment_emission = segment.source_radiance;
                        if (!volumes.has_emitters()) radiance += segment_emission;
                        if_(segment.direct_sample.valid & (invalid == 0u), [&] {
                            const auto t = segment.direct_sample.distance;
                            const auto position = origin + scale(direction, t);
                            const auto direct_width = cone_width + t * cone_spread;
                            const auto direct_spread = minimum(cone_spread + 1.f, 2.f);
                            const auto light = evaluate_finite_endpoint(position, endpoint, invalid);
                            if_(light.valid & (has_measure(light.pdf, PdfMeasure::SolidAngle) |
                                               has_measure(light.pdf, PdfMeasure::Discrete)),
                                [&] {
                                    volume::GuidedPhaseMixture phase(
                                        volumes, volume::RayPoint{origin, direction, t, distance},direction_guide,medium);
                                    if (stats) stats->extinction_queries += 1u;
                                    const auto evaluation = phase.evaluate(direction, light.wi);
                                    Float3 emitted = light.radiance;
                                    if (lights.area.count && has_feature(materials.features, SceneFeature::Cutouts))
                                        if_(light.endpoint.hit, [&] {
                                            emitted = scale(emitted, cutout_coverage(scene, materials, light.endpoint,
                                                                                     direct_width, direct_spread,
                                                                                     Ray{position, light.wi, Float{0.f},
                                                                                         Float{ray_max}}));
                                        });
                                    if (stats) stats->direct_connections += 1u;
                                    const auto tr = connection_transmittance(
                                        scene, materials, volumes, light.shadow, direct_width, direct_spread,
                                        sampling::pcg_hash(random.shadow_cutout_raw ^ 0x510e527fu),
                                        sampling::pcg_hash(volume_shadow_seed ^ 0x9b05688cu), medium, invalid, method,
                                        options);
                                    radiance +=
                                        scale(segment.direct_sample.scattering_weight * evaluation.value * emitted * tr,
                                              power_heuristic(light.pdf, evaluation.pdf) / light.pdf.value);
                                });
                        });
                    } else if (volume_sampling == VolumeSamplingKind::Functional) {
                        if (functional.guide == FunctionalGuideKind::Rrt) {
                            const auto norm = maximum_component(volume_guide);
                            if_(norm > 0.f, [&] {
                                volume_guide =
                                    make_float3(extract<0>(volume_guide) / norm, extract<1>(volume_guide) / norm,
                                                extract<2>(volume_guide) / norm);
                            });
                        }
                        const auto sample = volume::sample_functional_segment(
                            volumes, origin, direction, distance, throughput, volume_seed, invalid, medium, method,
                            Bool{bounce < max_depth}, [&](F t) { return fluence.at(origin + scale(direction, t)); },
                            volume_guide, functional, options);
                        volume_guide = volume_guide * sample.guide_factor;
                        collision = sample.segment.continuation.collision;
                        throughput = sample.segment.continuation.throughput;
                        segment_emission = sample.segment.source_radiance;
                        if (!volumes.has_emitters()) radiance += segment_emission;
                    } else {
                        const auto segment = volume::sample_collision_segment(
                            volumes, origin, direction, distance, throughput, volume_seed, invalid, medium, stats);
                        throughput = segment.continuation.throughput;
                        collision = segment.continuation.collision;
                        segment_emission = segment.source_radiance;
                        if (!volumes.has_emitters()) radiance += segment_emission;
                    }
                    if (volumes.has_emitters()) radiance = radiance + scale(segment_emission, emission_mis_weight);
                    if_((invalid != 0u) | (volume::absolute_max_component(throughput) == 0.f), [&] { break_(); });
                    // The upload summary is conservative physical support. A
                    // purely absorbing scene cannot reach this continuation.
                    if (volumes.scattering) if_(collision.scattered, [&] {
                        if_(bounce == max_depth, [&] { break_(); });
                        const auto position = origin + scale(direction, collision.distance);
                        cone_width += collision.distance * cone_spread;
                        cone_spread = minimum(cone_spread + 1.f, 2.f);
                        volume::GuidedPhaseMixture phase(
                            volumes, volume::RayPoint{origin, direction, collision.distance, distance},direction_guide,medium);
                        const Surface receiver{Float3{position},   Float3{runes::float3{}}, Float3{runes::float3{}},
                                               Float3{-direction}, Float2{runes::float2{}}, Float{0.f},
                                               Float{0.f}};
                        if (stats) stats->extinction_queries += 1u;
                        if (lights.count) {
                            const auto light = sample_volume_light(
                                lights, light_sampler, scene, position, random.selection_raw,
                                random[dimension(Dimension::light_index)], random[dimension(Dimension::light_u)],
                                random[dimension(Dimension::light_v)], invalid);
                            if_(light.valid & (!Bool{direct_mis} | !light.finite) &
                                    (has_measure(light.pdf, PdfMeasure::SolidAngle) |
                                     has_measure(light.pdf, PdfMeasure::Discrete)),
                                [&] {
                                    const auto evaluation = phase.evaluate(direction, light.wi);
                                    Float3 emitted = light.radiance;
                                    if (lights.area.count && has_feature(materials.features, SceneFeature::Cutouts))
                                        if_(light.endpoint.hit, [&] {
                                            const Ray connection{position, light.wi, Float{0.f}, Float{ray_max}};
                                            emitted =
                                                scale(emitted, cutout_coverage(scene, materials, light.endpoint,
                                                                               cone_width, cone_spread, connection));
                                        });
                                    if (stats) if_(light.finite, [&] { stats->direct_connections += 1u; });
                                    const auto tr = connection_transmittance(
                                        scene, materials, volumes, light.shadow, cone_width, cone_spread,
                                        random.shadow_cutout_raw, volume_shadow_seed, medium, invalid, method, options);
                                    if_(volume::absolute_max_component(tr) > 0.f, [&] {
                                        radiance = radiance +
                                                   scale(throughput * evaluation.value * emitted * tr,
                                                         power_heuristic(light.pdf, evaluation.pdf) / light.pdf.value);
                                    });
                                });
                        }
                        if (volumes.has_emitters()) {
                            connect_volume_emitters(
                                volumes, position, sampler, invalid, [&](const auto &light, UInt &source_state) {
                                    const auto evaluation = phase.evaluate(direction, light.wi);
                                    const auto cutout_seed = sampling::pcg_step(source_state);
                                    const auto source_seed = sampling::pcg_step(source_state);
                                    const auto emitted =
                                        volume_light_radiance(scene, materials, volumes, position, light.wi, cone_width,
                                                              cone_spread, cutout_seed, source_seed, medium, invalid,
                                                              method, volume_sampling, functional, options);
                                    radiance =
                                        radiance + scale(throughput * evaluation.value * emitted,
                                                         power_heuristic(light.pdf, evaluation.pdf) / light.pdf.value);
                                });
                        }
                        if (mnee) {
                            connect_manifold(scene, materials, lights, light_sampler, manifold_seeds, receiver,
                                             max_depth - bounce - 1u, random, sampler, [&](const auto &connection) {
                                                 const auto evaluation =
                                                     phase.evaluate(direction, connection.path.direction);
                                                 const auto incident = manifold::incident_radiance(
                                                     scene, materials, volumes, receiver, connection, medium,
                                                     volume_shadow_seed, invalid, method, options);
                                                 radiance += throughput * evaluation.value * incident;
                                             });
                        }
                        const auto wi = [&] {
                            if (direction_guide.angular_enabled)
                                return phase.sample(direction, random[dimension(Dimension::bsdf_component)],
                                                    random[dimension(Dimension::bsdf_u)], random[dimension(Dimension::bsdf_v)],
                                                    volume::guide_sample_seed(context.settings.seed,pixel,first_sample+offset,bounce));
                            return phase.sample(direction, random[dimension(Dimension::bsdf_component)],
                                                random[dimension(Dimension::bsdf_u)], random[dimension(Dimension::bsdf_v)]);
                        }();
                        const auto evaluation = phase.evaluate(direction, wi);
                        if_(!has_measure(evaluation.pdf, PdfMeasure::SolidAngle), [&] {
                            volume::tracking_failure(invalid, NumericalFailure::VolumePhaseSupport);
                            break_();
                        });
                        throughput = scale(throughput * evaluation.value, 1.f / evaluation.pdf.value);
                        volume_guide = volume_guide * evaluation.value;
                        volume::check_tracking_weight(throughput, invalid);
                        if_(invalid != 0u, [&] { break_(); });
                        if_(bounce + 1u >= 3u, [&] {
                            const auto survival = roulette_survival(throughput, eta_scale);
                            if_(random[dimension(Dimension::roulette)] >= survival, [&] { break_(); });
                            throughput = scale(throughput, 1.f / survival);
                        });
                        previous_position = position;
                        finite_selection_reference = direct_mis ? Float3{segment_origin} : Float3{position};
                        previous_pdf = evaluation.pdf;
                        if (mnee) manifold_path.start(receiver, wi, max_depth - bounce - 1u);
                        if (volumes.has_emitters())
                            emission_mis_weight = power_heuristic(
                                evaluation.pdf, volume::emission_direction_pdf(volumes, position, wi, invalid));
                        origin = position;
                        direction = wi;
                        bounce += 1u;
                        continue_();
                    });
                }
                if_(!hit.hit, [&] {
                    if (lights.count) {
                        Float weight = 1.f;
                        if_(has_measure(previous_pdf, PdfMeasure::SolidAngle), [&] {
                            const auto competing =
                                environment_light_pdf(lights, light_sampler, previous_position, direction);
                            weight = power_heuristic(previous_pdf, competing);
                        });
                        radiance = radiance + scale(throughput * environment_radiance(lights, direction), weight);
                    }
                    break_();
                });
                if (scene.accel.valid()) {
                    cone_width = cone_width + hit.t * cone_spread;
                    auto surface = surface_interaction(
                        scene, hit, -direction, cone_width,
                        (materials.features & mask_of({SceneFeature::SurfaceMapping, SceneFeature::Anisotropic})) != 0);
                    if (scene.has_medium_interfaces) {
                        const auto b = scene.instance_media->read(hit.instance_index);
                        if_((extract<3>(b) & 1u) != 0u, [&] {
                            surface.ng = boundary_normal(scene, hit);
                            if_(dot3(surface.ns, surface.ng) < 0.f, [&] { surface.ns = -surface.ns; });
                        });
                        if_((extract<3>(b) & 2u) != 0u, [&] {
                            medium = medium_on_side(scene, hit, surface.ng, direction, medium);
                            origin = offset_ray_origin(surface.position, surface.ng, direction, surface.position_error);
                            continue_();
                        });
                    }
                    UInt material_index = scene.instance_materials->read(hit.instance_index);
                    if (materials.mix_depth)
                        material_index = resolve_material(materials, material_index, surface, sampler.next_1d());
                    map_surface(materials, material_index, surface);
                    if (materials.features & coating_features) surface.scattering_seed = sampler.next_raw();
                    if (mask)
                        if_(bounce == 0u, [&] {
                            const std::array normals{surface.ng, surface.ns, surface.raw_ns};
                            for (unsigned i = 1; i < 4; ++i)
                                if (mask & (1u << i)) {
                                    const auto valid = diagnostic_sums[i].add(
                                        scale(normalized(normals[i - 1]) + Float3{runes::float3{1, 1, 1}},
                                              .5f * filter_weight));
                                    if_(!valid, [&] { invalid = invalid | failure_bit(NumericalFailure::PathArithmetic); });
                                }
                        });
                    if (debug.enabled) {
                        debug.bounce = bounce;
                        debug.instance = hit.instance_index;
                    }
                    auto material = material_parameters(materials, material_index, surface);
                    if (scene.has_medium_interfaces) {
                        const auto b = scene.instance_media->read(hit.instance_index);
                        if_(((extract<3>(b) & 1u) != 0u) & (material.kind == 3u),
                            [&] { material.eta = bitcast<float>(extract<2>(b)); });
                    }
                    if (lights.count) {
                        const auto emitted = surface_radiance(lights, scene, hit, -direction);
                        Float weight = 1.f;
                        if_(has_measure(previous_pdf, PdfMeasure::SolidAngle) & (maximum_component(emitted) > 0.f),
                            [&] {
                                const auto competing =
                                    surface_light_pdf(lights, light_sampler, scene, hit, surface, previous_position,
                                                      finite_selection_reference, invalid);
                                // A failed PDF is not an absent MIS competitor.
                                if_(invalid != 0u, [&] { break_(); });
                                weight = power_heuristic(previous_pdf, competing);
                            });
                        if (mnee)
                            if_(maximum_component(emitted) > 0.f, [&] {
                                if_(manifold_path.owns(scene, materials, manifold_seeds, surface),
                                    [&] { weight = 0.f; });
                            });
                        radiance = radiance + scale(throughput * emitted, weight);
                    }
                    if_(bounce == max_depth, [&] { break_(); });
                    if (lights.count) {
                        const auto light = sample_light(lights, light_sampler, scene, surface, random.selection_raw,
                                                        random[dimension(Dimension::light_index)],
                                                        random[dimension(Dimension::light_u)],
                                                        random[dimension(Dimension::light_v)], invalid);
                        if_(light.valid, [&] {
                            const auto bsdf = evaluate_bsdf(materials.features, material, surface, light.wi);
                            const auto shadow_spread = broadened_spread(materials.features, material, cone_spread);
                            Float3 emitted = light.radiance;
                            if (lights.area.count && has_feature(materials.features, SceneFeature::Cutouts))
                                if_(light.endpoint.hit, [&] {
                                    const Ray connection{surface.position, light.wi, Float{0.f}, Float{ray_max}};
                                    emitted = scale(emitted, cutout_coverage(scene, materials, light.endpoint,
                                                                             cone_width, shadow_spread, connection));
                                });
                            direct_contribution(
                                scene, materials, surface, throughput, bsdf, light.wi, emitted, light.pdf, light.shadow,
                                cone_width, shadow_spread, random.shadow_cutout_raw, radiance, invalid, debug, volumes,
                                volume_shadow_seed, outgoing_medium(scene, hit, surface, light.wi, medium), method,
                                options);
                        });
                    }
                    if (volumes.has_emitters()) {
                        const auto purely_specular =
                            ((material.kind == 2u) | (material.kind == 3u)) & (material.alpha == 0.f);
                        if_(!purely_specular, [&] {
                            connect_volume_emitters(
                                volumes, surface.position, sampler, invalid,
                                [&](const auto &light, UInt &source_state) {
                                    const auto bsdf = evaluate_bsdf(materials.features, material, surface, light.wi);
                                    if_(has_measure(bsdf.pdf, PdfMeasure::SolidAngle) &
                                            (maximum_component(bsdf.f) > 0.f),
                                        [&] {
                                            const auto shadow_origin = offset_ray_origin(
                                                surface.position, surface.ng, light.wi, surface.position_error);
                                            const auto shadow_spread =
                                                broadened_spread(materials.features, material, cone_spread);
                                            const auto cutout_seed = sampling::pcg_step(source_state);
                                            const auto source_seed = sampling::pcg_step(source_state);
                                            const auto emitted = volume_light_radiance(
                                                scene, materials, volumes, shadow_origin, light.wi, cone_width,
                                                shadow_spread, cutout_seed, source_seed,
                                                outgoing_medium(scene, hit, surface, light.wi, medium), invalid, method,
                                                volume_sampling, functional, options);
                                            radiance = radiance + scale(throughput * bsdf.f * emitted,
                                                                        absolute(dot3(surface.ns, light.wi)) *
                                                                            power_heuristic(light.pdf, bsdf.pdf) /
                                                                            light.pdf.value);
                                        });
                                });
                        });
                    }
                    if (mnee) {
                        const auto purely_specular =
                            ((material.kind == 2u) | (material.kind == 3u)) & (material.alpha == 0.f);
                        if_(!purely_specular, [&] {
                            connect_manifold(scene, materials, lights, light_sampler, manifold_seeds, surface,
                                             max_depth - bounce - 1u, random, sampler, [&](const auto &connection) {
                                                 const auto wi = connection.path.direction;
                                                 const auto evaluation =
                                                     evaluate_bsdf(materials.features, material, surface, wi);
                                                 if_(maximum_component(evaluation.f) > 0.f, [&] {
                                                     const auto incident = manifold::incident_radiance(
                                                         scene, materials, volumes, surface, connection,
                                                         outgoing_medium(scene, hit, surface, wi, medium),
                                                         volume_shadow_seed, invalid, method, options);
                                                     radiance += scale(throughput * evaluation.f * incident,
                                                                       absolute(dot3(surface.ns, wi)));
                                                 });
                                             });
                        });
                    }
                    if_(invalid != 0u, [&] { break_(); });
                    if (materials.features & coating_features) surface.scattering_seed = sampler.next_raw();
                    const auto scattered =
                        sample_bsdf(materials.features, material, surface, random[dimension(Dimension::bsdf_component)],
                                    random[dimension(Dimension::bsdf_u)], random[dimension(Dimension::bsdf_v)]);
                    if_(!valid_scatter_pdf(scattered) | (maximum_component(scattered.weight) <= 0.f),
                        [&] { break_(); });
                    if (mnee)
                        manifold_path.scatter(scene, materials, hit, surface, material, scattered,
                                              max_depth - bounce - 1u);
                    const auto length_squared = dot3(scattered.wi, scattered.wi);
                    if_(!(length_squared > 0.f) | !isfinite(length_squared), [&] {
                        invalid = failure_bit(NumericalFailure::PathArithmetic);
                        break_();
                    });
                    throughput = throughput * scattered.weight;
                    volume_guide = volume_guide * scattered.weight;
                    eta_scale = eta_scale * scattered.eta * scattered.eta;
                    if_(!finite3(throughput) | !isfinite(eta_scale), [&] {
                        invalid = failure_bit(NumericalFailure::PathArithmetic);
                        break_();
                    });
                    if_(volume::absolute_max_component(throughput) == 0.f, [&] { break_(); });
                    // The first roulette decision follows the third scattering event.
                    // Radiance-mode refraction stores 1/eta^2 in the sample weight; undo
                    // that temporary scale so entering glass does not kill the path.
                    if_(bounce + 1u >= 3u, [&] {
                        const auto survival = roulette_survival(throughput, eta_scale);
                        if_(random[dimension(Dimension::roulette)] >= survival, [&] { break_(); });
                        throughput = scale(throughput, 1.f / survival);
                    });
                    previous_position = surface.position;
                    finite_selection_reference = surface.position;
                    previous_pdf = scattered.pdf;
                    direction = scale(scattered.wi, 1.f / sqrt(length_squared));
                    if (volumes.has_emitters()) {
                        emission_mis_weight = 1.f;
                        if_(has_measure(scattered.pdf, PdfMeasure::SolidAngle), [&] {
                            emission_mis_weight =
                                power_heuristic(scattered.pdf, volume::emission_direction_pdf(volumes, surface.position,
                                                                                              direction, invalid));
                        });
                    }
                    if (scene.has_medium_interfaces)
                        if_(transmits(scattered),
                            [&] { medium = outgoing_medium(scene, hit, surface, direction, medium); });
                    origin = offset_ray_origin(surface.position, surface.ng, direction, surface.position_error);
                    scatter_ray_cone(cone_width, cone_spread, surface, scattered,
                                     scattering_broadening(materials.features, material));
                    if_(!finite3(origin) | !finite3(direction), [&] {
                        invalid = failure_bit(NumericalFailure::PathArithmetic);
                        break_();
                    });
                }
                bounce += 1u;
            });
        // Path termination preserves prior contributions. Check once for
        // non-finite radiance, sensor response and accumulation overflow.
        const auto valid = sum.add(scale(film_response(response, radiance), filter_weight));
        if_(!valid, [&] { invalid = invalid | failure_bit(NumericalFailure::PathArithmetic); });
        if (debug.enabled) {
            const auto aov_valid = diagnostic_sums[0].add(scale(debug.color, filter_weight));
            if_(!aov_valid, [&] { invalid = invalid | failure_bit(NumericalFailure::PathArithmetic); });
        }
        numerical_status = numerical_status | invalid;
    });
    sums.write(pixel, sum.sum);
    context.residuals->write(pixel, sum.residual);
    invalid_pixels->write(pixel, numerical_status);
    if (stats) counts->write(pixel, make_uint3(stats->extinction_queries, stats->emission_queries, stats->intervals));
    if (!direct_counts.empty())
        direct_counts->write(
            pixel, make_uint3(stats->direct_attempts, stats->direct_tracking_events, stats->direct_connections));
    for (unsigned i = 0; i < 4; ++i)
        if (mask & (1u << i)) {
            aovs[i]->write(pixel, diagnostic_sums[i].sum);
            context.aov_residuals[i]->write(pixel, diagnostic_sums[i].residual);
        }
}

} // namespace

struct MegaPathIntegrator::Impl {
    using Pipeline = runes::ComputePipeline<
        2, std::tuple<runes::BufferRead<runes::float3>, runes::BufferWrite<runes::float3>, runes::Uniform<runes::uint3>,
                      runes::BufferReadWrite<runes::float3>, runes::BufferReadWrite<runes::float3>,
                      runes::BufferReadWrite<std::uint32_t>>>;
    runes::Device device;
    runes::Buffer<runes::float3> sums;
    runes::Buffer<runes::float3> candidate_sums;
    runes::Buffer<runes::float3> residuals, candidate_residuals;
    std::array<runes::Buffer<runes::float3>, 4> aovs;
    std::array<runes::Buffer<runes::float3>, 4> candidate_aovs;
    std::array<runes::Buffer<runes::float3>, 4> aov_residuals, candidate_aov_residuals;
    std::uint32_t aov_mask{};
    runes::Buffer<std::uint32_t> invalid;
    runes::Buffer<std::uint32_t> candidate_invalid, urm_required;
    runes::Buffer<runes::uint3> volume_counts;
    runes::Buffer<runes::uint3> candidate_counts, direct_counts, candidate_direct_counts;
    runes::Buffer<runes::float3> urm_samples, urm_means;
    runes::UniformValue<runes::uint3> batch;
    Pipeline pipeline;
    std::uint32_t width{}, height{}, completed{}, validated{};
    std::uint32_t urm_capacity{1};
    bool failed{}, validate_numerics{}, urm{};
    std::shared_ptr<GpuFilmView::Validity> film_validity;
    double compile_ms{};
    struct Pending {
        runes::Submission submission;
        runes::Readback<std::uint32_t> required;
        std::chrono::steady_clock::time_point start;
        std::uint32_t first{}, count{};
        runes::ThreadgroupSize group;
        std::optional<double> gpu_ms{0.};
        double elapsed_ms{};
        bool committing{};
    };
    std::optional<Pending> pending;
    ~Impl() {
        if (pending) (void)pending->submission.wait();
    }

    void submit_attempt(Pending &pending) {
        runes::CommandEncoder commands;
        check_gpu(commands.update(batch, runes::uint3{pending.first, pending.count, urm_capacity}));
        check_gpu(
            commands.dispatch(pipeline(sums, urm ? candidate_sums : sums, batch, urm_samples, urm_means, urm_required),
                              runes::DispatchSize::two(width, height), pending.group));
        if (urm) pending.required = check_gpu(commands.download(urm_required));
        pending.submission = check_gpu(device.submit(std::move(commands)));
    }

    runes::Submission submit_commit() {
        const std::size_t pixels = std::size_t(width) * height;
        runes::CommandEncoder commands;
        check_gpu(commands.copy(candidate_sums, sums, pixels));
        check_gpu(commands.copy(candidate_residuals, residuals, pixels));
        check_gpu(commands.copy(candidate_invalid, invalid, pixels));
        if (!volume_counts.empty()) check_gpu(commands.copy(candidate_counts, volume_counts, pixels));
        if (!direct_counts.empty()) check_gpu(commands.copy(candidate_direct_counts, direct_counts, pixels));
        for (unsigned i = 0; i < 4; ++i)
            if (aov_mask & (1u << i)) {
                check_gpu(commands.copy(candidate_aovs[i], aovs[i], pixels));
                check_gpu(commands.copy(candidate_aov_residuals[i], aov_residuals[i], pixels));
            }
        return check_gpu(device.submit(std::move(commands)));
    }
};

MegaPathIntegrator::MegaPathIntegrator(const runes::Device &device, const GpuScene &scene,
                                       const RenderResources &resources, std::uint32_t width, std::uint32_t height,
                                       const RenderSettings &settings, const PreparationObserver &observer)
    : impl_{std::make_unique<Impl>()} {
    validate_volume_direct_sampling(settings);
    validate_volume_direction_guide(settings.volume_direction_guide);
    if(settings.volume_direct_sampling==VolumeDirectSamplingKind::Auto&&
       resources.volume_direct_sampling==VolumeDirectSamplingKind::Auto)
        throw std::invalid_argument("volume direct auto strategy must be resolved during resource preparation");
    const auto max_depth = settings.depth;
    const std::uint64_t count = static_cast<std::uint64_t>(width) * height;
    if (!width || !height || width > std::numeric_limits<int>::max() / 3 || height > std::numeric_limits<int>::max() ||
        count > std::numeric_limits<std::uint32_t>::max())
        throw std::invalid_argument("path tracing dimensions must be positive and fit image/pixel addressing limits");
    if (max_depth == std::numeric_limits<std::uint32_t>::max())
        throw std::invalid_argument("path tracing scattering depth must leave room for the terminal ray");
    PreparationPhase upload{observer, "upload_integrator"};
    const auto materials = resources.materials;
    const auto volumes = resources.volumes;
    const auto lights = resources.lights;
    const bool mnee = settings.mnee && lights.area.count &&
                      (has_feature(materials.features, SceneFeature::Dielectric) ||
                       has_feature(materials.features, SceneFeature::Conductor)) &&
                      !has_feature(materials.features, SceneFeature::Cutouts);
    impl_->device = device;
    impl_->width = width;
    impl_->height = height;
    impl_->sums = device.create_buffer<runes::float3>(count);
    impl_->residuals = device.create_buffer<runes::float3>(count);
    impl_->invalid = device.create_buffer<std::uint32_t>(count);
    if (settings.volume_statistics) impl_->volume_counts = device.create_buffer<runes::uint3>(count);
    if (settings.volume_statistics) impl_->direct_counts = device.create_buffer<runes::uint3>(count);
    impl_->validate_numerics = settings.validate_numerics || !volumes.empty();
    impl_->urm = settings.transmittance == TransmittanceKind::UnbiasedRayMarching;
    if (impl_->urm) {
        impl_->candidate_sums = device.create_buffer<runes::float3>(count);
        impl_->candidate_residuals = device.create_buffer<runes::float3>(count);
        impl_->candidate_invalid = device.create_buffer<std::uint32_t>(count);
        if (settings.volume_statistics) impl_->candidate_counts = device.create_buffer<runes::uint3>(count);
        if (!impl_->direct_counts.empty()) impl_->candidate_direct_counts = device.create_buffer<runes::uint3>(count);
    }
    impl_->urm_samples = device.create_buffer<runes::float3>(impl_->urm ? count : 1);
    impl_->urm_means = device.create_buffer<runes::float3>(impl_->urm ? count : 1);
    impl_->urm_required = device.create_buffer<std::uint32_t>(impl_->urm ? count : 1);
    impl_->batch = device.create_uniform(runes::uint3{0, 0, 1});
    impl_->aov_mask = settings.aovs;
    for (unsigned i = 0; i < 4; ++i)
        if (settings.aovs & (1u << i)) {
            impl_->aovs[i] = device.create_buffer<runes::float3>(count);
            impl_->aov_residuals[i] = device.create_buffer<runes::float3>(count);
        }
    if (impl_->urm)
        for (unsigned i = 0; i < 4; ++i)
            if (settings.aovs & (1u << i)) {
                impl_->candidate_aovs[i] = device.create_buffer<runes::float3>(count);
                impl_->candidate_aov_residuals[i] = device.create_buffer<runes::float3>(count);
            }
    const auto render_aovs = impl_->urm ? impl_->candidate_aovs : impl_->aovs;
    const auto render_invalid = impl_->urm ? impl_->candidate_invalid : impl_->invalid;
    const auto render_counts = impl_->urm ? impl_->candidate_counts : impl_->volume_counts;

    upload.finish();
    PreparationPhase record{observer, "record_kernel"};
    using namespace gpu;
    PathContext context{scene,
                        resources,
                        settings,
                        width,
                        height,
                        mnee,
                        render_aovs,
                        impl_->aovs,
                        impl_->urm ? impl_->candidate_aov_residuals : impl_->aov_residuals,
                        impl_->aov_residuals,
                        impl_->urm ? impl_->candidate_residuals : impl_->residuals,
                        impl_->residuals,
                        render_counts,
                        impl_->volume_counts,
                        impl_->urm ? impl_->candidate_direct_counts : impl_->direct_counts,
                        impl_->direct_counts,
                        render_invalid,
                        impl_->invalid};
    Kernel2D kernel = [context](BufferRead<runes::float3> prior_sums, BufferWrite<runes::float3> sums,
                                Uniform<runes::uint3> batch, BufferReadWrite<runes::float3> samples_scratch,
                                BufferReadWrite<runes::float3> means_scratch, BufferReadWrite<std::uint32_t> required) {
        trace_paths(context, prior_sums, sums, batch, samples_scratch, means_scratch, required);
    };
    record.finish();
    PreparationPhase compile{observer, "compile_kernel"};
    const auto compile_start = std::chrono::steady_clock::now();
    impl_->pipeline = check_gpu(device.compile(kernel, {.fast_math = false, .initial_threadgroup = {8, 8, 1}}));
    impl_->compile_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - compile_start).count();
    compile.finish();
}

MegaPathIntegrator::~MegaPathIntegrator() = default;
VolumeStatistics MegaPathIntegrator::volume_statistics() const {
    VolumeStatistics result;
    if (!impl_->volume_counts.empty())
        for (const auto value : check_gpu(impl_->volume_counts.download())) {
            result.coefficient_queries += value[0];
            result.emission_queries += value[1];
            result.intervals += value[2];
        }
    if (!impl_->direct_counts.empty())
        for (const auto value : check_gpu(impl_->direct_counts.download())) {
            result.direct_attempts += value[0];
            result.direct_tracking_events += value[1];
            result.direct_connections += value[2];
        }
    return result;
}
MegaPathIntegrator::MegaPathIntegrator(MegaPathIntegrator &&) noexcept = default;
MegaPathIntegrator &MegaPathIntegrator::operator=(MegaPathIntegrator &&) noexcept = default;

MegaPathIntegrator::Impl &MegaPathIntegrator::active() const {
    if (!impl_ || impl_->failed) throw std::logic_error("path integrator is unavailable after a failed batch");
    return *impl_;
}

void MegaPathIntegrator::submit_batch(std::uint32_t count, runes::ThreadgroupSize group) {
    (void)active();
    if (impl_->pending) throw std::logic_error("a path tracing batch is already pending");
    if (!count || count > std::numeric_limits<std::uint32_t>::max() - impl_->completed)
        throw std::invalid_argument("batch samples must be positive and fit the global sample index");
    const auto start = std::chrono::steady_clock::now();
    if (impl_->film_validity) impl_->film_validity->valid = false;
    impl_->film_validity.reset();
    try {
        auto &pending = impl_->pending.emplace();
        pending.start = start;
        pending.first = impl_->completed;
        pending.count = count;
        pending.group = group;
        impl_->submit_attempt(pending);
    } catch (...) {
        impl_->pending.reset();
        impl_->failed = true;
        throw;
    }
}

std::optional<BatchStatistics> MegaPathIntegrator::poll_batch() {
    return wait_batch_for(std::chrono::nanoseconds::zero());
}

std::optional<BatchStatistics> MegaPathIntegrator::wait_batch_for(std::chrono::nanoseconds timeout) {
    (void)active();
    if (!impl_->pending) throw std::logic_error("no path tracing batch is pending");
    auto &pending = *impl_->pending;
    if (!pending.submission.wait_for(timeout)) return {};
    try {
        check_gpu(pending.submission.wait());
        const auto profile = check_gpu(pending.submission.profile());
        if (pending.gpu_ms && profile.gpu_ms)
            *pending.gpu_ms += *profile.gpu_ms;
        else
            pending.gpu_ms.reset();
        pending.elapsed_ms += profile.elapsed_ms;
        if (impl_->urm && !pending.committing) {
            std::uint32_t needed = 0;
            for (const auto count : check_gpu(pending.required.wait())) needed = std::max(needed, count);
            if (needed > impl_->urm_capacity) {
                impl_->urm_capacity = needed;
                const std::size_t entries = std::size_t(impl_->width) * impl_->height * needed;
                impl_->urm_samples = impl_->device.create_buffer<runes::float3>(entries);
                impl_->urm_means = impl_->device.create_buffer<runes::float3>(entries);
                impl_->submit_attempt(pending);
                return {};
            }
            pending.submission = impl_->submit_commit();
            pending.committing = true;
            return {};
        }
        auto validity = std::make_shared<GpuFilmView::Validity>();
        impl_->completed += pending.count;
        impl_->film_validity = std::move(validity);
        const BatchStatistics result{
            pending.first,
            pending.count,
            impl_->completed,
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - pending.start).count(),
            pending.gpu_ms,
            pending.elapsed_ms};
        impl_->pending.reset();
        return result;
    } catch (...) {
        impl_->failed = true;
        impl_->pending.reset();
        throw;
    }
}

BatchStatistics MegaPathIntegrator::render_batch(std::uint32_t count, runes::ThreadgroupSize group) {
    submit_batch(count, group);
    for (;;) {
        // Advance scratch retries and result publication to completion.
        (void)impl_->pending->submission.wait();
        if (auto result = poll_batch()) return *result;
    }
}

std::uint32_t MegaPathIntegrator::completed_spp() const noexcept { return impl_ ? impl_->completed : 0u; }
double MegaPathIntegrator::compile_ms() const noexcept { return impl_ ? impl_->compile_ms : 0.; }
void MegaPathIntegrator::validate() const {
    if (active().pending) throw std::logic_error("cannot validate a pending or failed path integrator");
    if (!impl_->validate_numerics || impl_->validated == impl_->completed) return;
    try {
        gpu_film().validate_numerics();
        impl_->validated = impl_->completed;
    } catch (...) {
        impl_->failed = true;
        if (impl_->film_validity) impl_->film_validity->valid = false;
        throw;
    }
}
std::uint32_t MegaPathIntegrator::numerical_failure_pixels() const {
    if (active().pending || !impl_->completed)
        throw std::logic_error("numerical diagnostics require a completed batch");
    const auto status = check_gpu(impl_->invalid.download());
    return static_cast<std::uint32_t>(
        std::count_if(status.begin(), status.end(), [](auto value) { return value != 0u; }));
}
GpuFilmView MegaPathIntegrator::gpu_film() const {
    if (active().pending) throw std::logic_error("cannot read a pending or failed path integrator");
    if (!impl_->completed) throw std::logic_error("render at least one sample before reading the film");
    return {impl_->sums,      impl_->film_validity,
            impl_->width,     impl_->height,
            impl_->completed, impl_->validate_numerics ? impl_->invalid : runes::Buffer<std::uint32_t>{},
            impl_->residuals};
}
Film MegaPathIntegrator::download_film(const runes::Buffer<runes::float3> &buffer,
                                       const runes::Buffer<runes::float3> &residuals) const {
    validate();
    const auto sum = check_gpu(buffer.download());
    const auto residual = check_gpu(residuals.download());
    std::vector<Vec3> pixels;
    std::vector<Vec3> low;
    pixels.reserve(sum.size());
    for (const auto value : sum) pixels.push_back(from_runes(value));
    low.reserve(residual.size());
    for (const auto value : residual) low.push_back(from_runes(value));
    return Film{impl_->width, impl_->height, std::move(pixels), impl_->completed, std::move(low)};
}
Film MegaPathIntegrator::film() const {
    if (active().pending) throw std::logic_error("cannot read a pending or failed path integrator");
    if (!impl_->completed) throw std::logic_error("render at least one sample before reading the film");
    return download_film(impl_->sums, impl_->residuals);
}
Film MegaPathIntegrator::aov(Aov kind) const {
    if (active().pending || !impl_->completed) throw std::logic_error("AOV requires a completed, valid batch");
    const auto index = static_cast<unsigned>(kind);
    if (index >= 4 || !(impl_->aov_mask & (1u << index))) throw std::logic_error("AOV was not requested");
    return download_film(impl_->aovs[index], impl_->aov_residuals[index]);
}
} // namespace sowilo
