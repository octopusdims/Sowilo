#pragma once

#include "geometry/resources.hpp"
#include "integrator/statistics.hpp"
#include "integrator/path_samples.hpp"
#include "integrator/volume_lighting.hpp"
#include "integrator/shadow_diagnostic.hpp"
#include "integrator/light_sampling.hpp"
#include "transport/segment_result.hpp"
#include "film/accumulation_sampling.hpp"
#include "integrator/path_resources.hpp"
#include <runes/compute.hpp>
#include <type_traits>

namespace sowilo::path_tracing {
struct PathArgs {
    runes::Buffer<runes::float3> sums, residuals;
    runes::ImmutableBuffer<runes::float4> camera;
    runes::float3 velocity;
    runes::float2 shutter;
};
} // namespace sowilo::path_tracing

RUNES_BINDING_GROUP(sowilo::path_tracing::PathArgs, sums, residuals, camera, velocity, shutter);

namespace sowilo::path_tracing {
using PathView = runes::BindingGroup<PathArgs>;
using namespace sowilo::dsl;
using Dimension = path_sampling::BounceDimension;
constexpr unsigned dimension(Dimension d) { return static_cast<unsigned>(d); }

struct PathContext {
    GeometryResources scene_template;
    PathResources resources;
    RenderSettings settings;
    std::array<runes::Buffer<runes::float3>, 4> aovs, aov_residuals;
    runes::Buffer<runes::uint3> counts;
    runes::Buffer<runes::uint2> direct_counts;
    runes::Buffer<std::uint32_t> invalid_pixels;
    runes::Buffer<runes::uint2> spatial_counts;
    Sampler::DrawObserver sample_observer;
};

// These aggregates only borrow objects created by trace_paths. Constructing
// them records no nodes, loads, allocations or sampler draws.
template <class Color> struct BasicPathStateRefs {
    const GeometryResources &scene;
    Sampler &sampler;
    Var<std::uint32_t> &invalid;
    Var<std::uint32_t> &medium;
    Var<std::uint32_t> &bounce;
    Var<runes::float3> &origin;
    Var<runes::float3> &direction;
    Var<Color> &radiance;
    Var<Color> &throughput;
    Var<runes::float3> &previous_position;
    Var<runes::float3> &finite_selection_reference;
    Var<float> &eta_scale;
    Var<float> &cone_width;
    Var<float> &cone_spread;
    Var<float> &emission_mis_weight;
    PdfState &previous_pdf;
    ShadowDiagnostic &debug;
    const Float &filter_weight;
    const Float *shutter;
    const SpectralContext *spectral;
    Var<std::uint32_t> &previous_light_links;
};
using PathStateRefs = BasicPathStateRefs<runes::float3>;

// Existing BSDF and light records carry three equal values after spectral
// evaluation. Transport stores and combines only the sampled scalar.
template <class Color> auto path_color(V3 value) {
    if constexpr (std::is_same_v<Color, float>)
        return value.x;
    else
        return value;
}
template <class Color> Float3 volume_color(Value<Color> value) {
    if constexpr (std::is_same_v<Color, float>)
        return splat(value);
    else
        return value;
}
template <class Color> auto scale_path_color(Value<Color> value, F factor) {
    if constexpr (std::is_same_v<Color, float>)
        return value * factor;
    else
        return scale(value, factor);
}

struct PathRecordRefs {
    volume::QueryStatistics *const &queries;
    volume::TrackingEventStatistics *const &events;
    volume::ConnectionStatistics *const &connections;
    const volume::TransmittanceMethod &method;
    const volume::TransmittanceOptions &options;
    std::array<FilmSum, 4> &diagnostic_sums;
};

void trace_paths(const PathContext &context, PathView args, UInt2 batch);
inline auto record_path_kernel(const PathContext &context, runes::ThreadgroupSize group) {
    return Kernel2D{[context, group](PathView args, UInt2 batch) {
        runes::set_block_size(group.x, group.y, group.z);
        trace_paths(context, args, batch);
    }};
}

template <class Color>
void record_volume(const PathContext &context, const PathRecordRefs &record, const BasicPathStateRefs<Color> &state,
                   const Hit &hit, F ray_limit, const path_sampling::BounceSamples &random,
                   Var<std::uint32_t> &volume_shadow_seed);
template <class Color>
void record_surface(const PathContext &context, const PathRecordRefs &record, const BasicPathStateRefs<Color> &state,
                    const Hit &hit, const path_sampling::BounceSamples &random, Var<std::uint32_t> &volume_shadow_seed);

Float roulette_survival(V3 throughput, F eta_scale);
Float roulette_survival(F throughput, F eta_scale);

// The first decision follows the third scattering event.
template <class Color>
inline void apply_path_roulette(const Var<std::uint32_t> &bounce, const path_sampling::BounceSamples &random,
                                Var<Color> &throughput, const Var<float> &eta_scale) {
    if_(bounce.load() + 1u >= 3u, [&] {
        const auto survival = roulette_survival(throughput.load(), eta_scale.load());
        if_(random[dimension(Dimension::roulette)] >= survival, [&] { break_(); });
        throughput.store(scale_path_color<Color>(throughput.load(), 1.f / survival));
    });
}

// Callbacks retain the different phase/BSDF support, origin and medium rules.
// Sampling stays inside the caller's original host and DSL conditions.
template <typename Connect>
void connect_volume_emitters(const VolumeResources &volumes, V3 position, Sampler &sampler, Var<std::uint32_t> &invalid,
                             Connect connect) {
    sampler.event("emission-connection");
    Var<std::uint32_t> source_state = sampler.next_raw();
    const auto light = volume::sample_emission_direction(volumes, position, source_state, invalid);
    if_(light.valid.load(), [&] { connect(light, source_state); });
}

// Shared emitter-connection seeds and radiance. Surface and volume keep their
// own branch conditions, weights, diagnostics, and statistics.
template <class Add>
void connect_emission_radiance(const GeometryResources &scene, const MaterialResources &materials,
                               const VolumeResources &volumes, V3 origin, V3 wi, F cone_width, F cone_spread,
                               UInt medium, Var<std::uint32_t> &source_state, Var<std::uint32_t> &invalid,
                               volume::QueryStatistics *statistics, const runes::Float *shutter,
                               const SpectralContext *spectral, Add &&add) {
    const auto cutout_seed = sampling::pcg_step(source_state);
    const auto source_seed = sampling::pcg_step(source_state);
    const auto emitted = volume_light_radiance(scene, materials, volumes, origin, wi, cone_width, cone_spread,
                                               cutout_seed, source_seed, medium, invalid, statistics, shutter,
                                               spectral);
    add(emitted);
}

} // namespace sowilo::path_tracing
