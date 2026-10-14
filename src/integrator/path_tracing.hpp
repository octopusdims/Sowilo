#pragma once

#include "integrator/mega_path.hpp"
#include "integrator/path_samples.hpp"
#include "integrator/volume_lighting.hpp"
#include "integrator/shadow_diagnostic.hpp"
#include "light/light_sampling.hpp"
#include "volume/segment_result.hpp"
#include "film/accumulation_sampling.hpp"
#include "renderer/resources.hpp"

namespace sowilo::path_tracing {
using namespace gpu;
using Dimension = path_sampling::BounceDimension;
constexpr unsigned dimension(Dimension d) { return static_cast<unsigned>(d); }

struct PathContext {
    GpuScene scene_template;
    RenderResources resources;
    RenderSettings settings;
    std::uint32_t width, height;
    std::array<runes::Buffer<runes::float3>, 4> aovs, aov_residuals;
    runes::Buffer<runes::float3> residuals;
    runes::Buffer<runes::uint3> counts;
    runes::Buffer<runes::uint2> direct_counts;
    runes::Buffer<std::uint32_t> invalid_pixels;
};

// These aggregates only borrow objects created by trace_paths. Constructing
// them records no nodes, loads, allocations or sampler draws.
struct PathStateRefs {
    GpuScene &scene;
    Sampler &sampler;
    Var<std::uint32_t> &invalid;
    Var<std::uint32_t> &medium;
    Var<std::uint32_t> &bounce;
    Var<runes::float3> &origin;
    Var<runes::float3> &direction;
    Var<runes::float3> &radiance;
    Var<runes::float3> &throughput;
    Var<runes::float3> &previous_position;
    Var<runes::float3> &finite_selection_reference;
    Var<float> &eta_scale;
    Var<float> &cone_width;
    Var<float> &cone_spread;
    Var<float> &emission_mis_weight;
    PdfState &previous_pdf;
    ShadowDiagnostic &debug;
    const Float &filter_weight;
};

struct PathRecordRefs {
    volume::QueryStatistics *const &queries;
    volume::TrackingEventStatistics *const &events;
    volume::ConnectionStatistics *const &connections;
    const volume::TransmittanceMethod &method;
    const volume::TransmittanceOptions &options;
    std::array<FilmSum, 4> &diagnostic_sums;
};

void trace_paths(const PathContext &context, BufferReadWrite<runes::float3> sums, Uniform<runes::uint2> batch);

void record_volume(const PathContext &context, const PathRecordRefs &record, const PathStateRefs &state, const Hit &hit,
                   const path_sampling::BounceSamples &random, Var<std::uint32_t> &volume_shadow_seed);
void record_surface(const PathContext &context, const PathRecordRefs &record, const PathStateRefs &state,
                    const Hit &hit, const path_sampling::BounceSamples &random, Var<std::uint32_t> &volume_shadow_seed);

Float roulette_survival(V3 throughput, F eta_scale);

// The first decision follows the third scattering event.
inline void apply_path_roulette(const Var<std::uint32_t> &bounce, const path_sampling::BounceSamples &random,
                                Var<runes::float3> &throughput, const Var<float> &eta_scale) {
    if_(bounce.load() + 1u >= 3u, [&] {
        const auto survival = roulette_survival(throughput.load(), eta_scale.load());
        if_(random[dimension(Dimension::roulette)] >= survival, [&] { break_(); });
        throughput.store(scale(throughput.load(), 1.f / survival));
    });
}

// Callbacks retain the different phase/BSDF support, origin and medium rules.
// Sampling stays inside the caller's original host and DSL conditions.
template <typename Connect>
void connect_volume_emitters(const GpuVolumes &volumes, V3 position, Sampler &sampler, Var<std::uint32_t> &invalid,
                             Connect connect) {
    Var<std::uint32_t> source_state = sampler.next_raw();
    const auto light = volume::sample_emission_direction(volumes, position, source_state, invalid);
    if_(light.valid.load(), [&] { connect(light, source_state); });
}

} // namespace sowilo::path_tracing
