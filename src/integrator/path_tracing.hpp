#pragma once

#include "integrator/mega_path.hpp"
#include "integrator/path_samples.hpp"
#include "integrator/manifold_lighting.hpp"
#include "integrator/sms.hpp"
#include "integrator/volume_lighting.hpp"
#include "integrator/shadow_diagnostic.hpp"
#include "film/accumulation_sampling.hpp"
#include "renderer/resources.hpp"
#include "volume/guided_fluence.hpp"

namespace sowilo::path_tracing {
using namespace gpu;
using Dimension = path_sampling::BounceDimension;
constexpr unsigned dimension(Dimension d) { return static_cast<unsigned>(d); }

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
    std::uint32_t sms_queue_budget_bytes{64u * 1024u * 1024u};
    runes::Buffer<std::uint32_t> execution_counts;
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
    Var<runes::float3> &volume_guide;
    Var<runes::float3> &previous_position;
    Var<runes::float3> &finite_selection_reference;
    Var<float> &eta_scale;
    Var<float> &cone_width;
    Var<float> &cone_spread;
    Var<float> &emission_mis_weight;
    PdfState &previous_pdf;
    manifold::PathState &manifold_path;
    ShadowDiagnostic &debug;
    const Float &filter_weight;
    const UInt &pixel;
    const UInt &first_sample;
    const UInt &offset;
    const sms::Workspace &sms_workspace;
};

struct PathRecordRefs {
    const volume::GuidedFluence &fluence;
    volume::TrackingStatistics *const &stats;
    const volume::TransmittanceMethod &method;
    const volume::TransmittanceOptions &options;
    const bool &direct_mis;
    std::array<FilmSum, 4> &diagnostic_sums;
};

void trace_paths(const PathContext &context, BufferRead<runes::float3> prior_sums, BufferReadWrite<runes::float3> sums,
                 Uniform<runes::uint4> batch, BufferReadWrite<runes::float3> samples_scratch,
                 BufferReadWrite<runes::float3> means_scratch, BufferReadWrite<std::uint32_t> required,
                 BufferReadWrite<runes::uint4> sms_jobs, BufferReadWrite<std::uint32_t> sms_pending,
                 BufferReadWrite<std::uint32_t> sms_progress);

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

template <typename Connect>
Float3 connect_manifold(const GpuScene &scene, const GpuMaterials &materials, const GpuLightSet &lights,
                        const GpuLightSampler &light_sampler, const ManifoldSeeds &seeds, const Surface &receiver,
                        U remaining, const path_sampling::BounceSamples &random, Sampler &sampler,
                        const sms::Workspace &workspace, U event, Var<std::uint32_t> &invalid, Connect connect) {
    Var<runes::float3> value = runes::float3{};
    if (workspace.enabled) {
        // Keep exactly these sampler draws even when reusing a completed job.
        const auto initial = sampler.next_raw(), gate = sampler.next_raw(), inverse = sampler.next_raw();
        const auto offset = seeds.rough ? sampler.next_raw() : UInt{0u};
        const auto configuration = sampler.next_raw();
        const auto row = sms::job_rows * (workspace.base + event);
        auto compute = [&] {
            const auto connection = sms::sample(
                scene, materials, lights, light_sampler, seeds, receiver, remaining, random.selection_raw,
                random[dimension(Dimension::light_index)], random[dimension(Dimension::light_u)],
                random[dimension(Dimension::light_v)], initial, gate, inverse, workspace, event, offset, configuration);
            if_(connection.path.valid.load(), [&] { value.store(connect(connection)); });
        };
        if (workspace.cache_contributions) {
            const auto key = workspace.jobs.read(row + 1u);
            const auto same =
                (extract<1>(key) != 0u) & (extract<0>(key) == workspace.sample) & (extract<3>(key) == workspace.pixel);
            if_else(
                same & (extract<2>(key) != 0u),
                [&] {
                    const auto cached = workspace.jobs.read(row + 2u);
                    value.store(make_float3(bitcast<float>(extract<0>(cached)), bitcast<float>(extract<1>(cached)),
                                            bitcast<float>(extract<2>(cached))));
                    invalid.store(invalid.load() | extract<3>(cached));
                },
                [&] {
                    compute();
                    const auto current = workspace.jobs.read(row + 1u);
                    const auto initialized = (extract<1>(current) != 0u) & (extract<0>(current) == workspace.sample) &
                                             (extract<3>(current) == workspace.pixel);
                    const auto state = workspace.jobs.read(row);
                    const auto waiting = initialized & (extract<3>(state) == 0u);
                    if_(!waiting, [&] {
                        if_(!initialized, [&] { workspace.jobs.write(row, runes::UInt4{runes::uint4{}}); });
                        workspace.jobs.write(row + 1u,
                                             make_uint4(workspace.sample, UInt{1u}, UInt{1u}, workspace.pixel));
                        workspace.jobs.write(row + 2u, make_uint4(bitcast<std::uint32_t>(extract<0>(value.load())),
                                                                  bitcast<std::uint32_t>(extract<1>(value.load())),
                                                                  bitcast<std::uint32_t>(extract<2>(value.load())),
                                                                  invalid.load()));
                    });
                });
        } else
            compute();
        return value.load();
    }
    const auto seed_selection = sampler.next_raw();
    const auto event_selection = sampler.next_raw();
    const auto connection = manifold::sample(scene, materials, lights, light_sampler, seeds, receiver, remaining,
                                             random.selection_raw, random[dimension(Dimension::light_u)],
                                             random[dimension(Dimension::light_v)], seed_selection, event_selection);
    if_(connection.path.valid.load(), [&] { value.store(connect(connection)); });
    return value.load();
}

} // namespace sowilo::path_tracing
