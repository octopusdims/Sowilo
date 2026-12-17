#pragma once
#include "core/shader.hpp"

#include "geometry/resources.hpp"
#include "integrator/statistics.hpp"
#include "integrator/path_samples.hpp"
#include "integrator/volume_lighting.hpp"
#include "integrator/shadow_diagnostic.hpp"
#include "integrator/light_sampling.hpp"
#include "transport/segment_result.hpp"
#include "film/accumulation_sampling.hpp"
#include "integrator/path_resources.hpp"
#include "integrator/manifold.hpp"
#include "integrator/path_outputs.hpp"
#include <array>
#include <optional>
#include <runes/compute.hpp>
#include <type_traits>

namespace sowilo::path_tracing {
struct PathArgs {
    runes::Buffer<runes::float3> sums, residuals;
    runes::ImmutableBuffer<runes::float4> camera;
    runes::float3 velocity;
    runes::float2 shutter;
    runes::uint4 tile{}; // Full film extent, linear pixel offset and queue selector.
};
} // namespace sowilo::path_tracing

RUNES_BINDING_GROUP(sowilo::path_tracing::PathArgs, sums, residuals, camera, velocity, shutter, tile);

namespace sowilo::path_tracing {
using PathView = runes::BindingGroup<PathArgs>;
using namespace sowilo::dsl;
using Dimension = path_sampling::BounceDimension;
constexpr unsigned dimension(Dimension d) { return static_cast<unsigned>(d); }

// The recording environment owns the resources used to build a path. Output
// slots are separate so a compiled program can be rebound to another Film.
struct PathEnvironment {
    GeometryResources scene;
    PathResources resources;
    RenderSettings settings;
    manifold::Workspace manifold;
};

struct PathContext {
    PathEnvironment environment;
    PathOutputBuffers outputs;
    Sampler::DrawObserver sample_observer;

    PathContext(const GeometryResources &scene, const PathResources &resources, const RenderSettings &settings,
                const PathOutputBuffers &outputs = {})
        : environment{scene, resources, settings}, outputs{outputs} {}
};

// One pixel owns the compensated planes and counters across the whole batch.
// Disabled diagnostics create no device locals and require no placeholder planes.
class PixelAccumulator {
    const PathView &args_;
    const PathOutputBuffers &outputs_;
    UInt pixel_;
    FilmSum sum_;
    std::optional<Var<std::uint32_t>> numerical_status_;
    std::array<std::optional<FilmSum>, aov_choices.size()> diagnostics_;

  public:
    std::optional<volume::VolumeRecords> statistics;

    PixelAccumulator(const PathView &args, const PathOutputBuffers &outputs, UInt pixel);
    [[nodiscard]] volume::TransmittanceOptions tracking_options() {
        return {.statistics = statistics ? &statistics->query : nullptr};
    }
    void add_aov(unsigned index, Float3 color, Var<std::uint32_t> &invalid);
    void accumulate(Float3 value, Float weight, const std::optional<ShadowDiagnostic> &debug,
                    Var<std::uint32_t> &invalid);
    void commit() const;
};

// Sample inputs stay immutable over null interfaces. In particular the clipped
// origin and direction must survive updates of the live path ray.
struct SampleContext {
    PixelAccumulator &film;
    Sampler sampler;
    std::optional<Float> motion_time;
    std::optional<SpectralContext> spectrum;
    Float filter_weight;
    Float3 clipped_origin, primary_direction;
    UInt initial_medium;
    Float cone_width, cone_spread;
    std::optional<Float> clip_length;
    std::optional<manifold::Progress> progress;

    [[nodiscard]] const Float *shutter() const { return motion_time ? &*motion_time : nullptr; }
    [[nodiscard]] const SpectralContext *spectral() const { return spectrum ? &*spectrum : nullptr; }
};

// Own individual positions so helpers can read and write only the fields they use.
template <class Color> struct PathState {
    Var<std::uint32_t> invalid = 0u;
    Var<runes::float3> origin, direction;
    Var<Color> radiance = Color{}, throughput = Value<Color>{1.f};
    Var<float> eta_scale = 1.f;
    Var<std::uint32_t> medium;
    Var<float> cone_width, cone_spread;
    Var<runes::float3> previous_position = runes::float3{};
    Var<std::uint32_t> previous_light_links = ~0u; // Camera visibility includes every light.
    Var<runes::float3> finite_selection_reference = runes::float3{};
    PdfState previous_pdf = solid_angle_pdf(0.f);
    // Angular MIS weights the entire source integral until the next real scatter.
    Var<float> emission_mis_weight = 1.f;
    std::optional<ShadowDiagnostic> debug;
    Var<std::uint32_t> bounce = 0u;
    std::optional<manifold::History> history;

    [[nodiscard]] Bool zero_throughput() const {
        if constexpr (std::is_same_v<Color, float>)
            return throughput == 0.f;
        else
            return absolute_max(throughput) == 0.f;
    }

    PathState(const PathEnvironment &env, const SampleContext &sample)
        : origin{sample.clipped_origin}, direction{sample.primary_direction}, medium{sample.initial_medium},
          cone_width{sample.cone_width}, cone_spread{sample.cone_spread} {
        if (env.settings.mnee && env.resources.lights.area.count) history.emplace();
        if ((env.settings.aovs & aov_bit(Aov::Shadow)) && env.scene.accel.valid()) {
            auto &shadow = debug.emplace();
            shadow.enabled = true;
            shadow.boundaries = env.resources.boundaries;
        }
    }
};

// Existing BSDF and light records carry three equal values after spectral
// evaluation. Transport stores and combines only the sampled scalar.
template <class Color> auto path_color(Float3 value) {
    if constexpr (std::is_same_v<Color, float>)
        return value.x;
    else
        return value;
}

void trace_paths(const PathContext &context, PathView args, UInt2 batch);
inline auto record_path_kernel(const PathContext &context, runes::ThreadgroupSize group) {
    return Kernel2D{[context, group](PathView args, UInt2 batch) {
        runes::set_block_size(group.x, group.y, group.z);
        trace_paths(context, args, batch);
    }};
}

template <class Color>
void record_volume(const PathEnvironment &env, SampleContext &sample, PathState<Color> &path, const Hit &hit,
                   Float ray_limit, const path_sampling::BounceSamples &random, Var<std::uint32_t> &volume_shadow_seed);
template <class Color>
void record_surface(const PathEnvironment &env, SampleContext &sample, PathState<Color> &path, const Hit &hit,
                    const path_sampling::BounceSamples &random, Var<std::uint32_t> &volume_shadow_seed);

Float roulette_survival(Float3 throughput, Float eta_scale);
Float roulette_survival(Float throughput, Float eta_scale);

// The first decision follows the third scattering event.
template <class Color>
inline void apply_path_roulette(PathState<Color> &path, const path_sampling::BounceSamples &random) {
    $if (path.bounce + 1u >= 3u) {
        const auto survival = roulette_survival(path.throughput, path.eta_scale);
        $if (random[dimension(Dimension::roulette)] >= survival) {
            $break;
        };
        path.throughput *= 1.f / survival;
    };
}

// Callbacks retain the different phase/BSDF support, origin and medium rules.
// Sampling stays inside the caller's original host and DSL conditions.
template <typename Connect>
void connect_volume_emitters(const VolumeResources &volumes, Float3 position, Sampler &sampler,
                             Var<std::uint32_t> &invalid, Connect connect) {
    sampler.event("emission-connection");
    Var source_state = sampler.next_raw();
    const auto light = volume::sample_emission_direction(volumes, position, source_state, invalid);
    $if (light.valid) {
        connect(light, source_state);
    };
}

// Shared emitter-connection seeds and radiance. Surface and volume keep their
// own branch conditions, weights, diagnostics, and statistics.
template <class Add>
void connect_emission_radiance(const GeometryResources &scene, const MaterialResources &materials,
                               const VolumeResources &volumes, Float3 origin, Float3 wi, Float cone_width,
                               Float cone_spread, UInt medium, Var<std::uint32_t> &source_state,
                               Var<std::uint32_t> &invalid, volume::QueryStatistics *statistics,
                               const runes::Float *shutter, const SpectralContext *spectral, Add &&add) {
    const auto cutout_seed = sampling::pcg_step(source_state);
    const auto source_seed = sampling::pcg_step(source_state);
    const auto emitted =
        volume_light_radiance(scene, materials, volumes, origin, wi, cone_width, cone_spread, cutout_seed, source_seed,
                              medium, invalid, statistics, shutter, spectral);
    add(emitted);
}

} // namespace sowilo::path_tracing
