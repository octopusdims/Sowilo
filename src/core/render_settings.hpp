#pragma once
#include <algorithm>
#include <cstdint>
#include <array>
#include <stdexcept>
#include <string_view>

namespace sowilo {
enum class SamplerKind { Independent, Sobol };
enum class LightSamplerKind { Uniform, Power, Bvh };
enum class ManifoldMethod { Mnee, Sms };
inline constexpr unsigned sms_smooth_allocation_probes = 32u;
inline constexpr unsigned sms_rough_allocation_probes = 1u;
inline constexpr std::string_view manifold_method_name(ManifoldMethod method) {
    return method == ManifoldMethod::Sms ? "sms" : "mnee";
}
enum class TransmittanceKind {
    Delta,
    Ratio,
    ResidualDelta,
    ResidualRatio,
    RayMarchingMidpoint,
    RayMarchingJittered,
    PowerSeriesSingle,
    PowerSeriesTruncated,
    PowerSeriesRecursive,
    PowerSeriesCmf,
    UnbiasedRayMarching,
    BiasedRayMarching,
    PowerSeriesCmfMajorant
};
enum class SeriesOrderDistribution { Poisson, Geometric };

enum class VolumeSamplingKind { Functional, Collision };
enum class VolumeDirectSamplingKind { Collision, DistanceEquiangularMis, Auto };
enum class VolumeDirectionGuideKind { Phase, LightingCache };
enum class FunctionalGuideKind { Rrt, Estimator };
enum class VolumeControlKind { Constant, TrilinearContinuous, TrilinearDiscontinuous };
enum class VolumeControlGrid { Bounds, Voxel8 };
struct VolumeControlSettings {
    VolumeControlKind kind{VolumeControlKind::Constant};
    std::uint32_t resolution{}; // Zero retains the automatic super-grid resolution.
    VolumeControlGrid grid{VolumeControlGrid::Bounds};
};

struct FunctionalSamplingSettings {
    std::uint32_t guide_rate{1};
    std::uint32_t quadrature_samples{1};
    FunctionalGuideKind guide{FunctionalGuideKind::Rrt};
};

enum class Aov : unsigned { Shadow, Ng, Ns, NsRaw };
inline constexpr std::array<std::string_view, 4> aov_names{"shadow", "ng", "ns", "ns-raw"};
inline constexpr std::uint32_t aov_bit(Aov aov) { return 1u << static_cast<unsigned>(aov); }

template <typename T> struct Choice {
    std::string_view name;
    T value;
};
template <typename T, std::size_t N>
constexpr std::string_view choice_name(T value, const std::array<Choice<T>, N> &choices, std::string_view fallback) {
    for (const auto &choice : choices)
        if (choice.value == value) return choice.name;
    return fallback;
}

inline constexpr std::array manifold_method_choices{Choice{"mnee", ManifoldMethod::Mnee},
                                                    Choice{"sms", ManifoldMethod::Sms}};
inline constexpr std::array sampler_choices{Choice{"independent", SamplerKind::Independent},
                                            Choice{"sobol", SamplerKind::Sobol}};
inline constexpr std::array light_sampler_choices{Choice{"power", LightSamplerKind::Power},
                                                  Choice{"uniform", LightSamplerKind::Uniform},
                                                  Choice{"bvh", LightSamplerKind::Bvh}};
inline constexpr std::array transmittance_choices{Choice{"rrt", TransmittanceKind::ResidualRatio},
                                                  Choice{"rdt", TransmittanceKind::ResidualDelta},
                                                  Choice{"rt", TransmittanceKind::Ratio},
                                                  Choice{"dt", TransmittanceKind::Delta},
                                                  Choice{"rm-midpoint", TransmittanceKind::RayMarchingMidpoint},
                                                  Choice{"rm-jittered", TransmittanceKind::RayMarchingJittered},
                                                  Choice{"ps-single", TransmittanceKind::PowerSeriesSingle},
                                                  Choice{"ps-truncated", TransmittanceKind::PowerSeriesTruncated},
                                                  Choice{"ps-recursive", TransmittanceKind::PowerSeriesRecursive},
                                                  Choice{"ps-cmf", TransmittanceKind::PowerSeriesCmf},
                                                  Choice{"ps-cmf-majorant", TransmittanceKind::PowerSeriesCmfMajorant},
                                                  Choice{"urm", TransmittanceKind::UnbiasedRayMarching},
                                                  Choice{"urm-biased", TransmittanceKind::BiasedRayMarching}};
inline constexpr std::array series_order_choices{Choice{"poisson", SeriesOrderDistribution::Poisson},
                                                 Choice{"geometric", SeriesOrderDistribution::Geometric}};
inline constexpr std::array volume_sampling_choices{Choice{"functional", VolumeSamplingKind::Functional},
                                                    Choice{"collision", VolumeSamplingKind::Collision}};
inline constexpr std::array volume_direct_sampling_choices{
    Choice{"collision", VolumeDirectSamplingKind::Collision},
    Choice{"distance-equiangular-mis", VolumeDirectSamplingKind::DistanceEquiangularMis},
    Choice{"auto", VolumeDirectSamplingKind::Auto}};
inline constexpr std::array volume_direction_guide_choices{
    Choice{"phase", VolumeDirectionGuideKind::Phase},
    Choice{"lighting-cache", VolumeDirectionGuideKind::LightingCache}};
inline constexpr std::array functional_guide_choices{Choice{"rrt", FunctionalGuideKind::Rrt},
                                                     Choice{"estimator", FunctionalGuideKind::Estimator}};
inline constexpr std::array volume_control_choices{
    Choice{"constant", VolumeControlKind::Constant},
    Choice{"trilinear-continuous", VolumeControlKind::TrilinearContinuous},
    Choice{"trilinear-discontinuous", VolumeControlKind::TrilinearDiscontinuous}};
inline constexpr std::array volume_control_grid_choices{Choice{"bounds", VolumeControlGrid::Bounds},
                                                        Choice{"voxel8", VolumeControlGrid::Voxel8}};

inline constexpr std::string_view sampler_name(SamplerKind kind) {
    return choice_name(kind, sampler_choices, "independent");
}
inline constexpr std::string_view light_sampler_name(LightSamplerKind kind) {
    return choice_name(kind, light_sampler_choices, "power");
}
inline constexpr std::string_view transmittance_name(TransmittanceKind kind) {
    return choice_name(kind, transmittance_choices, "rrt");
}
inline constexpr std::string_view series_order_name(SeriesOrderDistribution kind) {
    return choice_name(kind, series_order_choices, "geometric");
}
inline constexpr std::string_view volume_sampling_name(VolumeSamplingKind kind) {
    return choice_name(kind, volume_sampling_choices, "collision");
}
inline constexpr std::string_view volume_direct_sampling_name(VolumeDirectSamplingKind kind) {
    return choice_name(kind, volume_direct_sampling_choices, "collision");
}
inline constexpr std::string_view volume_direction_guide_name(VolumeDirectionGuideKind kind) {
    return choice_name(kind, volume_direction_guide_choices, "phase");
}
inline constexpr std::string_view functional_guide_name(FunctionalGuideKind kind) {
    return choice_name(kind, functional_guide_choices, "rrt");
}
inline constexpr std::string_view volume_control_name(VolumeControlKind kind) {
    return choice_name(kind, volume_control_choices, "trilinear-discontinuous");
}
inline constexpr std::string_view volume_control_grid_name(VolumeControlGrid kind) {
    return choice_name(kind, volume_control_grid_choices, "voxel8");
}

struct RenderSettings {
    std::uint64_t seed{};
    std::uint32_t depth{4};
    SamplerKind sampler{SamplerKind::Independent};
    LightSamplerKind light_sampler{LightSamplerKind::Power};
    std::uint32_t aovs{};
    TransmittanceKind transmittance{TransmittanceKind::ResidualRatio};
    VolumeSamplingKind volume_sampling{VolumeSamplingKind::Collision};
    bool volume_statistics{};
    FunctionalSamplingSettings functional;
    VolumeControlSettings volume_control;
    std::uint32_t ray_marching_steps{16};
    SeriesOrderDistribution series_order{SeriesOrderDistribution::Poisson};
    bool mnee{false};
    std::uint32_t manifold_seed_points{16u};
    ManifoldMethod manifold_method{ManifoldMethod::Mnee};
    std::uint32_t sms_trial_batch{4u};
    bool manifold_statistics{};
    VolumeDirectSamplingKind volume_direct_sampling{VolumeDirectSamplingKind::Collision};
    VolumeDirectionGuideKind volume_direction_guide{VolumeDirectionGuideKind::Phase};
};

// Shared by CLI parsing and integrator construction. Direct-distance MIS keeps
// collision continuation and requires an unbiased connection transmittance.
// Auto retains the original MIS-safe input contract for a future validated
// selector; the current compatibility fallback always resolves to collision.
inline void validate_volume_direct_sampling(VolumeDirectSamplingKind direct, VolumeSamplingKind continuation,
                                            TransmittanceKind transmittance) {
    if (direct != VolumeDirectSamplingKind::Collision && direct != VolumeDirectSamplingKind::DistanceEquiangularMis &&
        direct != VolumeDirectSamplingKind::Auto)
        throw std::invalid_argument("invalid volume direct sampling kind");
    if (direct == VolumeDirectSamplingKind::Collision) return;
    if (continuation != VolumeSamplingKind::Collision)
        throw std::invalid_argument(
            direct == VolumeDirectSamplingKind::Auto
                ? "--volume-direct-sampling auto requires --volume-sampling collision"
                : "--volume-direct-sampling distance-equiangular-mis requires --volume-sampling collision");
    if (transmittance == TransmittanceKind::RayMarchingMidpoint ||
        transmittance == TransmittanceKind::RayMarchingJittered ||
        transmittance == TransmittanceKind::BiasedRayMarching)
        throw std::invalid_argument(
            direct == VolumeDirectSamplingKind::Auto
                ? "--volume-direct-sampling auto requires an unbiased --transmittance estimator; rm-midpoint, rm-jittered and urm-biased are unsupported"
                : "--volume-direct-sampling distance-equiangular-mis requires an unbiased --transmittance estimator; rm-midpoint, rm-jittered and urm-biased are unsupported");
    const bool known = std::any_of(transmittance_choices.begin(), transmittance_choices.end(),
                                   [&](const auto &choice) { return choice.value == transmittance; });
    if (!known) throw std::invalid_argument("invalid transmittance kind for volume direct sampling");
}
inline void validate_volume_direction_guide(VolumeDirectionGuideKind guide) {
    if (guide != VolumeDirectionGuideKind::Phase && guide != VolumeDirectionGuideKind::LightingCache)
        throw std::invalid_argument("invalid volume direction guide kind");
}
inline void validate_volume_direct_sampling(const RenderSettings &settings) {
    validate_volume_direct_sampling(settings.volume_direct_sampling, settings.volume_sampling, settings.transmittance);
    validate_volume_direction_guide(settings.volume_direction_guide);
}
} // namespace sowilo
