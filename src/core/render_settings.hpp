#pragma once
#include <cstdint>
#include <array>
#include <string_view>

namespace sowilo {
enum class SamplerKind { Independent, Sobol };
enum class LightSamplerKind { Uniform, Power, Bvh };
enum class TransmittanceKind { Delta, Ratio, ResidualDelta, ResidualRatio,
    RayMarchingMidpoint, RayMarchingJittered, PowerSeriesSingle,
    PowerSeriesTruncated, PowerSeriesRecursive, PowerSeriesCmf,
    UnbiasedRayMarching, BiasedRayMarching, PowerSeriesCmfMajorant };
enum class SeriesOrderDistribution { Poisson, Geometric };
inline constexpr std::string_view series_order_name(SeriesOrderDistribution kind) {
    return kind==SeriesOrderDistribution::Poisson?"poisson":"geometric";
}
enum class VolumeSamplingKind { Functional, Collision };
enum class FunctionalGuideKind { Rrt, Estimator };
enum class VolumeControlKind { Constant, TrilinearContinuous, TrilinearDiscontinuous };
enum class VolumeControlGrid { Bounds, Voxel8 };
struct VolumeControlSettings {
    VolumeControlKind kind{VolumeControlKind::Constant};
    std::uint32_t resolution{}; // Zero retains the automatic super-grid resolution.
    VolumeControlGrid grid{VolumeControlGrid::Bounds};
};
inline constexpr std::string_view volume_control_grid_name(VolumeControlGrid grid) {
    return grid==VolumeControlGrid::Bounds?"bounds":"voxel8";
}
inline constexpr std::string_view volume_control_name(VolumeControlKind kind) {
    return kind==VolumeControlKind::Constant?"constant":
        kind==VolumeControlKind::TrilinearContinuous?"trilinear-continuous":"trilinear-discontinuous";
}
struct FunctionalSamplingSettings {
    std::uint32_t guide_rate{1};
    std::uint32_t quadrature_samples{1};
    FunctionalGuideKind guide{FunctionalGuideKind::Rrt};
};
inline constexpr std::string_view functional_guide_name(FunctionalGuideKind guide) {
    return guide==FunctionalGuideKind::Estimator?"estimator":"rrt";
}
inline constexpr std::string_view volume_sampling_name(VolumeSamplingKind kind) {
    return kind==VolumeSamplingKind::Functional?"functional":"collision";
}
inline constexpr std::string_view transmittance_name(TransmittanceKind kind) {
    switch (kind) {
        case TransmittanceKind::Delta: return "dt";
        case TransmittanceKind::Ratio: return "rt";
        case TransmittanceKind::ResidualDelta: return "rdt";
        case TransmittanceKind::ResidualRatio: return "rrt";
        case TransmittanceKind::RayMarchingMidpoint: return "rm-midpoint";
        case TransmittanceKind::RayMarchingJittered: return "rm-jittered";
        case TransmittanceKind::PowerSeriesSingle: return "ps-single";
        case TransmittanceKind::PowerSeriesTruncated: return "ps-truncated";
        case TransmittanceKind::PowerSeriesRecursive: return "ps-recursive";
        case TransmittanceKind::PowerSeriesCmf: return "ps-cmf";
        case TransmittanceKind::PowerSeriesCmfMajorant: return "ps-cmf-majorant";
        case TransmittanceKind::UnbiasedRayMarching: return "urm";
        case TransmittanceKind::BiasedRayMarching: return "urm-biased";
    }
    return "rrt";
}
enum class Aov : unsigned { Shadow, Ng, Ns, NsRaw };
inline constexpr std::array<std::string_view, 4> aov_names{"shadow", "ng", "ns", "ns-raw"};
inline constexpr std::uint32_t aov_bit(Aov aov) { return 1u << static_cast<unsigned>(aov); }
inline constexpr std::string_view sampler_name(SamplerKind kind) { return kind == SamplerKind::Sobol ? "sobol" : "independent"; }
inline constexpr std::string_view light_sampler_name(LightSamplerKind kind) {
    return kind == LightSamplerKind::Uniform ? "uniform" : kind == LightSamplerKind::Bvh ? "bvh" : "power";
}
struct RenderSettings {
    std::uint64_t seed{};
    std::uint32_t depth{4};
    SamplerKind sampler{SamplerKind::Independent};
    LightSamplerKind light_sampler{LightSamplerKind::Power};
    std::uint32_t aovs{};
    // Reject numerical failures at explicit checkpoints and host exports.
    bool validate_numerics{};
    TransmittanceKind transmittance{TransmittanceKind::ResidualRatio};
    VolumeSamplingKind volume_sampling{VolumeSamplingKind::Collision};
    bool volume_statistics{};
    FunctionalSamplingSettings functional;
    VolumeControlSettings volume_control;
    std::uint32_t ray_marching_steps{16};
    SeriesOrderDistribution series_order{SeriesOrderDistribution::Poisson};
    bool mnee{false};
};
} // namespace sowilo
