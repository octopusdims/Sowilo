#pragma once
#include "core/numerical_checks.hpp"
#include <cstdint>
#include <string>

namespace sowilo {
// Pixel status is an OR of failures across samples. Keep the original path and
// volume bits so existing producers/readers can coexist with detailed reasons.
inline constexpr std::uint32_t volume_failure_flag = 2u;
enum class NumericalFailure : std::uint32_t {
    PathArithmetic = 1u,
    VolumeInterval = 1u << 2,
    VolumeExtinctionNonFinite = 1u << 3,
    VolumeExtinctionBounds = 1u << 4,
    VolumeResidualBounds = 1u << 5,
    VolumeWeightNonFinite = 1u << 6,
    VolumeProposal = 1u << 7,
    VolumePhaseSupport = 1u << 8,
};
inline constexpr std::uint32_t failure_bit(NumericalFailure failure) { return static_cast<std::uint32_t>(failure); }
inline std::string numerical_failure_description(std::uint32_t status) {
    std::string result;
    bool volume_reason = false;
    auto add = [&](NumericalFailure failure, const char *description) {
        if (!(status & failure_bit(failure))) return;
        if (!result.empty()) result += "; ";
        result += description;
        volume_reason |= failure != NumericalFailure::PathArithmetic;
    };
    add(NumericalFailure::PathArithmetic, "non-finite path arithmetic");
    add(NumericalFailure::VolumeInterval, "volume interval failed to advance or has a non-finite endpoint");
    add(NumericalFailure::VolumeExtinctionNonFinite, "non-finite volume extinction");
    add(NumericalFailure::VolumeExtinctionBounds, "volume extinction outside conservative bounds");
    add(NumericalFailure::VolumeResidualBounds, "volume residual outside conservative bounds");
    add(NumericalFailure::VolumeWeightNonFinite, "non-finite volume tracking weight or source integral");
    add(NumericalFailure::VolumeProposal, "invalid volume sampling proposal");
    add(NumericalFailure::VolumePhaseSupport, "volume scattering event has no phase support");
    if (!volume_reason && (status & volume_failure_flag)) {
        if (!result.empty()) result += "; ";
        result += "volume tracking failure";
    }
    if (result.empty()) result = "unknown numerical failure";
    return result;
}
} // namespace sowilo
