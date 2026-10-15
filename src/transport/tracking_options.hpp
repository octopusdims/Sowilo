#pragma once
#include "scene/query_statistics.hpp"
#include "scene/render_settings.hpp"
#include <stdexcept>

namespace sowilo::gpu::volume {
enum class ResidualControl { Paper, Minimum, Average };
class TransmittanceMethod {
    TransmittanceKind kind_;

  public:
    TransmittanceMethod(TransmittanceKind kind = TransmittanceKind::ResidualRatio) : kind_(kind) {
        if (kind != TransmittanceKind::Delta && kind != TransmittanceKind::Ratio &&
            kind != TransmittanceKind::ResidualRatio)
            throw std::invalid_argument("unsupported transmittance estimator");
    }
    TransmittanceKind kind() const { return kind_; }
};
struct TransmittanceOptions {
    ResidualControl control = ResidualControl::Paper;
    bool roulette = true;
    QueryStatistics *statistics = nullptr;
};
} // namespace sowilo::gpu::volume
