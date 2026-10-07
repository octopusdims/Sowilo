#pragma once
#include "volume/fluence.hpp"
#include "volume/direction_guide_sampling.hpp"

namespace sowilo::gpu::volume {
// A positive proposal for functional distance resampling. Cache lookup changes
// only the proposal; physical scattering, source and transmittance stay exact.
class GuidedFluence {
    const VolumeFluence &fallback_;
    DirectionGuide guide_;
    bool requested_;

  public:
    GuidedFluence(const VolumeFluence &fallback, const GpuDirectionGuide &guide, bool requested)
        : fallback_(fallback), guide_(guide), requested_(requested) {}
    Float at(V3 position) const {
        if (!requested_) return fallback_.at(position);
        Var<float> result = 0.f;
        const auto cell = guide_.lookup(position);
        if_else(
            cell.valid.load() & !cell.failed.load(), [&] { result.store(cell.fluence.load()); },
            [&] {
                result.store(fallback_.at(position));
                if_(!isfinite(result.load()) | (result.load() <= 0.f), [&] { result.store(1.f); });
            });
        return result.load();
    }
};
} // namespace sowilo::gpu::volume
