#pragma once
#include "transport/ratio_tracking.hpp"
#include "transport/residual_ratio_tracking.hpp"

namespace sowilo::dsl::volume {
inline Float3 transmittance(const VolumeResources &volumes, V3 origin, V3 direction, F limit, UInt seed,
                            Var<std::uint32_t> &invalid, UInt medium = UInt{0u}, TransmittanceMethod method = {},
                            const TransmittanceOptions &options = {}, const SpectralContext *spectral = nullptr) {
    if (spectral && !volumes.spectral_spatial()) {
        // Constant homogeneous extinction needs no tracking candidates for any method.
        Walker walker(volumes, origin, direction, limit, medium, false, options.statistics, QueryRole::Extinction,
                      spectral);
        Var<float> t = 0.f, tr = 1.f;
        while_([&] { return (t.load() < limit) & (invalid.load() == 0u) & (tr.load() > 0.f); },
               [&] {
                   const auto segment = walker.interval(t.load(), limit);
                   const auto end = segment.end.load();
                   check_interval(t.load(), end, invalid);
                   const auto extinction = extract<0>(segment.homogeneous_extinction.load());
                   check_tracking_rate(extinction, invalid);
                   if_(invalid.load() != 0u, [&] { break_(); });
                   tr.store(tr.load() * exp(-extinction * (end - t.load())));
                   t.store(end);
               });
        const auto value = splat(tr.load());
        check_tracking_weight(value, invalid);
        return value;
    }
    const auto estimator = method.kind();
    if (estimator == TransmittanceKind::ResidualRatio)
        return residual_ratio_transmittance(volumes, origin, direction, limit, seed, invalid, medium, options, 1.f,
                                            spectral);
    return detail::tracking_transmittance(volumes, origin, direction, limit, seed, invalid, medium, estimator, options,
                                          spectral);
}
} // namespace sowilo::dsl::volume
