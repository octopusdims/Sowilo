#pragma once
#include "reference/density_sampling.hpp"
#include "volume/ray_query_types.hpp"
#include <algorithm>
#include <memory>
#include <vector>

namespace sowilo::gpu::volume::reference {
// Frozen descriptor-based reference adapter; production uses runtime tables.
// Immutable geometry for one complete physical ray segment. It contains no
// density accessor or control-cell cache, so independent traversal cursors may
// safely visit the segment in different orders. GPU volumes must outlive it.
class MediumRayQuery {
    std::vector<std::unique_ptr<const RayRegionGeometry>> rays_;
    Float3 origin_, direction_;
    Float limit_;
    bool include_emission_, trilinear_;

  public:
    MediumRayQuery(const LegacyGpuVolumes &volumes, V3 o, V3 d, F limit, UInt medium = UInt{0u}, bool emission = false)
        : origin_(o), direction_(d), limit_(limit), include_emission_(emission), trilinear_(volumes.trilinear) {
        for (const auto &v : volumes.regions) {
            const auto extinction = volume_extinction(v);
            // Keep the legacy resource selection and region order. An emitting
            // continuation freezes this choice before any real collision.
            if (!emission && std::max({extinction.x, extinction.y, extinction.z}) == 0.f) continue;
            rays_.push_back(std::make_unique<const RayRegionGeometry>(v, o, d, limit, medium));
        }
    }
    const auto &regions() const { return rays_; }
    const Float3 &origin() const { return origin_; }
    const Float3 &direction() const { return direction_; }
    const Float &limit() const { return limit_; }
    bool includes_emission() const { return include_emission_; }
    bool trilinear() const { return trilinear_; }

    // Conservative hull of every region that may scatter, clipped to the full
    // physical segment and active boundary medium. Gaps deliberately remain in
    // the hull; a distance proposal there simply has zero physical contribution.
    ScatteringSupport scattering_support() const {
        ScatteringSupport result;
        result.begin.store(limit_);
        for (const auto &ray : rays_) {
            const auto &v = *ray->region;
            if (!volume_has_scattering(v) || (v.grid && v.density_scale == 0.f))
                continue;
            if_(ray->intersects.load(), [&] {
                result.valid.store(true);
                result.begin.store(minimum(result.begin.load(), ray->enter.load()));
                result.end.store(maximum(result.end.load(), ray->exit.load()));
            });
        }
        if_(!result.valid.load(), [&] { result.begin.store(0.f); });
        return result;
    }
};
} // namespace sowilo::gpu::volume::reference
