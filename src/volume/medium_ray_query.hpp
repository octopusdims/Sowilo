#pragma once
#include "volume/density_sampling.hpp"
#include "volume/runtime_medium_query.hpp"
#include <algorithm>
#include <memory>
#include <vector>

namespace sowilo::gpu::volume {
// Immutable geometry for one complete physical ray segment. It contains no
// density accessor or control-cell cache, so independent traversal cursors may
// safely visit the segment in different orders. GPU volumes must outlive it.
class MediumRayQuery {
    std::vector<std::unique_ptr<const RayRegionGeometry>> rays_;
    Float3 origin_, direction_;
    Float limit_;
    bool include_emission_, trilinear_;
    std::unique_ptr<const RuntimeMediumRayQuery> runtime_;

  public:
    MediumRayQuery(const GpuVolumes &volumes, V3 o, V3 d, F limit, UInt medium = UInt{0u}, bool emission = false)
        : origin_(o), direction_(d), limit_(limit), include_emission_(emission), trilinear_(volumes.trilinear) {
        if (volumes.runtime) {
            runtime_ = std::make_unique<const RuntimeMediumRayQuery>(volumes.runtime->tables, volumes.runtime->aggregate,
                                                                    o, d, limit, medium, emission, trilinear_);
            return;
        }
        for (const auto &v : volumes.regions) {
            const auto extinction = volume_extinction(v);
            // Keep the legacy resource selection and region order. An emitting
            // continuation freezes this choice before any real collision.
            if (!emission && std::max({extinction.x, extinction.y, extinction.z}) == 0.f) continue;
            rays_.push_back(std::make_unique<const RayRegionGeometry>(v, o, d, limit, medium));
        }
    }
    const auto &regions() const { return rays_; }
    const RuntimeMediumRayQuery *runtime() const { return runtime_.get(); }
    const Float3 &origin() const { return origin_; }
    const Float3 &direction() const { return direction_; }
    const Float &limit() const { return limit_; }
    bool includes_emission() const { return include_emission_; }
    bool trilinear() const { return trilinear_; }

    // Conservative hull of every region that may scatter, clipped to the full
    // physical segment and active boundary medium. Gaps deliberately remain in
    // the hull; a distance proposal there simply has zero physical contribution.
    ScatteringSupport scattering_support() const {
        if (runtime_) return runtime_->scattering_support();
        ScatteringSupport result;
        result.begin = limit_;
        for (const auto &ray : rays_) {
            const auto &v = *ray->region;
            if (!volume_has_scattering(v) || (v.grid && v.density_scale == 0.f))
                continue;
            if_(ray->intersects, [&] {
                result.valid = true;
                result.begin = minimum(result.begin, ray->enter);
                result.end = maximum(result.end, ray->exit);
            });
        }
        if_(!result.valid, [&] { result.begin = 0.f; });
        return result;
    }
};
} // namespace sowilo::gpu::volume
