#pragma once
#include "core/shader.hpp"
#include "scene/query/region_geometry.hpp"
#include "scene/query/ray_query_types.hpp"
#include "scene/volume_resources.hpp"
#include <stdexcept>

namespace sowilo::dsl::volume {
inline const RuntimeVolumes &require_runtime_volumes(const VolumeResources &volumes) {
    if (!volumes.runtime) throw std::invalid_argument("production volume queries require compact runtime tables");
    return *volumes.runtime;
}

// Query role is fixed while recording a cursor. Extinction-only cursors do
// not prepare scattering proposals or inspect albedo/phase/source properties.
enum class QueryRole { Extinction, Transport };

// Immutable geometry and placement policy for one physical ray. Cursors and
// prepared events own independent RuntimeRayQueryState objects; sharing this
// descriptor never shares caches or numerical failure state.
class MediumRayQuery {
    const VolumeTables &tables_;
    const VolumeAggregateResources &aggregate_;
    Float3 origin_, direction_;
    Float limit_;
    UInt medium_;
    bool include_emission_, point_query_{};
    Var<bool> geometry_failed_ = false;

  public:
    MediumRayQuery(const VolumeResources &volumes, Float3 origin, Float3 direction, Float limit, UInt medium = UInt{0u},
                   bool emission = false)
        : MediumRayQuery(require_runtime_volumes(volumes).tables, require_runtime_volumes(volumes).aggregate, origin,
                         direction, limit, medium, emission) {}
    MediumRayQuery(const VolumeTables &tables, const VolumeAggregateResources &aggregate, Float3 o, Float3 d,
                   Float limit, UInt medium = UInt{0u}, bool emission = false)
        : tables_(tables), aggregate_(aggregate), origin_(o), direction_(d), limit_(limit), medium_(medium),
          include_emission_(emission) {
        SOWILO_NUMERICAL_FAILURE_IF(geometry_failed_, any(!finite3(o), !finite3(d), !isfinite(limit), limit < 0.f));
    }
    MediumRayQuery(const VolumeTables &tables, const VolumeAggregateResources &aggregate, Float3 position,
                   UInt medium = UInt{0u}, bool emission = false)
        : tables_(tables), aggregate_(aggregate), origin_(position), direction_(runes::float3{}), limit_(0.f),
          medium_(medium), include_emission_(emission), point_query_(true) {
        SOWILO_NUMERICAL_FAILURE_IF(geometry_failed_, !finite3(position));
    }
    const VolumeTables &tables() const { return tables_; }
    const VolumeAggregateResources &aggregate() const { return aggregate_; }
    const Float3 &origin() const { return origin_; }
    const Float3 &direction() const { return direction_; }
    const Float &limit() const { return limit_; }
    const UInt &medium() const { return medium_; }
    bool includes_emission() const { return include_emission_; }
    bool is_point_query() const { return point_query_; }
    Bool geometry_failed() const { return geometry_failed_; }
    ScatteringSupport scattering_support() const {
        ScatteringSupport result;
        result.begin = limit_;
        Var failed = def(geometry_failed_);
        $if (!failed) {
            visit_runtime_aggregate_window(
                aggregate_, origin_, direction_, Float{0.f}, limit_, medium_, false, [&](UInt id, Float, Float) {
                    RuntimeRayRegionGeometry ray(TableRegion{tables_, id}, origin_, direction_, limit_, medium_,
                                                 point_query_);
                    failed = any(failed, ray.geometry_failed);
                    $if (all(!failed, ray.intersects, ray.region.has(volume_table::ScatteringSupport))) {
                        result.valid = true;
                        result.begin = minimum(result.begin, ray.enter);
                        result.end = maximum(result.end, ray.exit);
                    };
                });
        };
        $if (!result.valid) {
            result.begin = 0.f;
        };
        $if (failed) {
            result.begin = runtime_geometry_nan();
            result.end = runtime_geometry_nan();
        };
        return result;
    }
};

} // namespace sowilo::dsl::volume
