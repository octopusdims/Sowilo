#pragma once
#include "core/shader.hpp"
#include "scene/query/ray_query_state.hpp"
#include "scene/query/spectral_medium.hpp"
#include "medium/material_runtime.hpp"
#include "scene/query_statistics.hpp"
#include "phasefunction/distribution.hpp"
#include "core/pdf.hpp"

namespace sowilo::dsl::volume {
// Prepared only at a real scattering point. Physical RGB weights and scalar
// proposal masses use the same complete region set and local phase closures.
class PreparedScatteringEvent {
    static constexpr unsigned region_capacity = volume_table::logical_region_limit;
    MediumRayQuery query_;
    // This event alone owns traversal scratch for its immutable RayPoint.
    // Repeated overflow visits reuse the active-set state, never another
    // event's cursor or a cache hidden behind the geometric descriptor.
    RuntimeRayQueryState state_;
    RayPoint point_;
    UInt medium_;
    QueryStatistics *statistics_;
    const SpectralContext *spectral_;
    bool may_overflow_, prepare_moment_;
    runes::PrivateArray<runes::float3> scattering_;
    runes::PrivateArray<float> g_, lobe_weight_, mass_;
    runes::PrivateArray<std::uint32_t> kind_;
    Var<std::uint32_t> region_count_ = 0u, lobe_count_ = 0u;
    Var<bool> overflow_ = false, moment_valid_ = true;
    Var<bool> geometry_failed_ = false;
    Var<runes::float3> total_ = runes::float3{};
    Var<float> scale_ = 0.f, proposal_total_ = 0.f, axial_moment_ = 0.f;

    template <class Visitor> Bool visit_physical(Visitor &&visitor) {
        if (statistics_) statistics_->extinction_queries += 1u;
        state_.for_each_active(point_.distance, [&](const RuntimeRayRegionGeometry &geometry) {
            $if (geometry.region.has(volume_table::ScatteringSupport)) {
                const auto local = geometry.origin + geometry.direction * point_.distance;
                const auto coefficient = [&]() -> Float3 {
                    if (!spectral_)
                        return runtime_scattering(geometry.region, local, runtime_density(geometry.region, local));
                    if (query_.tables().recording.spectral_spatial)
                        return Float3{spatial_spectral_medium_sample(query_.tables(), geometry.region, *spectral_,
                                                                     local, runtime_density(geometry.region, local),
                                                                     true)
                                          .scattering};
                    return Float3{
                        spectral_medium_sample(query_.tables(), geometry.region, *spectral_, true).scattering};
                }();
                const auto &recording = query_.tables().recording;
                const bool constant_fields = spectral_ && recording.spectral_spatial && recording.max_field_nodes == 0u;
                $if (maximum_component(coefficient) > 0.f) {
                    visitor(coefficient, runtime_phase(geometry.region, local, constant_fields));
                };
            };
        });
        SOWILO_NUMERICAL_FAILURE_IF(geometry_failed_, state_.geometry_failed());
        return geometry_failed_;
    }
    Float proposal_mass(Float3 coefficient, Float weight) const {
        Var result = 0.f;
        $if (scale_ > 0.f) {
            result = (maximum_component(coefficient) / scale_) * weight;
        };
        return result;
    }
    template <class Visitor> Bool visit_prepared(Visitor &&visitor) {
        Var failed = def(geometry_failed_);
        auto cached = [&] {
            $for (i, lobe_count_) {
                const auto kind = kind_.read(i);
                visitor(scattering_.read(i), PhaseClosure{kind, g_.read(i)}, lobe_weight_.read(i), mass_.read(i));
            };
        };
        if (!may_overflow_) {
            cached();
            return failed;
        }
        $if (overflow_) {
            const auto traversal_failed = visit_physical([&](Float3 coefficient, const PhaseParameters &p) {
                const auto normalized = safe_divide(coefficient, total_);
                for_each_phase_lobe(p, [&](const PhaseClosure &closure, Float weight) {
                    visitor(normalized, closure, weight, proposal_mass(coefficient, weight));
                });
            });
            failed = any(failed, traversal_failed);
        } $else {
            cached();
        };
        return failed;
    }
    void add_proposal(const PhaseClosure &closure, Float mass) {
        proposal_total_ += mass;
        if (prepare_moment_) {
            // Built-in closures are rotationally symmetric; keep their axial
            // moment internally, expose the direction vector at the boundary.
            const auto moment = phase_first_moment(closure, Float3{runes::float3{0, 0, 1}});
            moment_valid_ = all(moment_valid_, any(mass == 0.f, moment.valid));
            axial_moment_ += mass * moment.direction.z;
        }
    }
    void prepare() {
        const auto failed = visit_physical([&](Float3 coefficient, const PhaseParameters &p) {
            total_ += coefficient;
            scale_ = maximum(scale_, maximum_component(coefficient));
            const auto fits = region_count_ < region_capacity;
            $if (!fits) {
                overflow_ = true;
            };
            for_each_phase_lobe(p, [&](const PhaseClosure &closure, Float weight) {
                $if (fits) {
                    scattering_.write(lobe_count_, coefficient);
                    g_.write(lobe_count_, closure.g);
                    kind_.write(lobe_count_, closure.kind);
                    lobe_weight_.write(lobe_count_, weight);
                    lobe_count_ += 1u;
                };
            });
            region_count_ += 1u;
        });
        SOWILO_NUMERICAL_FAILURE_IF(geometry_failed_, failed);
        auto cached = [&] {
            $for (i, lobe_count_) {
                const auto coefficient = scattering_.read(i);
                const auto mass = proposal_mass(coefficient, lobe_weight_.read(i));
                scattering_.write(i, safe_divide(coefficient, total_));
                mass_.write(i, mass);
                const auto kind = kind_.read(i);
                add_proposal(PhaseClosure{kind, g_.read(i)}, mass);
            };
        };
        if (may_overflow_)
            $if (overflow_) {
                const auto failed = visit_prepared(
                    [&](Float3, const PhaseClosure &closure, Float, Float mass) { add_proposal(closure, mass); });
                SOWILO_NUMERICAL_FAILURE_IF(geometry_failed_, failed);
            } $else {
                cached();
            };
        else
            cached();
    }
    PreparedScatteringEvent(const VolumeTables &tables, MediumRayQuery query, RayPoint point, UInt medium,
                            QueryStatistics *statistics, bool moment, const SpectralContext *spectral)
        : query_(std::move(query)), state_(query_, QueryRole::Transport, false), point_(point), medium_(medium),
          statistics_(statistics), spectral_(spectral), may_overflow_(tables.recording.may_overflow_region_cache),
          prepare_moment_(moment), scattering_(2u * runtime_storage_capacity(tables.recording.region_count)),
          g_(2u * runtime_storage_capacity(tables.recording.region_count)),
          lobe_weight_(2u * runtime_storage_capacity(tables.recording.region_count)),
          mass_(2u * runtime_storage_capacity(tables.recording.region_count)),
          kind_(2u * runtime_storage_capacity(tables.recording.region_count)) {
        prepare();
    }

  public:
    // The owned state borrows this object's query. Moving or copying an event
    // would either invalidate that relationship or share mutable device state.
    PreparedScatteringEvent(const PreparedScatteringEvent &) = delete;
    PreparedScatteringEvent &operator=(const PreparedScatteringEvent &) = delete;
    PreparedScatteringEvent(PreparedScatteringEvent &&) = delete;
    PreparedScatteringEvent &operator=(PreparedScatteringEvent &&) = delete;
    PreparedScatteringEvent(const VolumeTables &tables, const VolumeAggregateResources &aggregate,
                            const RayPoint &point, UInt medium = UInt{0u}, QueryStatistics *statistics = nullptr,
                            bool moment = false, const SpectralContext *spectral = nullptr)
        : PreparedScatteringEvent(tables,
                                  MediumRayQuery{tables, aggregate, point.origin, point.direction, point.limit, medium},
                                  point, medium, statistics, moment, spectral) {}
    PreparedScatteringEvent(const VolumeTables &tables, const VolumeAggregateResources &aggregate, Float3 position,
                            UInt medium = UInt{0u}, QueryStatistics *statistics = nullptr, bool moment = false,
                            const SpectralContext *spectral = nullptr)
        : PreparedScatteringEvent(tables, MediumRayQuery{tables, aggregate, position, medium},
                                  RayPoint{position, Float3{runes::float3{}}, Float{0.f}, Float{0.f}}, medium,
                                  statistics, moment, spectral) {}
    const RayPoint &point() const { return point_; }
    UInt medium() const { return medium_; }
    struct Evaluation {
        Float3 value;
        Pdf pdf;
    };
    Bool geometry_failed() const { return geometry_failed_; }
    Bool overflowed() const { return overflow_; }
    UInt cached_regions() const {
        Var result = def(region_count_);
        $if (result > region_capacity) {
            result = region_capacity;
        };
        return result;
    }
    Float3 scattering_coefficient() const {
        Var result = def(total_);
        $if (geometry_failed()) {
            result = runtime_geometry_nan3();
        };
        return result;
    }
    PhaseFirstMoment proposal_first_moment(Float3 incoming) const {
        Var mean = 0.f;
        if (prepare_moment_)
            $if (proposal_total_ > 0.f) {
                mean = axial_moment_ / proposal_total_;
            };
        return {incoming * mean, all(Bool{prepare_moment_}, proposal_total_ > 0.f, moment_valid_, !geometry_failed())};
    }
    Evaluation evaluate(Float3 incoming, Float3 outgoing) {
        Var value = runes::float3{};
        Var density = 0.f, pdf = 0.f;
        const auto failed =
            visit_prepared([&](Float3 scattering, const PhaseClosure &closure, Float weight, Float mass) {
                const auto angular = evaluate_phase(closure, incoming, outgoing);
                value += scattering * angular * weight;
                density += mass * angular;
            });
        $if (proposal_total_ > 0.f) {
            pdf = density / proposal_total_;
        };
        $if (failed) {
            value = runtime_geometry_nan3();
            pdf = runtime_geometry_nan();
        };
        return {value, solid_angle_pdf(pdf)};
    }
    Float3 sample(Float3 incoming, Float component, Float u, Float v) {
        Var selection = component * proposal_total_, g = 0.f;
        Var kind = unsigned(PhaseKind::Hg);
        Var chosen = false;
        const auto failed = visit_prepared([&](Float3, const PhaseClosure &closure, Float, Float mass) {
            $if (all(!chosen, mass > 0.f)) {
                g = closure.g;
                kind = closure.kind;
                $if (selection < mass) {
                    chosen = true;
                };
                selection -= mass;
            };
        });
        Var result = sample_phase(PhaseClosure{kind, g}, incoming, u, v);
        $if (failed) {
            result = runtime_geometry_nan3();
        };
        return result;
    }
};
} // namespace sowilo::dsl::volume
