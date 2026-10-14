#pragma once
#include "volume/query/ray_query_state.hpp"
#include "volume/runtime_material.hpp"
#include "volume/tracking_options.hpp"
#include "volume/phase_closure.hpp"
#include "sampling/pdf.hpp"

namespace sowilo::gpu::volume {
// Prepared only at a real scattering point. Physical RGB weights and scalar
// proposal masses use the same complete region set and local phase closures.
class PreparedScatteringEvent {
    static constexpr unsigned region_capacity = volume_table::logical_region_limit;
    RuntimeMediumRayQuery query_;
    // This event alone owns traversal scratch for its immutable RayPoint.
    // Repeated overflow visits reuse the active-set state, never another
    // event's cursor or a cache hidden behind the geometric descriptor.
    RuntimeRayQueryState state_;
    RayPoint point_;
    UInt medium_;
    TrackingStatistics *statistics_;
    bool dual_hg_, rayleigh_, may_overflow_, prepare_moment_;
    RuntimePrivateArray<runes::float3> scattering_;
    RuntimePrivateArray<float> g_, lobe_weight_, mass_;
    std::unique_ptr<RuntimePrivateArray<std::uint32_t>> kind_;
    Var<std::uint32_t> region_count_ = 0u, lobe_count_ = 0u;
    Var<bool> overflow_ = false, moment_valid_ = true;
    Var<bool> geometry_failed_ = false;
    Var<runes::float3> total_ = runes::float3{};
    Var<float> scale_ = 0.f, proposal_total_ = 0.f, axial_moment_ = 0.f;

    template <class Visitor> Bool visit_physical(Visitor &&visitor) {
        if (statistics_) statistics_->extinction_queries.store(statistics_->extinction_queries.load() + 1u);
        state_.for_each_active(point_.distance, [&](const RuntimeRayRegionGeometry &geometry) {
            if_(geometry.region.has(volume_table::ScatteringSupport), [&] {
                const auto local = geometry.origin + scale(geometry.direction, point_.distance);
                const auto coefficient =
                    runtime_scattering(geometry.region, local, runtime_density(geometry.region, local));
                if_(maximum_component(coefficient) > 0.f,
                    [&] { visitor(coefficient, runtime_phase(geometry.region, local)); });
            });
        });
        SOWILO_NUMERICAL_FAILURE_IF(geometry_failed_, state_.geometry_failed());
        return geometry_failed_.load();
    }
    template <class Visitor> void lobes(const RuntimePhase &p, Visitor &&visitor) const {
        auto single = [&] { visitor(PhaseClosure{p.kind, p.g1}, Float{1.f}); };
        if (dual_hg_)
            if_else(
                p.kind == unsigned(PhaseKind::DualHg),
                [&] {
                    visitor(PhaseClosure{UInt{unsigned(PhaseKind::Hg)}, p.g1}, p.weight);
                    visitor(PhaseClosure{UInt{unsigned(PhaseKind::Hg)}, p.g2}, 1.f - p.weight);
                },
                single);
        else
            single();
    }
    Float proposal_mass(V3 coefficient, F weight) const {
        Var<float> result = 0.f;
        if_(scale_.load() > 0.f, [&] { result.store((maximum_component(coefficient) / scale_.load()) * weight); });
        return result.load();
    }
    template <class Visitor> Bool visit_prepared(Visitor &&visitor) {
        Var<bool> failed = geometry_failed_.load();
        auto cached = [&] {
            for_(lobe_count_.load(), [&](UInt i) {
                const auto kind = kind_ ? kind_->read(i) : UInt{unsigned(PhaseKind::Hg)};
                visitor(scattering_.read(i), PhaseClosure{kind, g_.read(i)}, lobe_weight_.read(i), mass_.read(i));
            });
        };
        if (!may_overflow_) {
            cached();
            return failed.load();
        }
        if_else(
            overflow_.load(),
            [&] {
                const auto traversal_failed = visit_physical([&](V3 coefficient, const RuntimePhase &p) {
                    const auto normalized = safe_divide(coefficient, total_.load());
                    lobes(p, [&](const PhaseClosure &closure, F weight) {
                        visitor(normalized, closure, weight, proposal_mass(coefficient, weight));
                    });
                });
                failed.store(failed.load() | traversal_failed);
            },
            cached);
        return failed.load();
    }
    void add_proposal(const PhaseClosure &closure, F mass) {
        proposal_total_.store(proposal_total_.load() + mass);
        if (prepare_moment_) {
            // Built-in closures are rotationally symmetric; keep their axial
            // moment internally, expose the direction vector at the boundary.
            const auto moment = phase_first_moment(closure, Float3{runes::float3{0, 0, 1}}, rayleigh_);
            moment_valid_.store(moment_valid_.load() & ((mass == 0.f) | moment.valid));
            axial_moment_.store(axial_moment_.load() + mass * extract<2>(moment.direction));
        }
    }
    void prepare() {
        const auto failed = visit_physical([&](V3 coefficient, const RuntimePhase &p) {
            total_.store(total_.load() + coefficient);
            scale_.store(maximum(scale_.load(), maximum_component(coefficient)));
            const auto fits = region_count_.load() < region_capacity;
            if_(!fits, [&] { overflow_.store(true); });
            lobes(p, [&](const PhaseClosure &closure, F weight) {
                if_(fits, [&] {
                    scattering_.write(lobe_count_.load(), coefficient);
                    g_.write(lobe_count_.load(), closure.g);
                    if (kind_) kind_->write(lobe_count_.load(), closure.kind);
                    lobe_weight_.write(lobe_count_.load(), weight);
                    lobe_count_.store(lobe_count_.load() + 1u);
                });
            });
            region_count_.store(region_count_.load() + 1u);
        });
        SOWILO_NUMERICAL_FAILURE_IF(geometry_failed_, failed);
        auto cached = [&] {
            for_(lobe_count_.load(), [&](UInt i) {
                const auto coefficient = scattering_.read(i);
                const auto mass = proposal_mass(coefficient, lobe_weight_.read(i));
                scattering_.write(i, safe_divide(coefficient, total_.load()));
                mass_.write(i, mass);
                const auto kind = kind_ ? kind_->read(i) : UInt{unsigned(PhaseKind::Hg)};
                add_proposal(PhaseClosure{kind, g_.read(i)}, mass);
            });
        };
        if (may_overflow_)
            if_else(
                overflow_.load(),
                [&] {
                    const auto failed = visit_prepared(
                        [&](V3, const PhaseClosure &closure, F, F mass) { add_proposal(closure, mass); });
                    SOWILO_NUMERICAL_FAILURE_IF(geometry_failed_, failed);
                },
                cached);
        else
            cached();
    }
    PreparedScatteringEvent(const GpuVolumeTables &tables, RuntimeMediumRayQuery query, RayPoint point, U medium,
                            TrackingStatistics *statistics, bool moment)
        : query_(std::move(query)), state_(query_, QueryRole::Transport, false), point_(point), medium_(medium),
          statistics_(statistics), dual_hg_(tables.recording.dual_hg), rayleigh_(tables.recording.rayleigh),
          may_overflow_(tables.recording.may_overflow_region_cache), prepare_moment_(moment),
          scattering_(2u * runtime_region_storage_capacity(tables.recording.region_count)),
          g_(2u * runtime_region_storage_capacity(tables.recording.region_count)),
          lobe_weight_(2u * runtime_region_storage_capacity(tables.recording.region_count)),
          mass_(2u * runtime_region_storage_capacity(tables.recording.region_count)) {
        if (rayleigh_)
            kind_ = std::make_unique<RuntimePrivateArray<std::uint32_t>>(
                2u * runtime_region_storage_capacity(tables.recording.region_count));
        prepare();
    }

  public:
    // The owned state borrows this object's query. Moving or copying an event
    // would either invalidate that relationship or share mutable device state.
    PreparedScatteringEvent(const PreparedScatteringEvent &) = delete;
    PreparedScatteringEvent &operator=(const PreparedScatteringEvent &) = delete;
    PreparedScatteringEvent(PreparedScatteringEvent &&) = delete;
    PreparedScatteringEvent &operator=(PreparedScatteringEvent &&) = delete;
    PreparedScatteringEvent(const GpuVolumeTables &tables, const GpuVolumeAggregate &aggregate, const RayPoint &point,
                            U medium = UInt{0u}, TrackingStatistics *statistics = nullptr, bool moment = false)
        : PreparedScatteringEvent(
              tables, RuntimeMediumRayQuery{tables, aggregate, point.origin, point.direction, point.limit, medium},
              point, medium, statistics, moment) {}
    PreparedScatteringEvent(const GpuVolumeTables &tables, const GpuVolumeAggregate &aggregate, V3 position,
                            U medium = UInt{0u}, TrackingStatistics *statistics = nullptr, bool moment = false)
        : PreparedScatteringEvent(tables, RuntimeMediumRayQuery{tables, aggregate, position, medium},
                                  RayPoint{position, Float3{runes::float3{}}, Float{0.f}, Float{0.f}}, medium,
                                  statistics, moment) {}
    const RayPoint &point() const { return point_; }
    UInt medium() const { return medium_; }
    struct Evaluation {
        Float3 value;
        Pdf pdf;
    };
    Bool geometry_failed() const { return geometry_failed_.load(); }
    Bool overflowed() const { return overflow_.load(); }
    UInt cached_regions() const {
        Var<std::uint32_t> result = region_count_.load();
        if_(result.load() > region_capacity, [&] { result.store(region_capacity); });
        return result.load();
    }
    Float3 scattering_coefficient() const {
        Var<runes::float3> result = total_.load();
        if_(geometry_failed(), [&] { result.store(runtime_geometry_nan3()); });
        return result.load();
    }
    PhaseFirstMoment proposal_first_moment(V3 incoming) const {
        Var<float> mean = 0.f;
        if (prepare_moment_)
            if_(proposal_total_.load() > 0.f, [&] { mean.store(axial_moment_.load() / proposal_total_.load()); });
        return {scale(incoming, mean.load()),
                Bool{prepare_moment_} & (proposal_total_.load() > 0.f) & moment_valid_.load() & !geometry_failed()};
    }
    Evaluation evaluate(V3 incoming, V3 outgoing) {
        Var<runes::float3> value = runes::float3{};
        Var<float> density = 0.f, pdf = 0.f;
        const auto failed = visit_prepared([&](V3 scattering, const PhaseClosure &closure, F weight, F mass) {
            const auto angular = evaluate_phase(closure, incoming, outgoing, rayleigh_);
            value.store(value.load() + scale(scale(scattering, angular), weight));
            density.store(density.load() + mass * angular);
        });
        if_(proposal_total_.load() > 0.f, [&] { pdf.store(density.load() / proposal_total_.load()); });
        if_(failed, [&] {
            value.store(runtime_geometry_nan3());
            pdf.store(runtime_geometry_nan());
        });
        return {value.load(), solid_angle_pdf(pdf.load())};
    }
    Float3 sample(V3 incoming, F component, F u, F v) {
        Var<float> selection = component * proposal_total_.load(), g = 0.f;
        Var<std::uint32_t> kind = unsigned(PhaseKind::Hg);
        Var<bool> chosen = false;
        const auto failed = visit_prepared([&](V3, const PhaseClosure &closure, F, F mass) {
            if_(!chosen.load() & (mass > 0.f), [&] {
                g.store(closure.g);
                kind.store(closure.kind);
                if_(selection.load() < mass, [&] { chosen.store(true); });
                selection.store(selection.load() - mass);
            });
        });
        Var<runes::float3> result = sample_phase(PhaseClosure{kind.load(), g.load()}, incoming, u, v, rayleigh_);
        if_(failed, [&] { result.store(runtime_geometry_nan3()); });
        return result.load();
    }
};
} // namespace sowilo::gpu::volume
