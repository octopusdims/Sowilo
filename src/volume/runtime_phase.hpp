#pragma once
#include "volume/runtime_medium_query.hpp"
#include "volume/runtime_material.hpp"
#include "volume/tracking_options.hpp"
#include "volume/phase_function.hpp"
#include "sampling/pdf.hpp"

namespace sowilo::gpu::volume {
// Cache only the local physical scattering mixture. Long rays may intersect
// many regions without increasing this event cache. Overflow switches to the
// same deterministic query traversal and retains every physical component.
class RuntimePhaseMixture {
    static constexpr unsigned region_capacity = 64, lobe_capacity = region_capacity * 2;
    RuntimeMediumRayQuery query_;
    RayPoint point_;
    UInt medium_;
    TrackingStatistics *statistics_;
    bool dual_hg_,may_overflow_,prepare_proposal_moment_;
    RuntimePrivateArray<runes::float3> scattering_;
    RuntimePrivateArray<float> anisotropy_, lobe_weight_, proposal_mass_;
    UInt region_count_ = 0u, lobe_count_ = 0u;
    Bool overflow_ = false;
    Float3 total_ = runes::float3{};
    Float proposal_scale_ = 0.f, proposal_total_ = 0.f;
    Float proposal_moment_ = 0.f;

    template <class Visitor> void visit_regions(Visitor &&visitor) const {
        query_.for_each_active(point_.distance, [&](const RuntimeRayRegionGeometry &geometry) {
            if_(geometry.region.has(volume_table::ScatteringSupport), [&] {
                visitor(geometry.region, geometry.origin + scale(geometry.direction, point_.distance));
            });
        });
    }
    template <class Visitor> void visit_physical(Visitor &&visitor) const {
        if (statistics_) statistics_->extinction_queries += 1u;
        visit_regions([&](const TableRegion &region, V3 local) {
            const auto coefficient = runtime_scattering(region, local, runtime_density(region, local));
            if_(maximum_component(coefficient) > 0.f, [&] {
                const auto properties = runtime_phase(region, local);
                visitor(coefficient, properties);
            });
        });
    }
    Float proposal_mass(V3 coefficient, F weight) const {
        Float result = 0.f;
        if_(proposal_scale_ > 0.f, [&] {
            result = (maximum_component(coefficient) / proposal_scale_) * weight;
        });
        return result;
    }
    template <class Visitor> void visit_prepared_lobes(Visitor &&visitor) const {
        auto cached = [&] {
            for_(lobe_count_, [&](UInt i) {
                visitor(scattering_.read(i), anisotropy_.read(i), lobe_weight_.read(i), proposal_mass_.read(i));
            });
        };
        if (!may_overflow_) { cached(); return; }
        if_else(overflow_, [&] {
            visit_physical([&](V3 coefficient, const RuntimePhase &properties) {
                const auto normalized = safe_divide(coefficient, total_);
                auto lobe = [&](F g, F weight) {
                    visitor(normalized, g, weight, proposal_mass(coefficient, weight));
                };
                if (dual_hg_) if_else(properties.dual, [&] {
                    lobe(properties.g1, properties.weight);
                    lobe(properties.g2, 1.f - properties.weight);
                }, [&] { lobe(properties.g1, Float{1.f}); });
                else lobe(properties.g1, Float{1.f});
            });
        }, cached);
    }
    void prepare() {
        visit_physical([&](V3 coefficient, const RuntimePhase &properties) {
            total_ += coefficient;
            proposal_scale_ = maximum(proposal_scale_, maximum_component(coefficient));
            const Bool fits = region_count_ < region_capacity;
            if_(!fits, [&] { overflow_ = true; });
            auto lobe = [&](F anisotropy, F weight) {
                if_(fits, [&] {
                    // Normalize before applying the lobe weight. Multiplying
                    // two small physical factors here can remove an angular
                    // contribution which is representable after normalization.
                    scattering_.write(lobe_count_, coefficient);
                    anisotropy_.write(lobe_count_, anisotropy);
                    lobe_weight_.write(lobe_count_, weight);
                    lobe_count_ += 1u;
                });
            };
            if (dual_hg_) if_else(properties.dual, [&] {
                lobe(properties.g1, properties.weight);
                lobe(properties.g2, 1.f - properties.weight);
            }, [&] { lobe(properties.g1, Float{1.f}); });
            else lobe(properties.g1, Float{1.f});
            region_count_ += 1u;
        });
        auto cached = [&] {
            for_(lobe_count_, [&](UInt i) {
                const auto coefficient = scattering_.read(i);
                const auto mass = proposal_mass(coefficient, lobe_weight_.read(i));
                scattering_.write(i, safe_divide(coefficient, total_));
                proposal_mass_.write(i, mass);
                proposal_total_ += mass;
                if (prepare_proposal_moment_) proposal_moment_ += mass * anisotropy_.read(i);
            });
        };
        if (may_overflow_)
            if_else(overflow_, [&] {
                // Never normalize a truncated event mixture. The second pass sees
                // every physical region and uses the first pass's complete totals.
                visit_prepared_lobes([&](V3, F g, F, F mass) {
                    proposal_total_ += mass;
                    if (prepare_proposal_moment_) proposal_moment_ += mass * g;
                });
            }, cached);
        else cached();
    }

  public:
    RuntimePhaseMixture(const GpuVolumeTables &tables, const GpuVolumeAggregate &aggregate, const RayPoint &point,
                        UInt medium = UInt{0u}, TrackingStatistics *statistics = nullptr,
                        bool prepare_proposal_moment = false)
        : query_(tables, aggregate, point.origin, point.direction, point.limit, medium), point_(point),
          medium_(medium), statistics_(statistics), dual_hg_(tables.recording.dual_hg),
          may_overflow_(tables.recording.may_overflow_region_cache),prepare_proposal_moment_(prepare_proposal_moment),
          scattering_(2u * runtime_region_storage_capacity(tables.recording.region_count)),
          anisotropy_(2u * runtime_region_storage_capacity(tables.recording.region_count)),
          lobe_weight_(2u * runtime_region_storage_capacity(tables.recording.region_count)),
          proposal_mass_(2u * runtime_region_storage_capacity(tables.recording.region_count)) {
        prepare();
    }
    RuntimePhaseMixture(const GpuVolumeTables &tables, const GpuVolumeAggregate &aggregate, V3 position,
                        UInt medium = UInt{0u}, TrackingStatistics *statistics = nullptr,
                        bool prepare_proposal_moment = false)
        : query_(tables, aggregate, position, medium),
          point_{Float3{position}, Float3{runes::float3{}}, Float{0.f}, Float{0.f}},
          medium_(medium), statistics_(statistics), dual_hg_(tables.recording.dual_hg),
          may_overflow_(tables.recording.may_overflow_region_cache),prepare_proposal_moment_(prepare_proposal_moment),
          scattering_(2u * runtime_region_storage_capacity(tables.recording.region_count)),
          anisotropy_(2u * runtime_region_storage_capacity(tables.recording.region_count)),
          lobe_weight_(2u * runtime_region_storage_capacity(tables.recording.region_count)),
          proposal_mass_(2u * runtime_region_storage_capacity(tables.recording.region_count)) {
        prepare();
    }
    struct Evaluation { Float3 value; Pdf pdf; };
    Float3 scattering_coefficient() const {
        Float3 result=total_;
        if_(query_.geometry_failed(),[&]{result=runtime_geometry_nan3();});
        return result;
    }
    Bool geometry_failed() const { return query_.geometry_failed(); }
    Float proposal_first_moment() const {
        Float result=0.f;
        if (prepare_proposal_moment_) if_(proposal_total_>0.f,[&]{result=proposal_moment_/proposal_total_;});
        if_(query_.geometry_failed(),[&]{result=runtime_geometry_nan();});
        return result;
    }
    Bool overflowed() const { return overflow_; }
    UInt cached_regions() const {
        UInt result = region_count_;
        if_(result > region_capacity, [&] { result = region_capacity; });
        return result;
    }
    Evaluation evaluate(V3 incoming, V3 outgoing) const {
        Float3 value = runes::float3{};
        Float density = 0.f;
        visit_prepared_lobes([&](V3 scattering, F anisotropy, F weight, F mass) {
            const auto angular = phase(incoming, outgoing, anisotropy);
            // Normalized coefficients are at most one. Apply the finite HG
            // peak before a tiny lobe weight, preserving dilute/HDR mixtures
            // without overflowing an unnormalized physical coefficient.
            value += scale(scale(scattering, angular), weight);
            density += mass * angular;
        });
        Float pdf = 0.f;
        if_(proposal_total_ > 0.f, [&] { pdf = density / proposal_total_; });
        if_(query_.geometry_failed(),[&]{value=runtime_geometry_nan3();pdf=runtime_geometry_nan();});
        return {value, solid_angle_pdf(pdf)};
    }
    Float3 sample(V3 incoming, F component, F u, F v) const {
        Float selection = component * proposal_total_, anisotropy = 0.f;
        Bool chosen = false;
        visit_prepared_lobes([&](V3, F g, F, F mass) {
            if_(!chosen & (mass > 0.f), [&] {
                // Keep the last positive lobe if rounding reaches the CDF end.
                anisotropy = g;
                if_(selection < mass, [&] { chosen = true; });
                selection -= mass;
            });
        });
        Float3 result=sample_phase(incoming, anisotropy, u, v);
        if_(query_.geometry_failed(),[&]{result=runtime_geometry_nan3();});
        return result;
    }
};
} // namespace sowilo::gpu::volume
