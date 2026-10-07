#pragma once
#include "volume/phase.hpp"
#include "volume/direction_guide_sampling.hpp"
#include "sampling/pcg.hpp"
#include <limits>
#include <memory>
#include <stdexcept>

namespace sowilo::gpu::volume {
struct GuideDraws {
    Float accept, component, u, v;
};
// A separate counter domain, not a draw from the path/volume/URM samplers.
// Global sample identity makes whole/split batches and URM replay identical.
inline UInt guide_sample_seed(std::uint64_t render_seed, U pixel, U sample, U bounce) {
    Var<std::uint32_t> state =
        sampling::sample_seed(UInt{std::uint32_t(render_seed) ^ 0xd6e8feb9u}, UInt{pixel}, UInt{sample});
    state.store(sampling::pcg_hash(UInt{state.load() ^ UInt{std::uint32_t(render_seed >> 32) ^ 0xa0761d65u}}));
    return sampling::pcg_hash(UInt{state.load() ^ (UInt{bounce} * 0x9e3779b9u)});
}
class GuidedPhaseMixture {
    PhaseMixture physical_;
    DirectionGuide guide_;
    struct Event {
        DirectionGuideCell cell;
        Var<float> inverse_bound = 1.f;
        Var<bool> active = false;
        explicit Event(DirectionGuideCell value) : cell(std::move(value)) {}
    };
    std::unique_ptr<Event> event_;
    void prepare_guide(V3 position) {
        event_ = std::make_unique<Event>(guide_.lookup(position));
        auto &e = *event_;
        const auto coefficient = physical_.scattering_coefficient();
        const auto moment = physical_.proposal_first_moment(Float3{runes::float3{0, 0, 1}});
        e.active.store(e.cell.valid.load() & !e.cell.failed.load() & (maximum_component(coefficient) > 0.f) &
                       (dot3(e.cell.slope.load(), e.cell.slope.load()) > 0.f) & moment.valid);
        if_(e.active.load(),
            [&] { e.inverse_bound.store(1.f / (1.f + sqrt(dot3(e.cell.slope.load(), e.cell.slope.load())))); });
    }
    static Float3 failed_sample() { return splat(Float{std::numeric_limits<float>::quiet_NaN()}); }

  public:
    GuidedPhaseMixture(const GpuVolumes &volumes, const RayPoint &point, const GpuDirectionGuide &guide,
                       const UInt &medium = UInt{0u})
        : physical_(volumes, point, medium, guide.angular_enabled), guide_(guide) {
        // Host bypass: no event storage, lookup, first-moment accumulation or
        // rejection IR is recorded for uniform/black/delta-only angular data.
        if (guide.angular_enabled) prepare_guide(point.origin + scale(point.direction, point.distance));
    }
    GuidedPhaseMixture(const GpuVolumes &volumes, V3 position, const GpuDirectionGuide &guide,
                       const UInt &medium = UInt{0u})
        : physical_(volumes, position, medium, guide.angular_enabled), guide_(guide) {
        if (guide.angular_enabled) prepare_guide(position);
    }
    using Evaluation = PhaseMixture::Evaluation;
    Float3 scattering_coefficient() const { return physical_.scattering_coefficient(); }
    Bool guide_active() const { return event_ ? event_->active.load() : Bool{false}; }
    Evaluation evaluate(V3 incoming, V3 outgoing) {
        if (!event_) return physical_.evaluate(incoming, outgoing);
        const auto physical = physical_.evaluate(incoming, outgoing);
        Var<runes::float3> value = physical.value;
        PdfState pdf{physical.pdf};
        const auto moment = physical_.proposal_first_moment(incoming);
        const auto &e = *event_;
        // A failed physical query retains its value/None PDF. A bad uploaded
        // affine row is reported as a numerical failure, never a positive guide.
        if constexpr (numerical_checks)
            if_(e.cell.valid.load() & e.cell.failed.load(), [&] {
                value.store(failed_sample());
                pdf.store(solid_angle_pdf(Float{0.f}));
            });
        if_(e.active.load() & moment.valid & has_measure(pdf.load(), PdfMeasure::SolidAngle), [&] {
            // K=1: propose p, accept with L/M, else independently draw p.
            // a=Z/M, Z=1+b.dot(E_p[omega]), M=1+|b|.
            // The complete unconditional density is p[(1-a)+L/M].
            // This factor applies to both accepted and fallback directions.
            const auto factor = 1.f + dot3(e.cell.slope.load(), outgoing - moment.direction) * e.inverse_bound.load();
            pdf.store(solid_angle_pdf(pdf.value.load() * factor));
        });
        return {value.load(), pdf.load()};
    }
    Float3 sample_with_draws(V3 incoming, F component, F u, F v, const GuideDraws &draws) {
        if (!event_) return physical_.sample(incoming, component, u, v);
        Var<runes::float3> result = physical_.sample(incoming, component, u, v);
        const auto &e = *event_;
        const auto moment = physical_.proposal_first_moment(incoming);
        if constexpr (numerical_checks)
            if_(e.cell.valid.load() & e.cell.failed.load(), [&] { result.store(failed_sample()); });
        if_(e.active.load() & moment.valid, [&] {
            const auto valid =
                numerical_checks ? isfinite(draws.accept) & (draws.accept >= 0.f) & (draws.accept < 1.f) &
                                       isfinite(draws.component) & (draws.component >= 0.f) & (draws.component < 1.f) &
                                       isfinite(draws.u) & (draws.u >= 0.f) & (draws.u < 1.f) & isfinite(draws.v) &
                                       (draws.v >= 0.f) & (draws.v < 1.f) & finite3(incoming) & finite3(result.load()) &
                                       finite3(physical_.scattering_coefficient()) & finite3(moment.direction)
                                 : Bool{true};
            if_else(
                valid,
                [&] {
                    const auto acceptance = (1.f + dot3(e.cell.slope.load(), result.load())) * e.inverse_bound.load();
                    if_(draws.accept >= acceptance, [&] {
                        // The fallback must be independent of the rejected proposal.
                        // Reusing that proposal would undo guiding exactly.
                        result.store(physical_.sample(incoming, draws.component, draws.u, draws.v));
                    });
                },
                [&] { result.store(failed_sample()); });
        });
        return result.load();
    }
    // Disabled angular data must not even materialize an unused seed variable.
    // Value handles forward immutable arguments without recording copies.
    Float3 sample(V3 incoming, F component, F u, F v) {
        if (event_) throw std::logic_error("angular guiding requires an independent guide seed");
        return physical_.sample(incoming, component, u, v);
    }
    Float3 sample(V3 incoming, F component, F u, F v, U guide_seed) {
        if (!event_) return physical_.sample(incoming, component, u, v);
        Var<float> accept = 0.f, selected = 0.f, polar = 0.f, azimuth = 0.f;
        if_(event_->active.load(), [&] {
            Var<std::uint32_t> state = guide_seed;
            // Four independent auxiliary draws, bounded regardless of outcome.
            accept.store(random(state));
            selected.store(random(state));
            polar.store(random(state));
            azimuth.store(random(state));
        });
        return sample_with_draws(incoming, component, u, v,
                                 GuideDraws{accept.load(), selected.load(), polar.load(), azimuth.load()});
    }
};
} // namespace sowilo::gpu::volume
