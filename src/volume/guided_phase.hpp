#pragma once
#include "volume/phase.hpp"
#include "volume/direction_guide_sampling.hpp"
#include "sampling/pcg.hpp"
#include <limits>
#include <memory>
#include <stdexcept>

namespace sowilo::gpu::volume {
struct GuideDraws { Float accept,component,u,v; };
// A separate counter domain, not a draw from the path/volume/URM samplers.
// Global sample identity makes whole/split batches and URM replay identical.
inline UInt guide_sample_seed(std::uint64_t render_seed,U pixel,U sample,U bounce) {
    UInt state=sampling::sample_seed(UInt{std::uint32_t(render_seed)^0xd6e8feb9u},UInt{pixel},UInt{sample});
    state=sampling::pcg_hash(UInt{state^UInt{std::uint32_t(render_seed>>32)^0xa0761d65u}});
    return sampling::pcg_hash(UInt{state^(UInt{bounce}*0x9e3779b9u)});
}
class GuidedPhaseMixture {
    PhaseMixture physical_;
    DirectionGuide guide_;
    struct Event {
        DirectionGuideCell cell;
        Float mean=0.f,inverse_bound=1.f;
        Bool active=false;
    };
    std::unique_ptr<Event> event_;
    void prepare_guide(V3 position) {
        event_=std::make_unique<Event>();
        auto &e=*event_;
        e.cell=guide_.lookup(position);
        const auto coefficient=physical_.scattering_coefficient();
        e.active=e.cell.valid&!e.cell.failed&finite3(coefficient)&(maximum_component(coefficient)>0.f)&
                 (dot3(e.cell.slope,e.cell.slope)>0.f);
        if_(e.active,[&] {
            e.mean=physical_.proposal_first_moment();
            e.inverse_bound=1.f/(1.f+sqrt(dot3(e.cell.slope,e.cell.slope)));
        });
    }
    static Float3 failed_sample() {
        return splat(Float{std::numeric_limits<float>::quiet_NaN()});
    }
public:
    GuidedPhaseMixture(const GpuVolumes &volumes,const RayPoint &point,const GpuDirectionGuide &guide,
                       const UInt &medium=UInt{0u})
        :physical_(volumes,point,medium,guide.angular_enabled),guide_(guide) {
        // Host bypass: no event storage, lookup, first-moment accumulation or
        // rejection IR is recorded for uniform/black/delta-only angular data.
        if(guide.angular_enabled)prepare_guide(point.origin+scale(point.direction,point.distance));
    }
    GuidedPhaseMixture(const GpuVolumes &volumes,V3 position,const GpuDirectionGuide &guide,const UInt &medium=UInt{0u})
        :physical_(volumes,position,medium,guide.angular_enabled),guide_(guide) {
        if(guide.angular_enabled)prepare_guide(position);
    }
    using Evaluation=PhaseMixture::Evaluation;
    Float3 scattering_coefficient() const {return physical_.scattering_coefficient();}
    Bool guide_active() const {return event_?event_->active:Bool{false};}
    Evaluation evaluate(V3 incoming,V3 outgoing) const {
        if(!event_)return physical_.evaluate(incoming,outgoing);
        auto result=physical_.evaluate(incoming,outgoing);
        const auto &e=*event_;
        // A failed physical query retains its value/None PDF. A bad uploaded
        // affine row is reported as a numerical failure, never a positive guide.
        if_(e.cell.valid&e.cell.failed,[&]{result.value=failed_sample();result.pdf=solid_angle_pdf(Float{0.f});});
        if_(e.active&finite3(result.value)&has_measure(result.pdf,PdfMeasure::SolidAngle),[&] {
            // K=1: propose p, accept with L/M, else independently draw p.
            // a=Z/M, Z=1+b.dot(mean*incoming), M=1+|b|.
            // The complete unconditional density is p[(1-a)+L/M].
            // This factor applies to both accepted and fallback directions.
            const auto factor=1.f+(dot3(e.cell.slope,outgoing)-e.mean*dot3(e.cell.slope,incoming))*e.inverse_bound;
            result.pdf=solid_angle_pdf(result.pdf.value*factor);
        });
        return result;
    }
    Float3 sample_with_draws(V3 incoming,F component,F u,F v,const GuideDraws &draws) const {
        if(!event_)return physical_.sample(incoming,component,u,v);
        Float3 result=physical_.sample(incoming,component,u,v);
        const auto &e=*event_;
        if_(e.cell.valid&e.cell.failed,[&]{result=failed_sample();});
        if_(e.active,[&] {
            const auto valid=isfinite(draws.accept)&(draws.accept>=0.f)&(draws.accept<1.f)&
                isfinite(draws.component)&(draws.component>=0.f)&(draws.component<1.f)&
                isfinite(draws.u)&(draws.u>=0.f)&(draws.u<1.f)&
                isfinite(draws.v)&(draws.v>=0.f)&(draws.v<1.f)&finite3(incoming)&finite3(result)&
                finite3(physical_.scattering_coefficient())&isfinite(e.mean);
            if_else(valid,[&] {
                const auto acceptance=(1.f+dot3(e.cell.slope,result))*e.inverse_bound;
                if_(draws.accept>=acceptance,[&] {
                    // The fallback must be independent of the rejected proposal.
                    // Reusing that proposal would undo guiding exactly.
                    result=physical_.sample(incoming,draws.component,draws.u,draws.v);
                });
            },[&]{result=failed_sample();});
        });
        return result;
    }
    // Disabled angular data must not even materialize an unused seed variable.
    // Runes mutable Var copy/move constructors record locals, so forwarding
    // immutable arguments and results is part of this host bypass contract.
    Float3 sample(V3 incoming,F component,F u,F v) const {
        if(event_)throw std::logic_error("angular guiding requires an independent guide seed");
        return physical_.sample(incoming,component,u,v);
    }
    Float3 sample(V3 incoming,F component,F u,F v,U guide_seed) const {
        if(!event_)return physical_.sample(incoming,component,u,v);
        GuideDraws draws{Float{0.f},Float{0.f},Float{0.f},Float{0.f}};
        if_(event_->active,[&] {
            UInt state=guide_seed;
            // Four independent auxiliary draws, bounded regardless of outcome.
            draws.accept=random(state);draws.component=random(state);
            draws.u=random(state);draws.v=random(state);
        });
        return sample_with_draws(incoming,component,u,v,draws);
    }
};
} // namespace sowilo::gpu::volume
