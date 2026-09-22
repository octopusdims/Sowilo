#pragma once
#include "volume/transmittance_function.hpp"
#include "volume/delta_tracking.hpp"
#include "volume/phase.hpp"

namespace sowilo::gpu::volume {
inline Float component_sum(V3 value) { return extract<0>(value)+extract<1>(value)+extract<2>(value); }
inline Float open_random(UInt &state) {
    return (cast<float>(sampling::pcg_step(state)>>9u)+.5f)*0x1p-23f;
}
inline Float truncated_exponential(F extinction,F length,F u) {
    const auto x=extinction*length;
    Float distance=length*u;
    // Inverting the nearly uniform limit with a short series avoids 1-exp(-x)
    // cancellation. The omitted term is below FP32 precision at this threshold.
    if_else(x<.001f,[&] {
        distance=length*(u-.5f*x*u*(1.f-u)+x*x*u*(1.f-u)*(1.f-2.f*u)/6.f);
    },[&] { distance=-log2(1.f-u*(1.f-exp(-x)))*.6931471805599453f/extinction; });
    return minimum(length,maximum(distance,0.f));
}

// Streaming inverse-CDF equivalent: weighted reservoir selection chooses a
// piece, then an RGB exponential mixture chooses a location. Retain
// the realized T at that location, so RRT reuses the very same function.
struct DistanceReservoir {
    Float mass=0.f, distance=0.f, unnormalized_pdf=0.f;
    Float3 transmittance=runes::float3{};
    Float3 scattering=runes::float3{};
    void observe(const TransmittancePiece &piece,V3 weight,UInt &state) {
        const auto length=piece.end-piece.begin;
        const auto guided=weight*piece.prefix;
        const auto a=guided*attenuation_integral(piece.extinction,length);
        const auto added=component_sum(a);
        if_(added>0.f,[&] {
            mass+=added;
            if_(open_random(state)*mass<added,[&] {
                Float pick=open_random(state)*added,rate=extract<2>(piece.extinction);
                Bool selected=false;
                auto choose=[&](F m,F r) {
                    if_(!selected & (pick<m),[&] { rate=r; selected=true; });
                    pick-=m;
                };
                choose(extract<0>(a),extract<0>(piece.extinction)); choose(extract<1>(a),extract<1>(piece.extinction));
                const auto offset=truncated_exponential(rate,length,open_random(state));
                distance=maximum(piece.begin,minimum(next_float_down(piece.end),piece.begin+offset));
                const auto actual_offset=distance-piece.begin;
                transmittance=piece.prefix*exponential(piece.extinction,actual_offset);
                unnormalized_pdf=component_sum(guided*exponential(piece.extinction,actual_offset));
            });
        });
    }
    template<class Scattering,class Fluence>
    void observe_scattering(const TransmittancePiece &piece,V3 importance,UInt &state,
        Scattering &&coefficient,Fluence &&fluence,unsigned samples) {
        // Random quadrature nodes on every exponential piece avoid replacing
        // ray-local scattering by a volume-average density. Resampling the
        // weighted nodes preserves their Monte Carlo integral in expectation.
        for_(samples,[&](UInt) {
            DistanceReservoir node;
            node.observe(piece,importance,state);
            if_(node.mass>0.f,[&] {
                const auto sigma_s=coefficient(node.distance);
                const auto base_pdf=node.unnormalized_pdf/node.mass;
                const auto value=component_sum(importance*node.transmittance*sigma_s)*fluence(node.distance);
                const auto added=value/(base_pdf*float(samples));
                if_(added>0.f,[&] {
                    mass+=added;
                    if_(open_random(state)*mass<added,[&] {
                        distance=node.distance; transmittance=node.transmittance; scattering=sigma_s;
                        // Joint quadrature/resampling denominator, not the marginal
                        // distance PDF after integrating out all candidate nodes.
                        unnormalized_pdf=value;
                    });
                });
            });
        });
    }
};

struct FunctionalSample {
    Collision collision;
    Float3 emission=runes::float3{};
    Float3 guide_factor=runes::float3{1,1,1};
    Float distance_denominator=0.f, escape_probability=1.f;
};
struct UnitFluence { Float operator()(F) const { return Float{1.f}; } };

// Each piece contributes N quadrature nodes with within-piece density b.
// Resampling nodes with probabilities p and dividing by N*b*p preserves the sum
// of their Monte Carlo integrals; averaging the guide recovers physical T.
// RRT reuses that guide; RT/DT estimate T independently at the selected node.
// Guide state, quadrature nodes and resampling probabilities are common to all
// modes. The strict residual bound keeps guide factors positive.
template<class Fluence=UnitFluence>
FunctionalSample sample_functional(const GpuVolumes &volumes,V3 origin,V3 direction,F limit,
    Float3 &beta,UInt seed,UInt &invalid,UInt medium=UInt{0u},
    TransmittanceKind estimator=TransmittanceKind::ResidualRatio,Bool scatter=Bool{true},
    Fluence fluence={},TrackingStatistics *statistics=nullptr,V3 importance=Float3{runes::float3{1,1,1}},
    FunctionalSamplingSettings settings={}) {
    Walker walker(volumes,origin,direction,limit,medium,volumes.emissive,statistics);
    const auto original=Float3{beta};
    const auto guide_seed=sampling::pcg_hash(seed^0x82a2b175u);
    UInt proposal_state=sampling::pcg_hash(seed^0x7f4a7c15u),source_state=sampling::pcg_hash(seed^0xc2b2ae35u);
    DistanceReservoir collision,source;
    Float3 homogeneous_emission=runes::float3{};
    const auto terminal=transmittance_function(walker,limit,guide_seed,invalid,TransmittanceKind::ResidualRatio,
        ResidualControl::Paper,[&](const TransmittancePiece &piece,const Interval &segment) {
            if_(scatter & (maximum_component(segment.scattering_average)>0.f),[&] {
                collision.observe_scattering(piece,importance,proposal_state,[&](F position) {
                    const PhaseMixture phase(volumes,origin+scale(direction,position),medium);
                    if (statistics) statistics->extinction_queries+=1u;
                    return phase.scattering_coefficient();
                },fluence,settings.quadrature_samples);
            });
            if (volumes.emissive) {
                homogeneous_emission+=piece.prefix*segment.homogeneous_emission*
                    attenuation_integral(piece.extinction,piece.end-piece.begin);
                if_(segment.grid_source_bound>0.f,[&] {
                    source.observe(piece,scale(importance,segment.grid_source_bound),source_state);
                });
            }
        },float(settings.guide_rate));
    FunctionalSample result;
    const auto escape=component_sum(importance*terminal);
    const auto total=collision.mass+escape;
    Float selected_distance=limit;
    Float3 selected_tr=terminal,source_tr=source.transmittance;
    if_(total>0.f,[&] {
        result.escape_probability=escape/total;
        if_(open_random(proposal_state)*total<collision.mass,[&] {
            result.collision.scattered=true; result.collision.distance=collision.distance;
            selected_distance=collision.distance; selected_tr=collision.transmittance;
            result.distance_denominator=collision.unnormalized_pdf/total;
        });
    });
    // The separate spectral guide state follows the common RRT realization,
    // not the mode-dependent throughput. Scalar PDFs cancel when this state
    // is normalized before constructing the next distance proposal.
    const Float3 guide_tr=selected_tr;
    if (estimator!=TransmittanceKind::ResidualRatio) {
        const auto values=evaluate_function(walker,volumes.emissive?limit:F{selected_distance},sampling::pcg_hash(seed^0x9e3779b9u),invalid,
            estimator,selected_distance,source.distance);
        selected_tr=values.first; source_tr=values.second; homogeneous_emission=values.homogeneous_emission;
    }
    if (volumes.emissive) {
        result.emission=original*homogeneous_emission;
        if_(source.mass>0.f,[&] {
            result.emission+=scale(original*source_tr*walker.grid_emission(source.distance),source.mass/source.unnormalized_pdf);
        });
    }
    if_else(result.collision.scattered,[&] {
        beta=scale(original*selected_tr*collision.scattering,1.f/result.distance_denominator);
        result.guide_factor=guide_tr*collision.scattering;
    },[&] {
        result.guide_factor=guide_tr;
        beta=runes::float3{};
        if_(result.escape_probability>0.f,[&] { beta=scale(original*selected_tr,1.f/result.escape_probability); });
    });
    if_(!finite3(beta) | !finite3(result.emission),[&] { invalid=2u; });
    return result;
}
} // namespace sowilo::gpu::volume
