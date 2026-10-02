#pragma once
#include "volume/density_sampling.hpp"
#include "volume/phase_function.hpp"
#include "volume/runtime_phase.hpp"
#include "volume/runtime_volumes.hpp"
#include "sampling/pdf.hpp"
#include <algorithm>
#include <memory>
#include <vector>

namespace sowilo::gpu::volume {
// Cache scattering coefficients once per real event, and evaluate the full RGB
// phase mixture and the full scalar proposal PDF for every sampled direction.
class PhaseMixture {
    std::unique_ptr<RuntimePhaseMixture> runtime_;
    std::vector<Float3> scattering, normalized_scattering;
    std::vector<Float> anisotropy, lobe_weight, proposal_mass;
    Float3 total = runes::float3{};
    Float proposal_scale = 0.f, proposal_total = 0.f;
    Float proposal_moment = 0.f;
    bool prepare_proposal_moment_;
    void add(const GpuVolume &v, V3 local, F density) {
        const auto coefficient = scattering_at(v, local, density);
        total = total + coefficient;
        proposal_scale = maximum(proposal_scale, maximum_component(coefficient));
        const auto g1 = v.material ? field_scalar(v.phase.g1, local) : Float{v.g};
        if (v.material && v.phase.kind == PhaseKind::DualHg) {
            const auto weight = field_scalar(v.phase.weight, local);
            // Preserve the physical coefficient until its common normalization.
            // A dilute coefficient times a tiny lobe weight can round to zero
            // even when the normalized angular contribution is representable.
            scattering.push_back(coefficient);
            anisotropy.push_back(g1);
            lobe_weight.push_back(weight);
            scattering.push_back(coefficient);
            anisotropy.push_back(field_scalar(v.phase.g2, local));
            lobe_weight.push_back(1.f - weight);
        } else {
            scattering.push_back(coefficient);
            anisotropy.push_back(g1);
            lobe_weight.push_back(Float{1.f});
        }
    }
    void prepare_proposal() {
        // Divide out the largest unweighted coefficient before applying lobe
        // weights. Selection and PDF consume exactly the same prepared masses,
        // retaining one component-selection draw for all regions and lobes.
        for (unsigned i = 0; i < scattering.size(); ++i) {
            Float mass = 0.f;
            if_(proposal_scale > 0.f,
                [&] { mass = (maximum_component(scattering[i]) / proposal_scale) * lobe_weight[i]; });
            normalized_scattering.push_back(safe_divide(scattering[i], total));
            proposal_mass.push_back(mass);
            proposal_total += mass;
            if (prepare_proposal_moment_) proposal_moment += mass * anisotropy[i];
        }
    }

  public:
    // Use a RayPoint for sampled events so distance weights and phase support
    // share exactly the same coordinate arithmetic and half-open ray interval.
    PhaseMixture(const GpuVolumes &volumes, const RayPoint &point, const UInt &medium = UInt{0u},
                 bool prepare_proposal_moment = false) : prepare_proposal_moment_(prepare_proposal_moment) {
        if (volumes.runtime) {
            const auto &runtime = *volumes.runtime;
            runtime_ = std::make_unique<RuntimePhaseMixture>(runtime.tables, runtime.aggregate, point, medium,
                                                           nullptr, prepare_proposal_moment);
            return;
        }
        for (const auto &v : volumes.regions) {
            if (!volume_has_scattering(v)) continue;
            RayDensityQuery query(v, point.origin, point.direction, point.limit, medium);
            add(v, query.origin + scale(query.direction, point.distance), query.density(point.distance));
        }
        prepare_proposal();
    }
    PhaseMixture(const GpuVolumes &volumes, V3 position, const UInt &medium = UInt{0u},
                 bool prepare_proposal_moment = false) : prepare_proposal_moment_(prepare_proposal_moment) {
        if (volumes.runtime) {
            const auto &runtime = *volumes.runtime;
            runtime_ = std::make_unique<RuntimePhaseMixture>(runtime.tables, runtime.aggregate, position, medium,
                                                           nullptr, prepare_proposal_moment);
            return;
        }
        for (const auto &v : volumes.regions) {
            if (!volume_has_scattering(v)) continue;
            const auto p = transformed(v.world_to_local, position, true);
            Bool inside = v.unbounded ? Bool{true} : contains(v.bounds, p);
            if (v.medium_id) inside = inside & (medium == v.medium_id);
            Float density = 0.f;
            if_(inside, [&] { density = density_at(v, p); });
            add(v, p, density);
        }
        prepare_proposal();
    }
    struct Evaluation {
        Float3 value;
        Pdf pdf;
    };
    Float3 scattering_coefficient() const { return runtime_ ? runtime_->scattering_coefficient() : total; }
    // E_p[omega] = proposal_first_moment() * incoming for the same scalar
    // lobe masses used by sample/evaluate, including RGB overlap and dual HG.
    // Callers opt in at construction; the old phase path records no accumulation.
    Float proposal_first_moment() const {
        if (runtime_) return runtime_->proposal_first_moment();
        Float result=0.f;
        if (prepare_proposal_moment_) if_(proposal_total>0.f,[&]{result=proposal_moment/proposal_total;});
        return result;
    }
    Evaluation evaluate(V3 w, V3 wi) const {
        if (runtime_) {
            const auto evaluation = runtime_->evaluate(w, wi);
            return {evaluation.value, evaluation.pdf};
        }
        Float3 sum = runes::float3{};
        Float pdf = 0.f;
        for (unsigned i = 0; i < scattering.size(); ++i) {
            const auto p = phase(w, wi, anisotropy[i]);
            // Angular multiplication follows RGB normalization so a large HG
            // peak cannot overflow an otherwise finite normalized phase.
            sum = sum + scale(normalized_scattering[i], lobe_weight[i] * p);
            pdf += proposal_mass[i] * p;
        }
        Float density = 0.f;
        if_(proposal_total > 0.f, [&] { density = pdf / proposal_total; });
        return {sum, solid_angle_pdf(density)};
    }
    Float3 sample(V3 w, F component, F u, F v) const {
        if (runtime_) return runtime_->sample(w, component, u, v);
        Float selection = component * proposal_total, g = 0.f;
        Bool chosen = false;
        for (unsigned i = 0; i < scattering.size(); ++i) {
            const auto weight = proposal_mass[i];
            if_(!chosen & (weight > 0.f), [&] {
                // Retain the last nonzero component if rounding reaches the upper endpoint.
                g = anisotropy[i];
                if_(selection < weight, [&] { chosen = true; });
                selection -= weight;
            });
        }
        return sample_phase(w, g, u, v);
    }
};
} // namespace sowilo::gpu::volume
