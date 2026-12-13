#pragma once
#include "reference/density_sampling.hpp"
#include "phasefunction/phase.hpp"
#include "core/pdf.hpp"
#include <algorithm>
#include <memory>
#include <vector>

namespace sowilo::dsl::volume::reference {
// Cache scattering coefficients once per real event, and evaluate the full RGB
// phase mixture and the full scalar proposal PDF for every sampled direction.
class PhaseMixture {
    std::vector<Float3> scattering, normalized_scattering;
    std::vector<Float> anisotropy, lobe_weight, proposal_mass;
    Var<runes::float3> total = runes::float3{};
    Var<float> proposal_scale = 0.f, proposal_total = 0.f;
    Var<float> proposal_moment = 0.f;
    bool prepare_proposal_moment_;
    void add(const ReferenceVolume &v, Float3 local, Float density) {
        const auto coefficient = scattering_at(v, local, density);
        total.store(total.load() + coefficient);
        proposal_scale.store(maximum(proposal_scale.load(), maximum_component(coefficient)));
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
            Var<float> mass = 0.f;
            if_(proposal_scale.load() > 0.f,
                [&] { mass.store((maximum_component(scattering[i]) / proposal_scale.load()) * lobe_weight[i]); });
            normalized_scattering.push_back(safe_divide(scattering[i], total.load()));
            proposal_mass.push_back(mass.load());
            proposal_total.store(proposal_total.load() + (mass.load()));
            if (prepare_proposal_moment_) proposal_moment.store(proposal_moment.load() + (mass.load() * anisotropy[i]));
        }
    }

  public:
    // Use a RayPoint for sampled events so distance weights and phase support
    // share exactly the same coordinate arithmetic and half-open ray interval.
    PhaseMixture(const ReferenceVolumes &volumes, const RayPoint &point, const UInt &medium = UInt{0u},
                 bool prepare_proposal_moment = false)
        : prepare_proposal_moment_(prepare_proposal_moment) {
        for (const auto &v : volumes.regions) {
            if (!volume_has_scattering(v)) continue;
            RayDensityQuery query(v, point.origin, point.direction, point.limit, medium);
            add(v, query.origin + scale(query.direction, point.distance), query.density(point.distance));
        }
        prepare_proposal();
    }
    PhaseMixture(const ReferenceVolumes &volumes, Float3 position, const UInt &medium = UInt{0u},
                 bool prepare_proposal_moment = false)
        : prepare_proposal_moment_(prepare_proposal_moment) {
        for (const auto &v : volumes.regions) {
            if (!volume_has_scattering(v)) continue;
            const auto p = transformed(v.world_to_local, position, true);
            Var<bool> inside = v.unbounded ? Bool{true} : contains(v.bounds, p);
            if (v.medium_id) inside.store(inside.load() & (medium == v.medium_id));
            Var<float> density = 0.f;
            if_(inside.load(), [&] { density.store(density_at(v, p)); });
            add(v, p, density.load());
        }
        prepare_proposal();
    }
    struct Evaluation {
        Var<runes::float3> value;
        Pdf pdf;
    };
    Float3 scattering_coefficient() const { return total.load(); }
    // E_p[omega] = proposal_first_moment() * incoming for the same scalar
    // lobe masses used by sample/evaluate, including RGB overlap and dual HG.
    // Callers opt in at construction; the old phase path records no accumulation.
    Float proposal_first_moment() const {
        Var<float> result = 0.f;
        if (prepare_proposal_moment_)
            if_(proposal_total.load() > 0.f, [&] { result.store(proposal_moment.load() / proposal_total.load()); });
        return result.load();
    }
    Evaluation evaluate(Float3 w, Float3 wi) const {
        Var<runes::float3> sum = runes::float3{};
        Var<float> pdf = 0.f;
        for (unsigned i = 0; i < scattering.size(); ++i) {
            const auto p = phase(w, wi, anisotropy[i]);
            // Angular multiplication follows RGB normalization so a large HG
            // peak cannot overflow an otherwise finite normalized phase.
            sum.store(sum.load() + scale(normalized_scattering[i], lobe_weight[i] * p));
            pdf.store(pdf.load() + (proposal_mass[i] * p));
        }
        Var<float> density = 0.f;
        if_(proposal_total.load() > 0.f, [&] { density.store(pdf.load() / proposal_total.load()); });
        return {sum.load(), solid_angle_pdf(density.load())};
    }
    Float3 sample(Float3 w, Float component, Float u, Float v) const {
        Var<float> selection = component * proposal_total.load(), g = 0.f;
        Var<bool> chosen = false;
        for (unsigned i = 0; i < scattering.size(); ++i) {
            const auto weight = proposal_mass[i];
            if_(!chosen.load() & (weight > 0.f), [&] {
                // Retain the last nonzero component if rounding reaches the upper endpoint.
                g.store(anisotropy[i]);
                if_(selection.load() < weight, [&] { chosen.store(true); });
                selection.store(selection.load() - (weight));
            });
        }
        return sample_phase(w, g.load(), u, v);
    }
};
} // namespace sowilo::dsl::volume::reference
