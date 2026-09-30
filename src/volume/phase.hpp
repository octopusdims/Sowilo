#pragma once
#include "volume/density_sampling.hpp"
#include "sampling/pdf.hpp"
#include <algorithm>
#include <vector>

namespace sowilo::gpu::volume {
inline Float3 safe_divide(V3 numerator, V3 denominator) {
    auto component = [&](F n, F d) {
        Float v = 0.f;
        if_(d > 0.f, [&] { v = n / d; });
        return v;
    };
    return make_float3(component(extract<0>(numerator), extract<0>(denominator)),
                       component(extract<1>(numerator), extract<1>(denominator)),
                       component(extract<2>(numerator), extract<2>(denominator)));
}
// Propagation directions: positive g scatters forward. Stable inverse CDF at g=0.
inline Float phase(V3 incoming, V3 outgoing, F g) {
    const auto c = clamp(dot3(incoming, outgoing), -1.f, 1.f);
    // This form avoids cancellation in 1 + g*g - 2*g*c near the forward peak.
    Float d = (1.f - g) * (1.f - g) + 2.f * g * (1.f - c);
    if_(g < 0.f, [&] { d = (1.f + g) * (1.f + g) - 2.f * g * (1.f + c); });
    return (1.f - g) * (1.f + g) / (4.f * pi * d * sqrt(d));
}
inline Float3 sample_phase(V3 w, F g, F u, F v) {
    const auto t = 2.f * u - 1.f, d = 1.f + g * t;
    const auto c = clamp((t * (1.f + g * g) + .5f * g * (3.f + t * t + g * g * (t * t - 1.f))) / (d * d), -1.f, 1.f);
    const auto s = sqrt(maximum(1.f - c * c, 0.f)), phi = 2.f * pi * v;
    return normalized(Frame{w}.world(make_float3(s * cos(phi), s * sin(phi), c)));
}
// Cache scattering coefficients once per real event, and evaluate the full RGB
// phase mixture and the full scalar proposal PDF for every sampled direction.
class PhaseMixture {
    std::vector<Float3> scattering, normalized_scattering;
    std::vector<Float> anisotropy, lobe_weight, proposal_mass;
    Float3 total = runes::float3{};
    Float proposal_scale = 0.f, proposal_total = 0.f;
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
        }
    }

  public:
    // Use a RayPoint for sampled events so distance weights and phase support
    // share exactly the same coordinate arithmetic and half-open ray interval.
    PhaseMixture(const GpuVolumes &volumes, const RayPoint &point, UInt medium = UInt{0u}) {
        for (const auto &v : volumes.regions) {
            if (!volume_has_scattering(v)) continue;
            RayDensityQuery query(v, point.origin, point.direction, point.limit, medium);
            add(v, query.origin + scale(query.direction, point.distance), query.density(point.distance));
        }
        prepare_proposal();
    }
    PhaseMixture(const GpuVolumes &volumes, V3 position, UInt medium = UInt{0u}) {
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
    Float3 scattering_coefficient() const { return total; }
    Evaluation evaluate(V3 w, V3 wi) const {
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
