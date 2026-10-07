#pragma once
#include "volume/field.hpp"

namespace sowilo {
enum class PhaseKind { Hg, DualHg, Rayleigh };
// Weight selects g1; its complement selects g2. Every parameter is evaluated
// in the same material/query frame as the scattering coefficient.
struct MediumPhase {
    PhaseKind kind = PhaseKind::Hg;
    VolumeFieldRef g1 = field_constant(0.f);
    VolumeFieldRef g2 = field_constant(0.f);
    VolumeFieldRef weight = field_constant(1.f);
};
inline void validate_phase_descriptor(const MediumPhase &phase) {
    auto scalar = [](const VolumeFieldRef &field) {
        if (!field || field->type != VolumeFieldType::Scalar)
            throw std::invalid_argument("volume phase parameters must be scalar fields");
        validate_volume_field(field);
    };
    auto asymmetry = [&](const VolumeFieldRef &field) {
        scalar(field);
        if (!(field->lower.x > -1.f && field->upper.x < 1.f))
            throw std::invalid_argument("volume phase asymmetry must lie strictly inside (-1,1)");
    };
    if (phase.kind == PhaseKind::Rayleigh) return;
    if (phase.kind != PhaseKind::Hg && phase.kind != PhaseKind::DualHg)
        throw std::invalid_argument("unknown volume phase kind");
    asymmetry(phase.g1);
    if (phase.kind == PhaseKind::DualHg) {
        asymmetry(phase.g2);
        scalar(phase.weight);
        if (phase.weight->lower.x < 0.f || phase.weight->upper.x > 1.f)
            throw std::invalid_argument("dual HG weight must lie inside [0,1]");
    }
}
} // namespace sowilo
