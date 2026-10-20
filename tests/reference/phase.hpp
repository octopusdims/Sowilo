#pragma once
#include "scene/placed_volume.hpp"
#include "reference/field_sampling.hpp"
#include "medium/phase_descriptor.hpp"

namespace sowilo {
struct ReferencePhase {
    PhaseKind kind = PhaseKind::Hg;
    ReferenceField g1, g2;
    ReferenceField weight{.lower = {1, 1, 1}, .upper = {1, 1, 1}, .constant_value = {1, 1, 1}};
};
inline ReferencePhase upload_phase(const MediumMaterial &material, FieldUploadCache &cache,
                                   const Mat4 &query_to_material) {
    MediumPhase legacy;
    legacy.g1 = material.anisotropy;
    const auto &phase = material.phase ? *material.phase : legacy;
    validate_phase_descriptor(phase);
    if (phase.kind == PhaseKind::Rayleigh)
        throw std::invalid_argument(
            "descriptor reference upload supports HG and dual HG; use runtime tables for Rayleigh");
    ReferencePhase result;
    result.kind = phase.kind;
    result.g1 = bind_field(upload_field(phase.g1, cache), query_to_material);
    if (phase.kind == PhaseKind::DualHg) {
        result.g2 = bind_field(upload_field(phase.g2, cache), query_to_material);
        result.weight = bind_field(upload_field(phase.weight, cache), query_to_material);
    }
    return result;
}
} // namespace sowilo
