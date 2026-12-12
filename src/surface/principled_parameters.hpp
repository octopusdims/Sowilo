#pragma once
#include <runes/math/types.hpp>
#include <runes/struct.hpp>
#include <array>
#include <string_view>

namespace sowilo {
// Burley 2015 surface parameters. Volume absorption belongs to the medium;
// transmittance-at-distance must not be applied as a per-interface color.
struct PrincipledParameters {
    float metallic{}, specular_tint{}, anisotropy{}, clearcoat{}, clearcoat_gloss{1.f};
    float sheen{}, sheen_tint{.5f}, specular_transmission{}, diffuse_transmission{}, flatness{};
    bool thin{};
};
inline constexpr std::array principled_scalar_names{
    "metallic", "specular_tint", "anisotropy", "clearcoat", "clearcoat_gloss",
    "sheen", "sheen_tint", "specular_transmission", "diffuse_transmission", "flatness"};
inline constexpr std::array principled_scalar_members{
    &PrincipledParameters::metallic, &PrincipledParameters::specular_tint, &PrincipledParameters::anisotropy,
    &PrincipledParameters::clearcoat, &PrincipledParameters::clearcoat_gloss, &PrincipledParameters::sheen,
    &PrincipledParameters::sheen_tint, &PrincipledParameters::specular_transmission,
    &PrincipledParameters::diffuse_transmission, &PrincipledParameters::flatness};
} // namespace sowilo
RUNES_STRUCT(sowilo::PrincipledParameters, metallic, specular_tint, anisotropy, clearcoat, clearcoat_gloss,
             sheen, sheen_tint, specular_transmission, diffuse_transmission, flatness, thin);
