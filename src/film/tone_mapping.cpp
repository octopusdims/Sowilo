#include "core/numerical_checks.hpp"
#include "film/tone_mapping.hpp"
#include <algorithm>
#include <cmath>

namespace sowilo {
namespace {
float display_channel(float value, double scale, ToneMapping mapping) {
    const double exposed = std::max(0., static_cast<double>(value)) * scale;
    // An overflowing positive HDR product maps to white in both views.
    const double mapped =
        mapping == ToneMapping::Standard ? std::min(exposed, 1.) : (exposed == 0. ? 0. : 1. / (1. + 1. / exposed));
    return static_cast<float>(mapped <= .0031308 ? 12.92 * mapped : 1.055 * std::pow(mapped, 1. / 2.4) - .055);
}
} // namespace

ToneMapper::ToneMapper(ToneSettings settings)
    : scale_{std::exp2(static_cast<double>(settings.exposure_ev))}, mapping_{settings.mapping} {
    (void)tone_mapping_name(mapping_);
    if (!std::isfinite(settings.exposure_ev) || !std::isfinite(scale_) || scale_ == 0.)
        throw std::invalid_argument("exposure must have a finite, positive scale");
}
Vec3 ToneMapper::apply(Vec3 linear) const {
    if constexpr (numerical_checks)
        if (!finite(linear)) throw std::invalid_argument("display input must be finite");
    return {display_channel(linear[0], scale_, mapping_), display_channel(linear[1], scale_, mapping_),
            display_channel(linear[2], scale_, mapping_)};
}
Vec3 display_rgb(Vec3 linear, ToneSettings settings) { return ToneMapper{settings}.apply(linear); }
} // namespace sowilo
