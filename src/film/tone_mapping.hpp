#pragma once
#include "core/math.hpp"
#include "film/tone_settings.hpp"

namespace sowilo {
// Prepared CPU transform from linear Rec.709 pixels to bounded, unquantized sRGB.
// Independent of Film storage so resolved/post-processed images use the same path.
class ToneMapper {
    double scale_;
    ToneMapping mapping_;

  public:
    explicit ToneMapper(ToneSettings = {});
    [[nodiscard]] Vec3 apply(Vec3 linear) const;
};

[[nodiscard]] Vec3 display_rgb(Vec3 linear, ToneSettings = {});
} // namespace sowilo
