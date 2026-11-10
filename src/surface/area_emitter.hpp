#pragma once

#include "core/math.hpp"
#include "core/spectral_curve.hpp"

#include <optional>
#include <string>

namespace sowilo {

struct AreaEmitter {
    std::string name;
    Vec3 radiance{};
    bool double_sided{};
    std::optional<SpectralCurve> radiance_spectrum;
};

} // namespace sowilo
