#pragma once

#include "core/math.hpp"
#include "core/spectral_curve.hpp"

#include <optional>
#include <cstdint>
#include <string>

namespace sowilo {

struct AreaEmitter {
    std::string name;
    Vec3 radiance{};
    bool double_sided{};
    std::optional<SpectralCurve> radiance_spectrum;
    std::uint32_t light_link_mask{}; // Zero illuminates every receiver.
};

} // namespace sowilo
