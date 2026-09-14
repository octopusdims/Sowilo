#pragma once

#include "core/math.hpp"

#include <string>

namespace sowilo {

struct AreaEmitter {
    std::string name;
    Vec3 radiance{};
    bool double_sided{};
};

} // namespace sowilo
