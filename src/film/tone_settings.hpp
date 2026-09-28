#pragma once
#include <stdexcept>
#include <string_view>

namespace sowilo {
enum class ToneMapping { Standard, Reinhard };

// Display-only controls: never applied to accumulation, linear files or AOVs.
struct ToneSettings {
    float exposure_ev{};
    ToneMapping mapping{ToneMapping::Standard};
};

[[nodiscard]] inline std::string_view tone_mapping_name(ToneMapping mapping) {
    switch (mapping) {
    case ToneMapping::Standard:
        return "standard";
    case ToneMapping::Reinhard:
        return "reinhard";
    }
    throw std::invalid_argument("unknown tone mapping mode");
}
} // namespace sowilo
