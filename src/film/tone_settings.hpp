#pragma once
#include "core/choice.hpp"
#include <stdexcept>
#include <string_view>

namespace sowilo {
enum class ToneMapping { Standard, Reinhard };

// Display-only controls: never applied to accumulation, linear files or AOVs.
struct ToneSettings {
    float exposure_ev{};
    ToneMapping mapping{ToneMapping::Standard};
};

inline constexpr std::array tone_mapping_choices{Choice{"standard", ToneMapping::Standard},
                                                 Choice{"reinhard", ToneMapping::Reinhard}};

[[nodiscard]] inline std::string_view tone_mapping_name(ToneMapping mapping) {
    const auto name = choice_name(mapping, tone_mapping_choices, std::string_view{});
    if (name.empty()) throw std::invalid_argument("unknown tone mapping mode");
    return name;
}
[[nodiscard]] inline std::optional<ToneMapping> tone_mapping_from_name(std::string_view name) {
    return choice_from_name(name, tone_mapping_choices);
}
} // namespace sowilo
