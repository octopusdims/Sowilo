#pragma once
#include "core/choice.hpp"
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string_view>

namespace sowilo {
enum class Aov : unsigned { Shadow, Ng, Ns, NsRaw };
inline constexpr std::array aov_choices{Choice{"shadow", Aov::Shadow}, Choice{"ng", Aov::Ng}, Choice{"ns", Aov::Ns},
                                        Choice{"ns-raw", Aov::NsRaw}};
inline constexpr std::uint32_t aov_bit(Aov aov) { return 1u << static_cast<unsigned>(aov); }
[[nodiscard]] inline std::string_view aov_name(Aov aov) {
    const auto name = choice_name(aov, aov_choices, std::string_view{});
    if (name.empty()) throw std::invalid_argument("invalid AOV");
    return name;
}
[[nodiscard]] inline std::optional<Aov> aov_from_name(std::string_view name) {
    return choice_from_name(name, aov_choices);
}
} // namespace sowilo
