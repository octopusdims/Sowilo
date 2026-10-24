#pragma once
#include "core/choice.hpp"
#include <string_view>

namespace sowilo {
enum class TransmittanceKind { Delta, Ratio, ResidualRatio };
inline constexpr std::array transmittance_choices{Choice{"rrt", TransmittanceKind::ResidualRatio},
                                                  Choice{"rt", TransmittanceKind::Ratio},
                                                  Choice{"dt", TransmittanceKind::Delta}};
inline constexpr std::string_view transmittance_name(TransmittanceKind kind) {
    return choice_name(kind, transmittance_choices, "rrt");
}
struct TransportSettings {
    TransmittanceKind transmittance{TransmittanceKind::ResidualRatio};
    bool volume_statistics{};
};
} // namespace sowilo
