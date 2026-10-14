#pragma once
#include <array>
#include <optional>
#include <string_view>

namespace sowilo {
// One row of a closed name/value set shared by scene files and the command line.
template <typename T> struct Choice {
    std::string_view name;
    T value;
};

template <typename T, std::size_t N>
[[nodiscard]] constexpr std::string_view choice_name(T value, const std::array<Choice<T>, N> &choices,
                                                     std::string_view fallback) {
    for (const auto &choice : choices)
        if (choice.value == value) return choice.name;
    return fallback;
}

template <typename T, std::size_t N>
[[nodiscard]] constexpr std::optional<T> choice_from_name(std::string_view name,
                                                          const std::array<Choice<T>, N> &choices) {
    for (const auto &choice : choices)
        if (choice.name == name) return choice.value;
    return std::nullopt;
}
} // namespace sowilo
