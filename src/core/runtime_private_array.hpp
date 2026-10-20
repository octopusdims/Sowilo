#pragma once
#include "core/runes.hpp"
#include <cstdint>
#include <source_location>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <variant>

namespace sowilo::dsl::volume {
// Select a power-of-two physical bucket up to the caller's 64-entry cap.
// Two-lobe users can explicitly double the result to select the 128 bucket.
inline unsigned runtime_storage_capacity(std::uint32_t count) {
    unsigned capacity = 1u;
    while (capacity < 64u && capacity < count) capacity *= 2u;
    return capacity;
}
// Only the selected host alternative constructs a Runes Array. Monostate
// prevents a default alternative from recording an extra private allocation.
// std::visit dispatches while recording, never in the generated device program.
template <typename T> class RuntimePrivateArray {
    using Storage = std::variant<std::monostate, Array<T, 1>, Array<T, 2>, Array<T, 4>, Array<T, 8>, Array<T, 16>,
                                 Array<T, 32>, Array<T, 64>, Array<T, 128>>;
    Storage storage_;

  public:
    explicit RuntimePrivateArray(unsigned capacity = 64u) {
        switch (capacity) {
        case 1u:
            storage_.template emplace<Array<T, 1>>();
            break;
        case 2u:
            storage_.template emplace<Array<T, 2>>();
            break;
        case 4u:
            storage_.template emplace<Array<T, 4>>();
            break;
        case 8u:
            storage_.template emplace<Array<T, 8>>();
            break;
        case 16u:
            storage_.template emplace<Array<T, 16>>();
            break;
        case 32u:
            storage_.template emplace<Array<T, 32>>();
            break;
        case 64u:
            storage_.template emplace<Array<T, 64>>();
            break;
        case 128u:
            storage_.template emplace<Array<T, 128>>();
            break;
        default:
            throw std::invalid_argument("invalid volume private storage bucket");
        }
    }
    template <typename I>
    Value<T> read(I &&index, const std::source_location &where = std::source_location::current()) const {
        return std::visit(
            [&](const auto &array) -> Value<T> {
                if constexpr (std::is_same_v<std::remove_cvref_t<decltype(array)>, std::monostate>)
                    throw std::logic_error("volume private storage is not initialized");
                else
                    return array.read(std::forward<I>(index), where);
            },
            storage_);
    }
    template <typename I, typename V>
    void write(I &&index, V &&value, const std::source_location &where = std::source_location::current()) const {
        std::visit(
            [&](const auto &array) {
                if constexpr (std::is_same_v<std::remove_cvref_t<decltype(array)>, std::monostate>)
                    throw std::logic_error("volume private storage is not initialized");
                else
                    array.write(std::forward<I>(index), std::forward<V>(value), where);
            },
            storage_);
    }
};
} // namespace sowilo::dsl::volume
