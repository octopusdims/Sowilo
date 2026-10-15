#pragma once
#include "core/dsl_math.hpp"
#include <runes/runtime/buffer.hpp>
#include <stdexcept>

namespace sowilo {
// Host-selected directory slot. Recording emits one load and a fixed extract;
// the table owner chooses the directory layout without changing device records.
struct TableDirectoryEntry {
    std::uint32_t row, component;
    constexpr TableDirectoryEntry(std::uint32_t row, std::uint32_t component) : row(row), component(component) {
        if (component > 3) throw std::invalid_argument("table directory component must be in [0,3]");
    }
    runes::UInt component_value(runes::dsl::Value<runes::uint4> entry) const {
        using namespace runes::dsl;
        switch (component) {
        case 0: return extract<0>(entry);
        case 1: return extract<1>(entry);
        case 2: return extract<2>(entry);
        default: return extract<3>(entry);
        }
    }
    runes::UInt read(const runes::Buffer<runes::uint4> &meta) const {
        return component_value(meta->read(row));
    }
};
} // namespace sowilo
