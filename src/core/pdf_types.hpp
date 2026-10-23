#pragma once

#include <cstdint>
#include <runes/struct.hpp>

namespace sowilo {
enum class PdfMeasure : std::uint32_t { None, SolidAngle, Area, Discrete };

// A density retains its measure through sampling and MIS.
struct Pdf {
    float value{};
    std::uint32_t measure{static_cast<std::uint32_t>(PdfMeasure::None)};
};
} // namespace sowilo

RUNES_STRUCT(sowilo::Pdf, value, measure);
