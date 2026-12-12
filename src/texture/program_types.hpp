#pragma once

#include <runes/struct.hpp>

namespace sowilo {
struct TextureProgram {
    std::uint32_t offset{}, count{};
    friend bool operator==(const TextureProgram &, const TextureProgram &) = default;
};

struct TextureInstruction {
    std::uint32_t operation{};
    // Input slots for arithmetic, or a resource index for image/checker nodes.
    std::uint32_t first{}, second{};
    // Texture channel and scalar-result flags are part of the texture VM.
    std::uint32_t metadata{};
    runes::float3 constant{};
    std::uint32_t third{};
};

struct CheckerParameters {
    runes::float3 even{}, odd{};
    runes::float2 scale{1.f, 1.f}, offset{};
};
} // namespace sowilo

RUNES_STRUCT(sowilo::TextureProgram, offset, count);
RUNES_STRUCT(sowilo::TextureInstruction, operation, first, second, metadata, constant, third);
RUNES_STRUCT(sowilo::CheckerParameters, even, odd, scale, offset);
