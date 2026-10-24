#pragma once
#include "assets/asset_record.hpp"
#include <vector>

namespace sowilo::volume_table {
enum FieldFlag : std::uint32_t { Scalar = 1u, Constant = 2u };
}
namespace sowilo {
struct FieldProgram {
    std::uint32_t begin{}, count{}, flags{};
    runes::float3 lower{}, upper{};
};
struct FieldInstruction {
    std::uint32_t operation{}, first{}, second{}, third{};
    std::uint32_t asset{~0u}, ramp_begin{}, ramp_count{};
    runes::float3 lower{}, upper{}, parameters{};
    runes::float4x4 to_index{};
};
struct FieldRampPoint {
    float position{};
    runes::float3 value{};
};
struct HostFieldTables : HostAssetTables {
    std::vector<FieldProgram> fields;
    std::vector<FieldInstruction> instructions;
    std::vector<FieldRampPoint> ramps;
};
} // namespace sowilo
RUNES_STRUCT(sowilo::FieldProgram, begin, count, flags, lower, upper);
RUNES_STRUCT(sowilo::FieldInstruction, operation, first, second, third, asset, ramp_begin, ramp_count, lower, upper,
             parameters, to_index);
RUNES_STRUCT(sowilo::FieldRampPoint, position, value);
