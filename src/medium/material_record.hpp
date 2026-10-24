#pragma once
#include "field/field_record.hpp"
#include "medium/cell_record.hpp"
namespace sowilo {
struct MediumProgram {
    std::uint32_t extinction{}, albedo{}, g1{}, g2{~0u}, weight{}, phase{};
    runes::float3 extinction_lower{}, extinction_upper{}, extinction_mean{};
};
struct HostMediumTables : HostFieldTables {
    std::vector<MediumProgram> materials;
    std::vector<MediumCell> cells;
    std::vector<runes::float3> blackbody;
};
} // namespace sowilo
RUNES_STRUCT(sowilo::MediumProgram, extinction, albedo, g1, g2, weight, phase, extinction_lower, extinction_upper,
             extinction_mean);
