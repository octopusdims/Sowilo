#pragma once
#include "medium/local_plan.hpp"
namespace sowilo {
struct VolumeRegionPlan : MediumLocalPlan {
    Mat4 world_to_local;
    std::uint32_t medium_id{};
    bool unbounded{};
};
} // namespace sowilo
