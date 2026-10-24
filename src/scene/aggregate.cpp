#include "scene/aggregate.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <set>
#include <stdexcept>

namespace sowilo {
namespace {
constexpr auto invalid = aggregate_branch;
std::uint32_t row_index(std::size_t size) {
    if (size >= invalid) throw std::length_error("volume aggregate exceeds uint32 row addressing");
    return static_cast<std::uint32_t>(size);
}
float outward(float value, bool upper) {
    const auto result =
        std::nextafter(value, upper ? std::numeric_limits<float>::infinity() : -std::numeric_limits<float>::infinity());
    // At FLT_MAX, a finite conservative endpoint is preferable to infinity.
    return std::isfinite(result) ? result : value;
}
VolumeBounds joined(VolumeBounds a, VolumeBounds b) { return {min(a.min, b.min), max(a.max, b.max)}; }
double center(const VolumeBounds &b, unsigned axis) {
    const auto lo = axis == 0 ? b.min[0] : axis == 1 ? b.min[1] : b.min[2];
    const auto hi = axis == 0 ? b.max[0] : axis == 1 ? b.max[1] : b.max[2];
    return (double(lo) + hi) * .5;
}
} // namespace
HostVolumeAggregate make_volume_aggregate(std::span<const AggregateRegion> regions, std::uint32_t medium_count) {
    if (medium_count == invalid) throw std::length_error("volume aggregate medium count overflows");
    HostVolumeAggregate result;
    result.region_count = row_index(regions.size());
    const auto root_count = medium_count + 1u;
    if (std::uint64_t(root_count) + 1u >= invalid) throw std::length_error("volume aggregate roots overflow");
    std::vector<std::vector<const AggregateRegion *>> finite(root_count), unbounded(root_count);
    std::set<std::uint32_t> ids;
    for (const auto &region : regions) {
        if (region.id >= regions.size() || !ids.insert(region.id).second)
            throw std::invalid_argument("volume aggregate region IDs must index the complete region table uniquely");
        if (region.medium_id > medium_count)
            throw std::invalid_argument("volume aggregate medium identity out of range");
        if (!std::isfinite(region.k) || !std::isfinite(region.bias) || region.k < 0.f || region.bias < 0.f)
            throw std::invalid_argument("volume aggregate ray error coefficients must be finite and nonnegative");
        if (region.unbounded) {
            if (!region.medium_id) throw std::invalid_argument("unbounded additive volume lacks boundary activation");
            unbounded[region.medium_id].push_back(&region);
        } else {
            const auto &b = region.world_bounds;
            if (!sowilo::finite(b.min) || !sowilo::finite(b.max) || b.min[0] > b.max[0] || b.min[1] > b.max[1] ||
                b.min[2] > b.max[2])
                throw std::invalid_argument("volume aggregate bounds must be finite and ordered");
            finite[region.medium_id].push_back(&region);
        }
    }
    result.meta.resize(std::size_t(root_count) + 1u);
    const auto nodes_base = row_index(result.meta.size());
    auto build = [&](auto &self, std::span<const AggregateRegion *> input, unsigned depth) -> std::uint32_t {
        const auto index = row_index(result.meta.size());
        result.meta.push_back({});
        result.node_count += 1u;
        result.maximum_depth = std::max(result.maximum_depth, depth);
        auto bounds = input.front()->world_bounds;
        float k = 0.f, bias = 0.f;
        for (const auto *region : input) {
            bounds = joined(bounds, region->world_bounds);
            k = std::max(k, region->k);
            bias = std::max(bias, region->bias);
        }
        const auto bounds_row = row_index(result.bounds.size());
        result.bounds.push_back(
            {outward(bounds.min[0], false), outward(bounds.min[1], false), outward(bounds.min[2], false), k});
        result.bounds.push_back(
            {outward(bounds.max[0], true), outward(bounds.max[1], true), outward(bounds.max[2], true), bias});
        if (input.size() == 1) {
            result.meta[index] = {input.front()->id, index + 1u, bounds_row, 0};
            return index;
        }
        unsigned axis = 0;
        double greatest = -1;
        for (unsigned a = 0; a < 3; ++a) {
            double lo = center(input.front()->world_bounds, a), hi = lo;
            for (const auto *region : input) {
                const auto c = center(region->world_bounds, a);
                lo = std::min(lo, c);
                hi = std::max(hi, c);
            }
            if (hi - lo > greatest) {
                greatest = hi - lo;
                axis = a;
            }
        }
        std::stable_sort(input.begin(), input.end(), [&](const auto *a, const auto *b) {
            const auto ca = center(a->world_bounds, axis), cb = center(b->world_bounds, axis);
            return ca == cb ? a->id < b->id : ca < cb;
        });
        const auto midpoint = input.size() / 2u;
        self(self, input.first(midpoint), depth + 1u);
        self(self, input.subspan(midpoint), depth + 1u);
        result.meta[index] = {invalid, row_index(result.meta.size()), bounds_row, 0};
        return index;
    };
    for (std::uint32_t identity = 0; identity < root_count; ++identity) {
        const auto begin = row_index(result.meta.size());
        if (!finite[identity].empty()) build(build, std::span(finite[identity]), 1u);
        result.meta[1u + identity] = {begin, row_index(result.meta.size()), 0, 0};
    }
    for (std::uint32_t identity = 0; identity < root_count; ++identity) {
        result.meta[1u + identity][2] = row_index(result.meta.size());
        std::sort(unbounded[identity].begin(), unbounded[identity].end(),
                  [](const auto *a, const auto *b) { return a->id < b->id; });
        for (const auto *region : unbounded[identity]) result.meta.push_back({region->id, 0, 0, 0});
        result.meta[1u + identity][3] = row_index(result.meta.size());
    }
    result.meta[0] = {1u, root_count, nodes_base, result.node_count};
    return result;
}
namespace {
void validate_volume_aggregate(const HostVolumeAggregate &host) {
    const auto header = host.meta.front();
    const auto roots_end = std::uint64_t(header[0]) + header[1];
    const auto nodes_end = std::uint64_t(header[2]) + header[3];
    if (header[0] != 1u || !header[1] || roots_end > host.meta.size() || header[2] != roots_end ||
        nodes_end > host.meta.size() || header[3] != host.node_count)
        throw std::invalid_argument("invalid volume aggregate header");
    std::uint64_t next_node = header[2], next_unbounded = nodes_end;
    std::set<std::uint32_t> region_ids, bounds_rows;
    for (std::uint32_t group = 0; group < header[1]; ++group) {
        const auto root = host.meta[header[0] + group];
        if (root[0] != next_node || root[0] > root[1] || root[1] > nodes_end || root[2] != next_unbounded ||
            root[2] > root[3] || root[3] > host.meta.size())
            throw std::invalid_argument("invalid volume aggregate root span");
        next_node = root[1];
        next_unbounded = root[3];
        for (auto node = root[0]; node < root[1]; ++node) {
            const auto entry = host.meta[node];
            if (entry[1] <= node || entry[1] > root[1] || std::uint64_t(entry[2]) + 1u >= host.bounds.size() ||
                (entry[0] != invalid && entry[0] >= host.region_count) ||
                (entry[0] == invalid && entry[1] <= node + 1u) || (entry[0] != invalid && entry[1] != node + 1u))
                throw std::invalid_argument("invalid volume aggregate node");
            if ((entry[2] & 1u) || !bounds_rows.insert(entry[2]).second ||
                (entry[0] != invalid && !region_ids.insert(entry[0]).second))
                throw std::invalid_argument("aliased volume aggregate node or region");
            const auto lo = host.bounds[entry[2]], hi = host.bounds[entry[2] + 1u];
            if (!std::isfinite(lo[3]) || !std::isfinite(hi[3]) || lo[3] < 0.f || hi[3] < 0.f)
                throw std::invalid_argument("invalid volume aggregate ray error coefficients");
            for (unsigned axis = 0; axis < 3; ++axis)
                if (!std::isfinite(lo[axis]) || !std::isfinite(hi[axis]) || lo[axis] > hi[axis])
                    throw std::invalid_argument("invalid volume aggregate bounds");
        }
        for (auto row = root[2]; row < root[3]; ++row)
            if (!group || host.meta[row][0] >= host.region_count || !region_ids.insert(host.meta[row][0]).second)
                throw std::invalid_argument("invalid volume aggregate unbounded region");
        // Validate the exact two-child preorder structure used by near-first
        // traversal, rather than trusting an arbitrary uploaded escape index.
        auto subtree = [&](auto &self, std::uint32_t node, unsigned depth) -> std::uint32_t {
            if (node >= root[1] || depth > aggregate_pending_limit)
                throw std::invalid_argument("invalid volume aggregate tree depth");
            const auto entry = host.meta[node];
            auto end = node + 1u;
            if (entry[0] == invalid) {
                const auto right = self(self, node + 1u, depth + 1u);
                end = self(self, right, depth + 1u);
                for (const auto child : {node + 1u, right}) {
                    const auto child_row = host.meta[child][2];
                    if (host.bounds[entry[2]][3] < host.bounds[child_row][3] ||
                        host.bounds[entry[2] + 1u][3] < host.bounds[child_row + 1u][3])
                        throw std::invalid_argument("volume aggregate parent does not bound child ray error");
                    for (unsigned axis = 0; axis < 3; ++axis)
                        if (host.bounds[entry[2]][axis] > host.bounds[child_row][axis] ||
                            host.bounds[entry[2] + 1u][axis] < host.bounds[child_row + 1u][axis])
                            throw std::invalid_argument("volume aggregate parent does not bound child");
                }
            }
            if (end != entry[1]) throw std::invalid_argument("invalid volume aggregate binary subtree");
            return end;
        };
        if (root[0] != root[1] && subtree(subtree, root[0], 1u) != root[1])
            throw std::invalid_argument("invalid volume aggregate root subtree");
    }
    if (next_node != nodes_end || next_unbounded != host.meta.size() || region_ids.size() != host.region_count ||
        host.bounds.size() != std::uint64_t(host.node_count) * 2u)
        throw std::invalid_argument("incomplete volume aggregate tables");
}
} // namespace
VolumeAggregateResources upload_volume_aggregate(const runes::Device &device, const HostVolumeAggregate &host) {
    if (host.meta.empty()) return {};
    validate_volume_aggregate(host);
    VolumeAggregateResources result;
    result.meta =
        check_runes(device.create_immutable_buffer<runes::uint4>(host.meta), "upload volume aggregate metadata");
    // The recorded traversal still captures bounds when every runtime root is
    // empty. Keep a valid fixed resource set for all-unbounded scenes too.
    const std::array<runes::float4, 2> empty_bounds{};
    const auto bounds = host.bounds.empty() ? std::span<const runes::float4>(empty_bounds)
                                            : std::span<const runes::float4>(host.bounds);
    result.bounds =
        check_runes(device.create_immutable_buffer<runes::float4>(bounds), "upload volume aggregate bounds");
    result.bytes = host.meta.size() * sizeof(runes::uint4) + bounds.size_bytes();
    return result;
}
} // namespace sowilo
