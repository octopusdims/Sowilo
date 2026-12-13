#include "scene/aggregate.hpp"
#include "test_device.hpp"
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <functional>
#include <iostream>
#include <limits>
#include <set>
#include <string>

namespace {
using namespace sowilo;
using namespace runes;
using sowilo::test::require;
constexpr unsigned invalid = ~0u;
void check(bool value, const std::string &message) {
    if (!value) throw std::runtime_error(message);
}
template <class Float> void rejects(Float call, const char *message) {
    bool rejected = false;
    try {
        call();
    } catch (const std::exception &) {
        rejected = true;
    }
    check(rejected, message);
}
float component(Vec3 v, unsigned c) { return c == 0 ? v[0] : c == 1 ? v[1] : v[2]; }
float outward(float value, bool upper) {
    const float rounded =
        std::nextafter(value, upper ? std::numeric_limits<float>::infinity() : -std::numeric_limits<float>::infinity());
    return std::isfinite(rounded) ? rounded : value;
}

// Independently inspect the encoded tree, including every escape, child pair,
// group and support enclosure. This does not call the production traversal.
void inspect_structure(const HostVolumeAggregate &host, std::span<const AggregateRegion> regions,
                       unsigned medium_count) {
    check(host.region_count == regions.size(), "aggregate region count does not match input");
    check(host.meta.size() >= medium_count + 2u, "aggregate header/root table missing");
    const auto header = host.meta[0];
    check(header[0] == 1u && header[1] == medium_count + 1u && header[2] == medium_count + 2u &&
              header[3] == host.node_count,
          "aggregate header layout mismatch");
    check(host.bounds.size() == std::size_t(host.node_count) * 2u, "bounds are not two rows per node");
    std::vector<const AggregateRegion *> by_id(regions.size());
    for (const auto &region : regions) by_id.at(region.id) = &region;
    std::set<unsigned> seen, bound_rows;
    unsigned actual_depth = 0u, finite_nodes = 0u, next_node = header[2];
    auto enclosure = [&](unsigned parent, unsigned child) {
        const auto a = host.meta[parent][2], b = host.meta[child][2];
        for (unsigned c = 0; c < 3; ++c)
            check(host.bounds[a][c] <= host.bounds[b][c] && host.bounds[a + 1u][c] >= host.bounds[b + 1u][c],
                  "branch bounds do not enclose child bounds");
        check(host.bounds[a][3] >= host.bounds[b][3] && host.bounds[a + 1u][3] >= host.bounds[b + 1u][3],
              "branch ray error does not enclose child ray error");
    };
    std::function<unsigned(unsigned, unsigned, unsigned, unsigned)> parse;
    parse = [&](unsigned node, unsigned limit, unsigned group, unsigned depth) -> unsigned {
        check(node >= header[2] && node < limit && limit <= header[2] + host.node_count,
              "node outside its root/subtree range");
        const auto row = host.meta[node];
        check(row[1] > node && row[1] <= limit, "escape must advance within subtree");
        check(row[2] % 2u == 0u && row[2] + 1u < host.bounds.size() && bound_rows.insert(row[2]).second,
              "bounds row missing, aliased or misaligned");
        for (unsigned c = 0; c < 3; ++c)
            check(std::isfinite(host.bounds[row[2]][c]) && std::isfinite(host.bounds[row[2] + 1u][c]) &&
                      host.bounds[row[2]][c] <= host.bounds[row[2] + 1u][c],
                  "invalid stored node bounds");
        check(std::isfinite(host.bounds[row[2]][3]) && host.bounds[row[2]][3] >= 0.f &&
                  std::isfinite(host.bounds[row[2] + 1u][3]) && host.bounds[row[2] + 1u][3] >= 0.f,
              "invalid stored ray error coefficients");
        ++finite_nodes;
        actual_depth = std::max(actual_depth, depth);
        if (row[0] != invalid) {
            check(row[0] < by_id.size() && seen.insert(row[0]).second, "finite region ID missing or duplicated");
            const auto &region = *by_id[row[0]];
            check(!region.unbounded && region.medium_id == group && row[1] == node + 1u,
                  "leaf group or immediate escape mismatch");
            for (unsigned c = 0; c < 3; ++c)
                check(host.bounds[row[2]][c] == outward(component(region.world_bounds.min, c), false) &&
                          host.bounds[row[2] + 1u][c] == outward(component(region.world_bounds.max, c), true),
                      "leaf bounds do not round support outwards exactly once");
            check(host.bounds[row[2]][3] == region.k && host.bounds[row[2] + 1u][3] == region.bias,
                  "leaf ray error coefficients differ from input");
        } else {
            check(node + 1u < row[1], "branch has no children");
            const unsigned second = parse(node + 1u, row[1], group, depth + 1u);
            check(second < row[1], "branch is missing second child");
            check(parse(second, row[1], group, depth + 1u) == row[1], "branch has other than two children");
            enclosure(node, node + 1u);
            enclosure(node, second);
        }
        return row[1];
    };
    for (unsigned group = 0; group <= medium_count; ++group) {
        const auto root = host.meta[header[0] + group];
        check(root[0] == next_node && root[0] <= root[1], "root ranges do not partition preorder nodes");
        if (root[0] != root[1]) check(parse(root[0], root[1], group, 1u) == root[1], "root escape mismatch");
        next_node = root[1];
    }
    check(next_node == header[2] + host.node_count && finite_nodes == host.node_count &&
              actual_depth == host.maximum_depth,
          "node count or maximum depth does not match tree");
    unsigned next_unbounded = next_node;
    for (unsigned group = 0; group <= medium_count; ++group) {
        const auto root = host.meta[header[0] + group];
        check(root[2] == next_unbounded && root[2] <= root[3] && root[3] <= host.meta.size(),
              "unbounded ranges do not partition trailing rows");
        unsigned last = 0u;
        for (unsigned item = root[2]; item < root[3]; ++item) {
            const auto id = host.meta[item][0];
            check(id < by_id.size() && seen.insert(id).second && by_id[id]->unbounded && by_id[id]->medium_id == group,
                  "unbounded region ID, uniqueness or activation mismatch");
            if (item > root[2]) check(id > last, "unbounded IDs are not deterministically ordered");
            last = id;
        }
        next_unbounded = root[3];
    }
    check(next_unbounded == host.meta.size() && seen.size() == regions.size(), "regions missing from aggregate");
}

void host_contracts() {
    const std::array regions{AggregateRegion{{{0, 0, 0}, {1, 1, 1}}, 0u, false, 0u}};
    inspect_structure(make_volume_aggregate(regions, 0u), regions, 0u);
    inspect_structure(make_volume_aggregate({}, 3u), {}, 3u);
    rejects([&] { (void)make_volume_aggregate(regions, invalid); }, "overflowing medium count accepted");
    rejects([&] { (void)make_volume_aggregate(regions, invalid - 1u); }, "overflowing root table accepted");
    auto bad = regions;
    bad[0].id = 1u;
    rejects([&] { (void)make_volume_aggregate(bad, 0u); }, "region ID outside table accepted");
    bad = regions;
    bad[0].medium_id = 1u;
    rejects([&] { (void)make_volume_aggregate(bad, 0u); }, "medium identity outside root table accepted");
    bad = regions;
    bad[0].unbounded = true;
    rejects([&] { (void)make_volume_aggregate(bad, 0u); }, "unbounded additive support accepted");
    bad = regions;
    bad[0].world_bounds.min[0] = 2.f;
    rejects([&] { (void)make_volume_aggregate(bad, 0u); }, "unordered finite bounds accepted");
    bad = regions;
    bad[0].world_bounds.max[2] = std::numeric_limits<float>::infinity();
    rejects([&] { (void)make_volume_aggregate(bad, 0u); }, "infinite finite-support endpoint accepted");
    bad = regions;
    bad[0].world_bounds.min[1] = std::numeric_limits<float>::quiet_NaN();
    rejects([&] { (void)make_volume_aggregate(bad, 0u); }, "NaN finite-support endpoint accepted");
    bad = regions;
    bad[0].k = -.01f;
    rejects([&] { (void)make_volume_aggregate(bad, 0u); }, "negative ray error scale accepted");
    bad = regions;
    bad[0].bias = std::numeric_limits<float>::infinity();
    rejects([&] { (void)make_volume_aggregate(bad, 0u); }, "infinite ray error bias accepted");
    bad = regions;
    bad[0].k = std::numeric_limits<float>::quiet_NaN();
    rejects([&] { (void)make_volume_aggregate(bad, 0u); }, "NaN ray error scale accepted");
    const std::array duplicate{regions[0], regions[0]};
    rejects([&] { (void)make_volume_aggregate(duplicate, 0u); }, "duplicate region ID accepted");
}

struct Query {
    Vec3 origin{}, direction{};
    float limit{};
    unsigned medium{};
    bool point{};
    float begin{};
};
struct ReferenceInterval {
    bool hit{};
    double begin{}, end{};
};
ReferenceInterval brute(const AggregateRegion &region, const Query &query) {
    if (region.medium_id != 0u && region.medium_id != query.medium) return {};
    if (region.unbounded) return {true, query.begin, query.limit};
    double begin = query.begin, end = query.limit;
    // FP64 intersection against each original region's outward FP32 endpoints,
    // independently of encoded branches, escape indices and traversal order.
    for (unsigned c = 0; c < 3; ++c) {
        const double origin = component(query.origin, c), direction = query.point ? 0. : component(query.direction, c);
        const double lo = outward(component(region.world_bounds.min, c), false);
        const double hi = outward(component(region.world_bounds.max, c), true);
        if (direction == 0.) {
            if (origin < lo || origin > hi) return {};
        } else {
            const double a = (lo - origin) / direction, b = (hi - origin) / direction;
            begin = std::max(begin, std::min(a, b));
            end = std::min(end, std::max(a, b));
        }
    }
    return {begin <= end, begin, end};
}
struct Measurements {
    std::vector<uint2> costs;
    std::size_t nodes{}, captures{};
    std::uint64_t hash{}, bytes{};
};
Measurements compare(Device &device, std::span<const AggregateRegion> regions, unsigned medium_count,
                     const std::vector<Query> &queries) {
    const auto host = make_volume_aggregate(regions, medium_count);
    inspect_structure(host, regions, medium_count);
    const auto aggregate = upload_volume_aggregate(device, host);
    check(!aggregate.meta.empty() && !aggregate.bounds.empty(), "empty finite tree needs valid bound buffer binding");
    std::vector<float4> origins, directions;
    std::vector<unsigned> identities;
    std::vector<float> begins;
    for (const auto &query : queries) {
        origins.push_back({query.origin[0], query.origin[1], query.origin[2], query.point ? 0.f : query.limit});
        directions.push_back({query.direction[0], query.direction[1], query.direction[2], query.point ? 1.f : 0.f});
        identities.push_back(query.medium);
        begins.push_back(query.point ? 0.f : query.begin);
    }
    const auto in_origins = require(device.create_buffer<float4>(origins));
    const auto in_directions = require(device.create_buffer<float4>(directions));
    const auto in_identities = require(device.create_buffer<unsigned>(identities));
    const auto in_begins = require(device.create_buffer<float>(begins));
    const unsigned stride = static_cast<unsigned>(std::max<std::size_t>(1u, regions.size()));
    const auto shape = device.create_uniform(stride);
    const auto visited = require(device.create_buffer<unsigned>(std::vector<unsigned>(queries.size() * stride)));
    const auto intervals = device.create_buffer<float2>(queries.size() * stride);
    const auto costs = device.create_buffer<uint2>(queries.size());
    Kernel1D kernel = [aggregate](BufferRead<float4> origins, BufferRead<float4> directions,
                                  BufferRead<unsigned> identities, BufferRead<float> begins, Uniform<unsigned> stride,
                                  BufferReadWrite<unsigned> visited, BufferWrite<float2> intervals,
                                  BufferWrite<uint2> costs) {
        using namespace sowilo::dsl;
        using namespace sowilo::dsl::volume;
        const auto query = dispatch_id().x;
        const auto origin = origins.read(query), direction = directions.read(query);
        const auto medium = identities.read(query);
        const auto width = stride.value();
        Var<std::uint32_t> bounds_tests = 0u, leaf_visits = 0u;
        auto visitor = [&](UInt id, Float begin, Float end) {
            const auto index = query * width + id;
            visited.write(index, visited.read(index) + 1u);
            intervals.write(index, make_float2(begin, end));
        };
        if_else(
            extract<3>(direction) != 0.f,
            [&] {
                visit_aggregate_point(
                    aggregate, xyz(origin), medium, [&](UInt id) { visitor(id, Float{0.f}, Float{0.f}); },
                    &bounds_tests, &leaf_visits);
            },
            [&] {
                visit_aggregate_ray(aggregate, xyz(origin), xyz(direction), extract<3>(origin), medium, visitor,
                                    &bounds_tests, &leaf_visits, begins.read(query));
            });
        costs.write(query, make_uint2(bounds_tests.load(), leaf_visits.load()));
    };
    check(!kernel.build_error(), "aggregate DSL recording failed");
    const auto pipeline = require(device.compile(kernel, {.fast_math = false}));
    CommandEncoder commands;
    require(commands.dispatch(
        pipeline(in_origins, in_directions, in_identities, in_begins, shape, visited, intervals, costs),
        static_cast<unsigned>(queries.size())));
    require(require(device.submit(std::move(commands))).wait());
    const auto actual = require(visited.download());
    const auto spans = require(intervals.download());
    const auto query_costs = require(costs.download());
    for (unsigned q = 0; q < queries.size(); ++q) {
        unsigned expected_count = 0u;
        Query query = queries[q];
        if (query.point) {
            query.limit = 0.f;
            query.begin = 0.f;
        }
        for (const auto &region : regions) {
            const auto reference = brute(region, query);
            expected_count += reference.hit ? 1u : 0u;
            const auto index = std::size_t(q) * stride + region.id;
            check(actual[index] == unsigned(reference.hit),
                  "aggregate hit/uniqueness differs from brute force at query " + std::to_string(q) + " region " +
                      std::to_string(region.id));
            if (reference.hit) {
                for (unsigned c = 0; c < 2; ++c) {
                    const double expected = c == 0u ? reference.begin : reference.end;
                    const double scale = std::max({double(0x1p-126f), std::abs(expected), double(query.limit)});
                    check(std::isfinite(spans[index][c]) &&
                              std::abs(double(spans[index][c]) - expected) <= 2e-6 * scale,
                          "aggregate interval differs from independent FP64 slab intersection");
                }
            }
        }
        check(query_costs[q][1] == expected_count, "aggregate leaf counter does not match delivered callbacks");
    }
    return {query_costs, sowilo::test::executable(kernel).nodes.size(), sowilo::test::capture_bindings(kernel).size(),
            ir::stable_hash(sowilo::test::executable(kernel)), aggregate.bytes};
}

void forged_upload(Device &device) {
    const std::array regions{AggregateRegion{{{0, 0, 0}, {1, 1, 1}}, 0u, false, 0u},
                             AggregateRegion{{{4, 0, 0}, {5, 1, 1}}, 0u, false, 1u}};
    const auto good = make_volume_aggregate(regions, 0u);
    const unsigned root_row = good.meta[0][0], branch = good.meta[root_row][0], leaf = branch + 1u;
    auto bad = good;
    bad.meta[0][0] = 0u;
    rejects([&] { (void)upload_volume_aggregate(device, bad); }, "forged root table base admitted by upload");
    bad = good;
    bad.meta[0][1] = 0u;
    rejects([&] { (void)upload_volume_aggregate(device, bad); }, "missing root table admitted by upload");
    bad = good;
    bad.meta[0][3] = invalid;
    rejects([&] { (void)upload_volume_aggregate(device, bad); }, "overflowing node span admitted by upload");
    bad = good;
    bad.meta[root_row][0] = good.meta[0][2] - 1u;
    rejects([&] { (void)upload_volume_aggregate(device, bad); }, "root span inside root table admitted by upload");
    bad = good;
    bad.meta[root_row][1] = static_cast<unsigned>(good.meta.size()) + 1u;
    rejects([&] { (void)upload_volume_aggregate(device, bad); }, "root span outside node table admitted by upload");
    bad = good;
    ++bad.meta[root_row][0];
    rejects([&] { (void)upload_volume_aggregate(device, bad); },
            "root omission of a preorder branch admitted by upload");
    bad = good;
    bad.meta[leaf][1] = leaf;
    rejects([&] { (void)upload_volume_aggregate(device, bad); }, "nonadvancing escape admitted by upload");
    bad = good;
    bad.meta[branch][1] = good.meta[root_row][1] + 1u;
    rejects([&] { (void)upload_volume_aggregate(device, bad); }, "escape outside root admitted by upload");
    bad = good;
    --bad.meta[branch][1];
    rejects([&] { (void)upload_volume_aggregate(device, bad); }, "branch with missing second child admitted by upload");
    bad = good;
    bad.meta[leaf][0] = good.region_count;
    rejects([&] { (void)upload_volume_aggregate(device, bad); }, "dangling leaf region admitted by upload");
    bad = good;
    bad.meta[leaf][2] = invalid;
    rejects([&] { (void)upload_volume_aggregate(device, bad); }, "overflowing bounds pair admitted by upload");
    bad = good;
    bad.bounds[good.meta[leaf][2]][0] = std::numeric_limits<float>::quiet_NaN();
    rejects([&] { (void)upload_volume_aggregate(device, bad); }, "NaN bounds admitted by upload");
    bad = good;
    bad.bounds[good.meta[leaf][2] + 1u][1] = -2.f;
    rejects([&] { (void)upload_volume_aggregate(device, bad); }, "unordered bounds admitted by upload");
    bad = good;
    bad.bounds[good.meta[leaf][2]][3] = -1.f;
    rejects([&] { (void)upload_volume_aggregate(device, bad); }, "negative ray error scale admitted by upload");
    bad = good;
    bad.bounds[good.meta[leaf][2] + 1u][3] = std::numeric_limits<float>::quiet_NaN();
    rejects([&] { (void)upload_volume_aggregate(device, bad); }, "NaN ray error bias admitted by upload");
    bad = good;
    bad.bounds[good.meta[leaf][2]][3] = .01f;
    rejects([&] { (void)upload_volume_aggregate(device, bad); }, "parent omitted child ray error scale");
    bad = good;
    bad.bounds[good.meta[leaf][2] + 1u][3] = .01f;
    rejects([&] { (void)upload_volume_aggregate(device, bad); }, "parent omitted child ray error bias");
    // A valid binary encoding with depth 65 cannot be produced by the balanced
    // factory, but must be rejected before a forged upload reaches the fixed
    // 64-entry nearest-query stack. Do not trust the reported depth alone.
    HostVolumeAggregate deep;
    deep.region_count = 65u;
    deep.meta.resize(2u);
    std::function<unsigned(unsigned, unsigned)> skew;
    skew = [&](unsigned first, unsigned remaining) -> unsigned {
        const unsigned node = static_cast<unsigned>(deep.meta.size());
        const unsigned row = static_cast<unsigned>(deep.bounds.size());
        deep.meta.push_back({});
        deep.bounds.push_back({-1, -1, -1, 0});
        deep.bounds.push_back({1, 1, 1, 0});
        if (remaining == 1u)
            deep.meta[node] = {first, node + 1u, row, 0};
        else {
            skew(first, 1u);
            skew(first + 1u, remaining - 1u);
            deep.meta[node] = {invalid, static_cast<unsigned>(deep.meta.size()), row, 0};
        }
        return node;
    };
    skew(0u, deep.region_count);
    deep.node_count = static_cast<unsigned>(deep.meta.size()) - 2u;
    deep.maximum_depth = 65u;
    const auto end = static_cast<unsigned>(deep.meta.size());
    deep.meta[0] = {1u, 1u, 2u, deep.node_count};
    deep.meta[1] = {2u, end, end, end};
    rejects([&] { (void)upload_volume_aggregate(device, deep); }, "unsafe depth-65 nearest stack upload admitted");
    deep.maximum_depth = 1u;
    rejects([&] { (void)upload_volume_aggregate(device, deep); },
            "forged shallow depth bypassed stack bound validation");
}

Measurements compare_closest(Device &device, std::span<const AggregateRegion> regions, unsigned medium_count,
                             const std::vector<Query> &queries) {
    const auto host = make_volume_aggregate(regions, medium_count);
    const auto aggregate = upload_volume_aggregate(device, host);
    std::vector<float4> origins, directions;
    std::vector<unsigned> identities;
    std::vector<float> begins;
    for (const auto &query : queries) {
        origins.push_back({query.origin[0], query.origin[1], query.origin[2], query.limit});
        directions.push_back({query.direction[0], query.direction[1], query.direction[2], 0.f});
        identities.push_back(query.medium);
        begins.push_back(query.begin);
    }
    const auto in_origins = require(device.create_buffer<float4>(origins));
    const auto in_directions = require(device.create_buffer<float4>(directions));
    const auto in_identities = require(device.create_buffer<unsigned>(identities));
    const auto in_begins = require(device.create_buffer<float>(begins));
    const auto costs = device.create_buffer<uint4>(queries.size());
    const auto distance = device.create_buffer<float>(queries.size());
    Kernel1D kernel = [aggregate](BufferRead<float4> origins, BufferRead<float4> directions,
                                  BufferRead<unsigned> identities, BufferRead<float> begins, BufferWrite<uint4> costs,
                                  BufferWrite<float> distance) {
        using namespace sowilo::dsl;
        using namespace sowilo::dsl::volume;
        const auto query = dispatch_id().x;
        const auto origin = origins.read(query), direction = directions.read(query);
        Var<float> nearest = extract<3>(origin);
        Var<std::uint32_t> chosen = invalid, bounds_tests = 0u, leaf_visits = 0u;
        visit_aggregate_ray(
            aggregate, xyz(origin), xyz(direction), extract<3>(origin), identities.read(query),
            [&](UInt id, Float entry, Float) {
                if_((entry < nearest.load()) | ((entry == nearest.load()) & (id < chosen.load())), [&] {
                    nearest.store(entry);
                    chosen.store(id);
                });
            },
            &bounds_tests, &leaf_visits, begins.read(query), &nearest);
        Var<std::uint32_t> found = 0u;
        if_(chosen.load() != invalid, [&] { found.store(1u); });
        costs.write(query, make_uint4(bounds_tests.load(), leaf_visits.load(), chosen.load(), found.load()));
        distance.write(query, nearest.load());
    };
    check(!kernel.build_error(), "aggregate closest DSL recording failed");
    const auto pipeline = require(device.compile(kernel, {.fast_math = false}));
    CommandEncoder commands;
    require(commands.dispatch(pipeline(in_origins, in_directions, in_identities, in_begins, costs, distance),
                              static_cast<unsigned>(queries.size())));
    require(require(device.submit(std::move(commands))).wait());
    const auto actual = require(costs.download());
    const auto nearest = require(distance.download());
    std::vector<uint2> measurements;
    for (unsigned q = 0; q < queries.size(); ++q) {
        unsigned chosen = invalid;
        double closest = queries[q].limit;
        for (const auto &region : regions) {
            const auto interval = brute(region, queries[q]);
            if (interval.hit && (interval.begin < closest || (interval.begin == closest && region.id < chosen))) {
                closest = interval.begin;
                chosen = region.id;
            }
        }
        check(actual[q][2] == chosen && actual[q][3] == unsigned(chosen != invalid),
              "nearest callback update disagrees with brute-force closest region");
        check(std::isfinite(nearest[q]) &&
                  std::abs(double(nearest[q]) - closest) <=
                      2e-6 * std::max({double(0x1p-126f), std::abs(closest), double(queries[q].limit)}),
              "nearest clipped distance disagrees with independent FP64 intersection");
        measurements.push_back({actual[q][0], actual[q][1]});
    }
    return {measurements, sowilo::test::executable(kernel).nodes.size(), sowilo::test::capture_bindings(kernel).size(),
            ir::stable_hash(sowilo::test::executable(kernel)), aggregate.bytes};
}

void groups_and_empty(Device &device) {
    const auto default_output = device.create_buffer<unsigned>(1u);
    Kernel1D default_kernel = [](BufferWrite<unsigned> out) {
        using namespace sowilo::dsl;
        using namespace sowilo::dsl::volume;
        Var<std::uint32_t> callbacks = 0u;
        const VolumeAggregateResources absent;
        visit_aggregate_ray(absent, Float3{float3{}}, Float3{float3{1, 0, 0}}, Float{1.f}, UInt{0u},
                            [&](UInt, Float, Float) { callbacks.store(callbacks.load() + (1u)); });
        visit_aggregate_point(absent, Float3{float3{}}, UInt{0u},
                              [&](UInt) { callbacks.store(callbacks.load() + (1u)); });
        out.write(0u, callbacks.load());
    };
    check(sowilo::test::capture_bindings(default_kernel).empty(), "absent aggregate captured empty resources");
    const auto default_pipeline = require(device.compile(default_kernel));
    CommandEncoder default_commands;
    require(default_commands.dispatch(default_pipeline(default_output), 1u));
    require(require(device.submit(std::move(default_commands))).wait());
    check(require(default_output.download())[0] == 0u, "absent aggregate delivered callbacks");
    const VolumeBounds unit{{0, 0, 0}, {1, 1, 1}};
    std::vector<AggregateRegion> regions{{unit, 0u, false, 0u}, {unit, 1u, false, 1u},
                                         {unit, 2u, false, 2u}, {{}, 1u, true, 3u},
                                         {{}, 2u, true, 4u},    {{{4, 4, 4}, {5, 5, 5}}, 0u, false, 5u}};
    std::reverse(regions.begin(), regions.end());
    compare(device, regions, 3u,
            {{{.5f, .5f, .5f}, {}, 0.f, 0u, true},
             {{.5f, .5f, .5f}, {}, 0.f, 1u, true},
             {{.5f, .5f, .5f}, {}, 0.f, 2u, true},
             {{.5f, .5f, .5f}, {}, 0.f, 99u, true},
             {{4.5f, 4.5f, 4.5f}, {}, 0.f, 1u, true},
             {{-1, .5f, .5f}, {1, 0, 0}, 3.f, 2u, false}});
    compare_closest(device, regions, 3u,
                    {{{-1, .5f, .5f}, {1, 0, 0}, 3.f, 0u, false},
                     {{-1, .5f, .5f}, {1, 0, 0}, 3.f, 1u, false},
                     {{-1, .5f, .5f}, {1, 0, 0}, 3.f, 2u, false},
                     {{-1, .5f, .5f}, {1, 0, 0}, 3.f, 1u, false, 2.5f}});
    const std::array unbounded{AggregateRegion{{}, 1u, true, 0u}, AggregateRegion{{}, 2u, true, 1u},
                               AggregateRegion{{}, 1u, true, 2u}};
    const auto all_unbounded = compare(device, unbounded, 3u,
                                       {{{0, 0, 0}, {}, 0.f, 0u, true},
                                        {{1000000, -1000000, 0}, {}, 0.f, 1u, true},
                                        {{0, 0, 0}, {0, 0, 1}, 10.f, 2u, false},
                                        {{0, 0, 0}, {}, 4.f, 3u, false}});
    for (const auto cost : all_unbounded.costs) check(cost[0] == 0u, "unbounded group performed finite bounds tests");
    const auto closest_unbounded = compare_closest(
        device, unbounded, 3u, {{{0, 0, 0}, {1, 0, 0}, 10.f, 1u, false, 3.f}, {{0, 0, 0}, {1, 0, 0}, 10.f, 3u, false}});
    for (const auto cost : closest_unbounded.costs) check(cost[0] == 0u, "unbounded closest performed bounds tests");
    const auto empty =
        compare(device, {}, 3u, {{{0, 0, 0}, {1, 0, 0}, 4.f, 1u, false}, {{0, 0, 0}, {}, 0.f, 3u, true}});
    for (const auto cost : empty.costs) check(cost[0] == 0u && cost[1] == 0u, "empty aggregate delivered work");
    const auto closest_empty = compare_closest(device, {}, 3u, {{{0, 0, 0}, {1, 0, 0}, 4.f, 1u, false}});
    check(closest_empty.costs[0][0] == 0u && closest_empty.costs[0][1] == 0u, "empty closest query delivered work");
}

void disjoint_scaling(Device &device) {
    std::size_t nodes = 0u, captures = 0u;
    std::uint64_t hash = 0u, previous_bytes = 0u;
    std::size_t closest_nodes = 0u;
    std::uint64_t closest_hash = 0u;
    for (unsigned count : {1u, 8u, 64u, 256u}) {
        std::vector<AggregateRegion> regions;
        for (unsigned i = 0; i < count; ++i)
            regions.push_back({{{float(4u * i), 0, 0}, {float(4u * i + 1u), 1, 1}}, 0u, false, i});
        const float center = float(4u * (count / 2u)) + .5f;
        const float active_begin = center + .75f, active_end = center + 1.25f;
        const auto measurement = compare(device, regions, 0u,
                                         {{{center, .5f, -1.f}, {0, 0, 1}, 3.f, 0u, false},
                                          {{center, .5f, .5f}, {}, 0.f, 0u, true},
                                          {{-2, .5f, -1}, {0, 0, 1}, 3.f, 0u, false},
                                          {{-1, .5f, .5f}, {1, 0, 0}, float(4u * count + 2u), 0u, false},
                                          {{-1, .5f, .5f}, {1, 0, 0}, active_end, 0u, false, active_begin},
                                          {{-1, .5f, .5f}, {1, 0, 0}, active_begin, 0u, false, active_begin}});
        if (!nodes) {
            nodes = measurement.nodes;
            captures = measurement.captures;
            hash = measurement.hash;
        }
        check(measurement.nodes == nodes && measurement.captures == captures && measurement.hash == hash &&
                  captures == 2u,
              "aggregate query descriptors or shader IR grow with scene region count");
        unsigned depth = 0u;
        for (unsigned n = count; n > 1u; n /= 2u) ++depth;
        for (unsigned q : {0u, 1u, 4u, 5u})
            check(measurement.costs[q][1] == 1u && measurement.costs[q][0] <= 2u * depth + 1u,
                  "disjoint query cost does not follow local BVH depth");
        check(measurement.costs[2][0] == 1u && measurement.costs[2][1] == 0u, "outside ray did not reject at root");
        check(measurement.costs[3][0] == 2u * count - 1u && measurement.costs[3][1] == count,
              "through-all ray omitted regions or revisited nodes");
        check(measurement.bytes == 32u + std::uint64_t(2u * count - 1u) * 48u && measurement.bytes > previous_bytes,
              "aggregate storage is not linear in nodes with fixed root overhead");
        previous_bytes = measurement.bytes;
        const auto closest =
            compare_closest(device, regions, 0u,
                            {{{-1, .5f, .5f}, {1, 0, 0}, float(4u * count + 2u), 0u, false},
                             {{float(4u * count) + .5f, .5f, .5f}, {-1, 0, 0}, float(4u * count + 2u), 0u, false},
                             {{-1, .5f, .5f}, {1, 0, 0}, float(4u * count + 2u), 0u, false, active_begin}});
        if (!closest_nodes) {
            closest_nodes = closest.nodes;
            closest_hash = closest.hash;
        }
        check(closest.nodes == closest_nodes && closest.hash == closest_hash && closest.captures == 2u,
              "nearest traversal shader/captures grow with region count");
        for (const auto cost : closest.costs)
            check(cost[1] == 1u && cost[0] <= 8u * depth + 3u,
                  "closest query scans disjoint future or past leaves instead of pruning by local depth");
        std::cout << "aggregate regions=" << count << " local bounds_tests=" << measurement.costs[0][0]
                  << " leaf_visits=" << measurement.costs[0][1] << " bytes=" << measurement.bytes
                  << " IR_nodes=" << nodes << " captures=" << captures
                  << " nearest_forward_bounds=" << closest.costs[0][0]
                  << " nearest_reverse_bounds=" << closest.costs[1][0]
                  << " clipped_active_bounds=" << measurement.costs[4][0] << '\n';
    }
}

void overlap_and_geometry(Device &device) {
    std::vector<AggregateRegion> overlaps;
    for (unsigned i = 0; i < 129u; ++i) overlaps.push_back({{{-1, -1, -1}, {1, 1, 1}}, 0u, false, i});
    const auto crowded =
        compare(device, overlaps, 0u, {{{0, 0, 0}, {}, 0.f, 0u, true}, {{-2, 0, 0}, {1, 0, 0}, 4.f, 0u, false}});
    for (const auto cost : crowded.costs)
        check(cost[0] == 257u && cost[1] == 129u, "overlap query truncated an activity set above 64 regions");
    const float upper = std::nextafter(1.f, 2.f), outside = std::nextafter(upper, 2.f);
    const std::array geometry{AggregateRegion{{{0, 0, 0}, {1, 1, 1}}, 0u, false, 0u},
                              AggregateRegion{{{.000001f, 2, 2}, {.000002f, 2.00001f, 2.00001f}}, 0u, false, 1u},
                              AggregateRegion{{{1000000, -2, -2}, {1000000.0625f, -1, -1}}, 0u, false, 2u},
                              AggregateRegion{{{4, 4, 4}, {4, 4, 4}}, 0u, false, 3u}};
    compare(device, geometry, 0u,
            {{{.5f, .5f, .5f}, {}, 4.f, 0u, false},
             {{2, .5f, .5f}, {}, 4.f, 0u, false},
             {{-1, 1, 1}, {1, 0, 0}, 1.f, 0u, false},
             {{2, 1, 1}, {-1, 0, 0}, 1.f, 0u, false},
             {{.5f, upper, .5f}, {}, 0.f, 0u, true},
             {{.5f, outside, .5f}, {}, 0.f, 0u, true},
             {{0, 2.000005f, 2.000005f}, {1, 0, 0}, .000003f, 0u, false},
             {{0, 2.000005f, 2.000005f}, {1, 0, 0}, .00000175f, 0u, false, .00000125f},
             {{1000000, -1.5f, -1.5f}, {1, 0, 0}, .125f, 0u, false},
             {{1000000, -1.5f, -1.5f}, {1, 0, 0}, .0625f, 0u, false, .03125f},
             {{1000000.0625f, -1.5f, -1.5f}, {}, 0.f, 0u, true},
             {{4, 4, 4}, {}, 0.f, 0u, true},
             {{3, 4, 4}, {1, 0, 0}, 1.f, 0u, false},
             {{1, .5f, .5f}, {1, 0, 0}, 0.f, 0u, false}});
}
void conservative_local_frames(Device &device) {
    struct Case {
        Mat4 world_to_local = runes::identity_matrix<4>();
        VolumeBounds local;
        AggregateRegion region;
        Vec3 origin, direction, point;
        float limit;
        bool use_entry;
    };
    const auto ceiling = [](double value) {
        return std::max(std::numeric_limits<float>::min(), std::nextafter(float(value), INFINITY));
    };
    constexpr float s = 0x1p20f;
    Mat4 shear = runes::identity_matrix<4>();
    shear(0, 0) = 1.f;
    shear(0, 1) = s;
    shear(1, 0) = 1.f;
    shear(1, 1) = s + 1.f;
    const double shear_inverse_norm = 2. * s + 1., shear_norm = s + 2.;
    const double gamma = 32. * std::numeric_limits<float>::epsilon();
    const float shear_k = ceiling(gamma * shear_inverse_norm * shear_norm);
    const float shear_bias = ceiling(32. * std::numeric_limits<float>::min() * shear_inverse_norm);
    // FP32 multiplies yield [2162689-2162688,2162689-2162690]
    // == [1,-1]. The exact inverse's corner AABB is far smaller than this
    // numerically supported point; one-ULP corner padding cannot cover it.
    const Case sheared{
        shear,
        {{-1, -1, -1}, {1, 1, 1}},
        {{{-float(2. * s + 1.), -2, -1}, {float(2. * s + 1.), 2, 1}}, 0u, false, 0u, shear_k, shear_bias},
        {2162689.f, -2.0625f, 0.f},
        {0, 0, 1},
        {2162689.f, -2.0625f, 0.f},
        2.f,
        false};

    constexpr float a = .6f, b = .8f, distance = 0x1p30f;
    Mat4 rotation = runes::identity_matrix<4>();
    rotation(0, 0) = a;
    rotation(0, 1) = -b;
    rotation(1, 0) = b;
    rotation(1, 1) = a;
    const double determinant = double(a) * a + double(b) * b;
    const double norm = double(a) + b, inverse_norm = norm / determinant;
    const float rotation_k = ceiling(gamma * norm * inverse_norm);
    const float rotation_bias = ceiling(32. * std::numeric_limits<float>::min() * inverse_norm);
    constexpr float thin = 1.f / 4096.f, extent = 96.f;
    const float wx = std::nextafter(float((double(a) * thin + double(b) * extent) / determinant), INFINITY);
    const float wy = std::nextafter(float((double(b) * thin + double(a) * extent) / determinant), INFINITY);
    // The local ray's dot products cancel its transverse origin/direction.
    // Its rounded entry is distance-128; ordinary world-space x slabs enter
    // at distance-64. Query the original ray at the exact local-frame entry.
    const Case distant{rotation,
                       {{-thin, -extent, -1}, {thin, extent, 1}},
                       {{{-wx, -wy, -1}, {wx, wy, 1}}, 0u, false, 0u, rotation_k, rotation_bias},
                       {b * distance, a * distance, 0},
                       {-b, -a, 0},
                       {0, 0, 0},
                       distance * 2.f,
                       true};

    for (const auto &test : {sheared, distant}) {
        const auto aggregate = upload_volume_aggregate(device, make_volume_aggregate(std::array{test.region}, 0u));
        auto exact_box = test.region;
        exact_box.k = exact_box.bias = 0.f;
        const auto plain = upload_volume_aggregate(device, make_volume_aggregate(std::array{exact_box}, 0u));
        const auto output = device.create_buffer<uint4>(1u);
        const auto distances = device.create_buffer<float4>(1u);
        Kernel1D kernel = [=](BufferWrite<uint4> out, BufferWrite<float4> recorded) {
            using namespace sowilo::dsl;
            using namespace sowilo::dsl::volume;
            const Float3 origin = (test.origin), direction = (test.direction);
            auto local = [&](Float3 p, bool point) {
                auto row = [&](unsigned r) {
                    Var<float> value = extract<0>(p) * test.world_to_local(r, 0) +
                                       extract<1>(p) * test.world_to_local(r, 1) +
                                       extract<2>(p) * test.world_to_local(r, 2);
                    if (point) value.store(value.load() + test.world_to_local(r, 3));
                    return value.load();
                };
                return make_float3(row(0), row(1), row(2));
            };
            const auto o = local(origin, true), d = local(direction, false);
            Var<float> enter = 0.f, exit = test.limit;
            Var<bool> hit = true;
            auto narrow = [&](Float p, Float w, float lo, float hi) {
                if_else(
                    w == 0.f, [&] { hit.store(hit.load() & (p >= lo) & (p <= hi)); },
                    [&] {
                        const auto a0 = (lo - p) / w, a1 = (hi - p) / w;
                        enter.store(maximum(enter.load(), minimum(a0, a1)));
                        exit.store(minimum(exit.load(), maximum(a0, a1)));
                    });
            };
            narrow(extract<0>(o), extract<0>(d), test.local.min[0], test.local.max[0]);
            narrow(extract<1>(o), extract<1>(d), test.local.min[1], test.local.max[1]);
            narrow(extract<2>(o), extract<2>(d), test.local.min[2], test.local.max[2]);
            const Float t = test.use_entry ? Float{enter.load()} : Float{.5f};
            hit.store(hit.load() & (exit.load() > enter.load()) & (t >= enter.load()) & (t < exit.load()));
            Var<std::uint32_t> covered = 0u, lost = 0u, point_covered = 0u, point_plain = 0u;
            // These are [t,t] broad queries of the original world ray. The
            // independent narrow calculation never reconstructs a world point.
            visit_aggregate_ray(
                aggregate, origin, direction, t, UInt{0u}, [&](UInt, Float, Float) { covered.store(covered.load() + (1u)); },
                nullptr, nullptr, t);
            visit_aggregate_ray(
                plain, origin, direction, t, UInt{0u}, [&](UInt, Float, Float) { lost.store(lost.load() + (1u)); }, nullptr,
                nullptr, t);
            visit_aggregate_point(aggregate, Float3{(test.point)}, UInt{0u},
                                  [&](UInt) { point_covered.store(point_covered.load() + (1u)); });
            visit_aggregate_point(plain, Float3{(test.point)}, UInt{0u},
                                  [&](UInt) { point_plain.store(point_plain.load() + (1u)); });
            out.write(0u, make_uint4(covered.load(), lost.load(), point_covered.load(), point_plain.load()));
            recorded.write(0u, make_float4(t, enter.load(), exit.load(), cast<float>(hit.load())));
        };
        check(!kernel.build_error(), "independent local-frame cone DSL recording failed");
        const auto pipeline = require(device.compile(kernel, {.fast_math = false}));
        CommandEncoder commands;
        require(commands.dispatch(pipeline(output, distances), 1u));
        require(require(device.submit(std::move(commands))).wait());
        const auto counts = require(output.download())[0];
        const auto frame = require(distances.download())[0];
        check(
            frame[3] == 1.f && counts[0] == 1u && counts[1] == 0u,
            "widening cone misses independent FP32 local ray support or regression no longer exercises a plain-box miss");
        check(counts[2] == 1u && counts[3] == unsigned(test.use_entry),
              "widening cone loses closed local-frame point support");
    }
    const std::array fallback{
        AggregateRegion{{{0, 0, 0}, {1, 1, 1}}, 0u, false, 0u, 0.f, std::numeric_limits<float>::max()},
        AggregateRegion{{{0, 0, 0}, {1, 1, 1}}, 0u, false, 1u, std::numeric_limits<float>::max(), 0.f}};
    const auto aggregate = upload_volume_aggregate(device, make_volume_aggregate(fallback, 0u));
    const auto output = device.create_buffer<unsigned>(1u);
    Kernel1D fallback_kernel = [=](BufferWrite<unsigned> out) {
        using namespace sowilo::dsl;
        using namespace sowilo::dsl::volume;
        Var<std::uint32_t> count = 0u;
        visit_aggregate_point(aggregate, Float3{float3{100, 100, 100}}, UInt{0u},
                              [&](UInt) { count.store(count.load() + (1u)); });
        out.write(0u, count.load());
    };
    const auto pipeline = require(device.compile(fallback_kernel));
    CommandEncoder commands;
    require(commands.dispatch(pipeline(output), 1u));
    require(require(device.submit(std::move(commands))).wait());
    check(require(output.download())[0] == 2u,
          "uncullable or overflowing numerical enclosure omitted a finite candidate");
    std::cout << "aggregate ill-conditioned shear, distant thin local ray frames and numerical fallback passed\n";
}

void conservative_clip_edges(Device &device) {
    enum class Expected { Miss, EnclosesUnit, FullRange };
    struct Case {
        float4 origin, direction, options;
        Expected expected;
    };
    const float scale = 32.f * std::numeric_limits<float>::epsilon();
    const float bias = 32.f * std::numeric_limits<float>::min();
    const float tiny = std::numeric_limits<float>::denorm_min();
    const float huge = std::numeric_limits<float>::max();
    const float inf = std::numeric_limits<float>::infinity();
    const float nan = std::numeric_limits<float>::quiet_NaN();
    std::vector<Case> cases;
    for (unsigned axis = 0; axis < 3; ++axis) {
        for (float sign : {-1.f, 1.f}) {
            float4 origin{.5f, .5f, .5f, 0.f}, direction{-0.f, 0.f, -0.f, 0.f};
            origin[axis] = sign > 0.f ? -1.f : 2.f;
            direction[axis] = sign;
            cases.push_back({origin, direction, {0.f, 3.f, scale, bias}, Expected::EnclosesUnit});
            auto outside = origin;
            outside[(axis + 1u) % 3u] = 2.f;
            cases.push_back({outside, direction, {0.f, 3.f, scale, bias}, Expected::Miss});
        }
        for (float zero : {-0.f, 0.f, -tiny, tiny}) {
            float4 direction{};
            direction[axis] = zero;
            cases.push_back({{.5f, .5f, .5f, 0.f}, direction, {0.f, 1.f, scale, bias}, Expected::FullRange});
        }
        for (float invalid : {-inf, inf, nan}) {
            float4 origin{.5f, .5f, .5f, 0.f}, direction{};
            origin[axis] = invalid;
            cases.push_back({origin, direction, {0.f, 1.f, scale, bias}, Expected::Miss});
            origin[axis] = .5f;
            direction[axis] = invalid;
            cases.push_back({origin, direction, {0.f, 1.f, scale, bias}, Expected::Miss});
        }
    }
    for (float uncertain : {huge, inf, nan}) {
        cases.push_back({{100, 100, 100, 0}, {1, 0, 0, 0}, {.25f, 4.f, scale, uncertain}, Expected::FullRange});
    }
    // X tightens the interval before a later axis overflows its quotient.
    // The sticky uncertainty must discard that partial clip on either axis.
    for (unsigned axis : {1u, 2u}) {
        float4 origin{-1.f, .5f, .5f, 0.f};
        origin[axis] = 10.f;
        cases.push_back(
            {origin, {1, 0, 0, 0}, {.25f, 4.f, 0.f, std::numeric_limits<float>::min()}, Expected::FullRange});
    }
    cases.push_back({{.5f, .5f, .5f, 0}, {}, {0.f, huge, scale, bias}, Expected::FullRange});
    std::vector<float4> input;
    for (const auto &test : cases) {
        input.push_back(test.origin);
        input.push_back(test.direction);
        input.push_back(test.options);
    }
    const auto data = require(device.create_buffer<float4>(input));
    const auto output = device.create_buffer<uint3>(cases.size());
    // One data-driven kernel covers every axis and exceptional value. Scene
    // variations must not create another copy of the clipping shader.
    Kernel1D kernel = [](BufferRead<float4> data, BufferWrite<uint3> out) {
        using namespace sowilo::dsl;
        using namespace sowilo::dsl::volume;
        const auto id = dispatch_id().x;
        const auto origin = data.read(id * 3u), direction = data.read(id * 3u + 1u), options = data.read(id * 3u + 2u);
        const auto interval =
            aggregate_interval(xyz(origin), xyz(direction), extract<1>(options), Float3{float3{}},
                               Float3{float3{1, 1, 1}}, extract<0>(options), extract<2>(options), extract<3>(options));
        out.write(id, make_uint3(cast<unsigned>(interval.hit.load()), bitcast<unsigned>(interval.begin.load()),
                                 bitcast<unsigned>(interval.end.load())));
    };
    const auto pipeline = require(device.compile(kernel, {.fast_math = false}));
    CommandEncoder commands;
    require(commands.dispatch(pipeline(data, output), static_cast<unsigned>(cases.size())));
    require(require(device.submit(std::move(commands))).wait());
    const auto actual = require(output.download());
    for (std::size_t i = 0; i < cases.size(); ++i) {
        const auto &test = cases[i];
        check(bool(actual[i][0]) == (test.expected != Expected::Miss),
              "conservative clip edge hit " + std::to_string(i));
        if (test.expected == Expected::EnclosesUnit) {
            const auto begin = std::bit_cast<float>(actual[i][1]), end = std::bit_cast<float>(actual[i][2]);
            check(std::isfinite(begin) && std::isfinite(end) && begin <= 1.f && end >= 2.f,
                  "conservative clip edge does not enclose exact unit-box intersection");
        } else if (test.expected == Expected::FullRange) {
            check(actual[i][1] == std::bit_cast<unsigned>(test.options[0]) &&
                      actual[i][2] == std::bit_cast<unsigned>(test.options[1]),
                  "conservative clip fallback/inside ray changed the original interval");
        }
    }
    std::cout << "conservative clip " << cases.size() << " axis/zero/subnormal/nonfinite/fallback cases passed\n";
}

void cone_huge_limit_scaling(Device &device) {
    std::size_t nodes = 0u, closest_nodes = 0u;
    std::uint64_t hash = 0u, closest_hash = 0u;
    for (unsigned count : {1u, 8u, 64u, 256u}) {
        std::vector<AggregateRegion> regions;
        for (unsigned i = 0; i < count; ++i)
            regions.push_back({{{float(4u * i), 0, 0}, {float(4u * i + 1u), 1, 1}},
                               0u,
                               false,
                               i,
                               32.f * std::numeric_limits<float>::epsilon(),
                               32.f * std::numeric_limits<float>::min()});
        const float center = float(4u * (count / 2u)) + .5f, huge = std::numeric_limits<float>::max();
        const auto local = compare(device, regions, 0u,
                                   {{{center, .5f, -1.f}, {0, 0, 1}, huge, 0u, false},
                                    {{center, .5f, .5f}, {}, 0.f, 0u, true},
                                    {{-2, .5f, -1.f}, {0, 0, 1}, huge, 0u, false}});
        const auto nearest = compare_closest(device, regions, 0u,
                                             {{{-1, .5f, .5f}, {1, 0, 0}, huge, 0u, false},
                                              {{float(4u * count) + .5f, .5f, .5f}, {-1, 0, 0}, huge, 0u, false}});
        if (!nodes) {
            nodes = local.nodes;
            hash = local.hash;
            closest_nodes = nearest.nodes;
            closest_hash = nearest.hash;
        }
        check(local.nodes == nodes && local.hash == hash && nearest.nodes == closest_nodes &&
                  nearest.hash == closest_hash && local.captures == 2u && nearest.captures == 2u,
              "cone query shader IR or resources grow with scene size");
        unsigned depth = 0u;
        for (unsigned n = count; n > 1u; n /= 2u) ++depth;
        for (unsigned q : {0u, 1u})
            check(local.costs[q][1] == 1u && local.costs[q][0] <= 2u * depth + 1u,
                  "FLT_MAX ray limit expands the numerical cone into a full-scene scan");
        check(local.costs[2][0] == 1u && local.costs[2][1] == 0u,
              "FLT_MAX cone failed to reject an ordinary outside ray at root");
        for (const auto cost : nearest.costs)
            check(cost[1] == 1u && cost[0] <= 8u * depth + 3u, "FLT_MAX cone prevents nearest-entry pruning");
        std::cout << "aggregate cone regions=" << count << " infinite_limit_bounds=" << local.costs[0][0]
                  << " leaf_visits=" << local.costs[0][1] << " nearest_bounds=" << nearest.costs[0][0] << '\n';
    }
}
} // namespace

int main(int argc, char **argv) {
    try {
        host_contracts();
        auto device = sowilo::test::device(argc > 1 ? argv[1] : "vulkan");
        forged_upload(device);
        groups_and_empty(device);
        disjoint_scaling(device);
        overlap_and_geometry(device);
        conservative_local_frames(device);
        conservative_clip_edges(device);
        cone_huge_limit_scaling(device);
        std::cout << "aggregate structural, brute-force ray/point, activation, overlap and scaling checks passed\n";
        return 0;
    } catch (const std::exception &error) {
        std::cerr << "volume aggregate tests failed: " << error.what() << '\n';
        return 1;
    }
}
