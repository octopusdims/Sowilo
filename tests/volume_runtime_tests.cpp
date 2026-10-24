#include "reference/volumes.hpp"
#include "scene/volume_arena.hpp"
#include "transport/traversal.hpp"
#include "reference/volume_traversal.hpp"
#include "transport/prepared_scattering_event.hpp"
#include "integrator/statistics.hpp"
#include "light/emitter_sampling_runtime.hpp"
#include "transport/phase_mixture.hpp"
#include "reference/volume_phase.hpp"
#include "reference/volume_emitter.hpp"
#include "light/emitter_sampling.hpp"
#include "transport/transmittance.hpp"
#include "medium/density_grid.hpp"
#include "test_device.hpp"
#include <nanovdb/tools/CreateNanoGrid.h>
#include <nanovdb/math/SampleFromVoxels.h>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <iostream>
#include <limits>
#include <numbers>
#include <vector>
#include <type_traits>

using namespace runes;
using namespace sowilo;
using sowilo::test::require;
namespace sowilo::dsl::volume {
using RuntimePhaseMixture = PreparedScatteringEvent;
}
namespace {
using Query = sowilo::dsl::volume::MediumRayQuery;
using QueryState = sowilo::dsl::volume::RuntimeRayQueryState;
using QueryCursor = sowilo::dsl::volume::TrackingCursor;
static_assert(std::is_constructible_v<QueryState, const Query &>);
static_assert(std::is_constructible_v<QueryCursor, const Query &>);
static_assert(!std::is_constructible_v<QueryState, Query &&>);
static_assert(!std::is_constructible_v<QueryState, const Query &&>);
static_assert(!std::is_constructible_v<QueryCursor, Query &&>);
static_assert(!std::is_constructible_v<QueryCursor, const Query &&>);
static_assert(!std::is_copy_constructible_v<QueryState> && !std::is_move_constructible_v<QueryState>);
static_assert(!std::is_copy_constructible_v<QueryCursor>);
using PreparedEvent = sowilo::dsl::volume::PreparedScatteringEvent;
static_assert(!std::is_copy_constructible_v<PreparedEvent> && !std::is_move_constructible_v<PreparedEvent>);
static_assert(!std::is_copy_assignable_v<PreparedEvent> && !std::is_move_assignable_v<PreparedEvent>);
void check(bool value, const char *message) {
    if (!value) throw std::runtime_error(message);
}
void near(float value, float expected, float tolerance, const char *message) {
    if (!std::isfinite(value) || !std::isfinite(expected) || std::abs(value - expected) > tolerance)
        throw std::runtime_error(std::string(message) + ": " + std::to_string(value) + " expected " +
                                 std::to_string(expected));
}
VolumeControlSettings control_settings() {
    VolumeControlSettings value;
    return value;
}
struct RuntimeScene {
    HostVolumeTables host;
    VolumeTables tables;
    VolumeAggregateResources aggregate, emitters;
    RuntimeScene(Device &device, std::span<const Medium> media, std::span<const Volume> regions,
                 VolumeControlSettings control = {})
        : host(pack_volume_tables(media, regions, control)), tables(upload_volume_tables(device, host)),
          aggregate(upload_volume_aggregate(device, make_volume_aggregate(host.regions, unsigned(media.size())))),
          emitters(upload_volume_aggregate(device, make_volume_aggregate(host.emitter_regions, 0u))) {}
};
struct MixedFixture {
    std::vector<Medium> media;
    std::vector<Volume> regions;
    MixedFixture() {
        nanovdb::tools::build::FloatGrid raw(0.f), parameter(0.f), temperature(0.f), source(0.f);
        auto rho = raw.getAccessor(), p = parameter.getAccessor(), temp = temperature.getAccessor(),
             e = source.getAccessor();
        for (int x = 0; x <= 7; ++x)
            for (int y = 0; y <= 3; ++y)
                for (int z = 0; z <= 3; ++z) {
                    rho.setValue({x, y, z}, .1f + .03f * x);
                    p.setValue({x, y, z}, float(x) / 7.f);
                    temp.setValue({x, y, z}, 1200.f + 150.f * x);
                    e.setValue({x, y, z}, x >= 3 && x <= 5 ? 1.f : 0.f);
                }
        const auto density_handle = nanovdb::tools::createNanoGrid(raw),
                   parameter_handle = nanovdb::tools::createNanoGrid(parameter);
        const auto temperature_handle = nanovdb::tools::createNanoGrid(temperature),
                   emission_handle = nanovdb::tools::createNanoGrid(source);
        const auto density =
            std::make_shared<DensityGrid>(prepare_density_grid(density_handle, runes::identity_matrix<4>()));
        Mat4 shifted_temperature = runes::identity_matrix<4>();
        shifted_temperature(0, 3) = 1.f;
        const auto heat = std::make_shared<DensityGrid>(prepare_density_grid(temperature_handle, shifted_temperature));
        const auto emission =
            std::make_shared<DensityGrid>(prepare_density_grid(emission_handle, runes::identity_matrix<4>()));
        const auto attribute =
            std::make_shared<FieldAsset>(prepare_field_asset(parameter_handle, runes::identity_matrix<4>()));
        Mat4 shifted_attribute = runes::identity_matrix<4>();
        shifted_attribute(0, 3) = .25f;
        const auto scalar = field_grid({attribute, shifted_attribute});
        auto material = std::make_shared<MediumMaterial>();
        material->extinction_field = field_color_ramp(scalar, {{0.f, {.2f, .3f, 0.f}}, {1.f, {.8f, .1f, .6f}}});
        material->albedo = field_rgb(field_remap(scalar, .4f, .2f), field_constant(.5f), field_constant(0.f));
        auto phase = std::make_shared<MediumPhase>();
        phase->kind = PhaseKind::DualHg;
        phase->g1 = field_remap(scalar, .3f, .1f);
        phase->g2 = field_constant(-.4f);
        phase->weight = field_remap(scalar, .5f, .2f);
        material->phase = phase;
        Medium grid;
        grid.kind = MediumKind::Grid;
        grid.grid = density;
        grid.material = material;
        grid.density_scale = 2.f;
        grid.temperature_grid = heat;
        grid.emission_scale = .002f;
        grid.emission_grid = emission;
        grid.emission = {.1f, .2f, .3f};
        media.push_back(grid);
        regions.push_back(Volume{.medium_index = 0});
        Medium legacy;
        legacy.kind = MediumKind::Homogeneous;
        legacy.sigma_a = {.03f, .02f, .01f};
        legacy.sigma_s = {.01f, .02f, .03f};
        legacy.g = -.1f;
        legacy.emission = {.02f, .01f, .005f};
        media.push_back(legacy);
        regions.push_back(Volume{.medium_index = 1, .bounds = {{1, 0, 0}, {3, 3, 3}}});
        Medium boundary = legacy;
        boundary.emission = {};
        boundary.sigma_a = {.3f, 0.f, .1f};
        boundary.sigma_s = {.2f, .1f, 0.f};
        media.push_back(boundary);
        regions.push_back(Volume{.medium_index = 2, .bounds = {{0, 0, 0}, {7, 3, 3}}, .boundary_medium = true});
    }
};
void parity(Device &device) {
    const MixedFixture fixture;
    const RuntimeScene runtime(device, fixture.media, fixture.regions, control_settings());
    const auto legacy = upload_volumes(device, fixture.media, fixture.regions, nullptr, control_settings());
    const std::vector<float> times{0.f, .25f, .8f, 1.f, 1.9f, 3.f, 4.125f, 6.99f, 7.f, 3.3f, .5f};
    const auto input = require(device.create_buffer<float>(times));
    constexpr unsigned fields = 15;
    const auto output = device.create_buffer<float4>(times.size() * fields * 2);
    // Separate independent contracts so native optimizer cost is bounded by
    // one query family rather than many repeated material programs in one IR.
    for (unsigned group = 0; group < 5; ++group) {
        std::cout << "runtime parity group=" << group << " recording" << std::endl;
        Kernel1D kernel = [=](BufferRead<float> time, BufferWrite<float4> out) {
            using namespace sowilo::dsl;
            using namespace sowilo::dsl::volume;
            const auto id = dispatch_id().x;
            const auto t = time.read(id);
            const Float3 origin = float3{0, 1.5f, 1.5f}, direction = float3{1, 0, 0};
            for_(2u, [&](UInt side) {
                Var<std::uint32_t> medium = 0u;
                if_(side != 0u, [&] { medium.store(3u); });
                const auto base = (id * 2u + side) * fields;
                Walker current(runtime.tables, runtime.aggregate, origin, direction, Float{8.f}, medium.load(), true,
                               nullptr, true);
                reference::Walker old_walker(legacy, origin, direction, Float{8.f}, medium.load(), true);
                if (group == 0) {
                    const auto a = current.interval(t, Float{8.f}), b = old_walker.interval(t, Float{8.f});
                    out.write(base, make_float4(a.end.load() - b.end.load(),
                                                a.extinction_majorant.load() - b.extinction_majorant.load(),
                                                a.candidate_rate.load() - b.candidate_rate.load(), 0.f));
                    out.write(base + 7u, pack(a.heterogeneous_extinction_control.load() -
                                                  b.heterogeneous_extinction_control.load(),
                                              Float{0.f}));
                    out.write(base + 8u, pack((a.heterogeneous_extinction_minimum.load() -
                                               a.heterogeneous_extinction_control.load()) -
                                                  (b.heterogeneous_extinction_minimum.load() -
                                                   b.heterogeneous_extinction_control.load()),
                                              Float{0.f}));
                    out.write(
                        base + 9u,
                        pack((a.heterogeneous_extinction_bound.load() - a.heterogeneous_extinction_control.load()) -
                                 (b.heterogeneous_extinction_bound.load() - b.heterogeneous_extinction_control.load()),
                             Float{0.f}));
                    const auto midpoint = (t + a.end.load()) * .5f;
                    const auto truth = current.heterogeneous_extinction(midpoint);
                    const auto residual = truth - a.heterogeneous_extinction_control.load();
                    out.write(base + 13u, pack(residual - (a.heterogeneous_extinction_minimum.load() -
                                                           a.heterogeneous_extinction_control.load()),
                                               Float{0.f}));
                    out.write(base + 14u, pack((a.heterogeneous_extinction_bound.load() -
                                                a.heterogeneous_extinction_control.load()) -
                                                   residual,
                                               Float{0.f}));
                }
                if (group == 1) {
                    const auto ca = current.coefficients(t), cb = old_walker.coefficients(t);
                    out.write(base + 1u, pack(ca.extinction.load() - cb.extinction.load(), Float{0.f}));
                    out.write(base + 2u, pack(ca.scattering.load() - cb.scattering.load(), Float{0.f}));
                    out.write(base + 3u, pack(ca.absorption.load() - cb.absorption.load(), Float{0.f}));
                    out.write(base + 4u, pack(ca.emission.load() - cb.emission.load(), Float{0.f}));
                }
                if (group == 2) {
                    out.write(base + 5u, pack(current.grid_emission(t) - old_walker.grid_emission(t), Float{0.f}));
                    out.write(
                        base + 6u,
                        pack(current.heterogeneous_extinction(t) - old_walker.heterogeneous_extinction(t), Float{0.f}));
                }
                if (group == 3) {
                    RuntimePhaseMixture phase(runtime.tables, runtime.aggregate,
                                              RayPoint{origin, direction, Float{t}, Float{8.f}}, medium.load());
                    reference::PhaseMixture old_phase(legacy, RayPoint{origin, direction, Float{t}, Float{8.f}},
                                                      medium.load());
                    const auto incoming = Float3{float3{1, 0, 0}}, outgoing = Float3{float3{0, 1, 0}};
                    const auto p = phase.evaluate(incoming, outgoing);
                    const auto q = old_phase.evaluate(incoming, outgoing);
                    out.write(base + 10u, pack(p.value - q.value.load(), p.pdf.value - q.pdf.value));
                }
                if (group == 4) {
                    const auto ca = current.coefficients(t);
                    // Visit another distance backwards, reset, then return to exactly t.
                    (void)current.interval(Float{.375f}, Float{8.f});
                    (void)current.coefficients(Float{6.5f});
                    current.reset();
                    const auto reset = current.coefficients(t);
                    out.write(base + 11u, pack(reset.extinction.load() - ca.extinction.load(), Float{0.f}));
                    out.write(base + 12u, pack(reset.emission.load() - ca.emission.load(), Float{0.f}));
                }
            });
        };
        check(!kernel.build_error(), "runtime parity kernel recording failed");
        std::cout << "runtime parity group=" << group << " compiling IR_nodes=" << kernel.ir_function().nodes.size()
                  << std::endl;
        const auto pipeline = require(device.compile(kernel, {.initial_threadgroup = {64, 1, 1}}));
        CommandEncoder commands;
        std::cout << "runtime parity group=" << group << " dispatch" << std::endl;
        require(commands.dispatch(pipeline(input, output), unsigned(times.size())));
        require(require(device.submit(std::move(commands))).wait());
        std::cout << "runtime parity group=" << group << " completed" << std::endl;
        const auto values = require(output.download());
        const std::array<std::vector<unsigned>, 5> checked{
            {{0, 7, 8, 9, 13, 14}, {1, 2, 3, 4}, {5, 6}, {10}, {11, 12}}};
        for (unsigned ray = 0; ray < times.size() * 2; ++ray)
            for (const auto field : checked[group]) {
                for (unsigned c = 0; c < (field >= 13 ? 3u : 4u); ++c) {
                    const auto label = "runtime parity t=" + std::to_string(times[ray / 2]) +
                                       " medium=" + std::to_string(ray % 2 ? 3 : 0) +
                                       " field=" + std::to_string(field) + " component=" + std::to_string(c);
                    if (field >= 13)
                        check(values[ray * fields + field][c] >= -2e-6f, label.c_str());
                    else
                        near(values[ray * fields + field][c], 0.f,
                             field == 4 || field == 5 || field == 12 ? 2e-4f : 1e-5f, label.c_str());
                }
            }
    }
    const auto values = require(output.download());
    for (unsigned ray = 0; ray < times.size() * 2; ++ray) {
        for (unsigned f = 0; f < 13; ++f)
            for (unsigned c = 0; c < 4; ++c)
                near(values[ray * fields + f][c], 0.f, f == 4 || f == 5 || f == 12 ? 2e-4f : 1e-5f,
                     "runtime/legacy traversal, material, phase or reset mismatch");
        for (unsigned f = 13; f < 15; ++f)
            for (unsigned c = 0; c < 3; ++c)
                check(values[ray * fields + f][c] >= -2e-6f,
                      "packed residual bounds fail to cover true extinction minus control");
    }
    std::cout << "runtime/reference material, density, thermal/source, activation, phase and cursor parity passed\n";
}
void overflow(Device &device) {
    Medium medium;
    medium.kind = MediumKind::Homogeneous;
    medium.sigma_s = {.004f, .003f, 0.f};
    medium.sigma_a = {.001f, .002f, .005f};
    medium.g = .35f;
    const std::array media{medium};
    std::vector<Volume> regions(96);
    for (auto &r : regions) r.bounds = {{0, 0, 0}, {1, 1, 1}};
    const RuntimeScene scene(device, media, regions);
    const auto output = device.create_buffer<float4>(4);
    Kernel1D kernel = [=](BufferWrite<float4> out) {
        using namespace sowilo::dsl;
        using namespace sowilo::dsl::volume;
        const Float3 origin = float3{0, .5f, .5f}, direction = float3{1, 0, 0};
        MediumRayQuery query(scene.tables, scene.aggregate, origin, direction, Float{2.f});
        TrackingCursor cursor(query);
        auto &query_state = cursor;
        Var<std::uint32_t> count = 0u;
        query_state.for_each_active(Float{.5f},
                                    [&](const RuntimeRayRegionGeometry &) { count.store(count.load() + (1u)); });
        const auto c = cursor.coefficients(Float{.5f});
        out.write(0u, pack(c.extinction.load(), cast<float>(count.load())));
        out.write(1u, pack(c.scattering.load(), cast<float>(query_state.cache_overflow())));
        RuntimePhaseMixture phase(scene.tables, scene.aggregate, RayPoint{origin, direction, Float{.5f}, Float{2.f}});
        const auto p = phase.evaluate(direction, direction);
        out.write(2u, pack(p.value, p.pdf.value));
        out.write(3u, make_float4(cast<float>(phase.overflowed()), cast<float>(phase.cached_regions()), 0.f, 0.f));
    };
    const auto pipeline = require(device.compile(kernel, {.initial_threadgroup = {64, 1, 1}}));
    CommandEncoder commands;
    require(commands.dispatch(pipeline(output), 1u));
    require(require(device.submit(std::move(commands))).wait());
    const auto values = require(output.download());
    for (unsigned c = 0; c < 3; ++c)
        near(values[0][c], 96 * .005f, 2e-6f, "overflow active set lost extinction contributions");
    near(values[1][0], 96 * .004f, 2e-6f, "overflow active set lost red scattering");
    near(values[1][1], 96 * .003f, 2e-6f, "overflow active set lost green scattering");
    check(values[0][3] == 96.f && values[1][3] == 1.f && values[3][0] == 1.f && values[3][1] == 64.f,
          "active/phase overflow did not stream every region");
    const float peak = (1.f + .35f) / (4.f * sowilo::dsl::pi * (1.f - .35f) * (1.f - .35f));
    near(values[2][0], peak, 2e-6f, "overflow RGB phase not normalized");
    near(values[2][1], peak, 2e-6f, "overflow RGB phase not normalized");
    near(values[2][2], 0.f, 0.f, "phase created scattering in a zero channel");
    near(values[2][3], peak, 2e-6f, "overflow full mixture PDF mismatch");
}
void query_cache_geometry(Device &device) {
    Medium physical;
    physical.kind = MediumKind::Homogeneous;
    physical.sigma_s = {.2f, .2f, .2f};
    Medium source;
    source.kind = MediumKind::Homogeneous;
    source.emission = {1.f, 1.f, 1.f};
    const std::array media{physical, source};
    std::array<Volume, 3> regions{};
    regions[0].bounds = {{0, 0, 0}, {4, 1, 1}};
    regions[1].medium_index = 1u;
    regions[1].bounds = {{1, 0, 0}, {2, 1, 1}};
    regions[2].medium_index = 1u;
    regions[2].boundary_medium = true;
    regions[2].bounds = {{0, 0, 0}, {1, 1, 1}};
    regions[2].object_to_world(0, 0) = 1e-38f;
    // A legal finite frame becomes non-finite only at a later ray point.
    // Extinction-only queries elide this source's coefficients, but retain its
    // numerical-status contract. The finite source separately tests entry cuts.
    const auto local_direction = transform_vector(inverse_affine(regions[2].object_to_world), Vec3{1, 0, 0});
    check(std::isfinite(local_direction[0] * .5f) && !std::isfinite(local_direction[0] * 3.5f),
          "source-only cache fixture no longer has a finite-to-overflow local point");
    const RuntimeScene scene(device, media, regions);
    const std::vector<float> times{.25f, .5f, 1.f, 1.5f, 2.f, 3.5f, .5f};
    const auto input = require(device.create_buffer<float>(times));
    std::array<std::vector<uint4>, 2> results;
    for (unsigned variant = 0; variant < 2; ++variant) {
        const auto output = device.create_buffer<uint4>(times.size() * 2u * 2u);
        Kernel1D kernel = [=](BufferRead<float> positions, BufferWrite<uint4> out) {
            using namespace sowilo::dsl;
            using namespace sowilo::dsl::volume;
            const auto id = dispatch_id().x;
            Var<std::uint32_t> medium = 0u;
            if_(id == 1u, [&] { medium.store(2u); });
            MediumRayQuery query(scene.tables, scene.aggregate, Float3{float3{0, .5f, .5f}}, Float3{float3{1, 0, 0}},
                                 Float{4.f}, medium.load());
            TrackingCursor cursor(query);
            auto &query_state = cursor;
            for_(unsigned(times.size()), [&](UInt index) {
                if (variant == 0u) query_state.reset();
                const auto t = positions.read(index);
                Var<std::uint32_t> bounds = 0u, leaves = 0u;
                const auto next = query_state.next_entry(t, Float{4.f}, &bounds, &leaves);
                query_state.for_each_active(t, [&](const RuntimeRayRegionGeometry &) {}, &bounds, &leaves);
                const auto c = cursor.coefficients(t);
                const auto base = (id * unsigned(times.size()) + index) * 2u;
                out.write(base, make_uint4(bitcast<unsigned>(extract<0>(c.scattering.load())),
                                           bitcast<unsigned>(extract<1>(c.scattering.load())),
                                           bitcast<unsigned>(extract<2>(c.scattering.load())),
                                           cast<unsigned>(query_state.geometry_failed())));
                out.write(base + 1u, make_uint4(bitcast<unsigned>(next), bounds.load(), leaves.load(), 0u));
            });
        };
        check(!kernel.build_error(), "source-only cache geometry kernel recording failed");
        const auto pipeline = require(device.compile(kernel, {.fast_math = false, .initial_threadgroup = {64, 1, 1}}));
        CommandEncoder commands;
        require(commands.dispatch(pipeline(input, output), 2u));
        require(require(device.submit(std::move(commands))).wait());
        results[variant] = require(output.download());
    }
    for (unsigned medium = 0; medium < 2; ++medium)
        for (unsigned i = 0; i < times.size(); ++i) {
            const auto row = (medium * times.size() + i) * 2u;
            const bool failed = numerical_checks && medium && i >= 5u;
            for (unsigned component = 0; component < 4; ++component)
                check(results[0][row][component] == results[1][row][component],
                      "source-only cached/cold numerical status or coefficient raw bits differ");
            check(results[0][row + 1u][0] == results[1][row + 1u][0],
                  "source-only certificate changed tracker next-entry raw bits");
            check(results[1][row][3] == unsigned(failed),
                  "source-only local overflow was elided or failed before its actual point");
            for (unsigned component = 0; component < 3; ++component) {
                const auto value = std::bit_cast<float>(results[1][row][component]);
                check(failed ? std::isnan(value) : value == .2f,
                      "source-only cache changed physical scattering or failure classification");
            }
            const auto next = std::bit_cast<float>(results[1][row + 1u][0]);
            check(numerical_checks && medium && i == 6u ? std::isnan(next) : next == 4.f,
                  "geometric entry leaked into tracker next-entry or reset cleared sticky failure");
        }
    auto bounds = [&](unsigned medium, unsigned i) { return results[1][(medium * times.size() + i) * 2u + 1u][1]; };
    check(bounds(0u, 1u) == 0u && bounds(0u, 5u) == 0u, "ordinary certified interval did not reuse its active cache");
    for (unsigned i : std::array{2u, 6u})
        check(bounds(0u, i) > 0u, "source-only entry or reverse query skipped its geometry refresh");
    for (unsigned i : std::array{3u, 4u})
        check((bounds(0u, i) > 0u) == numerical_checks,
              "excluded source geometry refresh must follow numerical diagnostics");
    if constexpr (numerical_checks)
        for (unsigned i = 1; i < 5; ++i)
            check(bounds(1u, i) > 0u, "active excluded geometry incorrectly reused a multi-point window");
    std::cout << "source-only entry certificates, finite-to-overflow checks and sticky numerical status passed"
              << std::endl;
}
void prepared_event_ownership(Device &device, unsigned count) {
    Medium medium;
    medium.kind = MediumKind::Homogeneous;
    medium.sigma_s = {.2f, .3f, .4f};
    medium.g = .25f;
    const std::vector<Volume> regions(count, Volume{.bounds = {{0, 0, 0}, {2, 1, 1}}});
    const RuntimeScene scene(device, std::array{medium}, regions);
    const auto output = device.create_buffer<uint4>(9u);
    Kernel1D kernel = [=](BufferWrite<uint4> out) {
        using namespace sowilo::dsl;
        using namespace sowilo::dsl::volume;
        Var<runes::float3> origin = float3{0, .5f, .5f};
        const Float3 incoming = float3{1, 0, 0}, outgoing = float3{0, 1, 0};
        VolumeRecords statistics;
        RuntimePhaseMixture first(scene.tables, scene.aggregate,
                                  RayPoint{origin.load(), incoming, Float{.5f}, Float{2.f}}, UInt{0u},
                                  &statistics.query);
        const auto before = first.evaluate(incoming, outgoing);
        const auto sampled_before = first.sample(incoming, Float{.37f}, Float{.43f}, Float{.61f});
        auto bits = [&](V3 value, F fourth) {
            return make_uint4(bitcast<unsigned>(extract<0>(value)), bitcast<unsigned>(extract<1>(value)),
                              bitcast<unsigned>(extract<2>(value)), bitcast<unsigned>(fourth));
        };
        out.write(0u, bits(before.value, before.pdf.value));
        out.write(2u, bits(sampled_before, Float{0.f}));

        // Mutating the original storage and consuming independent events must
        // neither rebind this event's geometry snapshot nor share its cache.
        origin.store(float3{8, .5f, .5f});
        RuntimePhaseMixture vacuum(scene.tables, scene.aggregate,
                                   RayPoint{origin.load(), incoming, Float{.5f}, Float{2.f}});
        const auto empty = vacuum.evaluate(incoming, outgoing);
        out.write(6u, bits(vacuum.scattering_coefficient(), cast<float>(empty.pdf.measure)));
        origin.store(float3{std::numeric_limits<float>::quiet_NaN(), .5f, .5f});
        RuntimePhaseMixture failed(scene.tables, scene.aggregate,
                                   RayPoint{origin.load(), incoming, Float{.5f}, Float{2.f}});
        const auto failed_before = failed.evaluate(incoming, outgoing);

        const auto after = first.evaluate(incoming, outgoing);
        const auto sampled_after = first.sample(incoming, Float{.37f}, Float{.43f}, Float{.61f});
        out.write(1u, bits(after.value, after.pdf.value));
        out.write(3u, bits(sampled_after, Float{0.f}));
        out.write(4u, bits(first.scattering_coefficient(), cast<float>(first.cached_regions())));
        const auto failed_sample = failed.sample(incoming, Float{.37f}, Float{.43f}, Float{.61f});
        const auto failed_after = failed.evaluate(incoming, outgoing);
        out.write(5u, make_uint4(cast<unsigned>(first.overflowed()), cast<unsigned>(first.geometry_failed()),
                                 cast<unsigned>(failed.geometry_failed()), cast<unsigned>(vacuum.geometry_failed())));
        out.write(7u, make_uint4(cast<unsigned>(!finite3(failed_before.value) & !finite3(failed_after.value) &
                                                !finite3(failed_sample) & !finite3(failed.scattering_coefficient())),
                                 failed_before.pdf.measure, failed_after.pdf.measure,
                                 cast<unsigned>(failed.geometry_failed())));
        out.write(8u, make_uint4(statistics.query.extinction_queries.load(), statistics.query.intervals.load(),
                                 statistics.query.emission_queries.load(), 0u));
    };
    check(!kernel.build_error(), "prepared event ownership kernel recording failed");
    const auto pipeline = require(device.compile(kernel, {.fast_math = false, .initial_threadgroup = {64, 1, 1}}));
    CommandEncoder commands;
    require(commands.dispatch(pipeline(output), 1u));
    require(require(device.submit(std::move(commands))).wait());
    const auto rows = require(output.download());
    for (unsigned c = 0; c < 4; ++c) {
        check(rows[0][c] == rows[1][c], "another event changed an existing event's physical value or PDF");
        check(rows[2][c] == rows[3][c], "repeated event sampling changed its fixed random-dimension result");
        check(rows[6][c] == 0u, "independent vacuum event inherited scattering or a valid phase PDF");
    }
    for (unsigned c = 0; c < 3; ++c)
        check(std::bit_cast<float>(rows[4][c]) > 0.f, "event lost complete physical scattering");
    check(std::bit_cast<float>(rows[4][3]) == float(std::min(count, 64u)),
          "event cache did not retain its physical-region capacity");
    check(rows[5][0] == unsigned(count > 64u) && rows[5][1] == 0u && rows[5][2] == unsigned(numerical_checks) &&
              rows[5][3] == 0u,
          "prepared event overflow or failure leaked between independent owners");
    if constexpr (numerical_checks)
        check(rows[7][0] == 1u && rows[7][1] == 0u && rows[7][2] == 0u && rows[7][3] == 1u,
              "repeated phase evaluate/sample cleared an event's numerical failure");
    check(rows[8][0] == (count > 64u ? 6u : 1u) && rows[8][1] == 0u && rows[8][2] == 0u && rows[8][3] == 0u,
          "prepared event cache reuse changed physical-query statistics");
}
void cursor_ownership(Device &device) {
    Medium medium;
    medium.kind = MediumKind::Homogeneous;
    medium.sigma_s = {.2f, .3f, .4f};
    Volume region;
    region.bounds = {{0, 0, 0}, {2, 1, 1}};
    const RuntimeScene scene(device, std::array{medium}, std::array{region});
    const auto output = device.create_buffer<float4>(5u);
    Kernel1D kernel = [=](BufferWrite<float4> out) {
        using namespace sowilo::dsl;
        using namespace sowilo::dsl::volume;
        const MediumRayQuery query(scene.tables, scene.aggregate, Float3{float3{0, .5f, .5f}}, Float3{float3{1, 0, 0}},
                                   Float{2.f});
        TrackingCursor a(query), b(query);
        (void)a.interval(Float{.25f}, Float{2.f});
        const auto first = a.coefficients(Float{.25f});
        (void)b.interval(Float{1.5f}, Float{2.f});
        (void)b.coefficients(Float{1.5f});
        b.reset();
        Var<std::uint32_t> bounds = 0u, leaves = 0u;
        a.for_each_active(Float{.5f}, [&](const RuntimeRayRegionGeometry &) {}, &bounds, &leaves);
        out.write(0u, pack(first.scattering.load(), cast<float>(bounds.load())));
        out.write(1u, pack(b.coefficients(Float{.125f}).scattering.load(), cast<float>(leaves.load())));
        // A failed cursor must retain its error after reset, without poisoning
        // another cursor or the immutable geometric descriptor they share.
        (void)a.next_entry(runtime_geometry_nan(), Float{2.f});
        a.reset();
        out.write(2u, pack(a.coefficients(Float{.5f}).scattering.load(), cast<float>(a.geometry_failed())));
        out.write(3u, pack(b.coefficients(Float{.5f}).scattering.load(), cast<float>(b.geometry_failed())));
        out.write(4u, make_float4(cast<float>(query.geometry_failed()), cast<float>(a.cached_count()),
                                  cast<float>(b.cached_count()), 0.f));
    };
    check(!kernel.build_error(), "independent cursor kernel recording failed");
    const auto pipeline = require(device.compile(kernel, {.fast_math = false, .initial_threadgroup = {64, 1, 1}}));
    CommandEncoder commands;
    require(commands.dispatch(pipeline(output), 1u));
    require(require(device.submit(std::move(commands))).wait());
    const auto rows = require(output.download());
    for (unsigned c = 0; c < 3; ++c) {
        const auto expected = std::array{.2f, .3f, .4f}[c];
        for (unsigned row : std::array{0u, 1u, 3u})
            near(rows[row][c], expected, 0.f, "independent cursor changed coefficients");
        if constexpr (numerical_checks) check(std::isnan(rows[2][c]), "reset cleared a cursor's sticky failure");
    }
    check(rows[0][3] == 0.f && rows[1][3] == 0.f, "reset of another cursor invalidated the active-set certificate");
    check(rows[2][3] == float(numerical_checks) && rows[3][3] == 0.f && rows[4][0] == 0.f,
          "cursor numerical failure leaked into another owner");
    check(rows[4][1] == float(!numerical_checks) && rows[4][2] == 1.f,
          "cursor reset or failure changed another cursor's active set");
    prepared_event_ownership(device, 3u);
    prepared_event_ownership(device, 69u);
}

void query_roles(Device &device) {
    nanovdb::tools::build::FloatGrid attributes(.25f);
    auto accessor = attributes.getAccessor();
    accessor.setValue({0, 0, 0}, .75f);
    const auto handle = nanovdb::tools::createNanoGrid(attributes);
    auto material = std::make_shared<MediumMaterial>();
    material->extinction = {.4f, .8f, 1.2f};
    const auto attribute =
        field_grid({std::make_shared<FieldAsset>(prepare_field_asset(handle, runes::identity_matrix<4>())),
                    runes::identity_matrix<4>()});
    material->albedo = field_rgb(attribute, attribute, attribute);
    Medium medium;
    medium.kind = MediumKind::Homogeneous;
    medium.material = material;
    medium.emission = {1, 2, 3};
    Volume region;
    region.bounds = {{0, 0, 0}, {2, 1, 1}};
    const RuntimeScene scene(device, std::array{medium}, std::array{region});
    const auto output = device.create_buffer<float4>(8u);
    std::array<std::size_t, 2> nodes{};
    for (unsigned role = 0; role < 2u; ++role) {
        Kernel1D kernel = [=](BufferWrite<float4> out) {
            using namespace sowilo::dsl;
            using namespace sowilo::dsl::volume;
            // Even an emission-enabled shared query must not make a shadow
            // cursor prepare source/scattering metadata or vary its fast path.
            const MediumRayQuery query(scene.tables, scene.aggregate, Float3{float3{0, .5f, .5f}},
                                       Float3{float3{1, 0, 0}}, Float{2.f}, UInt{0u}, true);
            TrackingCursor cursor(query, nullptr, true, role ? QueryRole::Transport : QueryRole::Extinction);
            const auto interval = cursor.interval(Float{.25f}, Float{2.f});
            const auto base = role * 4u;
            out.write(base, pack(interval.homogeneous_extinction.load(), interval.end.load()));
            out.write(base + 1u,
                      pack(interval.scattering_average.load(), cast<float>(interval.scattering_varying.load())));
            out.write(base + 2u, pack(interval.homogeneous_emission.load(), interval.grid_source_bound.load()));
            out.write(base + 3u, make_float4(cast<float>(interval.heterogeneous.load()),
                                             cast<float>(interval.emission_varying.load()),
                                             interval.extinction_majorant.load(), interval.candidate_rate.load()));
        };
        check(!kernel.build_error(), "query role kernel recording failed");
        nodes[role] = kernel.ir_function().nodes.size();
        const auto pipeline = require(device.compile(kernel, {.fast_math = false, .initial_threadgroup = {64, 1, 1}}));
        CommandEncoder commands;
        require(commands.dispatch(pipeline(output), 1u));
        require(require(device.submit(std::move(commands))).wait());
    }
    const auto rows = require(output.download());
    for (unsigned c = 0; c < 3; ++c) {
        near(rows[0][c], std::array{.4f, .8f, 1.2f}[c], 0.f, "shadow constant extinction changed");
        near(rows[4][c], rows[0][c], 0.f, "query role changed physical extinction");
        near(rows[1][c], 0.f, 0.f, "shadow prepared a scattering proxy");
        near(rows[2][c], 0.f, 0.f, "shadow prepared an emission source");
        check(rows[5][c] > 0.f, "transport query lost its conservative scattering support");
        near(rows[6][c], std::array{1.f, 2.f, 3.f}[c], 0.f, "transport query lost independent emission");
    }
    check(rows[1][3] == 0.f && rows[2][3] == 0.f && rows[3][0] == 0.f && rows[3][1] == 0.f,
          "spatial albedo or emission contaminated the shadow homogeneous fast path");
    check(rows[5][3] == 1.f && rows[7][0] == 1.f,
          "transport query incorrectly treated spatial scattering as homogeneous");
    check(nodes[0] < nodes[1], "extinction role still recorded scattering/source preparation");
    std::cout << "query roles shadow_nodes=" << nodes[0] << " transport_nodes=" << nodes[1] << std::endl;
}

void query_cache(Device &device) {
    nanovdb::tools::build::FloatGrid raw_a(0.f), raw_b(0.f);
    auto a = raw_a.getAccessor(), b = raw_b.getAccessor();
    for (int x = 0; x < 8; ++x)
        for (int y = 0; y < 2; ++y)
            for (int z = 0; z < 2; ++z) {
                a.setValue({x, y, z}, .1f + .02f * x);
                b.setValue({x, y, z}, .6f + .04f * x);
            }
    // Different tree layouts ensure a stale slot cannot safely reuse another
    // asset's node offsets even when its local voxel keys are identical.
    b.setValue({0, 128, 0}, .7f);
    const auto handle_a = nanovdb::tools::createNanoGrid(raw_a), handle_b = nanovdb::tools::createNanoGrid(raw_b);
    Medium first;
    first.kind = MediumKind::Grid;
    first.sigma_s = {.2f, .2f, .2f};
    first.grid = std::make_shared<DensityGrid>(prepare_density_grid(handle_a, runes::identity_matrix<4>()));
    Medium second = first;
    second.grid = std::make_shared<DensityGrid>(prepare_density_grid(handle_b, runes::identity_matrix<4>()));
    const std::array media{first, second};
    std::array<Volume, 2> regions{};
    regions[1].medium_index = 1u;
    regions[1].boundary_medium = true;
    regions[1].object_to_world(0, 3) = 4.f;
    check(first.grid->bounds().min[0] == -1.f && first.grid->bounds().max[0] == 8.f &&
              second.grid->bounds().min[0] == -1.f && second.grid->bounds().max[0] == 8.f,
          "cache fixture physical x support changed");
    const RuntimeScene scene(device, media, regions);
    const std::vector<float> times{.25f, .75f,  .5f,   1.25f, 2.f, 3.f,  4.5f,  5.5f,
                                   8.f,  8.25f, 9.25f, 4.75f, .5f, 1.5f, 8.25f, 12.f};
    const auto input = require(device.create_buffer<float>(times));
    std::array<std::vector<uint4>, 2> results;
    for (unsigned variant = 0; variant < 2; ++variant) {
        const auto output = device.create_buffer<uint4>(times.size() * 2u * 2u);
        Kernel1D kernel = [=](BufferRead<float> positions, BufferWrite<uint4> out) {
            using namespace sowilo::dsl;
            using namespace sowilo::dsl::volume;
            const auto id = dispatch_id().x;
            Var<std::uint32_t> medium = 0u;
            if_(id == 1u, [&] { medium.store(2u); });
            MediumRayQuery query(scene.tables, scene.aggregate, Float3{float3{0, .5f, .5f}}, Float3{float3{1, 0, 0}},
                                 Float{14.f}, medium.load());
            RuntimeRayQueryState query_state(query, QueryRole::Transport, true);
            for_(unsigned(times.size()), [&](UInt index) {
                const auto t = positions.read(index);
                // Variant zero is the same uploaded data and arithmetic with
                // a cold geometry/reader state before every observation.
                if (variant == 0u) query_state.reset();
                if_(index == 12u, [&] { query_state.reset(); });
                Var<std::uint32_t> bounds = 0u, leaves = 0u, roots = 0u, active = 0u, fingerprint = 0u;
                Var<float> limit = 14.f;
                if_((index == 0u) | (index == 3u), [&] { limit.store(2.f); });
                const auto next = query_state.next_entry(t, limit.load(), &bounds, &leaves);
                Var<float> sum = 0.f;
                query_state.for_each_active(
                    t,
                    [&](const RuntimeRayRegionGeometry &ray) {
                        sum.store(sum.load() + (ray.density(t, &roots) * cast<float>(ray.region.id + 1u)));
                        active.store(active.load() + (1u));
                        fingerprint.store(fingerprint.load() * 17u + ray.region.id + 1u);
                    },
                    &bounds, &leaves);
                const auto base = (id * unsigned(times.size()) + index) * 2u;
                out.write(base, make_uint4(bitcast<unsigned>(sum.load()), active.load(), fingerprint.load(),
                                           bitcast<unsigned>(next)));
                out.write(base + 1u, make_uint4(bounds.load(), leaves.load(), roots.load(),
                                                cast<unsigned>(query_state.geometry_failed())));
            });
        };
        check(!kernel.build_error(), "query cache kernel recording failed");
        const auto &allocations = kernel.ir_function().private_allocations;
        unsigned density_arrays = 0u;
        for (const auto &allocation : allocations)
            if (allocation.element_type == runes::ir::type_of<uint4>() && allocation.count == 2u) ++density_arrays;
        check(density_arrays == 3u, "ray query did not record exactly three bucket-sized density cache levels");
        std::cout << "query cache variant=" << variant << " IR_nodes=" << kernel.ir_function().nodes.size()
                  << " private_allocations=" << allocations.size() << " density_cache_lane_bytes=96 compiling"
                  << std::endl;
        const auto pipeline = require(device.compile(kernel, {.fast_math = false, .initial_threadgroup = {64, 1, 1}}));
        CommandEncoder commands;
        require(commands.dispatch(pipeline(input, output), 2u));
        require(require(device.submit(std::move(commands))).wait());
        results[variant] = require(output.download());
    }
    auto native_a = handle_a.grid<float>()->getAccessor(), native_b = handle_b.grid<float>()->getAccessor();
    nanovdb::math::SampleFromVoxels<decltype(native_a), 1, false> sample_a(native_a), sample_b(native_b);
    for (unsigned medium = 0; medium < 2; ++medium)
        for (unsigned i = 0; i < times.size(); ++i) {
            const auto row = (medium * times.size() + i) * 2u;
            for (unsigned channel = 0; channel < 4; ++channel)
                check(results[0][row][channel] == results[1][row][channel],
                      "cache changed density, activation/order or next entry raw bits");
            const float t = times[i];
            const bool active_a = t < 8.f, active_b = medium && t >= 3.f && t < 12.f;
            const float expected = (active_a ? sample_a(nanovdb::Vec3f(t, .5f, .5f)) : 0.f) +
                                   (active_b ? 2.f * sample_b(nanovdb::Vec3f(t - 4.f, .5f, .5f)) : 0.f);
            const auto oracle_label =
                "cached density differs from official NanoVDB interpolation at t=" + std::to_string(t) +
                " medium=" + std::to_string(medium) + " actual_bits=" + std::to_string(results[1][row][0]) +
                " expected_bits=" + std::to_string(std::bit_cast<unsigned>(expected));
            // Official NanoVDB uses nested lerps; the device reader sums eight corner
            // weights. The nonnegative fixture admits a small FP32 rounding
            // difference (the t=4.75 overlap differs by two ULPs). Cold/cache
            // parity above stays bit-exact, and exact zero remains exact here.
            const auto actual = std::bit_cast<float>(results[1][row][0]);
            const auto expected_bits = std::bit_cast<unsigned>(expected), actual_bits = results[1][row][0];
            const auto ulps = actual_bits > expected_bits ? actual_bits - expected_bits : expected_bits - actual_bits;
            check(std::isfinite(actual) && actual >= 0.f && (expected == 0.f ? actual == 0.f : ulps <= 4u),
                  oracle_label.c_str());
            check(results[1][row][1] == unsigned(active_a) + unsigned(active_b),
                  "half-open boundary/medium activation changed");
            check(results[0][row + 1u][3] == 0u && results[1][row + 1u][3] == 0u, "cache produced a geometry failure");
        }
    // Same certified active interval and the same NanoVDB leaf: neither BVH
    // traversal nor root search repeats. Backwards movement inside that same
    // interval is allowed; crossing its lower endpoint refreshes the slots.
    for (unsigned medium = 0; medium < 2; ++medium)
        for (unsigned i : std::array{2u, 3u, 4u, 6u, 7u, 9u, 10u, 13u}) {
            const auto row = (medium * times.size() + i) * 2u + 1u;
            check(results[1][row][0] == 0u && results[1][row][1] == 0u && results[1][row][2] == 0u,
                  "stable query interval repeated BVH traversal or NanoVDB root search");
        }
    for (unsigned medium = 0; medium < 2; ++medium) {
        const auto row = (medium * times.size() + 1u) * 2u + 1u;
        check(results[1][row][0] > 0u && results[1][row][2] == 0u,
              "expanding the short entry limit did not rescan or discarded the density cache");
        const auto shortened = (medium * times.size() + 3u) * 2u;
        check(std::bit_cast<float>(results[1][shortened][3]) == 2.f && results[1][shortened + 1u][0] == 0u,
              "short next-entry request shrank the reusable certificate");
    }
    check(results[1][(times.size() + 5u) * 2u + 1u][0] > 0u,
          "exact entry endpoint did not refresh boundary activation");
    for (unsigned medium = 0; medium < 2; ++medium)
        for (unsigned i : std::array{0u, 8u, 11u, 12u, 14u}) {
            const auto row = (medium * times.size() + i) * 2u + 1u;
            check(results[1][row][0] > 0u, "boundary/backwards query did not refresh its activity certificate");
            if (results[1][row - 1u][1])
                check(results[1][row][2] > 0u, "refreshed slot retained another grid's node cache");
        }
    for (unsigned variant = 0; variant < 2; ++variant) {
        std::array<unsigned, 3> totals{};
        for (unsigned row = 1; row < results[variant].size(); row += 2u)
            for (unsigned component = 0; component < 3; ++component)
                totals[component] += results[variant][row][component];
        std::cout << "query cache variant=" << variant << " bounds_tests=" << totals[0] << " leaf_visits=" << totals[1]
                  << " root_searches=" << totals[2] << std::endl;
    }
    std::cout << "query cache raw parity, official density, interval reuse, reverse order and slot invalidation passed"
              << std::endl;
    query_cache_geometry(device);
}
void query_cache_overflow(Device &device) {
    Medium medium;
    medium.kind = MediumKind::Homogeneous;
    medium.sigma_s = {.004f, .003f, 0.f};
    const std::array media{medium};
    std::vector<Volume> regions(96);
    for (auto &region : regions) region.bounds = {{0, 0, 0}, {1, 1, 1}};
    const RuntimeScene scene(device, media, regions);
    const auto output = device.create_buffer<float4>(2u);
    Kernel1D kernel = [=](BufferWrite<float4> out) {
        using namespace sowilo::dsl;
        using namespace sowilo::dsl::volume;
        MediumRayQuery query(scene.tables, scene.aggregate, Float3{float3{0, .5f, .5f}}, Float3{float3{1, 0, 0}},
                             Float{2.f});
        TrackingCursor cursor(query);
        auto &query_state = cursor;
        for_(2u, [&](UInt index) {
            const auto t = .25f + .5f * cast<float>(index);
            (void)query_state.next_entry(t, Float{2.f});
            Var<std::uint32_t> count = 0u;
            query_state.for_each_active(t, [&](const RuntimeRayRegionGeometry &) { count.store(count.load() + (1u)); });
            const auto c = cursor.coefficients(t);
            out.write(index, pack(c.scattering.load(), cast<float>(count.load())));
        });
    };
    check(!kernel.build_error(), "overflow cache kernel recording failed");
    unsigned density_arrays = 0u;
    for (const auto &allocation : kernel.ir_function().private_allocations)
        if (allocation.element_type == runes::ir::type_of<uint4>()) {
            check(allocation.count == 64u, "density cache exceeds the logical region capacity");
            ++density_arrays;
        }
    check(density_arrays == 3u, "cursor must record three generic density cache levels");
    const auto pipeline = require(device.compile(kernel, {.fast_math = false, .initial_threadgroup = {64, 1, 1}}));
    CommandEncoder commands;
    require(commands.dispatch(pipeline(output), 1u));
    require(require(device.submit(std::move(commands))).wait());
    const auto values = require(output.download());
    for (const auto &value : values) {
        check(value[3] == 96.f, "interval cache truncated overflow activity");
        near(value[0], 96 * .004f, 2e-6f, "overflow interval cache lost red scattering");
        near(value[1], 96 * .003f, 2e-6f, "overflow interval cache lost green scattering");
        near(value[2], 0.f, 0.f, "overflow interval cache created a zero-channel contribution");
    }
}
// Compare recording specializations using the same uploaded resources. The
// variants are separate kernels; no scene-count or per-dispatch specialization
// changes traversal, geometry checks, statistics or physical arithmetic.
void capability_bit_parity(Device &device, const RuntimeScene &scene, const char *label, bool source_only = false) {
    constexpr unsigned rows = 20, samples = 6;
    const auto infinity = std::numeric_limits<float>::infinity(), nan = std::numeric_limits<float>::quiet_NaN();
    const std::array<float4, samples * 2> rays{{
        {0, .5f, .5f, .5f},
        {1, 0, 0, 4},
        {0, .5f, .5f, 0},
        {1, 0, 0, 4},
        {0, .5f, .5f, 3},
        {1, 0, 0, 4},
        {infinity, .5f, .5f, .5f},
        {1, 0, 0, 4},
        {0, .5f, .5f, .5f},
        {infinity, 0, 0, 4},
        {0, .5f, .5f, nan},
        {1, 0, 0, 4},
    }};
    const auto input = require(device.create_buffer<float4>(std::span{rays}));
    const auto output = device.create_buffer<uint4>(samples * rows);
    std::array<std::vector<uint4>, 2> values;
    std::array<std::size_t, 2> nodes{}, captures{};
    for (unsigned variant = 0; variant < 2; ++variant) {
        auto tables = scene.tables;
        const auto aggregate = scene.aggregate;
        Kernel1D kernel = [=](BufferRead<float4> ray_data, BufferWrite<uint4> out) {
            using namespace sowilo::dsl;
            using namespace sowilo::dsl::volume;
            const auto id = dispatch_id().x;
            const auto base = id * rows;
            const auto origin = ray_data.read(id * 2u), direction = ray_data.read(id * 2u + 1u);
            const Float t = extract<3>(origin), limit = extract<3>(direction);
            VolumeRecords statistics;
            Walker walker(tables, aggregate, xyz(origin), xyz(direction), limit, UInt{0u}, true, &statistics.query,
                          true);
            auto raw = [&](unsigned row, V4 value) {
                out.write(base + row,
                          make_uint4(bitcast<unsigned>(extract<0>(value)), bitcast<unsigned>(extract<1>(value)),
                                     bitcast<unsigned>(extract<2>(value)), bitcast<unsigned>(extract<3>(value))));
            };
            auto rgb = [&](unsigned row, V3 value) { raw(row, pack(value, Float{0.f})); };
            const auto interval = walker.interval(t, limit);
            raw(0u, make_float4(interval.end.load(), interval.extinction_majorant.load(),
                                interval.candidate_rate.load(), interval.grid_source_bound.load()));
            rgb(1u, interval.heterogeneous_extinction_bound.load());
            rgb(2u, interval.heterogeneous_extinction_minimum.load());
            rgb(3u, interval.heterogeneous_extinction_average.load());
            rgb(4u, interval.heterogeneous_extinction_control.load());
            rgb(5u, interval.scattering_average.load());
            rgb(6u, interval.homogeneous_extinction.load());
            rgb(7u, interval.homogeneous_scattering.load());
            rgb(8u, interval.homogeneous_emission.load());
            out.write(base + 9u, make_uint4(cast<unsigned>(interval.heterogeneous.load()),
                                            cast<unsigned>(interval.scattering_varying.load()),
                                            cast<unsigned>(interval.emission_varying.load()),
                                            cast<unsigned>(walker.geometry_failed())));
            const auto coefficients = walker.coefficients(t);
            rgb(10u, coefficients.extinction.load());
            rgb(11u, coefficients.scattering.load());
            rgb(12u, coefficients.absorption.load());
            rgb(13u, coefficients.emission.load());
            rgb(14u, walker.scattering(t));
            rgb(15u, walker.heterogeneous_extinction(t));
            rgb(16u, walker.grid_emission(t));
            out.write(base + 17u,
                      make_uint4(statistics.query.extinction_queries.load(), statistics.query.intervals.load(),
                                 statistics.query.emission_queries.load(), 0u));
            out.write(base + 18u, make_uint4(statistics.events.direct_tracking_events.load(),
                                             statistics.connections.direct_connections.load(), walker.cached_count(),
                                             cast<unsigned>(walker.cache_overflow())));
            Var<std::uint32_t> invalid = 0u;
            check_interval(t, interval.end.load(), invalid);
            out.write(base + 19u, make_uint4(cast<unsigned>(walker.geometry_failed()), invalid.load(), 0u, 0u));
        };
        check(!kernel.build_error(), "runtime capability bit-parity kernel recording failed");
        nodes[variant] = kernel.ir_function().nodes.size();
        captures[variant] = kernel.captures().size();
        std::cout << "runtime capability fixture=" << label << " variant=" << variant << " IR_nodes=" << nodes[variant]
                  << " captures=" << captures[variant] << " compiling" << std::endl;
        const auto compile_begin = std::chrono::steady_clock::now();
        ir::CompilationDiagnostics diagnostics;
        const auto shader = require(device.compile(kernel, {.fast_math = false,
                                                            .initial_threadgroup = {64, 1, 1},
                                                            .optimize_ir = variant != 0u,
                                                            .diagnostics = &diagnostics}));
        nodes[variant] = diagnostics.preparation.optimized.nodes;
        const auto compile_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - compile_begin).count();
        CommandEncoder commands;
        require(commands.dispatch(shader(input, output), samples));
        require(require(device.submit(std::move(commands))).wait());
        values[variant] = require(output.download());
        std::cout << "runtime capability fixture=" << label << " variant=" << variant << " compile_ms=" << compile_ms
                  << " completed" << std::endl;
    }
    check(nodes[1] < nodes[0], "runtime derived capabilities did not reduce cursor IR");
    check(captures[1] <= captures[0], "runtime capability pruning increased used shader resources");
    for (unsigned sample = 0; sample < samples; ++sample)
        for (unsigned row = 0; row < rows; ++row)
            for (unsigned c = 0; c < 4; ++c) {
                const auto a = values[0][sample * rows + row][c], b = values[1][sample * rows + row][c];
                // Float NaN payloads need not be identical between independently
                // compiled kernels. Every finite value, integer flag and counter is
                // compared by raw bits, including signed zero and subnormal results.
                const bool floating = row < 9u || (row >= 10u && row <= 16u);
                if (a != b && !(floating && std::isnan(std::bit_cast<float>(a)) && std::isnan(std::bit_cast<float>(b))))
                    throw std::runtime_error(std::string("runtime capability parity fixture=") + label +
                                             " sample=" + std::to_string(sample) + " row=" + std::to_string(row) +
                                             " component=" + std::to_string(c));
            }
    const auto interval_failure = volume_failure_flag | failure_bit(NumericalFailure::VolumeInterval);
    for (unsigned sample = 0; sample < samples; ++sample) {
        const auto base = sample * rows;
        const auto &actual = values[1];
        check(actual[base + 17u][0] == 3u && actual[base + 17u][1] == 1u && actual[base + 17u][2] == 1u &&
                  actual[base + 17u][3] == 0u && actual[base + 18u][0] == 0u && actual[base + 18u][1] == 0u,
              "runtime capability query statistics changed");
        if (sample < 3u || !numerical_checks)
            check(actual[base + 9u][3] == 0u && actual[base + 19u][0] == 0u && actual[base + 19u][1] == 0u,
                  "valid or unchecked runtime query reported geometry failure");
        else {
            check(actual[base + 9u][3] == 1u && actual[base + 19u][0] == 1u &&
                      actual[base + 19u][1] == interval_failure,
                  "capability pruning hid a geometry/interval failure");
            check(std::isnan(std::bit_cast<float>(actual[base][0])),
                  "capability geometry failure retained a finite interval");
            for (unsigned row = 10u; row <= 16u; ++row)
                for (unsigned c = 0; c < 3; ++c)
                    check(std::isnan(std::bit_cast<float>(actual[base + row][c])),
                          "capability pruning returned vacuum from a failed physical/source query");
        }
    }
    const auto &actual = values[1];
    if (source_only) {
        for (unsigned c = 0; c < 3; ++c) {
            check(actual[10u][c] == std::bit_cast<unsigned>(0.f) && actual[11u][c] == std::bit_cast<unsigned>(0.f),
                  "independent source capability fixture has physical extinction/scattering");
            check(std::bit_cast<float>(actual[13u][c]) > 0.f && std::bit_cast<float>(actual[16u][c]) > 0.f,
                  "independent source capability fixture lost emission support");
        }
        check(actual[0u][1] == std::bit_cast<unsigned>(0.f) && std::bit_cast<float>(actual[0u][2]) > 0.f,
              "independent zero-extinction source lost its positive candidate fallback");
    } else
        check(std::bit_cast<float>(actual[10u][0]) > 0.f && std::bit_cast<float>(actual[11u][0]) > 0.f,
              "homogeneous capability fixture did not exercise physical contributions");
    std::cout << "runtime capability full interval/coefficient/source/statistics/error bit parity passed: " << label
              << '\n';
}

void constant_physical_coefficients(Device &device) {
    auto material = std::make_shared<MediumMaterial>();
    material->extinction = {.25f, .5f, .75f};
    material->albedo = field_constant(Vec3{.2f, .4f, .8f});
    Medium medium;
    medium.kind = MediumKind::Homogeneous;
    medium.material = material;
    const std::array media{medium};
    const std::array regions{Volume{.bounds = {{0, 0, 0}, {1, 1, 1}}}};
    const RuntimeScene scene(device, media, regions);
    const auto output = device.create_buffer<uint4>(2);
    Kernel1D kernel = [=](BufferWrite<uint4> out) {
        using namespace sowilo::dsl;
        using namespace sowilo::dsl::volume;
        Walker walker(scene.tables, scene.aggregate, Float3{float3{0, .5f, .5f}}, Float3{float3{1, 0, 0}}, Float{1.f});
        const auto interval = walker.interval(Float{0.f}, Float{1.f});
        const auto coefficients = walker.coefficients(Float{.5f});
        out.write(0u, make_uint4(bitcast<unsigned>(extract<0>(interval.homogeneous_scattering.load())),
                                 bitcast<unsigned>(extract<1>(interval.homogeneous_scattering.load())),
                                 bitcast<unsigned>(extract<2>(interval.homogeneous_scattering.load())),
                                 cast<unsigned>(interval.scattering_varying.load())));
        out.write(1u, make_uint4(bitcast<unsigned>(extract<0>(coefficients.scattering.load())),
                                 bitcast<unsigned>(extract<1>(coefficients.scattering.load())),
                                 bitcast<unsigned>(extract<2>(coefficients.scattering.load())),
                                 cast<unsigned>(interval.heterogeneous.load())));
    };
    check(!kernel.build_error(), "constant material coefficient kernel recording failed");
    const auto shader = require(device.compile(kernel, {.fast_math = false, .initial_threadgroup = {64, 1, 1}}));
    CommandEncoder commands;
    require(commands.dispatch(shader(output), 1u));
    require(require(device.submit(std::move(commands))).wait());
    const auto values = require(output.download());
    const std::array expected{.25f * .2f, .5f * .4f, .75f * .8f};
    for (unsigned c = 0; c < 3; ++c)
        check(values[0][c] == std::bit_cast<unsigned>(expected[c]) && values[1][c] == values[0][c],
              "constant scattering used an inflated conservative bound as a physical coefficient");
    check(values[0][3] == 0u && values[1][3] == 0u, "constant material lost its analytic fast path");

    Medium legacy;
    legacy.kind = MediumKind::Homogeneous;
    legacy.sigma_a = {.05f, .1f, .15f};
    legacy.sigma_s = {.2f, .3f, .4f};
    legacy.emission = {.02f, .03f, .04f};
    const std::array legacy_media{legacy};
    const RuntimeScene legacy_scene(device, legacy_media, regions);
    capability_bit_parity(device, legacy_scene, "legacy homogeneous");
    capability_bit_parity(device, scene, "constant material");

    nanovdb::tools::build::FloatGrid raw_source(0.f);
    auto source_values = raw_source.getAccessor();
    for (int x = 0; x < 2; ++x)
        for (int y = 0; y < 2; ++y)
            for (int z = 0; z < 2; ++z) source_values.setValue({x, y, z}, 1.f);
    const auto source_handle = nanovdb::tools::createNanoGrid(raw_source);
    Medium source;
    source.kind = MediumKind::Homogeneous;
    source.emission = {.2f, .4f, .8f};
    source.emission_grid =
        std::make_shared<DensityGrid>(prepare_density_grid(source_handle, runes::identity_matrix<4>()));
    const std::array source_media{source};
    const RuntimeScene source_scene(device, source_media, regions, control_settings());
    const auto source_flags = source_scene.host.region_records[0].medium.flags;
    check(source_scene.host.region_records.size() == 1u && (source_flags & volume_table::Grid) != 0u &&
              (source_flags & volume_table::Emissive) != 0u &&
              (source_flags & (volume_table::Material | volume_table::ScatteringSupport)) == 0u,
          "independent source capability fixture did not expand to one zero-extinction Grid");
    capability_bit_parity(device, source_scene, "independent zero-extinction source", true);
}
void scale_and_local_cost(Device &device, bool interpreter) {
    Medium m;
    m.kind = MediumKind::Homogeneous;
    m.sigma_a = {.1f, .2f, .3f};
    const std::array media{m};
    std::array<std::size_t, 2> class_nodes{};
    std::size_t nodes = 0, captures = 0;
    for (unsigned count : std::array{1u, 8u, 64u, 256u, 128u}) {
        std::vector<Volume> regions(count);
        for (unsigned i = 0; i < count; ++i) {
            regions[i].bounds = {{0, 0, 0}, {1, 1, 1}};
            regions[i].object_to_world(1, 3) = float(i) * 4.f;
        }
        const RuntimeScene scene(device, media, regions);
        // The recorded checks read one ray. The large repeated dispatch is a GPU timing sample.
        const unsigned query_count = interpreter ? 64u : 65536u;
        const unsigned repetitions = interpreter ? 1u : 4u;
        const auto output = device.create_buffer<float4>(query_count);
        Kernel1D kernel = [=](BufferWrite<float4> out) {
            using namespace sowilo::dsl;
            using namespace sowilo::dsl::volume;
            MediumRayQuery query(scene.tables, scene.aggregate, Float3{float3{0, .5f, .5f}}, Float3{float3{1, 0, 0}},
                                 Float{2.f});
            TrackingCursor cursor(query);
            auto &query_state = cursor;
            Var<std::uint32_t> bounds = 0u, leaves = 0u, active = 0u;
            query_state.for_each_active(
                Float{.5f}, [&](const RuntimeRayRegionGeometry &) { active.store(active.load() + (1u)); }, &bounds,
                &leaves);
            const auto c = cursor.coefficients(Float{.5f});
            out.write(dispatch_id().x, make_float4(cast<float>(bounds.load()), cast<float>(leaves.load()),
                                                   cast<float>(active.load()), extract<0>(c.extinction.load())));
        };
        check(!kernel.build_error(), "runtime scaling kernel recording failed");
        const unsigned recording_class = unsigned(scene.tables.recording.may_overflow_region_cache);
        check(recording_class == unsigned(count > 64u),
              "scaling summary did not use the complete validated global region count");
        if (class_nodes[recording_class])
            check(class_nodes[recording_class] == kernel.ir_function().nodes.size() &&
                      captures == kernel.captures().size(),
                  "runtime traversal compile/resource scale grows within a recording capability class");
        nodes = kernel.ir_function().nodes.size();
        captures = kernel.captures().size();
        class_nodes[recording_class] = nodes;
        // Capture each authoritative record buffer once, independent of instance count.
        const auto &fields = scene.tables.programs.fields;
        const std::array expected_resources{fields.words.state().get(),
                                            fields.assets.state().get(),
                                            fields.fields.state().get(),
                                            fields.instructions.state().get(),
                                            fields.ramps.state().get(),
                                            scene.tables.programs.materials.state().get(),
                                            scene.tables.programs.cells.state().get(),
                                            scene.tables.regions.state().get(),
                                            scene.aggregate.meta.state().get(),
                                            scene.aggregate.bounds.state().get()};
        check(captures == expected_resources.size(), "coefficient traversal changed its record resource set");
        for (const auto *expected : expected_resources)
            check(std::any_of(kernel.captures().begin(), kernel.captures().end(),
                              [&](const auto &capture) { return capture.resource.get() == expected; }),
                  "coefficient traversal changed its consumed resource set");
        const auto compile_begin = std::chrono::steady_clock::now();
        const auto pipeline = require(device.compile(kernel, {.fast_math = false, .initial_threadgroup = {64, 1, 1}}));
        const auto compile_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - compile_begin).count();
        double gpu_ms = 0.;
        bool gpu_timing = true;
        for (unsigned repetition = 0; repetition < repetitions; ++repetition) {
            CommandEncoder commands;
            require(commands.dispatch(pipeline(output), query_count));
            const auto submission = require(device.submit(std::move(commands)));
            require(submission.wait());
            const auto profile = require(submission.profile());
            if (repetition) {
                if (profile.gpu_ms)
                    gpu_ms += *profile.gpu_ms;
                else
                    gpu_timing = false;
            }
        }
        const auto result = require(output.download())[0];
        check(result[1] == 1.f && result[2] == 1.f, "off-ray instances increased local region queries");
        check(result[0] <= 2.f * std::ceil(std::log2(float(count))) + 1.f,
              "BVH bounds cost does not follow tree depth/local complexity");
        near(result[3], .1f, 1e-6f, "runtime scaling changes physical extinction");
        const auto table_bytes = scene.tables.size_bytes();
        std::cout << "runtime regions=" << count << " IR_nodes=" << nodes << " captures=" << captures
                  << " bounds_tests=" << result[0] << " leaf_visits=" << result[1] << " active=" << result[2]
                  << " table_bytes=" << table_bytes << " aggregate_bytes=" << scene.aggregate.bytes
                  << " device_bytes=" << (table_bytes + scene.aggregate.bytes + scene.emitters.bytes)
                  << " compile_ms=" << compile_ms << " queries=" << query_count
                  << " mean_gpu_ms=" << (gpu_timing && repetitions > 1 ? gpu_ms / double(repetitions - 1) : -1.)
                  << '\n';
    }
}
void large_thin_geometry(Device &device) {
    Medium m;
    m.kind = MediumKind::Homogeneous;
    m.sigma_a = {.1f, .2f, .3f};
    const std::array media{m};
    Volume v;
    v.bounds = {{-1.f / 4096, -1, -1}, {1.f / 4096, 1, 1}};
    v.object_to_world =
        runes::matrix_from_rows<4>({0, -1, .5f, 1000000, 1, 0, .25f, 2000000, 0, 0, 1, 3000000, 0, 0, 0, 1});
    const std::array regions{v};
    const RuntimeScene scene(device, media, regions);
    const auto legacy = upload_volumes(device, media, regions);
    const auto output = device.create_buffer<float4>(3);
    Kernel1D kernel = [=](BufferWrite<float4> out) {
        using namespace sowilo::dsl;
        using namespace sowilo::dsl::volume;
        const Float3 o = float3{1000000, 2000000, 3000000}, d = float3{0, 1, 0};
        Walker a(scene.tables, scene.aggregate, o, d, Float{1.f / 1024});
        reference::Walker b(legacy, o, d, Float{1.f / 1024});
        const auto aa = a.coefficients(Float{1.f / 8192}), bb = b.coefficients(Float{1.f / 8192});
        out.write(0u, pack(aa.extinction.load() - bb.extinction.load(), extract<0>(aa.extinction.load())));
        out.write(1u, pack(a.coefficients(Float{1.f / 4096}).extinction.load(), Float{0.f}));
        MediumRayQuery point(scene.tables, scene.aggregate, o);
        TrackingCursor p(point);
        out.write(2u, pack(p.coefficients(Float{0.f}).extinction.load(), Float{0.f}));
    };
    const auto pipeline = require(device.compile(kernel, {.initial_threadgroup = {64, 1, 1}}));
    CommandEncoder commands;
    require(commands.dispatch(pipeline(output), 1u));
    require(require(device.submit(std::move(commands))).wait());
    const auto values = require(output.download());
    for (unsigned c = 0; c < 3; ++c) {
        near(values[0][c], 0.f, 1e-6f, "large rotated/sheared thin support was culled by aggregate");
        near(values[1][c], 0.f, 0.f, "thin ray exit is not half open");
    }
    near(values[0][3], .1f, 1e-6f, "thin aggregate test did not hit its physical region");
    near(values[2][0], .1f, 1e-6f, "closed world-point geometry lost thin support");
}
void emitter_parity(Device &device) {
    const MixedFixture fixture;
    const RuntimeScene scene(device, fixture.media, fixture.regions, control_settings());
    const auto legacy = upload_volumes(device, fixture.media, fixture.regions, nullptr, control_settings());
    const auto output = device.create_buffer<float4>(16);
    Kernel1D kernel = [=](BufferWrite<float4> out) {
        using namespace sowilo::dsl;
        using namespace sowilo::dsl::volume;
        const auto id = dispatch_id().x;
        const Float3 reference = float3{-2, 1.5f, 1.5f};
        Var<std::uint32_t> state = id + 7u, old_state = id + 7u, invalid = 0u, old_invalid = 0u;
        const auto a = runtime_sample_emission_direction(scene.tables, scene.emitters, reference, state, invalid);
        const auto b = reference::sample_emission_direction(legacy, reference, old_state, old_invalid);
        out.write(id * 2u, pack(a.wi.load() - b.wi.load(), a.pdf.value.load() - b.pdf.value.load()));
        out.write(id * 2u + 1u, make_float4(cast<float>(invalid.load() | old_invalid.load()),
                                            cast<float>(state.load() != old_state.load()),
                                            cast<float>(a.valid.load() != b.valid.load()), 0.f));
    };
    const auto pipeline = require(device.compile(kernel, {.initial_threadgroup = {64, 1, 1}}));
    CommandEncoder commands;
    require(commands.dispatch(pipeline(output), 8u));
    require(require(device.submit(std::move(commands))).wait());
    const auto values = require(output.download());
    for (unsigned i = 0; i < values.size(); ++i)
        for (unsigned c = 0; c < 4; ++c)
            near(values[i][c], 0.f, 2e-5f, "runtime emitter sample, marginal PDF or random stream mismatch");

    const auto failures = device.create_buffer<uint4>(6);
    Kernel1D invalid_kernel = [=](BufferWrite<uint4> out) {
        using namespace sowilo::dsl;
        using namespace sowilo::dsl::volume;
        const auto id = dispatch_id().x;
        Var<runes::float3> reference = float3{-2, 1.5f, 1.5f}, wi = float3{1, 0, 0};
        const float nan = std::numeric_limits<float>::quiet_NaN(), inf = std::numeric_limits<float>::infinity();
        if_(id == 0u, [&] { reference.store(float3{nan, 0, 0}); });
        if_(id == 1u, [&] { reference.store(float3{inf, 0, 0}); });
        if_(id == 2u, [&] { wi.store(float3{nan, 0, 0}); });
        if_(id == 3u, [&] { wi.store(float3{inf, 0, 0}); });
        if_(id >= 4u, [&] { wi.store(float3{}); });
        if_(id == 5u, [&] { reference.store(float3{10000, 10000, 10000}); });
        Var<std::uint32_t> invalid = 0u, old_invalid = 0u;
        const auto pdf =
            runtime_emission_direction_pdf(scene.tables, scene.emitters, reference.load(), wi.load(), invalid);
        const auto old_pdf = reference::emission_direction_pdf(legacy, reference.load(), wi.load(), old_invalid);
        out.write(id, make_uint4(invalid.load(), old_invalid.load(), cast<unsigned>(pdf.value == 0.f),
                                 cast<unsigned>(old_pdf.value == 0.f)));
    };
    check(!invalid_kernel.build_error(), "invalid emitter query kernel recording failed");
    const auto invalid_pipeline = require(device.compile(invalid_kernel, {.initial_threadgroup = {64, 1, 1}}));
    CommandEncoder invalid_commands;
    require(invalid_commands.dispatch(invalid_pipeline(failures), 6u));
    require(require(device.submit(std::move(invalid_commands))).wait());
    const auto proposal_failure =
        numerical_checks ? volume_failure_flag | failure_bit(NumericalFailure::VolumeProposal) : 0u;
    for (const auto &value : require(failures.download()))
        check(value[0] == proposal_failure && value[1] == proposal_failure &&
                  (!numerical_checks || (value[2] == 1u && value[3] == 1u)),
              "emitter reference/direction diagnostics must follow the compile option");
}
double reference_hg(double cosine, double g) {
    const double denominator =
        g >= 0. ? (1. - g) * (1. - g) + 2. * g * (1. - cosine) : (1. + g) * (1. + g) - 2. * g * (1. + cosine);
    return (1. - g) * (1. + g) / (4. * std::numbers::pi * denominator * std::sqrt(denominator));
}
void relative(double value, double expected, const char *message) {
    if (!std::isfinite(value) || std::abs(value - expected) > std::max(1e-35, std::abs(expected) * 6e-5))
        throw std::runtime_error(std::string(message) + ": " + std::to_string(value) + " expected " +
                                 std::to_string(expected));
}
struct PhaseReference {
    Vec3 scattering;
    float g1{}, g2{}, weight{};
    unsigned instances{1};
};
void robust_phase(Device &device, unsigned only_case = ~0u) {
    const auto positive = std::nextafter(1.f, 0.f), negative = -positive;
    const std::vector<std::vector<PhaseReference>> cases{
        {{{1e-30f, 2e-30f, 0.f}, positive, negative, 1e-20f, 1}},
        {{{1e30f, 2e30f, 0.f}, positive, -.6f, .25f, 1}},
        {{{1e-30f, 2e-30f, 0.f}, positive, negative, std::nextafter(1.f, 0.f), 1}},
        {{{.2f, .3f, 0.f}, positive, negative, 0.f, 1}},
        {{{.2f, .3f, 0.f}, positive, negative, 1.f, 1}},
        {{{1e-30f, 2e-30f, 0.f}, positive, negative, 1e-20f, 96}},
        {{{1e30f, 2e-30f, 0.f}, positive, -.5f, .3f, 1}, {{2e30f, 1e-30f, 0.f}, negative, .5f, .7f, 1}}};
    check(only_case == ~0u || only_case < cases.size(), "unknown runtime phase case");
    for (unsigned case_index = 0; case_index < cases.size(); ++case_index) {
        if (only_case != ~0u && only_case != case_index) continue;
        const auto &specifications = cases[case_index];
        std::cout << "runtime phase case=" << case_index << " started" << std::endl;
        std::vector<Medium> media;
        std::vector<Volume> regions;
        unsigned count = 0;
        for (const auto &spec : specifications) {
            auto descriptor = std::make_shared<MediumPhase>();
            descriptor->kind = PhaseKind::DualHg;
            descriptor->g1 = field_constant(spec.g1);
            descriptor->g2 = field_constant(spec.g2);
            descriptor->weight = field_constant(spec.weight);
            auto material = std::make_shared<MediumMaterial>();
            material->extinction = spec.scattering;
            material->phase = descriptor;
            Medium medium;
            medium.kind = MediumKind::Homogeneous;
            medium.material = material;
            const auto index = unsigned(media.size());
            media.push_back(medium);
            for (unsigned i = 0; i < spec.instances; ++i)
                regions.push_back(Volume{.medium_index = index, .bounds = {{0, 0, 0}, {1, 1, 1}}});
            count += spec.instances;
        }
        const RuntimeScene scene(device, media, regions);
        const auto output = device.create_buffer<float4>(5);
        Kernel1D kernel = [=](BufferWrite<float4> out) {
            using namespace sowilo::dsl;
            using namespace sowilo::dsl::volume;
            const Float3 origin = float3{0, .5f, .5f}, direction = float3{1, 0, 0};
            RuntimePhaseMixture phase(scene.tables, scene.aggregate,
                                      RayPoint{origin, direction, Float{.5f}, Float{2.f}});
            const auto forward = phase.evaluate(direction, direction), backward = phase.evaluate(direction, -direction);
            out.write(0u, pack(forward.value, forward.pdf.value));
            out.write(1u, pack(backward.value, backward.pdf.value));
            out.write(2u, pack(phase.scattering_coefficient(), cast<float>(phase.overflowed())));
            const auto first = phase.sample(direction, Float{0.f}, Float{.37f}, Float{.61f});
            const auto last = phase.sample(direction, Float{0x1.fffffep-1f}, Float{.37f}, Float{.61f});
            out.write(3u, pack(first, phase.evaluate(direction, first).pdf.value));
            out.write(4u, pack(last, phase.evaluate(direction, last).pdf.value));
        };
        check(!kernel.build_error(), "robust runtime phase kernel recording failed");
        const auto shader = require(device.compile(kernel, {.initial_threadgroup = {64, 1, 1}}));
        CommandEncoder commands;
        require(commands.dispatch(shader(output), 1u));
        require(require(device.submit(std::move(commands))).wait());
        const auto values = require(output.download());
        std::array<double, 3> total{};
        for (const auto &spec : specifications) {
            const float coefficient[]{spec.scattering[0], spec.scattering[1], spec.scattering[2]};
            for (unsigned c = 0; c < 3; ++c) total[c] += double(coefficient[c]) * spec.instances;
        }
        for (unsigned angle = 0; angle < 2; ++angle) {
            std::array<double, 3> numerator{};
            double proposal = 0., mass = 0.;
            for (const auto &spec : specifications) {
                const float coefficient[]{spec.scattering[0], spec.scattering[1], spec.scattering[2]};
                const auto p1 = reference_hg(angle == 0 ? 1. : -1., spec.g1),
                           p2 = reference_hg(angle == 0 ? 1. : -1., spec.g2);
                // Use the scene's stored FP32 complement, just as the material
                // model does; coefficient products and integration use FP64.
                const double w1 = spec.weight, w2 = 1.f - spec.weight;
                const auto angular = w1 * p1 + w2 * p2;
                for (unsigned c = 0; c < 3; ++c) numerator[c] += double(coefficient[c]) * spec.instances * angular;
                const auto maximum = std::max({coefficient[0], coefficient[1], coefficient[2]});
                proposal += double(maximum) * spec.instances * angular;
                mass += double(maximum) * spec.instances * (w1 + w2);
            }
            for (unsigned c = 0; c < 3; ++c) {
                if (total[c] > 0.)
                    relative(values[angle][c], numerator[c] / total[c],
                             "runtime phase lost dilute/HDR/endpoint RGB contribution");
                else
                    check(values[angle][c] == 0.f, "runtime phase created a zero-channel contribution");
            }
            relative(values[angle][3], proposal / mass, "runtime phase proposal PDF lost a full normalized lobe");
        }
        for (unsigned c = 0; c < 3; ++c)
            relative(values[2][c], total[c], "phase robustness changed physical scattering totals");
        check(values[2][3] == float(count > 64), "robust runtime phase did not use its complete overflow path");
        for (unsigned sample = 3; sample < 5; ++sample) {
            const auto value = values[sample];
            check(value[3] > 0.f && std::isfinite(value[3]), "robust runtime phase sample has no finite full PDF");
            near(length(Vec3{value[0], value[1], value[2]}), 1.f, 3e-6f,
                 "robust runtime phase sample is not normalized");
        }
        if (specifications.size() == 1) {
            const auto &spec = specifications[0];
            const auto first_g = spec.weight > 0.f ? spec.g1 : spec.g2;
            if (std::abs(first_g) > .99f)
                check(first_g > 0.f ? values[3][0] > .99f : values[3][0] < -.99f,
                      "runtime phase component-zero selection lost its tiny surviving lobe");
        }
        std::cout << "runtime phase case=" << case_index << " completed" << std::endl;
    }
    std::cout << "runtime phase FP64 dilute/HDR/near-endpoint/zero-channel and overflow regressions passed\n";
}
// Compare shared compiler preparation on/off for the same complete phase VM.
// Finite values, sampling, full-mixture PDFs and counters must retain raw bits.
void phase_kind_capabilities(Device &device, unsigned configuration) {
    check(configuration < 3u, "unknown phase-kind capability configuration");
    std::vector<Medium> media;
    std::vector<Volume> regions;
    for (unsigned component = 0; component < 2; ++component) {
        auto material = std::make_shared<MediumMaterial>();
        material->extinction = component ? Vec3{.5f, 0.f, .25f} : Vec3{.25f, .5f, 0.f};
        material->albedo = field_constant(Vec3{1.f, 1.f, 1.f});
        auto descriptor = std::make_shared<MediumPhase>();
        descriptor->g1 = field_constant(component ? -.4f : .2f);
        if (configuration == 2u && component == 1u) {
            descriptor->kind = PhaseKind::DualHg;
            descriptor->g2 = field_constant(.6f);
            descriptor->weight = field_constant(.3f);
        }
        material->phase = descriptor;
        Medium medium;
        medium.kind = MediumKind::Homogeneous;
        medium.material = material;
        media.push_back(medium);
        const unsigned instances = configuration == 1u ? 48u : 1u;
        for (unsigned instance = 0; instance < instances; ++instance)
            regions.push_back(Volume{.medium_index = component,
                                     .bounds = {{0, 0, 0}, {1, 1, 1}},
                                     .boundary_medium = configuration == 0u && component == 1u});
    }
    const RuntimeScene scene(device, media, regions);
    auto bad = scene.host;
    bad.materials[0].phase = unsigned(PhaseKind::Rayleigh) + 1u;
    bool rejected = false;
    try {
        (void)upload_volume_tables(device, bad);
    } catch (const std::invalid_argument &) {
        rejected = true;
    }
    check(rejected, "upload admitted an unknown phase kind before deriving capabilities");
    constexpr unsigned points = 3, rows = 6;
    std::array<std::vector<uint4>, 2> results;
    std::array<std::size_t, 2> nodes{}, captures{};
    for (unsigned variant = 0; variant < 2; ++variant) {
        auto tables = scene.tables;
        const auto aggregate = scene.aggregate;
        const auto output = device.create_buffer<uint4>(points * rows);
        Kernel1D kernel = [=](BufferWrite<uint4> out) {
            using namespace sowilo::dsl;
            using namespace sowilo::dsl::volume;
            const auto id = dispatch_id().x;
            Var<runes::float3> origin = float3{0.f, .5f, .5f};
            const Float3 direction = float3{1.f, 0.f, 0.f};
            Var<std::uint32_t> active_medium = 2u;
            if_(id == 1u, [&] { active_medium.store(0u); });
            if_(id == 2u, [&] { origin.store(float3{std::numeric_limits<float>::quiet_NaN(), .5f, .5f}); });
            VolumeRecords statistics;
            RuntimePhaseMixture mixture(tables, aggregate, RayPoint{origin.load(), direction, Float{.5f}, Float{2.f}},
                                        active_medium.load(), &statistics.query);
            const auto evaluation = mixture.evaluate(direction, Float3{float3{0.f, 1.f, 0.f}});
            const auto sampled = mixture.sample(direction, Float{.37f}, Float{.43f}, Float{.61f});
            auto bits = [&](V3 value, F w) {
                return make_uint4(bitcast<unsigned>(extract<0>(value)), bitcast<unsigned>(extract<1>(value)),
                                  bitcast<unsigned>(extract<2>(value)), bitcast<unsigned>(w));
            };
            const auto base = id * rows;
            out.write(base, bits(evaluation.value, evaluation.pdf.value));
            out.write(base + 1u, bits(sampled, Float{0.f}));
            out.write(base + 2u, bits(mixture.scattering_coefficient(), Float{0.f}));
            out.write(base + 3u, make_uint4(mixture.cached_regions(), cast<unsigned>(mixture.overflowed()),
                                            cast<unsigned>(mixture.geometry_failed()), evaluation.pdf.measure));
            out.write(base + 4u,
                      make_uint4(statistics.query.extinction_queries.load(), statistics.query.intervals.load(),
                                 statistics.query.emission_queries.load(), 0u));
            out.write(base + 5u, make_uint4(statistics.events.direct_tracking_events.load(),
                                            statistics.connections.direct_connections.load(), 0u, 0u));
        };
        check(!kernel.build_error(), "phase kind capability kernel recording failed");
        nodes[variant] = kernel.ir_function().nodes.size();
        captures[variant] = kernel.captures().size();
        std::cout << "phase kind config=" << configuration << " variant=" << variant << " IR_nodes=" << nodes[variant]
                  << " captures=" << captures[variant] << " compiling" << std::endl;
        const auto start = std::chrono::steady_clock::now();
        ir::CompilationDiagnostics diagnostics;
        const auto shader = require(device.compile(kernel, {.fast_math = false,
                                                            .initial_threadgroup = {64, 1, 1},
                                                            .optimize_ir = variant != 0u,
                                                            .diagnostics = &diagnostics}));
        nodes[variant] = diagnostics.preparation.optimized.nodes;
        const auto compile_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
        std::cout << "phase kind config=" << configuration << " variant=" << variant
                  << " host_compile_ms=" << compile_ms << " dispatch" << std::endl;
        CommandEncoder commands;
        require(commands.dispatch(shader(output), points));
        require(require(device.submit(std::move(commands))).wait());
        results[variant] = require(output.download());
        std::cout << "phase kind config=" << configuration << " variant=" << variant << " completed" << std::endl;
    }
    for (unsigned row = 0; row < points * rows; ++row)
        for (unsigned channel = 0; channel < 4; ++channel) {
            const auto expected = results[0][row][channel], actual = results[1][row][channel];
            if (row / rows < 2u && row % rows < 3u)
                check(std::isfinite(std::bit_cast<float>(expected)) && std::isfinite(std::bit_cast<float>(actual)),
                      "valid phase fixture produced a nonfinite RGB/direction/scattering value");
            if (row % rows < 3u && std::isnan(std::bit_cast<float>(expected)))
                check(std::isnan(std::bit_cast<float>(actual)),
                      "phase summary changed geometry-failure NaN classification");
            else
                check(expected == actual, "phase summary changed complete mixture/PDF/sample/stat raw bits");
        }
    check(nodes[1] < nodes[0], "generic compiler preparation did not reduce phase IR");
    check(captures[1] <= captures[0], "phase kind summary added a device resource capture");
    for (unsigned point = 0; point < 2u; ++point) {
        const auto base = point * rows;
        const auto &metadata = results[1][base + 3u];
        const unsigned expected_regions = configuration == 1u ? 64u : configuration == 0u && point == 1u ? 1u : 2u;
        check(metadata[0] == expected_regions && metadata[1] == unsigned(configuration == 1u) && metadata[2] == 0u,
              "phase fixture lost cached/overflow or active identity behavior");
        check(metadata[3] == unsigned(sowilo::dsl::PdfMeasure::SolidAngle),
              "valid phase lost its solid-angle PDF measure");
        check(std::isfinite(std::bit_cast<float>(results[1][base][3])) &&
                  std::bit_cast<float>(results[1][base][3]) > 0.f,
              "valid phase produced no finite full mixture PDF");
        const Vec3 expected = configuration == 1u                  ? Vec3{36.f, 24.f, 12.f}
                              : configuration == 0u && point == 1u ? Vec3{.25f, .5f, 0.f}
                                                                   : Vec3{.75f, .5f, .25f};
        const float channels[]{expected[0], expected[1], expected[2]};
        for (unsigned channel = 0; channel < 3; ++channel)
            check(results[1][base + 2u][channel] == std::bit_cast<unsigned>(channels[channel]),
                  "phase summary omitted a full physical RGB component");
        const auto statistics = results[1][base + 4u];
        check(statistics[0] == (configuration == 1u ? 4u : 1u) && statistics[1] == 0u && statistics[2] == 0u &&
                  statistics[3] == 0u && results[1][base + 5u][0] == 0u && results[1][base + 5u][1] == 0u,
              "phase summary changed logical query statistics");
    }
    const auto invalid_base = 2u * rows;
    check(results[1][invalid_base + 3u][2] == unsigned(numerical_checks),
          "phase geometry diagnostics must follow the compile option");
    if constexpr (numerical_checks) {
        check(results[1][invalid_base + 3u][0] == 0u && results[1][invalid_base + 3u][1] == 0u &&
                  results[1][invalid_base + 3u][3] == unsigned(sowilo::dsl::PdfMeasure::None),
              "phase summary changed invalid PDF measure");
        check(results[1][invalid_base][3] == 0u, "failed phase PDF must retain the generic zero-density contract");
        for (unsigned row = 0; row < 3u; ++row)
            for (unsigned channel = 0; channel < 3; ++channel)
                check(std::isnan(std::bit_cast<float>(results[1][invalid_base + row][channel])),
                      "phase summary returned a finite contribution/direction from failed geometry");
    }
    std::cout << "phase kind full cached/overflow/activation/error bit parity passed config=" << configuration
              << std::endl;
}

// Same uploaded buffers, isolated query and phase kernels. Storage mode
// restores only region_count; overflow mode restores only the conservative
// overflow flag and retains the validated physical array capacity.
void region_storage_capabilities(Device &device, unsigned region_count, bool overflow_capability = false) {
    check(region_count == 1u || region_count == 7u || region_count == 64u || region_count == 96u,
          "unknown region storage capability fixture");
    check(VolumeRecordingCapabilities{}.region_count == 64u, "manual region storage must keep64");
    check(VolumeRecordingCapabilities{}.may_overflow_region_cache,
          "manual tables must retain complete overflow traversal");
    if (overflow_capability)
        check(region_count == 7u || region_count == 64u || region_count == 96u,
              "unknown overflow recording capability fixture");
    using sowilo::dsl::volume::runtime_storage_capacity;
    for (unsigned input = 0; input <= 130u; ++input) {
        const unsigned expected = std::clamp(input, 1u, 64u);
        check(runtime_storage_capacity(input) == expected,
              "region storage does not preserve the bounded logical extent");
    }
    check(runtime_storage_capacity(std::numeric_limits<unsigned>::max()) == 64u,
          "large global region count changed the logical cache limit");
    Medium legacy;
    legacy.kind = MediumKind::Homogeneous;
    legacy.sigma_s = {.125f, .0625f, 0.f};
    legacy.sigma_a = {.0625f, 0.f, .25f};
    legacy.g = .2f;
    legacy.emission = {.03125f, .015625f, 0.f};
    auto material = std::make_shared<MediumMaterial>();
    material->extinction = {.25f, .5f, .125f};
    material->albedo = field_constant(Vec3{.5f, .25f, 1.f});
    auto descriptor = std::make_shared<MediumPhase>();
    descriptor->kind = PhaseKind::DualHg;
    descriptor->g1 = field_constant(.4f);
    descriptor->g2 = field_constant(-.25f);
    descriptor->weight = field_constant(.3f);
    material->phase = descriptor;
    Medium dual;
    dual.kind = MediumKind::Homogeneous;
    dual.material = material;
    std::vector<Medium> media{legacy, dual};
    std::vector<Volume> regions;
    if (region_count >= 64u) {
        auto second = std::make_shared<MediumMaterial>();
        second->extinction = {.5f, .25f, .125f};
        second->albedo = field_constant(Vec3{.5f, 1.f, 1.f});
        auto second_phase = std::make_shared<MediumPhase>();
        second_phase->kind = PhaseKind::DualHg;
        second_phase->g1 = field_constant(-.5f);
        second_phase->g2 = field_constant(.6f);
        second_phase->weight = field_constant(.2f);
        second->phase = second_phase;
        Medium component;
        component.kind = MediumKind::Homogeneous;
        component.material = second;
        media.push_back(component);
    }
    if (region_count == 7u) {
        nanovdb::tools::build::FloatGrid raw(0.f);
        auto accessor = raw.getAccessor();
        for (int x = 0; x < 2; ++x)
            for (int y = 0; y < 2; ++y)
                for (int z = 0; z < 2; ++z) accessor.setValue({x, y, z}, 1.f);
        const auto handle = nanovdb::tools::createNanoGrid(raw);
        Medium source = legacy;
        source.emission = {.125f, .0625f, .03125f};
        source.emission_grid = std::make_shared<DensityGrid>(prepare_density_grid(handle, runes::identity_matrix<4>()));
        media.push_back(source);
        regions.resize(6);
        for (auto &region : regions) region.bounds = {{0, 0, 0}, {1, 1, 1}};
        regions[1].medium_index = 1;
        regions[1].boundary_medium = true;
        regions[2].object_to_world(0, 3) = 10.f;
        regions[3].medium_index = 2;
    } else {
        regions.resize(region_count);
        for (unsigned instance = 0; instance < regions.size(); ++instance) {
            auto &region = regions[instance];
            region.bounds = {{0, 0, 0}, {1, 1, 1}};
            region.medium_index = region_count == 1u ? 0u : instance < region_count / 2u ? 1u : 2u;
        }
    }
    const RuntimeScene scene(device, media, regions);
    check(scene.host.region_records.size() == region_count && scene.host.regions.size() == region_count &&
              scene.tables.recording.region_count == region_count,
          "storage summary did not count the complete final region table");
    check(scene.tables.recording.may_overflow_region_cache == bool(region_count > 64u),
          "overflow summary was not derived from the complete validated final region table");
    if (region_count == 7u)
        check(regions.size() == 6u, "source fixture must expand six input instances into seven final regions");
    auto bad = scene.host;
    bad.regions.pop_back();
    bool rejected = false;
    try {
        (void)upload_volume_tables(device, bad);
    } catch (const std::invalid_argument &) {
        rejected = true;
    }
    check(rejected, "region count summary was derived before validating the complete region table");
    bad = scene.host;
    bad.regions[0].id = region_count;
    rejected = false;
    try {
        (void)upload_volume_tables(device, bad);
    } catch (const std::invalid_argument &) {
        rejected = true;
    }
    check(rejected, "region count summary accepted a mismatched dense region identity");
    const auto bucket = runtime_storage_capacity(region_count);
    constexpr unsigned points = 3, query_rows = 8, phase_rows = 8;
    std::array<std::array<std::vector<uint4>, 2>, 2> results;
    const bool point_query = region_count == 7u;
    for (unsigned family = 0; family < 2u; ++family) {
        std::array<std::size_t, 2> nodes{}, captures{}, private_elements{}, field_scratch{}, traversal_stacks{};
        for (unsigned variant = 0; variant < 2u; ++variant) {
            auto tables = scene.tables;
            const auto aggregate = scene.aggregate;
            if (variant == 0u) {
                if (overflow_capability)
                    tables.recording.may_overflow_region_cache = true;
                else
                    tables.recording.region_count = 64u;
            }
            check(tables.recording.region_count == (overflow_capability || variant ? region_count : 64u) &&
                      tables.recording.may_overflow_region_cache ==
                          (overflow_capability && variant == 0u ? true : bool(region_count > 64u)),
                  "capability parity variant changed an unrelated recording summary");
            const auto output = device.create_buffer<uint4>(points * (family == 0u ? query_rows : phase_rows));
            Kernel1D kernel = [=](BufferWrite<uint4> out) {
                using namespace sowilo::dsl;
                using namespace sowilo::dsl::volume;
                const auto id = dispatch_id().x;
                Var<runes::float3> origin = float3{.5f, .5f, .5f};
                const Float3 direction = float3{1.f, 0.f, 0.f};
                Var<std::uint32_t> active_medium = 2u;
                if_(id == 1u, [&] { active_medium.store(0u); });
                if_(id == 2u, [&] { origin.store(float3{std::numeric_limits<float>::quiet_NaN(), .5f, .5f}); });
                auto bits = [&](V3 value, F w) {
                    return make_uint4(bitcast<unsigned>(extract<0>(value)), bitcast<unsigned>(extract<1>(value)),
                                      bitcast<unsigned>(extract<2>(value)), bitcast<unsigned>(w));
                };
                VolumeRecords statistics;
                if (family == 0u) {
                    auto evaluate = [&](const MediumRayQuery &query) {
                        TrackingCursor cursor(query, &statistics.query);
                        auto &query_state = cursor;
                        Var<std::uint32_t> visits = 0u, fingerprint = 0u, bounds_tests = 0u, leaf_visits = 0u;
                        query_state.for_each_active(
                            Float{0.f},
                            [&](const RuntimeRayRegionGeometry &geometry) {
                                visits.store(visits.load() + (1u));
                                fingerprint.store(fingerprint.load() * 17u + geometry.region.id + 1u);
                            },
                            &bounds_tests, &leaf_visits);
                        const auto coefficients = cursor.coefficients(Float{0.f});
                        const auto next = query_state.next_entry(Float{0.f}, Float{2.f});
                        const auto base = id * query_rows;
                        out.write(base, bits(coefficients.extinction.load(), Float{0.f}));
                        out.write(base + 1u, bits(coefficients.scattering.load(), Float{0.f}));
                        out.write(base + 2u, bits(coefficients.absorption.load(), Float{0.f}));
                        out.write(base + 3u, bits(coefficients.emission.load(), next));
                        out.write(base + 4u, make_uint4(visits.load(), query_state.cached_count(),
                                                        cast<unsigned>(query_state.cache_overflow()),
                                                        cast<unsigned>(query_state.geometry_failed())));
                        out.write(base + 5u, make_uint4(bounds_tests.load(), leaf_visits.load(), fingerprint.load(),
                                                        statistics.query.extinction_queries.load()));
                        out.write(base + 6u, make_uint4(statistics.query.intervals.load(),
                                                        statistics.query.emission_queries.load(), 0u,
                                                        statistics.events.direct_tracking_events.load()));
                        query_state.reset();
                        Var<std::uint32_t> repeated = 0u;
                        query_state.for_each_active(Float{0.f}, [&](const RuntimeRayRegionGeometry &) {
                            repeated.store(repeated.load() + (1u));
                        });
                        out.write(base + 7u, make_uint4(repeated.load(), query_state.cached_count(),
                                                        cast<unsigned>(query_state.geometry_failed()),
                                                        statistics.connections.direct_connections.load()));
                    };
                    if (point_query) {
                        MediumRayQuery query(tables, aggregate, origin.load(), active_medium.load(), true);
                        evaluate(query);
                    } else {
                        MediumRayQuery query(tables, aggregate, origin.load(), direction, Float{2.f},
                                             active_medium.load(), true);
                        evaluate(query);
                    }
                } else {
                    auto evaluate = [&](RuntimePhaseMixture &mixture) {
                        const auto evaluation = mixture.evaluate(direction, Float3{float3{0.f, 1.f, 0.f}});
                        const auto sampled = mixture.sample(direction, Float{.37f}, Float{.43f}, Float{.61f});
                        const auto sampled_evaluation = mixture.evaluate(direction, sampled);
                        const auto base = id * phase_rows;
                        out.write(base, bits(evaluation.value, evaluation.pdf.value));
                        out.write(base + 1u, bits(sampled, sampled_evaluation.pdf.value));
                        out.write(base + 2u, bits(mixture.scattering_coefficient(), Float{0.f}));
                        out.write(base + 3u, bits(sampled_evaluation.value, Float{0.f}));
                        out.write(base + 4u,
                                  make_uint4(mixture.cached_regions(), cast<unsigned>(mixture.overflowed()),
                                             cast<unsigned>(mixture.geometry_failed()), evaluation.pdf.measure));
                        out.write(base + 5u, make_uint4(statistics.query.extinction_queries.load(),
                                                        statistics.query.intervals.load(),
                                                        statistics.query.emission_queries.load(), 0u));
                        out.write(base + 6u, make_uint4(statistics.events.direct_tracking_events.load(),
                                                        statistics.connections.direct_connections.load(),
                                                        sampled_evaluation.pdf.measure, 0u));
                        out.write(base + 7u, make_uint4(0u, 0u, 0u, 0u));
                    };
                    if (point_query) {
                        RuntimePhaseMixture mixture(tables, aggregate, origin.load(), active_medium.load(),
                                                    &statistics.query);
                        evaluate(mixture);
                    } else {
                        RuntimePhaseMixture mixture(tables, aggregate,
                                                    RayPoint{origin.load(), direction, Float{0.f}, Float{2.f}},
                                                    active_medium.load(), &statistics.query);
                        evaluate(mixture);
                    }
                }
            };
            check(!kernel.build_error(), "region storage capability recording failed");
            nodes[variant] = kernel.ir_function().nodes.size();
            captures[variant] = kernel.captures().size();
            const auto capacity = !overflow_capability && variant == 0u ? 64u : bucket;
            const auto &allocations = kernel.ir_function().private_allocations;
            const unsigned cache_arrays = family == 1u ? 9u : point_query ? 4u : 7u;
            const auto field_capacity = runtime_storage_capacity(tables.recording.max_field_nodes);
            check(allocations.size() >= cache_arrays + (family == 0u ? 1u : 0u),
                  "runtime omitted required query or phase cache storage");
            for (unsigned i = 0; i < allocations.size(); ++i) {
                if (i < 4u) {
                    const auto expected_type = i == 0u   ? runes::ir::type_of<unsigned>()
                                               : i == 3u ? runes::ir::type_of<float2>()
                                                         : runes::ir::type_of<float3>();
                    check(allocations[i].count == capacity && allocations[i].element_type == expected_type,
                          "query storage did not use the exact logical extent");
                } else if (family == 1u && i < 9u) {
                    const auto expected_type = i == 4u   ? runes::ir::type_of<float3>()
                                               : i == 8u ? runes::ir::type_of<unsigned>()
                                                         : runes::ir::type_of<float>();
                    check(allocations[i].count == 2u * capacity && allocations[i].element_type == expected_type,
                          "phase cache did not preserve two lobes per logical region");
                } else if (i < cache_arrays) {
                    check(allocations[i].count == capacity &&
                              allocations[i].element_type == runes::ir::type_of<runes::uint4>(),
                          "density cache did not preserve its three levels per logical region");
                } else if (allocations[i].name == "field_vm_values") {
                    check(allocations[i].element_type == runes::ir::type_of<runes::float3>() &&
                              allocations[i].count == field_capacity,
                          "field interpreter scratch did not use its exact program extent");
                    ++field_scratch[variant];
                } else {
                    check(allocations[i].element_type == runes::ir::type_of<unsigned>() &&
                              allocations[i].count == sowilo::aggregate_pending_limit,
                          "unexpected private storage outside query, phase, field VM and traversal");
                    ++traversal_stacks[variant];
                }
                private_elements[variant] += allocations[i].count;
            }
            check(traversal_stacks[variant] == (family == 0u ? 1u : 0u),
                  "query/phase fixture changed its nearest-entry traversal stack count");
            std::cout << (overflow_capability ? "overflow capability R=" : "region storage R=") << region_count
                      << " family=" << family << " variant=" << variant << " IR_nodes=" << nodes[variant]
                      << " private_allocations=" << allocations.size()
                      << " private_elements=" << private_elements[variant] << " captures=" << captures[variant]
                      << " compiling" << std::endl;
            const auto start = std::chrono::steady_clock::now();
            const auto shader =
                require(device.compile(kernel, {.fast_math = false, .initial_threadgroup = {64, 1, 1}}));
            std::cout << (overflow_capability ? "overflow capability R=" : "region storage R=") << region_count
                      << " family=" << family << " variant=" << variant << " host_compile_ms="
                      << std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count()
                      << " dispatch" << std::endl;
            CommandEncoder commands;
            require(commands.dispatch(shader(output), points));
            require(require(device.submit(std::move(commands))).wait());
            results[family][variant] = require(output.download());
            std::cout << (overflow_capability ? "overflow capability R=" : "region storage R=") << region_count
                      << " family=" << family << " variant=" << variant << " completed" << std::endl;
        }
        if (overflow_capability) {
            // Each recorded field evaluation owns one temporary VM array.
            // Removing the streaming branch can remove those call-local arrays,
            // while query/phase/density caches and traversal stacks stay exact.
            const auto field_capacity = runtime_storage_capacity(scene.tables.recording.max_field_nodes);
            check(captures[0] == captures[1] && traversal_stacks[0] == traversal_stacks[1] &&
                      field_scratch[1] <= field_scratch[0] &&
                      private_elements[0] - field_scratch[0] * field_capacity ==
                          private_elements[1] - field_scratch[1] * field_capacity,
                  "overflow pruning changed storage other than field-call scratch");
            if (region_count <= 64u)
                check(nodes[1] < nodes[0], "certified nonoverflow table did not remove the recorded overflow branch");
            else
                check(nodes[1] == nodes[0], "large table changed conservative complete overflow recording");
        } else {
            check(nodes[0] == nodes[1] && captures[0] == captures[1],
                  "physical bucket changed IR nodes or device resource captures");
            if (region_count < 64u)
                check(private_elements[1] < private_elements[0],
                      "small global region bound did not reduce actual IR private-array elements");
            else
                check(private_elements[1] == private_elements[0],
                      "logical cache boundary/overflow must retain full original storage");
        }
        const unsigned rows = family == 0u ? query_rows : phase_rows;
        for (unsigned row = 0; row < points * rows; ++row)
            for (unsigned channel = 0; channel < 4u; ++channel) {
                const auto expected = results[family][0][row][channel], actual = results[family][1][row][channel];
                if (row / rows < 2u && row % rows < 4u)
                    check(std::isfinite(std::bit_cast<float>(expected)) && std::isfinite(std::bit_cast<float>(actual)),
                          "valid storage fixture produced a nonfinite physical value/PDF/sample");
                if (row % rows < 4u && std::isnan(std::bit_cast<float>(expected)))
                    check(std::isnan(std::bit_cast<float>(actual)),
                          "storage bucket changed sticky geometry-failure NaN classification");
                else
                    check(expected == actual,
                          "storage bucket changed physical/sample/PDF/activation/visited-order/stat raw bits");
            }
    }
    for (unsigned point = 0; point < 2u; ++point) {
        const auto base = point * query_rows;
        const auto &query = results[0][1];
        const auto &phase = results[1][1];
        const unsigned expected_visits = region_count == 7u ? (point == 0u ? 6u : 5u) : region_count;
        const unsigned expected_scatterers = region_count == 7u ? (point == 0u ? 5u : 4u) : region_count;
        check(query[base + 4u][0] == expected_visits && query[base + 4u][1] == std::min(expected_visits, 64u) &&
                  query[base + 4u][2] == unsigned(region_count > 64u) && query[base + 4u][3] == 0u &&
                  query[base + 7u][0] == expected_visits && query[base + 7u][1] == std::min(expected_visits, 64u) &&
                  query[base + 7u][2] == 0u,
              "storage bucket changed complete active visits, logical cache overflow, reset or activation");
        check(phase[base + 4u][0] == std::min(expected_scatterers, 64u) &&
                  phase[base + 4u][1] == unsigned(region_count > 64u) && phase[base + 4u][2] == 0u &&
                  phase[base + 4u][3] == unsigned(sowilo::dsl::PdfMeasure::SolidAngle),
              "storage bucket truncated the complete phase cache/overflow mixture");
        const Vec3 expected = region_count == 1u ? legacy.sigma_s
                              : region_count == 7u
                                  ? (point == 0u ? Vec3{.625f, .375f, .125f} : Vec3{.5f, .25f, 0.f})
                                  : Vec3{.1875f * region_count, .1875f * region_count, .125f * region_count};
        const float channels[]{expected[0], expected[1], expected[2]};
        for (unsigned channel = 0; channel < 3u; ++channel) {
            check(query[base + 1u][channel] == std::bit_cast<unsigned>(channels[channel]) &&
                      phase[base + 2u][channel] == std::bit_cast<unsigned>(channels[channel]),
                  "storage bucket omitted a full RGB scattering contribution");
        }
        if (region_count == 7u) {
            const Vec3 extinction = point == 0u ? Vec3{1.f, .75f, 1.125f} : Vec3{.75f, .25f, 1.f};
            const float extinction_channels[]{extinction[0], extinction[1], extinction[2]};
            const float source_channels[]{.21875f, .109375f, .03125f};
            for (unsigned channel = 0; channel < 3u; ++channel)
                check(query[base][channel] == std::bit_cast<unsigned>(extinction_channels[channel]) &&
                          query[base + 3u][channel] == std::bit_cast<unsigned>(source_channels[channel]),
                      "global storage bound lost independent zero-extinction emission or boundary activation");
        }
        const auto pdf = std::bit_cast<float>(phase[base][3]), sample_pdf = std::bit_cast<float>(phase[base + 1u][3]);
        check(pdf > 0.f && sample_pdf > 0.f && std::isfinite(pdf) && std::isfinite(sample_pdf) &&
                  phase[base + 6u][2] == unsigned(sowilo::dsl::PdfMeasure::SolidAngle),
              "full cached/overflow sample has no finite full PDF");
        const auto sampled = phase[base + 1u];
        // Independent FP64 reference includes both RGB components and both
        // lobes, including regions beyond the first64 in the overflow fixture.
        auto reference = [&](double cosine) {
            const double old = reference_hg(cosine, .2f);
            const double first =
                double(.3f) * reference_hg(cosine, .4f) + double(1.f - .3f) * reference_hg(cosine, -.25f);
            const double second =
                double(.2f) * reference_hg(cosine, -.5f) + double(1.f - .2f) * reference_hg(cosine, .6f);
            std::array<double, 4> value{};
            if (region_count == 1u)
                value = {old, old, 0., old};
            else if (region_count == 7u) {
                const double count = 4.;
                if (point == 0u)
                    value = {(count * old + first) / (count + 1.),
                             (count * .0625 * old + .125 * first) / (count * .0625 + .125), first,
                             (count * old + first) / (count + double(.3f) + double(1.f - .3f))};
                else
                    value = {old, old, 0., old};
            } else {
                const auto angular = (.125 * first + .25 * second) / .375;
                value = {angular, angular, (first + second) * .5,
                         (.125 * first + .25 * second) /
                             (.125 * (double(.3f) + double(1.f - .3f)) + .25 * (double(.2f) + double(1.f - .2f)))};
            }
            return value;
        };
        const auto reference_evaluation = reference(0.), reference_sample = reference(std::bit_cast<float>(sampled[0]));
        for (unsigned channel = 0; channel < 4u; ++channel) {
            const auto evaluated = std::bit_cast<float>(phase[base][channel]);
            near(evaluated, float(reference_evaluation[channel]),
                 3e-5f * float(std::max(1., reference_evaluation[channel])),
                 "cached/overflow phase omitted a full RGB/lobe/PDF component");
            const auto sampled_value = std::bit_cast<float>(phase[base + (channel == 3u ? 1u : 3u)][channel]);
            near(sampled_value, float(reference_sample[channel]),
                 3e-5f * float(std::max(1., reference_sample[channel])),
                 "cached/overflow sampled direction did not use the full mixture PDF/RGB");
        }
        near(length(Vec3{std::bit_cast<float>(sampled[0]), std::bit_cast<float>(sampled[1]),
                         std::bit_cast<float>(sampled[2])}),
             1.f, 3e-6f, "cached/overflow phase sample is not normalized");
        check(query[base + 5u][3] == 1u && query[base + 6u][0] == 0u && query[base + 6u][1] == 0u &&
                  query[base + 6u][2] == 0u && query[base + 6u][3] == 0u && query[base + 7u][3] == 0u,
              "storage bucket changed query statistics");
        check(phase[base + 5u][0] == (region_count > 64u ? 5u : 1u) && phase[base + 5u][1] == 0u &&
                  phase[base + 5u][2] == 0u && phase[base + 5u][3] == 0u && phase[base + 6u][0] == 0u &&
                  phase[base + 6u][1] == 0u,
              "storage bucket changed complete overflow/revisit statistics");
    }
    if constexpr (numerical_checks) {
        const auto invalid_base = 2u * query_rows;
        for (unsigned family = 0; family < 2u; ++family) {
            const auto &values = results[family][1];
            check(values[invalid_base + 4u][2u + unsigned(family == 0u)] == 1u,
                  "storage bucket elided sticky geometry failure");
            for (unsigned row = 0; row < 4u; ++row)
                for (unsigned channel = 0; channel < 3u; ++channel)
                    check(std::isnan(std::bit_cast<float>(values[invalid_base + row][channel])),
                          "failed geometry returned finite physical/sample RGB");
        }
        check(results[1][1][invalid_base][3] == 0u && results[1][1][invalid_base + 1u][3] == 0u &&
                  results[1][1][invalid_base + 4u][3] == unsigned(sowilo::dsl::PdfMeasure::None) &&
                  results[1][1][invalid_base + 6u][2] == unsigned(sowilo::dsl::PdfMeasure::None),
              "failed geometry retained a valid sampled/evaluated PDF");
    }
    std::cout
        << (overflow_capability
                ? "overflow conservative/derived recording, complete mixture and raw bit parity passed R="
                : "region storage generic64/derived private allocation, complete mixture and raw bit parity passed R=")
        << region_count << std::endl;
}

void geometry_failures(Device &device) {
    if constexpr (!numerical_checks) return;
    Medium medium;
    medium.kind = MediumKind::Homogeneous;
    medium.sigma_a = {.1f, .2f, .3f};
    medium.sigma_s = {.2f, .1f, 0.f};
    medium.emission = {.1f, .2f, .3f};
    const std::array media{medium};
    Volume tiny;
    tiny.bounds = {{0, 0, 0}, {1, 1, 1}};
    tiny.object_to_world(0, 0) = tiny.object_to_world(1, 1) = tiny.object_to_world(2, 2) = 0x1p-20f;
    const std::array tiny_regions{tiny};
    const RuntimeScene tiny_scene(device, media, tiny_regions);
    const auto compact = upload_compact_volumes(device, media, tiny_regions);
    Volume boundary;
    boundary.bounds = {{0, 0, 0}, {1, 1, 1}};
    boundary.boundary_medium = true;
    const std::array boundary_regions{boundary};
    const RuntimeScene unbounded(device, media, boundary_regions);
    tiny.boundary_medium = true;
    const std::array tiny_boundary_regions{tiny};
    const RuntimeScene tiny_unbounded(device, media, tiny_boundary_regions);
    Volume wide;
    wide.bounds = {{1e38f, 0, 0}, {2e38f, 1, 1}};
    wide.object_to_world(0, 0) = 0x1p-126f;
    const std::array wide_regions{wide};
    const RuntimeScene wide_scene(device, media, wide_regions);

    // A finite attribute coordinate outside signed-int32 addressability is an
    // honest background lookup. It must remain distinct from failed physical
    // region/ray coordinates.
    nanovdb::tools::build::FloatGrid raw(.25f);
    raw.getAccessor().setValue({0, 0, 0}, .75f);
    const auto handle = nanovdb::tools::createNanoGrid(raw);
    const auto asset = std::make_shared<FieldAsset>(prepare_field_asset(handle, runes::identity_matrix<4>()));
    Mat4 placement = runes::identity_matrix<4>();
    placement(0, 3) = -1e33f;
    const auto attribute = field_grid({asset, placement});
    auto material = std::make_shared<MediumMaterial>();
    material->extinction = {.2f, .4f, .8f};
    material->albedo = field_rgb(attribute, attribute, attribute);
    Medium background;
    background.kind = MediumKind::Homogeneous;
    background.material = material;
    const std::array background_media{background};
    const std::array background_regions{Volume{.bounds = {{0, 0, 0}, {1, 1, 1}}}};
    const RuntimeScene background_scene(device, background_media, background_regions);
    const auto output = device.create_buffer<float4>(16);
    for (unsigned group = 0; group < 4; ++group) {
        std::cout << "runtime geometry group=" << group << " recording" << std::endl;
        Kernel1D kernel = [=](BufferWrite<float4> out) {
            using namespace sowilo::dsl;
            using namespace sowilo::dsl::volume;
            const Float3 origin = float3{1e33f, 0, 0}, direction = float3{-1, 0, 0};
            const Float limit = 1e33f;
            if (group == 0) {
                Walker runtime(tiny_scene.tables, tiny_scene.aggregate, origin, direction, limit, UInt{0u}, true);
                const auto interval = runtime.interval(Float{0.f}, limit);
                Var<std::uint32_t> invalid = 0u;
                check_interval(Float{0.f}, interval.end.load(), invalid);
                out.write(0u, make_float4(interval.end.load(), cast<float>(runtime.geometry_failed()),
                                          cast<float>(invalid.load()), 0.f));
                const auto coefficients = runtime.coefficients(Float{0.f});
                out.write(1u,
                          pack(coefficients.extinction.load(), cast<float>(!finite3(coefficients.scattering.load()) &
                                                                           !finite3(coefficients.absorption.load()) &
                                                                           !finite3(coefficients.emission.load()))));
                Walker wrapper(compact, origin, direction, limit);
                Var<std::uint32_t> wrapper_invalid = 0u;
                const auto wrapper_interval = wrapper.interval(Float{0.f}, limit);
                check_interval(Float{0.f}, wrapper_interval.end.load(), wrapper_invalid);
                out.write(2u, make_float4(wrapper_interval.end.load(), cast<float>(wrapper_invalid.load()), 0.f, 0.f));
                Var<std::uint32_t> transmittance_invalid = 0u;
                const auto tr = transmittance(compact, origin, direction, limit, UInt{7u}, transmittance_invalid);
                out.write(3u, pack(tr, cast<float>(transmittance_invalid.load())));
            }

            if (group == 1) {
                const float infinity = std::numeric_limits<float>::infinity();
                const Float3 invalid_position = float3{infinity, 0, 0};
                Walker invalid_input(tiny_scene.tables, tiny_scene.aggregate, invalid_position, direction, Float{1.f});
                const auto invalid_interval = invalid_input.interval(Float{0.f}, Float{1.f});
                out.write(4u, make_float4(cast<float>(invalid_input.geometry_failed()), invalid_interval.end.load(),
                                          extract<0>(invalid_input.coefficients(Float{0.f}).extinction.load()), 0.f));
                RuntimePhaseMixture invalid_point(tiny_scene.tables, tiny_scene.aggregate, invalid_position);
                const auto invalid_phase = invalid_point.evaluate(direction, direction);
                out.write(5u, pack(invalid_phase.value, invalid_phase.pdf.value));
                RuntimePhaseMixture failed_transform(tiny_unbounded.tables, tiny_unbounded.aggregate, origin, UInt{1u});
                const auto transformed_phase = failed_transform.evaluate(direction, direction);
                out.write(6u, pack(transformed_phase.value, transformed_phase.pdf.value));
                out.write(14u, make_float4(cast<float>(invalid_phase.pdf.measure),
                                           cast<float>(transformed_phase.pdf.measure), 0.f, 0.f));
            }

            if (group == 2) {
                const Float3 zero = float3{}, huge_direction = float3{1e20f, 0, 0};
                const Float huge_limit = 1e30f;
                Walker local_overflow(unbounded.tables, unbounded.aggregate, zero, huge_direction, huge_limit, UInt{1u},
                                      true);
                const auto overflow_coefficients = local_overflow.coefficients(Float{1e29f});
                const auto overflow_source = local_overflow.grid_emission(Float{1e29f});
                const auto overflow_extinction = local_overflow.heterogeneous_extinction(Float{1e29f});
                out.write(7u, pack(overflow_coefficients.extinction.load(),
                                   cast<float>(local_overflow.geometry_failed() &
                                               !finite3(overflow_coefficients.emission.load()) &
                                               !finite3(overflow_source) & !finite3(overflow_extinction))));
                RuntimePhaseMixture overflow_phase(unbounded.tables, unbounded.aggregate,
                                                   RayPoint{zero, huge_direction, Float{1e29f}, huge_limit}, UInt{1u});
                const auto local_phase = overflow_phase.evaluate(direction, direction);
                out.write(8u, pack(local_phase.value, local_phase.pdf.value));
                out.write(15u, make_float4(cast<float>(local_phase.pdf.measure), 0.f, 0.f, 0.f));
                out.write(12u,
                          pack(overflow_phase.scattering_coefficient(), cast<float>(overflow_phase.geometry_failed())));
            }
            if (group == 3) {
                const Float3 zero = float3{};
                Walker direction_overflow(tiny_scene.tables, tiny_scene.aggregate, zero, Float3{float3{1e33f, 0, 0}},
                                          Float{1.f});
                const auto direction_interval = direction_overflow.interval(Float{0.f}, Float{1.f});
                out.write(9u, make_float4(direction_interval.end.load(),
                                          cast<float>(direction_overflow.geometry_failed()), 0.f, 0.f));
                MediumRayQuery background_query(background_scene.tables, background_scene.aggregate,
                                                Float3{float3{.5f, .5f, .5f}});
                TrackingCursor background_cursor(background_query);
                out.write(10u, pack(background_cursor.coefficients(Float{0.f}).scattering.load(),
                                    cast<float>(background_cursor.geometry_failed())));
                Walker off_ray(tiny_scene.tables, tiny_scene.aggregate, origin, Float3{float3{1, 0, 0}}, Float{1.f});
                const auto off_interval = off_ray.interval(Float{0.f}, Float{1.f});
                out.write(11u, make_float4(off_interval.end.load(), cast<float>(off_ray.geometry_failed()),
                                           extract<0>(off_ray.coefficients(Float{0.f}).extinction.load()), 0.f));
                Walker slab_overflow(wide_scene.tables, wide_scene.aggregate, Float3{float3{-2, .5f, .5f}},
                                     Float3{float3{1, 0, 0}}, Float{10.f});
                const auto slab = slab_overflow.interval(Float{0.f}, Float{10.f});
                Var<std::uint32_t> slab_invalid = 0u;
                check_interval(Float{0.f}, slab.end.load(), slab_invalid);
                out.write(13u, make_float4(slab.end.load(), cast<float>(slab_overflow.geometry_failed()),
                                           cast<float>(slab_invalid.load()), 0.f));
            }
        };
        if (kernel.build_error())
            throw std::runtime_error("runtime geometry-failure kernel recording failed: " +
                                     kernel.build_error()->message);
        std::cout << "runtime geometry group=" << group << " compiling IR_nodes=" << kernel.ir_function().nodes.size()
                  << std::endl;
        const auto shader = require(device.compile(kernel, {.initial_threadgroup = {64, 1, 1}}));
        CommandEncoder commands;
        require(commands.dispatch(shader(output), 1u));
        require(require(device.submit(std::move(commands))).wait());
        std::cout << "runtime geometry group=" << group << " completed" << std::endl;
    }
    const auto values = require(output.download());
    const auto interval_failure = volume_failure_flag | failure_bit(NumericalFailure::VolumeInterval);
    for (unsigned row = 0; row < values.size(); ++row)
        std::cout << "runtime geometry row=" << row << " value=" << values[row][0] << ',' << values[row][1] << ','
                  << values[row][2] << ',' << values[row][3] << std::endl;
    check(std::isnan(values[0][0]) && values[0][1] == 1.f && unsigned(values[0][2]) == interval_failure,
          "finite world ray with overflowing local origin did not expose an interval failure");
    for (unsigned c = 0; c < 3; ++c)
        check(std::isnan(values[1][c]), "failed geometry silently produced vacuum coefficients");
    check(values[1][3] == 1.f, "failed geometry did not poison scattering, absorption and source queries");
    check(std::isnan(values[2][0]) && unsigned(values[2][1]) == interval_failure,
          "compact Walker lost numerical geometry failure");
    check(unsigned(values[3][3]) == interval_failure, "transmittance silently accepted failed region geometry");
    check(values[4][0] == 1.f && std::isnan(values[4][1]) && std::isnan(values[4][2]),
          "nonfinite world inputs bypassed query failure checks");
    for (unsigned row : std::array{5u, 6u, 8u}) {
        for (unsigned c = 0; c < 3; ++c)
            if (!std::isnan(values[row][c]))
                throw std::runtime_error("failed point/ray phase row=" + std::to_string(row) + " component=" +
                                         std::to_string(c) + " returned " + std::to_string(values[row][c]));
        // measured_pdf deliberately maps a nonfinite density to no measure.
        // Physical RGB must retain the failure, while no valid proposal exists.
        check(values[row][3] == 0.f, "failed phase retained a proposal density");
    }
    check(values[14][0] == 0.f && values[14][1] == 0.f && values[15][0] == 0.f,
          "failed phase retained a valid PDF measure");
    for (unsigned c = 0; c < 3; ++c) {
        check(std::isnan(values[7][c]), "active local(t) overflow silently produced vacuum");
        check(std::isnan(values[12][c]), "failed phase lost its physical scattering failure");
    }
    check(values[7][3] == 1.f && values[12][3] == 1.f,
          "active local/source/phase query did not retain its failure predicate");
    check(std::isnan(values[9][0]) && values[9][1] == 1.f,
          "overflowing transformed direction was elided as an empty region");
    for (unsigned c = 0; c < 3; ++c)
        near(values[10][c], std::array{.05f, .1f, .2f}[c], 1e-6f,
             "finite far attribute coordinate lost its background");
    check(values[10][3] == 0.f, "honest out-of-int32 attribute lookup became a geometry failure");
    check(values[11][0] == 1.f && values[11][1] == 0.f && values[11][2] == 0.f,
          "off-ray region was queried or reported a spurious failure");
    check(std::isnan(values[13][0]) && values[13][1] == 1.f && unsigned(values[13][2]) == interval_failure,
          "finite slab subtraction overflow silently extended the physical interval");
    std::cout
        << "runtime transformed-frame/active-point failure, transmittance propagation and honest attribute background regressions passed\n";
}
} // namespace
int main(int argc, char **argv) {
    try {
        auto device = sowilo::test::device(argc > 1 ? argv[1] : "interpreter");
        const std::string selected = argc > 2 ? argv[2] : "all";
        bool matched = false;
        const unsigned phase_case = argc > 3 ? unsigned(std::stoul(argv[3])) : ~0u;
        auto run = [&](const char *name, auto test) {
            if (selected != "all" && selected != name) return;
            matched = true;
            std::cout << "runtime " << name << " started" << std::endl;
            test(device);
            std::cout << "runtime " << name << " completed" << std::endl;
        };
        run("parity", parity);
        run("overflow", overflow);
        run("constant", constant_physical_coefficients);
        const bool interpreter = std::string(argc > 1 ? argv[1] : "interpreter") == "interpreter";
        run("scaling", [&](Device &runtime_device) { scale_and_local_cost(runtime_device, interpreter); });
        run("large-thin", large_thin_geometry);
        run("emitter", emitter_parity);
        run("phase", [&](Device &d) { robust_phase(d, phase_case); });
        run("geometry", geometry_failures);
        if (selected.starts_with("phase-capabilities"))
            check(argc <= 3, "phase capability selectors take no configuration argument");
        run("phase-capabilities-cached", [&](Device &d) { phase_kind_capabilities(d, 0u); });
        run("phase-capabilities-overflow", [&](Device &d) { phase_kind_capabilities(d, 1u); });
        run("phase-capabilities-dual", [&](Device &d) { phase_kind_capabilities(d, 2u); });
        if (selected.starts_with("region-capacity-"))
            check(argc <= 3, "region capacity selectors take no configuration argument");
        run("region-capacity-1", [&](Device &d) { region_storage_capabilities(d, 1u); });
        run("region-capacity-7", [&](Device &d) { region_storage_capabilities(d, 7u); });
        run("region-capacity-64", [&](Device &d) { region_storage_capabilities(d, 64u); });
        run("region-capacity-96", [&](Device &d) { region_storage_capabilities(d, 96u); });
        if (selected.starts_with("overflow-capabilities-"))
            check(argc <= 3, "overflow capability selectors take no configuration argument");
        run("overflow-capabilities-7", [&](Device &d) { region_storage_capabilities(d, 7u, true); });
        run("overflow-capabilities-64", [&](Device &d) { region_storage_capabilities(d, 64u, true); });
        run("overflow-capabilities-96", [&](Device &d) { region_storage_capabilities(d, 96u, true); });
        run("query-cache", query_cache);
        run("query-cache-overflow", query_cache_overflow);
        run("cursor-ownership", cursor_ownership);
        run("query-roles", query_roles);
        check(matched, "unknown runtime contract selection");
        std::cout << "runtime selected contracts passed: " << selected << '\n';
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
