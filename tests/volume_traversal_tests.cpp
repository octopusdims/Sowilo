#include "reference/volumes.hpp"
#include "scene/query/traversal.hpp"
#include "reference/volume_traversal.hpp"
#include "medium/density_grid.hpp"
#include "test_device.hpp"
#include <nanovdb/tools/CreateNanoGrid.h>
#include <array>
#include <cmath>
#include <iostream>
#include <string>

using namespace sowilo;
using namespace runes;
using sowilo::test::require;
namespace {
void check(bool ok, const std::string &why) {
    if (!ok) throw std::runtime_error(why);
}
void near(float value, float expected, float tolerance, const std::string &why) {
    check(std::isfinite(value) && std::abs(value - expected) <= tolerance,
          why + ": " + std::to_string(value) + " != " + std::to_string(expected));
}
ReferenceVolumes slabs() {
    ReferenceVolumes result;
    auto add = [&](float lo, float hi, Vec3 absorption, Vec3 scattering, Vec3 emission = {}) -> ReferenceVolume & {
        ReferenceVolume region;
        region.bounds = {{lo, -1, -1}, {hi, 1, 1}};
        region.sigma_a = absorption;
        region.sigma_s = scattering;
        region.emission = emission;
        region.emissive = emission != Vec3{};
        result.regions.push_back(region);
        return result.regions.back();
    };
    add(0, .5f, {}, {}, {2, 3, 4});
    add(1, 2, {.1f, .2f, .3f}, {.4f, .3f, .2f});
    add(4, 5, {}, {.2f, .4f, .6f});
    add(6, 7, {.1f, .2f, .3f}, {});
    auto &boundary = add(0, 1, {}, {1, 1, 1});
    boundary.medium_id = 1;
    boundary.unbounded = true;
    result.emissive = result.scattering = true;
    return result;
}
void support_test(Device &device) {
    auto volumes = slabs();
    // A zero-density grid has no scattering support and querying geometry must
    // not require a density buffer/accessor for it.
    auto zero = volumes.regions[1];
    zero.bounds = {{0, -1, -1}, {8, 1, 1}};
    zero.grid = true;
    zero.density_scale = 0;
    volumes.regions.push_back(zero);
    struct Case {
        float3 origin, direction;
        float limit;
        unsigned medium;
        float3 expected; // begin, end, valid
    };
    const std::array cases{
        Case{{0, 0, 0}, {1, 0, 0}, 8, 0, {1, 5, 1}}, Case{{0, 0, 0}, {1, 0, 0}, 3, 0, {1, 2, 1}},
        Case{{0, 0, 0}, {1, 0, 0}, 8, 1, {0, 8, 1}}, Case{{8, 0, 0}, {-1, 0, 0}, 8, 0, {3, 7, 1}},
        Case{{0, 2, 0}, {1, 0, 0}, 8, 0, {0, 0, 0}}, Case{{1, 0, 0}, {-1, 0, 0}, 8, 0, {0, 0, 0}},
        Case{{0, 1, 0}, {1, 0, 0}, 8, 0, {1, 5, 1}}, Case{{0, 0, 0}, {2, 0, 0}, 8, 0, {.5f, 2.5f, 1}},
        Case{{0, 0, 0}, {1, 0, 0}, 0, 1, {0, 0, 0}}};
    auto output = device.create_buffer<float3>(cases.size());
    Kernel1D kernel = [=](BufferWrite<float3> out) {
        using namespace sowilo::dsl;
        for (unsigned i = 0; i < cases.size(); ++i) {
            const auto &c = cases[i];
            const volume::reference::MediumRayQuery query(volumes, Float3{c.origin}, Float3{c.direction},
                                                          Float{c.limit}, UInt{c.medium});
            const auto support = query.scattering_support();
            out.write(i, make_float3(support.begin.load(), support.end.load(), cast<float>(support.valid.load())));
        }
    };
    const auto pipeline = require(device.compile(kernel));
    CommandEncoder commands;
    require(commands.dispatch(pipeline(output), 1));
    require(require(device.submit(std::move(commands))).wait());
    const auto result = require(output.download());
    for (unsigned i = 0; i < cases.size(); ++i)
        for (unsigned c = 0; c < 3; ++c)
            near(result[i][c], cases[i].expected[c], 0, "physical scattering support case " + std::to_string(i));
    std::cout << "physical scattering support passed\n";
}

void homogeneous_test(Device &device) {
    const auto volumes = slabs();
    const std::array times{0.f, .5f, 1.f, 2.f, 4.f, 5.f, 6.f, 7.f};
    const std::array ends{.5f, 1.f, 2.f, 4.f, 5.f, 6.f, 7.f, 8.f};
    constexpr unsigned fields = 7;
    auto input = require(device.create_buffer<float>(times));
    auto output = device.create_buffer<float3>(times.size() * fields);
    Kernel1D kernel = [=](BufferRead<float> in, BufferWrite<float3> out) {
        using namespace sowilo::dsl;
        const auto id = dispatch_id().x;
        const auto t = in.read(id);
        const Float3 origin = float3{0, 0, 0}, direction = float3{1, 0, 0};
        const volume::reference::MediumRayQuery query(volumes, origin, direction, Float{8.f}, UInt{0u}, true);
        volume::QueryStatistics stats;
        volume::reference::MediumTraversalCursor cursor(query, &stats);
        volume::reference::Walker legacy(volumes, origin, direction, Float{8.f}, UInt{0u}, true);
        const auto interval = cursor.interval(t, Float{8.f});
        const auto old_interval = legacy.interval(t, Float{8.f});
        const auto values = cursor.coefficients(t);
        const auto old_values = legacy.coefficients(t);
        out.write(id * fields, make_float3(interval.end.load(), interval.extinction_majorant.load(),
                                           interval.candidate_rate.load()));
        out.write(id * fields + 1u, values.extinction.load());
        out.write(id * fields + 2u, values.scattering.load());
        out.write(id * fields + 3u, values.emission.load());
        out.write(id * fields + 4u,
                  values.extinction.load() - old_values.extinction.load() + values.scattering.load() -
                      old_values.scattering.load() + values.emission.load() - old_values.emission.load() +
                      make_float3(interval.end.load() - old_interval.end.load(),
                                  interval.extinction_majorant.load() - old_interval.extinction_majorant.load(),
                                  interval.candidate_rate.load() - old_interval.candidate_rate.load()));
        out.write(id * fields + 5u, cursor.heterogeneous_extinction(t) + cursor.grid_emission(t));
        out.write(id * fields + 6u,
                  make_float3(cast<float>(stats.intervals.load()), cast<float>(stats.extinction_queries.load()),
                              cast<float>(stats.emission_queries.load())));
    };
    const auto pipeline = require(device.compile(kernel));
    CommandEncoder commands;
    require(commands.dispatch(pipeline(input, output), times.size()));
    require(require(device.submit(std::move(commands))).wait());
    const auto result = require(output.download());
    for (unsigned i = 0; i < times.size(); ++i) {
        const auto t = times[i];
        const Vec3 extinction = t == 1   ? Vec3{.5f, .5f, .5f}
                                : t == 4 ? Vec3{.2f, .4f, .6f}
                                : t == 6 ? Vec3{.1f, .2f, .3f}
                                         : Vec3{};
        const Vec3 scattering = t == 1 ? Vec3{.4f, .3f, .2f} : t == 4 ? Vec3{.2f, .4f, .6f} : Vec3{};
        const Vec3 emission = t == 0 ? Vec3{2, 3, 4} : Vec3{};
        const auto bound = std::max({extinction[0], extinction[1], extinction[2]});
        near(result[i * fields][0], ends[i], 0, "half-open slab interval");
        for (unsigned c = 1; c < 3; ++c)
            near(result[i * fields][c], bound > 0 ? std::nextafter(bound, INFINITY) : 0.f, 0,
                 "legacy conservative homogeneous rate");
        for (unsigned c = 0; c < 3; ++c) {
            near(result[i * fields + 1][c], (extinction)[c], 1e-7f, "homogeneous extinction");
            near(result[i * fields + 2][c], (scattering)[c], 0, "homogeneous scattering");
            near(result[i * fields + 3][c], (emission)[c], 0, "source-only interval emission");
            near(result[i * fields + 4][c], 0, 0, "legacy Walker facade preserves traversal");
            near(result[i * fields + 5][c], 0, 0, "homogeneous queries have no grid term");
            near(result[i * fields + 6][c], std::array{1.f, 2.f, 1.f}[c], 0, "query statistics unchanged");
        }
    }
    std::cout << "homogeneous traversal and compatibility passed\n";
}

void independent_cursor_test(Device &device) {
    nanovdb::tools::build::FloatGrid source(0.f);
    auto access = source.getAccessor();
    for (int x = 0; x < 16; ++x)
        for (int y = 0; y < 8; ++y)
            for (int z = 0; z < 8; ++z) access.setValue({x, y, z}, .2f + .2f * x);
    auto handle = nanovdb::tools::createNanoGrid(source, nanovdb::tools::StatsMode::Disable);
    auto density = std::make_shared<DensityGrid>(prepare_density_grid(handle, runes::identity_matrix<4>()));
    const std::array media{Medium{.name = "grid",
                                  .kind = MediumKind::Grid,
                                  .sigma_a = {.1f, .2f, .3f},
                                  .sigma_s = {.4f, .3f, .2f},
                                  .grid = density,
                                  .emission = {.2f, .4f, .6f}},
                           Medium{.name = "source", .kind = MediumKind::Grid, .grid = density, .emission = {2, 3, 4}},
                           Medium{.name = "homogeneous",
                                  .kind = MediumKind::Homogeneous,
                                  .sigma_a = {.2f, .3f, .4f},
                                  .sigma_s = {.3f, .2f, .1f}}};
    const std::array regions{Volume{.name = "grid", .medium_index = 0}, Volume{.name = "source", .medium_index = 1},
                             Volume{.name = "homogeneous", .medium_index = 2, .bounds = {{0, 0, 0}, {15, 7, 7}}}};
    const auto volumes = upload_volumes(device, media, regions, nullptr, {});
    constexpr unsigned count = 16, fields = 16;
    auto output = device.create_buffer<float3>(count * fields);
    Kernel1D kernel = [=](BufferWrite<float3> out) {
        using namespace sowilo::dsl;
        const auto id = dispatch_id().x;
        const auto t = .25f + cast<float>(id) * .875f, other = 14.5f - t;
        const Float3 origin = float3{0, 3, 3}, direction = float3{1, 0, 0};
        const volume::reference::MediumRayQuery query(volumes, origin, direction, Float{15.f}, UInt{0u}, true);
        volume::QueryStatistics stats;
        volume::reference::MediumTraversalCursor a(query, &stats), b(query);
        volume::reference::Walker legacy(volumes, origin, direction, Float{15.f}, UInt{0u}, true);
        const auto initial = a.interval(t, Float{15.f});
        const auto values = a.coefficients(t);
        const auto unrelated_interval = b.interval(other, Float{15.f});
        const auto unrelated = b.coefficients(other);
        const auto revisited = a.interval(t, Float{15.f});
        const auto after = a.coefficients(t);
        const auto canonical = legacy.interval(t, Float{15.f});
        const auto canonical_values = legacy.coefficients(t);
        const auto forward_interval = a.interval(Float{14.25f}, Float{15.f});
        const auto forward = a.coefficients(Float{14.25f});
        const auto backward_interval = a.interval(Float{.25f}, Float{15.f});
        const auto backward = a.coefficients(Float{.25f});
        a.reset();
        const auto reset_interval = a.interval(t, Float{15.f});
        const auto reset_values = a.coefficients(t);
        const auto preserved = b.coefficients(other);
        legacy.reset();
        const auto reset_legacy = legacy.coefficients(t);
        Var<runes::float3> reference = float3{};
        for (const auto &v : volumes.regions) {
            volume::RayDensityQuery point(v, origin, direction, Float{15.f});
            reference.store(reference.load() + (scale(Float3{(v.sigma_a + v.sigma_s)}, point.density(t))));
        }
        out.write(id * fields, values.extinction.load());
        out.write(id * fields + 1u, values.emission.load());
        out.write(id * fields + 2u, values.extinction.load() - reference.load());
        out.write(id * fields + 3u,
                  after.extinction.load() - values.extinction.load() + after.emission.load() - values.emission.load());
        out.write(id * fields + 4u,
                  make_float3(revisited.end.load() - initial.end.load(),
                              revisited.candidate_rate.load() - initial.candidate_rate.load(),
                              revisited.extinction_majorant.load() - initial.extinction_majorant.load()));
        out.write(id * fields + 5u, initial.heterogeneous_extinction_control.load() -
                                        revisited.heterogeneous_extinction_control.load() +
                                        initial.heterogeneous_extinction_control.load() -
                                        canonical.heterogeneous_extinction_control.load());
        out.write(id * fields + 6u, values.extinction.load() - canonical_values.extinction.load() +
                                        values.emission.load() - canonical_values.emission.load());
        // Make the independent cursor's operations observably live on native
        // backends, rather than allowing optimization to discard its caches.
        out.write(id * fields + 7u,
                  make_float3(unrelated_interval.end.load() - other, extract<0>(unrelated.extinction.load()),
                              initial.candidate_rate.load() - initial.extinction_majorant.load()));
        out.write(id * fields + 8u, forward.extinction.load());
        out.write(id * fields + 9u, backward.extinction.load());
        out.write(id * fields + 10u, reset_values.extinction.load() - values.extinction.load() +
                                         reset_values.emission.load() - values.emission.load());
        out.write(id * fields + 11u,
                  make_float3(reset_interval.end.load() - initial.end.load(),
                              reset_interval.candidate_rate.load() - initial.candidate_rate.load(),
                              reset_interval.extinction_majorant.load() - initial.extinction_majorant.load()));
        out.write(id * fields + 12u, reset_interval.heterogeneous_extinction_control.load() -
                                         initial.heterogeneous_extinction_control.load());
        out.write(id * fields + 13u, preserved.extinction.load() - unrelated.extinction.load() +
                                         preserved.emission.load() - unrelated.emission.load());
        out.write(id * fields + 14u,
                  make_float3(cast<float>(stats.intervals.load()), cast<float>(stats.extinction_queries.load()),
                              minimum(forward_interval.end.load() - 14.25f, backward_interval.end.load() - .25f)));
        out.write(id * fields + 15u, reset_legacy.extinction.load() - values.extinction.load() +
                                         reset_legacy.emission.load() - values.emission.load());
    };
    const auto pipeline = require(device.compile(kernel));
    CommandEncoder commands;
    require(commands.dispatch(pipeline(output), count));
    require(require(device.submit(std::move(commands))).wait());
    const auto result = require(output.download());
    for (unsigned i = 0; i < count; ++i) {
        const float density_value = .2f + .2f * (.25f + i * .875f);
        for (unsigned c = 0; c < 3; ++c) {
            near(result[i * fields][c], .5f * density_value + .5f, 2e-6f, "overlapping grid extinction");
            near(result[i * fields + 1][c], std::array{2.2f, 3.4f, 4.6f}[c] * density_value, 4e-6f,
                 "source-only grid included by frozen query policy");
            for (unsigned f = 2; f <= 6; ++f)
                near(result[i * fields + f][c], 0, 1e-6f, "independent cursor/cache agreement");
            near(result[i * fields + 8][c], .5f * (.2f + .2f * 14.25f) + .5f, 2e-6f,
                 "forward traversal across NanoVDB leaves");
            near(result[i * fields + 9][c], .5f * (.2f + .2f * .25f) + .5f, 2e-6f,
                 "backward traversal across NanoVDB leaves");
            for (unsigned f = 10; f <= 13; ++f)
                near(result[i * fields + f][c], 0, 1e-6f, "reset preserves coefficients and independent cursor");
            near(result[i * fields + 15][c], 0, 1e-6f, "Walker reset preserves coefficients");
        }
        check(result[i * fields + 7][0] > 0 && result[i * fields + 7][1] > 0,
              "interleaved cursor must visit a valid independent interval");
        check(result[i * fields + 7][2] > 0, "source candidates remain distinct from extinction majorants");
        near(result[i * fields + 14][0], 5, 0, "reset must retain accumulated interval statistics");
        near(result[i * fields + 14][1], 5, 0, "reset must retain accumulated density statistics");
        check(result[i * fields + 14][2] > 0, "forward/backward visits retain positive interval lengths");
    }
    std::cout << "independent/backward/reset grid/control caches and overlapping source passed\n";
}
} // namespace
int main(int argc, char **argv) {
    try {
        auto device = sowilo::test::device(argc > 1 ? argv[1] : "interpreter");
        support_test(device);
        homogeneous_test(device);
        independent_cursor_test(device);
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
