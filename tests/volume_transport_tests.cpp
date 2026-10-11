#include "film_snapshot.hpp"
#include "reference/gpu_volumes.hpp"
#include "reference/density_sampling.hpp"
#include "volume/delta_tracking.hpp"
#include "volume/transmittance.hpp"
#include "volume/phase.hpp"
#include "volume/functional_sampling.hpp"
#include "volume/emission_tracking.hpp"
#include "volume/density_grid.hpp"
#include "volume/blackbody.hpp"
#include "volume/residual_control.hpp"
#include "integrator/mega_path.hpp"
#include "integrator/medium_boundary.hpp"
#include "renderer/resources.hpp"
#include "test_device.hpp"
#include "manifold_mapped_scene.hpp"
#include "volume_test_upload.hpp"
#include "volume/volume_arena.hpp"
#include "reference/volume_traversal.hpp"
#include "volume/runtime_volumes.hpp"
#include <nanovdb/tools/CreateNanoGrid.h>
#include <algorithm>
#include <bit>
#include <chrono>
#include <iostream>
#include <limits>
#include <numbers>
using namespace runes;
using namespace sowilo;
using sowilo::test::require;
namespace {
void check(bool b, const std::string &s) {
    if (!b) throw std::runtime_error(s);
}
void near(float a, float b, float tolerance, const std::string &s) {
    check(std::isfinite(a) && std::abs(a - b) <= tolerance,
          s + ": " + std::to_string(a) + " expected " + std::to_string(b));
}
HostScene slab() {
    HostScene host;
    host.media.push_back(
        {.name = "fog", .kind = MediumKind::Homogeneous, .sigma_a = {.2f, .3f, .4f}, .sigma_s = {.4f, .2f, .1f}});
    host.volumes.push_back({.name = "slab", .medium_index = 0, .bounds = {{-10, -10, 0}, {10, 10, 2}}});
    return host;
}
std::shared_ptr<DensityGrid> constant_grid() {
    nanovdb::tools::build::FloatGrid source(0.f);
    // Explicit voxels keep the fixture exactly 8^3. GridBuilder::addTile<1>
    // initializes a newly allocated parent with the tile value as well.
    auto accessor = source.getAccessor();
    for (int x = 0; x < 8; ++x)
        for (int y = 0; y < 8; ++y)
            for (int z = 0; z < 8; ++z) accessor.setValue({x, y, z}, 1.f);
    auto handle = nanovdb::tools::createNanoGrid(source, nanovdb::tools::StatsMode::Disable);
    return std::make_shared<DensityGrid>(prepare_density_grid(handle, {}));
}
void transport(Device &device, unsigned count) {
    const auto start = std::chrono::steady_clock::now();
    auto host = slab();
    auto homogeneous = test_upload_volumes(device, host.media, host.volumes);
    host.media[0].sigma_a = host.media[0].sigma_a * .5f;
    host.media[0].sigma_s = host.media[0].sigma_s * .5f;
    host.volumes.push_back(host.volumes[0]);
    auto overlap = test_upload_volumes(device, host.media, host.volumes);
    host = slab();
    host.media[0].kind = MediumKind::Grid;
    host.media[0].grid = constant_grid();
    auto grid = test_upload_volumes(device, host.media, host.volumes);
    auto scaled_host = host;
    scaled_host.media[0].density_scale = 2.f;
    scaled_host.volumes[0].object_to_world(1, 1) = 2.f;
    scaled_host.volumes[0].object_to_world(2, 2) = .25f;
    const auto scaled_grid = test_upload_volumes(device, scaled_host.media, scaled_host.volumes);
    host.media[0].sigma_a = host.media[0].sigma_a * .5f;
    host.media[0].sigma_s = host.media[0].sigma_s * .5f;
    host.media.push_back({.name = "homogeneous",
                          .kind = MediumKind::Homogeneous,
                          .sigma_a = {.1f, .15f, .2f},
                          .sigma_s = {.2f, .1f, .05f}});
    host.volumes.push_back({.name = "overlap", .medium_index = 1, .bounds = {{-10, -10, 0}, {10, 10, 8}}});
    const auto mixed = test_upload_volumes(device, host.media, host.volumes);
    auto output = device.create_buffer<float3>(count * 9);
    auto status = device.create_buffer<std::uint32_t>(count);
    Kernel1D kernel = [=](BufferWrite<float3> out, BufferWrite<std::uint32_t> error) {
        using namespace sowilo::gpu;
        const auto id = dispatch_id().x;
        Var<std::uint32_t> invalid = 0u;
        const Float3 origin = float3{0, 0, -1}, direction = float3{0, 0, 1};
        out.write(id * 9u, volume::transmittance(homogeneous, origin, direction, Float{4.f}, id, invalid));
        out.write(id * 9u + 1u, volume::transmittance(overlap, origin, direction, Float{4.f}, id, invalid));
        Var<runes::float3> beta = float3{1, 1, 1};
        const auto event =
            volume::sample(homogeneous, origin, direction, Float{4.f}, beta, sampling::pcg_hash(id), invalid);
        Var<runes::float3> escape = float3{}, scatter = float3{};
        if_else(event.scattered.load(), [&] { scatter.store(beta.load()); }, [&] { escape.store(beta.load()); });
        out.write(id * 9u + 2u, escape.load());
        out.write(id * 9u + 3u, scatter.load());
        out.write(id * 9u + 4u, volume::transmittance(grid, Float3{float3{2, 2, -2}}, direction, Float{12.f},
                                                      sampling::pcg_hash(id + 31u), invalid));
        beta.store(float3{1, 1, 1});
        escape.store(float3{});
        scatter.store(float3{});
        const auto grid_event = volume::sample(grid, Float3{float3{2, 2, 2}}, direction, Float{2.f}, beta,
                                               sampling::pcg_hash(id + 71u), invalid);
        if_else(grid_event.scattered.load(), [&] { scatter.store(beta.load()); }, [&] { escape.store(beta.load()); });
        out.write(id * 9u + 5u, escape.load());
        out.write(id * 9u + 6u, scatter.load());
        out.write(id * 9u + 7u, volume::transmittance(mixed, Float3{float3{2, 2, 2}}, direction, Float{2.f},
                                                      sampling::pcg_hash(id + 151u), invalid));
        out.write(id * 9u + 8u, volume::transmittance(scaled_grid, Float3{float3{2, 4, .5f}}, direction, Float{.5f},
                                                      sampling::pcg_hash(id + 201u), invalid));
        error.write(id, invalid.load());
    };
    const auto pipeline = require(device.compile(kernel));
    CommandEncoder commands;
    require(commands.dispatch(pipeline(output, status), count));
    require(require(device.submit(std::move(commands))).wait());
    const auto values = require(output.download());
    const auto errors = require(status.download());
    std::array<double, 3> escaped{}, scattered{}, shadow{}, grid_escaped{}, grid_scattered{}, mixed_shadow{},
        scaled_shadow{};
    const std::array<float, 3> extinction{.6f, .5f, .5f}, sigma_s{.4f, .2f, .1f};
    for (unsigned i = 0; i < count; ++i) {
        check(errors[i] == 0, "medium traversal/majorant failure");
        for (unsigned c = 0; c < 3; ++c) {
            const auto exact = std::exp(-extinction[c] * 2);
            near(values[i * 9][c], exact, 2e-6f, "analytic RGB transmittance");
            near(values[i * 9 + 1][c], exact, 2e-6f, "additive overlapping media");
            escaped[c] += values[i * 9 + 2][c];
            scattered[c] += values[i * 9 + 3][c];
            shadow[c] += values[i * 9 + 4][c];
            grid_escaped[c] += values[i * 9 + 5][c];
            grid_scattered[c] += values[i * 9 + 6][c];
            mixed_shadow[c] += values[i * 9 + 7][c];
            scaled_shadow[c] += values[i * 9 + 8][c];
        }
    }
    for (unsigned c = 0; c < 3; ++c) {
        const auto tr = std::exp(-extinction[c] * 2);
        near(float(escaped[c] / count), tr, .035f, "RGB weighted tracking escape");
        near(float(scattered[c] / count), sigma_s[c] / extinction[c] * (1 - tr), .035f,
             "RGB weighted tracking scattering");
        // A constant 8^3 tile with trilinear ramps has integrated density exactly 8.
        near(float(shadow[c] / count), std::exp(-extinction[c] * 8), .014f,
             "sparse grid ratio tracking with interpolation support");
        near(float(grid_escaped[c] / count), tr, .035f, "constant-grid free-flight equivalence");
        near(float(grid_scattered[c] / count), sigma_s[c] / extinction[c] * (1 - tr), .035f,
             "constant-grid scattering equivalence");
        near(float(mixed_shadow[c] / count), tr, .035f, "grid and homogeneous overlap equivalence");
        near(float(scaled_shadow[c] / count), std::exp(-extinction[c]), .035f,
             "grid transform and density scale use world metres");
    }
    std::cout << "transport samples=" << count << " asset bytes=" << grid.runtime->asset_bytes
              << " cell bytes=" << grid.runtime->cell_bytes << " elapsed_ms="
              << std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count() << '\n';
}
void stratified_distance(Device &device) {
    auto host = slab();
    host.media[0].sigma_a = {.2f, .2f, .2f};
    host.media[0].sigma_s = {.4f, .4f, .4f};
    const auto volumes = test_upload_volumes(device, host.media, host.volumes);
    constexpr std::array<std::uint32_t, 8> seeds{0u,          1u,          0x20000000u, 0x40000000u,
                                                 0x60000000u, 0x80000000u, 0xc0000000u, 0xffffff00u};
    auto input = require(device.create_buffer<std::uint32_t>(seeds));
    auto output = device.create_buffer<float4>(seeds.size());
    Kernel1D kernel = [volumes](BufferRead<std::uint32_t> raw, BufferWrite<float4> out) {
        using namespace sowilo::gpu;
        const auto id = dispatch_id().x;
        Var<std::uint32_t> invalid = 0u;
        Var<runes::float3> beta = float3{1, 1, 1};
        const auto event = volume::sample(volumes, Float3{float3{0, 0, .5f}}, Float3{float3{0, 0, 1}}, Float{1.f}, beta,
                                          raw.read(id), invalid, UInt{0u}, nullptr, nullptr, true);
        out.write(id, make_float4(cast<float>(event.scattered.load()), event.distance.load(), extract<0>(beta.load()),
                                  cast<float>(invalid.load())));
    };
    const auto pipeline = require(device.compile(kernel));
    CommandEncoder commands;
    require(commands.dispatch(pipeline(input, output), static_cast<unsigned>(seeds.size())));
    require(require(device.submit(std::move(commands))).wait());
    const auto values = require(output.download());
    for (unsigned i = 0; i < seeds.size(); ++i) {
        const auto uniform = sampling::unit_float(seeds[i]);
        const auto distance = -std::log2(std::max(1.f - uniform, 0x1p-24f)) * std::numbers::ln2_v<float> / .6f;
        const bool scatter = distance < 1.f;
        check(values[i][0] == float(scatter) && values[i][3] == 0.f, "stratified collision selected the wrong event");
        near(values[i][1], scatter ? std::max(distance, 0x1p-126f) : 0.f, 5e-6f,
             "first collision distance permuted the supplied Sobol word");
        near(values[i][2], scatter ? .4f / .6f : 1.f, 2e-6f, "stratified collision changed the continuation weight");
    }
}
void residual_tracking(Device &device, unsigned count) {
    auto host = slab();
    host.media[0].kind = MediumKind::Grid;
    host.media[0].grid = constant_grid();
    host.media[0].sigma_a = {.1f, .25f, 0};
    host.media[0].sigma_s = {};
    const auto constant = test_upload_volumes(device, host.media, host.volumes);
    nanovdb::tools::build::FloatGrid source(0.f);
    auto accessor = source.getAccessor();
    for (int x = 0; x < 8; ++x)
        for (int y = 0; y < 8; ++y)
            for (int z = 0; z < 8; ++z) accessor.setValue({x, y, z}, .2f + .2f * x);
    auto handle = nanovdb::tools::createNanoGrid(source, nanovdb::tools::StatsMode::Disable);
    auto density = std::make_shared<DensityGrid>(prepare_density_grid(handle, {}));
    host.media[0].grid = density;
    check(density->hierarchy.majorants[0].children != 0, "linear density fixture needs interval subdivisions");
    const auto segmented = test_upload_volumes(device, host.media, host.volumes);
    // Retain a valid, deliberately loose single-cell bound. Along x in [0,7],
    // density is linear with midpoint .9 and integral 6.3. This forces both
    // positive and negative residuals in one interval, in either direction.
    density->hierarchy.majorants.resize(1);
    density->hierarchy.majorants[0].children = 0;
    density->hierarchy.majorants[0].average = .9f;
    const auto ramp = test_upload_volumes(device, host.media, host.volumes);
    host.media.push_back({.name = "analytic", .kind = MediumKind::Homogeneous, .sigma_a = {.03f, .06f, .09f}});
    host.volumes.push_back({.name = "analytic", .medium_index = 1, .bounds = {{0, 0, 0}, {7, 7, 7}}});
    const auto mixed = test_upload_volumes(device, host.media, host.volumes);
    host.media.resize(1);
    host.volumes.resize(1);
    host.volumes[0].boundary_medium = true;
    const auto boundary = test_upload_volumes(device, host.media, host.volumes);
    host.volumes[0].boundary_medium = false;
    host.volumes.push_back(host.volumes[0]);
    host.media[0].sigma_a = {.05f, .125f, 0};
    const auto overlap = test_upload_volumes(device, host.media, host.volumes);
    // Extremely dilute coefficients and long segments retain their metric scale.
    host.volumes.resize(1);
    host.media[0].grid = constant_grid();
    host.media[0].sigma_a = {2e-38f, 4e-38f, 0};
    host.volumes[0].object_to_world(0, 0) = 5e36f;
    const auto dilute = test_upload_volumes(device, host.media, host.volumes);
    constexpr unsigned fields = 24;
    auto output = device.create_buffer<float3>(count * fields);
    auto status = device.create_buffer<std::uint32_t>(count);
    // Each group records only four original row expressions. The host selection
    // bounds Callable expansion for both upload adapters without a GPU mode branch.
    // Keep invalid sticky across dispatches, exactly as in the original one-kernel
    // call order; group zero initializes it before any status-buffer read.
    for (unsigned group = 0; group < 6u; ++group) {
        std::cout << "residual group=" << group << " rows=" << group * 4u << ".." << group * 4u + 3u << " recording"
                  << std::endl;
        Kernel1D kernel = [=](BufferWrite<float3> out, BufferReadWrite<std::uint32_t> errors) {
            using namespace sowilo::gpu;
            const auto id = dispatch_id().x, seed = sampling::pcg_hash(id + 719u);
            Var<std::uint32_t> invalid = 0u;
            if (group != 0u) invalid.store(errors.read(id));
            const Float3 origin = float3{0, 3, 3}, direction = float3{1, 0, 0};
            if (group == 0u) {
                out.write(id * fields, volume::transmittance(constant, Float3{float3{2, 3, 3}}, direction, Float{3.f},
                                                             seed, invalid));
                out.write(id * fields + 1u, volume::transmittance(ramp, origin, direction, Float{7.f}, seed, invalid));
                out.write(id * fields + 2u, volume::transmittance(ramp, Float3{float3{7, 3, 3}},
                                                                  Float3{float3{-1, 0, 0}}, Float{7.f}, seed, invalid));
                out.write(id * fields + 3u, volume::transmittance(mixed, origin, direction, Float{7.f}, seed, invalid));
            }
            if (group == 1u) {
                out.write(id * fields + 4u,
                          volume::transmittance(boundary, origin, direction, Float{7.f}, seed, invalid));
                out.write(id * fields + 5u,
                          volume::transmittance(boundary, origin, direction, Float{7.f}, seed, invalid, UInt{1u}));
                out.write(id * fields + 6u,
                          volume::transmittance(overlap, origin, direction, Float{7.f}, seed, invalid));
                out.write(id * fields + 7u, volume::transmittance(dilute, Float3{float3{1e37f, 3, 3}}, direction,
                                                                  Float{1e37f}, seed, invalid));
            }
            if (group == 2u) {
                out.write(id * fields + 8u,
                          volume::transmittance(segmented, origin, direction, Float{7.f}, seed, invalid));
                out.write(id * fields + 9u, volume::transmittance(ramp, origin, direction, Float{7.f}, seed, invalid,
                                                                  UInt{0u}, TransmittanceKind::Ratio));
                out.write(id * fields + 10u, volume::transmittance(ramp, origin, direction, Float{7.f}, seed, invalid,
                                                                   UInt{0u}, TransmittanceKind::Delta));
                // The paper heuristic can make >1 outcomes too rare in this fixture.
                // An explicit average control isolates preservation of signed residuals.
                out.write(id * fields + 11u,
                          volume::transmittance(ramp, origin, direction, Float{7.f}, seed, invalid, UInt{0u},
                                                TransmittanceKind::ResidualRatio,
                                                {.control = volume::ResidualControl::Average, .roulette = false}));
            }
            if (group == 3u) {
                out.write(id * fields + 12u, volume::transmittance(ramp, origin, direction, Float{7.f}, seed, invalid,
                                                                   UInt{0u}, TransmittanceKind::ResidualDelta));
                out.write(id * fields + 13u,
                          volume::transmittance(constant, Float3{float3{2, 3, 3}}, direction, Float{3.f}, seed, invalid,
                                                UInt{0u}, TransmittanceKind::ResidualDelta));
                out.write(id * fields + 14u, volume::transmittance(ramp, origin, direction, Float{7.f}, seed, invalid,
                                                                   UInt{0u}, TransmittanceKind::RayMarchingMidpoint));
                out.write(id * fields + 15u, volume::transmittance(ramp, origin, direction, Float{7.f}, seed, invalid,
                                                                   UInt{0u}, TransmittanceKind::RayMarchingJittered));
            }
            if (group == 4u) {
                out.write(id * fields + 16u, volume::transmittance(ramp, origin, direction, Float{7.f}, seed, invalid,
                                                                   UInt{0u}, TransmittanceKind::PowerSeriesSingle));
                out.write(id * fields + 17u,
                          volume::transmittance(ramp, origin, direction, Float{7.f}, seed, invalid, UInt{0u},
                                                TransmittanceKind::PowerSeriesSingle,
                                                {.series_order = SeriesOrderDistribution::Geometric}));
                out.write(id * fields + 18u, volume::transmittance(ramp, origin, direction, Float{7.f}, seed, invalid,
                                                                   UInt{0u}, TransmittanceKind::PowerSeriesTruncated));
                out.write(id * fields + 19u, volume::transmittance(ramp, origin, direction, Float{7.f}, seed, invalid,
                                                                   UInt{0u}, TransmittanceKind::PowerSeriesRecursive));
            }
            if (group == 5u) {
                out.write(id * fields + 20u, volume::transmittance(ramp, origin, direction, Float{7.f}, seed, invalid,
                                                                   UInt{0u}, TransmittanceKind::PowerSeriesCmf));
                out.write(id * fields + 21u,
                          volume::transmittance(constant, Float3{float3{2, 3, 3}}, direction, Float{3.f}, seed, invalid,
                                                UInt{0u}, TransmittanceKind::PowerSeriesTruncated));
                out.write(id * fields + 22u,
                          volume::transmittance(constant, Float3{float3{2, 3, 3}}, direction, Float{3.f}, seed, invalid,
                                                UInt{0u}, TransmittanceKind::PowerSeriesRecursive));
                out.write(id * fields + 23u,
                          volume::transmittance(constant, Float3{float3{2, 3, 3}}, direction, Float{3.f}, seed, invalid,
                                                UInt{0u}, TransmittanceKind::PowerSeriesCmf));
            }
            errors.write(id, invalid.load());
        };
        std::cout << "residual group=" << group << " rows=" << group * 4u << ".." << group * 4u + 3u
                  << " compiling IR_nodes=" << kernel.ir_function().nodes.size() << std::endl;
        const auto pipeline = require(device.compile(kernel));
        CommandEncoder commands;
        require(commands.dispatch(pipeline(output, status), count));
        require(require(device.submit(std::move(commands))).wait());
    }
    const auto values = require(output.download());
    std::array<std::array<double, 3>, fields> sums{}, squares{};
    bool above_one = false;
    for (unsigned i = 0; i < count; ++i)
        for (unsigned j = 0; j < fields; ++j)
            for (unsigned c = 0; c < 3; ++c) {
                const auto value = values[i * fields + j][c];
                check(std::isfinite(value) && value >= 0, "invalid residual transmittance");
                sums[j][c] += value;
                squares[j][c] += double(value) * value;
                if (j == 11 && c == 0 && value > 1.f) above_one = true;
                if (j == 0)
                    near(value,
                         std::exp(-(c == 0   ? .1f
                                    : c == 1 ? .25f
                                             : 0.f) *
                                  3),
                         2e-6f, "constant grid interior has sample-wise analytic transmittance");
                if (j == 13)
                    near(value,
                         std::exp(-(c == 0   ? .1f
                                    : c == 1 ? .25f
                                             : 0.f) *
                                  3),
                         2e-6f, "constant grid residual delta analytic transmittance");
                if (j == 14)
                    near(value,
                         std::exp(-(c == 0   ? .1f
                                    : c == 1 ? .25f
                                             : 0.f) *
                                  6.3f),
                         2e-5f, "midpoint ray marching integrates a linear extinction exactly");
                if (j == 10) check(value == 0.f || value == 1.f, "delta transmittance must be binary per channel");
                if (j == 12) check(value == 0.f || (value > 0.f && value <= 1.f), "residual delta transmittance range");
                if (j == 4) near(value, 1.f, 0, "inactive boundary grid is vacuum");
                if (j == 7)
                    near(value,
                         std::exp(-(c == 0   ? .2f
                                    : c == 1 ? .4f
                                             : 0.f)),
                         2e-6f, "dilute residual tracking remains finite");
                if (j == 5) near(value, values[i * fields + 1][c], 0, "active boundary grid residual tracking");
            }
    for (auto error : require(status.download())) check(error == 0, "residual tracking bound/numerical failure");
    check(above_one, "signed residual compensation was clamped to physical transmittance");
    for (unsigned c = 0; c < 3; ++c) {
        const double expected = std::exp(-(c == 0 ? .1 : c == 1 ? .25 : 0.) * 6.3);
        for (unsigned j : {1u, 2u, 5u, 6u, 8u, 9u, 10u, 11u, 12u, 14u, 15u, 16u, 17u})
            near(float(sums[j][c] / count), float(expected), .018f, "linear density estimator mean");
        for (unsigned j : {18u, 19u, 20u})
            near(float(sums[j][c] / count), float(expected), .035f, "linear density truncated-series mean");
        for (unsigned j : {21u, 22u, 23u})
            near(float(sums[j][c] / count),
                 std::exp(-(c == 0   ? .1f
                            : c == 1 ? .25f
                                     : 0.f) *
                          3),
                 .035f, "constant density truncated-series mean with a loose majorant");
        near(float(sums[3][c] / count), float(expected) * std::exp(-float(c + 1) * .03f * 7), .018f,
             "homogeneous overlap preserves expected transmittance with roulette");
        const double variance = squares[0][c] / count - std::pow(sums[0][c] / count, 2);
        check(variance < 1e-10, "constant grid residual variance exceeds rounding noise");
    }
    std::cout << "residual samples=" << count
              << " constant_variance=" << squares[0][0] / count - std::pow(sums[0][0] / count, 2)
              << " ramp_mean=" << sums[1][0] / count << ',' << sums[1][1] / count << ',' << sums[1][2] / count << '\n';
}
void shadow_roulette(Device &device, unsigned count) {
    auto host = slab();
    auto density = constant_grid();
    density->hierarchy.majorants = {{2.f, 0u, 0.f, .5f}}; // Deliberately loose but valid bounds.
    host.media[0].kind = MediumKind::Grid;
    host.media[0].grid = density;
    host.media[0].sigma_a = {.5f, .6f, .7f};
    host.media[0].sigma_s = {};
    const auto volumes = test_upload_volumes(device, host.media, host.volumes);
    auto output = device.create_buffer<float3>(count * 2);
    auto status = device.create_buffer<std::uint32_t>(count);
    Kernel1D kernel = [=](BufferWrite<float3> out, BufferWrite<std::uint32_t> errors) {
        using namespace sowilo::gpu;
        const auto id = dispatch_id().x;
        Var<std::uint32_t> invalid = 0u;
        for (unsigned method = 0; method < 2; ++method)
            out.write(id * 2u + method,
                      volume::transmittance(volumes, Float3{float3{0, 3, 3}}, Float3{float3{1, 0, 0}}, Float{7.f},
                                            sampling::pcg_hash(id + 9187u), invalid, UInt{0u},
                                            method == 0 ? TransmittanceKind::Ratio : TransmittanceKind::ResidualRatio));
        errors.write(id, invalid.load());
    };
    const auto pipeline = require(device.compile(kernel));
    CommandEncoder commands;
    require(commands.dispatch(pipeline(output, status), count));
    require(require(device.submit(std::move(commands))).wait());
    const auto values = require(output.download());
    for (auto error : require(status.download())) check(error == 0, "roulette tracking numerical failure");
    for (unsigned method = 0; method < 2; ++method) {
        unsigned zeros = 0;
        const std::array sigma{.5f, .6f, .7f};
        for (unsigned c = 0; c < 3; ++c) {
            double sum = 0., squares = 0.;
            for (unsigned i = 0; i < count; ++i) {
                const double v = values[i * 2 + method][c];
                sum += v;
                squares += v * v;
                check(std::isfinite(v) && v >= 0., "invalid roulette weight");
                if (c == 0 && v == 0.) ++zeros;
            }
            const double mean = sum / count, variance = std::max(0., squares / count - mean * mean);
            const double expected = std::exp(-double(sigma[c]) * 7);
            check(std::abs(mean - expected) < 6 * std::sqrt(variance / count) + .0003,
                  "roulette lost survival compensation");
        }
        check(zeros > count / 4 && zeros < count, "opaque connections must terminate and retain nonzero survivors");
    }
}
void paper_control(Device &device, unsigned count) {
    near(float(residual_control(0, .8, 1, 1)), .8f, 1e-7f, "paper control clamps to average");
    near(float(residual_control(0, .8, 1, std::sqrt(3.))), .49210624f, 1e-7f,
         "paper control uses cell diagonal and full range");
    check(residual_control(2, 2, 2, 1) == 2 && residual_control(0, 0, 0, 1) == 0, "constant control limits");
    check(residual_control(0, 1e-300, 2e-300, 1e-300) == 1e-300, "dilute control avoids exponential overflow");
    auto host = slab();
    auto density = constant_grid();
    density->hierarchy.majorants = {{2.f, 0u, 0.f, 1.f}};
    host.media[0].kind = MediumKind::Grid;
    host.media[0].grid = density;
    host.media[0].sigma_a = {.2f, .3f, .4f};
    host.media[0].sigma_s = {};
    host.volumes.push_back(host.volumes.front());
    // This is the legacy descriptor allocation ABI. The statistical tracker
    // below uses the selected test upload implementation independently.
    auto shared = upload_volumes(device, host.media, host.volumes);
    check(shared.residual_control_bytes == sizeof(float3), "identical instances must share controls");
    check(!shared.scattering && !shared.emissive, "pure absorption classification");
    host.volumes.resize(1);
    const auto descriptor = upload_volumes(device, host.media, host.volumes);
    const auto control = require(descriptor.regions[0].residual_control.download())[0];
    const auto volumes = test_upload_volumes(device, host.media, host.volumes);
    auto scaled = host;
    scaled.volumes[0].object_to_world(0, 0) = 2.f;
    const auto scaled_volumes = upload_volumes(device, scaled.media, scaled.volumes);
    const auto scaled_control = require(scaled_volumes.regions[0].residual_control.download())[0];
    const auto extent = density->hierarchy.bounds.max - density->hierarchy.bounds.min;
    const auto diagonal = std::hypot(double(extent.x) * 2, extent.y, extent.z);
    near(scaled_control[0], float(residual_control(0, .2, .4, diagonal)), 1e-7f, "control uses transformed diagonal");
    check(scaled_control[0] < control[0], "world scale must affect control");
    constexpr unsigned fields = 4;
    auto output = device.create_buffer<float3>(count * fields);
    auto counters = device.create_buffer<uint3>(count * fields);
    // Preserve each original instrumented/plain pair and independent method
    // state. Only the four recording boundaries move to this host loop.
    for (unsigned method = 0; method < fields; ++method) {
        const auto stage = "paper_control method=" + std::to_string(method) +
                           (method == 0   ? " rrt/paper"
                            : method == 1 ? " rrt/minimum"
                            : method == 2 ? " rrt/average"
                                          : " ratio");
        std::cout << stage << " recording samples=" << count << std::endl;
        Kernel1D kernel = [=](BufferWrite<float3> out, BufferWrite<uint3> stats) {
            using namespace sowilo::gpu;
            const auto id = dispatch_id().x, seed = sampling::pcg_hash(id + 34819u);
            {
                Var<std::uint32_t> invalid = 0u;
                volume::TrackingStatistics queries;
                volume::TransmittanceOptions options{.control = method == 1   ? volume::ResidualControl::Minimum
                                                                : method == 2 ? volume::ResidualControl::Average
                                                                              : volume::ResidualControl::Paper,
                                                     .roulette = false,
                                                     .statistics = &queries};
                const auto estimator = method == 3 ? TransmittanceKind::Ratio : TransmittanceKind::ResidualRatio;
                const Float3 origin = float3{2, 3, 3}, direction = float3{1, 0, 0};
                const auto value = volume::transmittance(volumes, origin, direction, Float{3.f}, seed, invalid,
                                                         UInt{0u}, estimator, options);
                options.statistics = nullptr;
                const auto plain = volume::transmittance(volumes, origin, direction, Float{3.f}, seed, invalid,
                                                         UInt{0u}, estimator, options);
                out.write(id * fields + method, value);
                stats.write(
                    id * fields + method,
                    dsl::make_uint3(queries.extinction_queries.load(), queries.intervals.load(),
                                    invalid.load() + cast<unsigned>(maximum_component(abs(value - plain)) > 0.f)));
            }
        };
        if (kernel.build_error()) {
            std::cout << stage << " recording failed: " << kernel.build_error()->describe() << std::endl;
            throw std::runtime_error(kernel.build_error()->describe());
        }
        std::cout << stage << " compiling IR_nodes=" << kernel.ir_function().nodes.size() << std::endl;
        const auto compile_started = std::chrono::steady_clock::now();
        const auto pipeline = require(device.compile(kernel, {.initial_threadgroup = {64, 1, 1}}));
        std::cout
            << stage << " compiled host_wall_ms="
            << std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - compile_started).count()
            << std::endl;
        CommandEncoder commands;
        std::cout << stage << " dispatch recording started" << std::endl;
        const auto dispatch_started = std::chrono::steady_clock::now();
        require(commands.dispatch(pipeline(output, counters), count));
        std::cout
            << stage << " dispatch recording ended host_wall_ms="
            << std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - dispatch_started).count()
            << std::endl;
        {
            std::cout << stage << " submit started" << std::endl;
            const auto submit_started = std::chrono::steady_clock::now();
            const auto submission = require(device.submit(std::move(commands)));
            std::cout
                << stage << " submit ended host_wall_ms="
                << std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - submit_started).count()
                << std::endl;
            std::cout << stage << " wait started" << std::endl;
            const auto wait_started = std::chrono::steady_clock::now();
            require(submission.wait());
            std::cout
                << stage << " wait ended host_wall_ms="
                << std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - wait_started).count()
                << std::endl;
        }
    }
    const auto values = require(output.download());
    const auto stats = require(counters.download());
    for (unsigned method = 0; method < fields; ++method) {
        double total_queries = 0;
        for (unsigned i = 0; i < count; ++i) {
            const auto s = stats[i * fields + method];
            total_queries += s[0];
            check(s[1] == 1 && s[2] == 0, "query instrumentation changes samples or interval count");
        }
        const double rate = method == 2 ? .4 : method == 0 ? .8 - control[2] : .8;
        near(float(total_queries / count), float(3 * rate), float(6 * std::sqrt(3 * rate / count)),
             "Poisson extinction query count");
        for (unsigned c = 0; c < 3; ++c) {
            const double sigma = std::array{.2f, .3f, .4f}[c];
            const double cv = method == 2 ? sigma : method == 0 ? control[c] : 0.;
            const double expected = std::exp(-3 * sigma);
            const double variance = expected * expected * std::expm1(3 * (sigma - cv) * (sigma - cv) / rate);
            double sum = 0, squares = 0;
            for (unsigned i = 0; i < count; ++i) {
                const double v = values[i * fields + method][c];
                sum += v;
                squares += v * v;
            }
            near(float(sum / count), float(expected), float(6 * std::sqrt(variance / count) + 2e-6),
                 "canonical tracker mean");
            near(float(squares / count - std::pow(sum / count, 2)), float(variance), float(.2 * variance + 1e-6),
                 "canonical tracker second moment");
        }
    }
}
void hg(Device &device, unsigned count) {
    auto output = device.create_buffer<float3>(count);
    Kernel1D kernel = [=](BufferWrite<float3> out) {
        using namespace sowilo::gpu;
        const auto id = dispatch_id().x;
        Var<std::uint32_t> state = sampling::pcg_hash(id);
        const auto u = gpu::random(state), v = gpu::random(state);
        const Float3 w = float3{0, 0, 1};
        out.write(id, make_float3(extract<2>(volume::sample_phase(w, Float{-.85f}, u, v)),
                                  extract<2>(volume::sample_phase(w, Float{0.f}, u, v)),
                                  extract<2>(volume::sample_phase(w, Float{.85f}, u, v))));
    };
    auto pipeline = require(device.compile(kernel));
    CommandEncoder commands;
    require(commands.dispatch(pipeline(output), count));
    require(require(device.submit(std::move(commands))).wait());
    std::array<double, 3> sum{};
    for (auto p : require(output.download()))
        for (unsigned c = 0; c < 3; ++c) sum[c] += p[c];
    for (unsigned c = 0; c < 3; ++c) near(float(sum[c] / count), float(int(c) - 1) * .85f, .025f, "HG mean cosine");
}
void phase_mixture(Device &device, unsigned count) {
    auto host = slab();
    host.media[0].sigma_a = {};
    host.media[0].sigma_s = {1, 0, 0};
    host.media[0].g = .7f;
    host.media.push_back({.name = "blue", .kind = MediumKind::Homogeneous, .sigma_s = {0, .5f, 2}, .g = -.4f});
    host.volumes.push_back(host.volumes[0]);
    host.volumes[1].medium_index = 1;
    const auto volumes = test_upload_volumes(device, host.media, host.volumes);
    auto output = device.create_buffer<float4>(count);
    Kernel1D kernel = [=](BufferWrite<float4> out) {
        using namespace sowilo::gpu;
        const auto id = dispatch_id().x;
        Var<std::uint32_t> state = sampling::pcg_hash(id);
        volume::PhaseMixture mixture(volumes, Float3{float3{0, 0, 1}});
        const auto component = gpu::random(state), u = gpu::random(state), v = gpu::random(state);
        const Float3 w = float3{0, 0, 1};
        const auto wi = mixture.sample(w, component, u, v);
        const auto evaluation = mixture.evaluate(w, wi);
        out.write(id, make_float4(extract<2>(wi), extract<0>(evaluation.value), extract<2>(evaluation.value),
                                  evaluation.pdf.value));
    };
    const auto pipeline = require(device.compile(kernel));
    CommandEncoder commands;
    require(commands.dispatch(pipeline(output), count));
    require(require(device.submit(std::move(commands))).wait());
    double mean_cosine = 0;
    auto phase = [](double cosine, double g) {
        const double d = 1 + g * g - 2 * g * cosine;
        return (1 - g * g) / (4 * std::numbers::pi * d * std::sqrt(d));
    };
    for (const auto sample : require(output.download())) {
        mean_cosine += sample[0];
        const auto red = float(phase(sample[0], .7)), blue = float(phase(sample[0], -.4));
        near(sample[1], red, 2e-5f, "overlap RGB red phase");
        near(sample[2], blue, 2e-5f, "overlap RGB blue phase");
        near(sample[3], (red + 2 * blue) / 3, 2e-5f, "full mixture proposal PDF");
    }
    near(float(mean_cosine / count), (.7f - 2 * .4f) / 3, .035f, "sampled anisotropic mixture");
}
void majorant_violation(Device &device) {
    if constexpr (!numerical_checks) return;
    std::cout << "majorant fixture-start" << std::endl;
    auto host = slab();
    auto density = constant_grid();
    host.media[0].kind = MediumKind::Grid;
    host.media[0].grid = density;
    host.media[0].sigma_a = {8, 8, 8};
    host.media[0].sigma_s = {};
    density->hierarchy.majorants[0].minimum = density->hierarchy.majorants[0].maximum * 2.f;
    bool malformed = false;
    try {
        (void)test_upload_volumes(device, host.media, host.volumes);
    } catch (const std::invalid_argument &) {
        malformed = true;
    }
    check(malformed, "unordered density statistics were uploaded");
    // Keep statistics internally ordered, but make the upper bound too small.
    // A nonzero sampling rate exercises event validation without a control lookup.
    for (auto &node : density->hierarchy.majorants) {
        node.maximum *= .25f;
        node.minimum = 0.f;
        node.average = 0.f;
    }
    const auto volumes = test_upload_volumes(device, host.media, host.volumes);
    auto lower_host = host;
    auto lower_density = constant_grid();
    for (auto &node : lower_density->hierarchy.majorants) {
        node.maximum = 2.f;
        node.minimum = 1.5f;
        node.average = 1.75f;
    }
    lower_host.media[0].grid = lower_density;
    const auto bad_lower = test_upload_volumes(device, lower_host.media, lower_host.volumes);
    auto residual_host = host;
    residual_host.media[0].grid = constant_grid();
    // Corrupt the packed control values while keeping physical extinction and
    // the upper/lower bounds valid. Both checks exercise production tables.
    auto bad_residual = test_upload_volumes(device, residual_host.media, residual_host.volumes, nullptr,
                                            {VolumeControlKind::TrilinearContinuous, 1});
    auto packed =
        pack_volume_tables(residual_host.media, residual_host.volumes, {VolumeControlKind::TrilinearContinuous, 1});
    const auto cells = packed.meta[packed.meta[0][0] + 1u];
    for (unsigned cell = 0; cell < cells[1]; ++cell) {
        const auto base = packed.meta[cells[0] + cell][1];
        packed.values[base + 4u] = float4{-.5f, -.5f, -.5f, 0.f};
        packed.values[base + 5u] = float4{.5f, .5f, .5f, 0.f};
        packed.values[base + 6u] = packed.values[base + 7u] = float4{};
    }
    auto corrupted = std::make_shared<RuntimeVolumes>(*bad_residual.runtime);
    corrupted->tables = upload_volume_tables(device, packed);
    bad_residual.runtime = std::move(corrupted);
    constexpr unsigned cases = 9;
    auto output = device.create_buffer<std::uint32_t>(64 * cases);
    std::cout << "majorant fixture-ready" << std::endl;
    // Host selection records each original row in exactly one three-case group.
    // Each case keeps its independent status reset; no state crosses groups.
    for (unsigned group = 0; group < 3u; ++group) {
        std::cout << "majorant group=" << group << " rows=" << group * 3u << ".." << group * 3u + 2u << " recording"
                  << std::endl;
        Kernel1D kernel = [=](BufferWrite<std::uint32_t> out) {
            using namespace sowilo::gpu;
            const auto id = dispatch_id().x;
            Var<std::uint32_t> invalid = 0u;
            if (group == 0u) {
                (void)volume::transmittance(volumes, Float3{float3{2, 2, 1}}, Float3{float3{0, 0, 1}}, Float{5.f},
                                            sampling::pcg_hash(id), invalid);
                out.write(id * cases, invalid.load());
                invalid.store(0u);
                Var<runes::float3> beta = float3{1, 1, 1};
                (void)volume::sample(volumes, Float3{float3{2, 2, 1}}, Float3{float3{0, 0, 1}}, Float{5.f}, beta,
                                     sampling::pcg_hash(id), invalid);
                out.write(id * cases + 1u, invalid.load());
                invalid.store(0u);
                (void)volume::transmittance(bad_lower, Float3{float3{2, 2, 1}}, Float3{float3{0, 0, 1}}, Float{5.f},
                                            sampling::pcg_hash(id), invalid);
                out.write(id * cases + 2u, invalid.load());
            }
            unsigned index = 3;
            for (auto mode : {TransmittanceKind::Ratio, TransmittanceKind::Delta}) {
                if (index / 3u == group) {
                    invalid.store(0u);
                    (void)volume::transmittance(volumes, Float3{float3{2, 2, 1}}, Float3{float3{0, 0, 1}}, Float{5.f},
                                                sampling::pcg_hash(id), invalid, UInt{0u}, mode);
                    out.write(id * cases + index, invalid.load());
                }
                ++index;
            }
            for (auto mode : {TransmittanceKind::Ratio, TransmittanceKind::Delta}) {
                if (index / 3u == group) {
                    invalid.store(0u);
                    volume::Walker walker(volumes, Float3{float3{2, 2, 1}}, Float3{float3{0, 0, 1}}, Float{5.f});
                    (void)volume::evaluate_function(walker, Float{5.f}, sampling::pcg_hash(id), invalid, mode,
                                                    Float{2.f}, Float{5.f});
                    out.write(id * cases + index, invalid.load());
                }
                ++index;
            }
            if (group == 2u) {
                invalid.store(0u);
                (void)volume::transmittance(bad_residual, Float3{float3{2, 2, 1}}, Float3{float3{0, 0, 1}}, Float{5.f},
                                            sampling::pcg_hash(id), invalid);
                out.write(id * cases + 7u, invalid.load());
                invalid.store(0u);
                volume::Walker walker(bad_residual, Float3{float3{2, 2, 1}}, Float3{float3{0, 0, 1}}, Float{5.f});
                (void)volume::evaluate_function(walker, Float{5.f}, sampling::pcg_hash(id), invalid,
                                                TransmittanceKind::ResidualRatio, Float{2.f}, Float{5.f});
                out.write(id * cases + 8u, invalid.load());
            }
        };
        if (kernel.build_error()) {
            std::cout << "majorant group=" << group << " recording failed: " << kernel.build_error()->describe()
                      << std::endl;
            throw std::runtime_error(kernel.build_error()->describe());
        }
        std::cout << "majorant group=" << group << " compiling IR_nodes=" << kernel.ir_function().nodes.size()
                  << std::endl;
        const auto started = std::chrono::steady_clock::now();
        const auto pipeline = require(device.compile(kernel, {.initial_threadgroup = {64, 1, 1}}));
        std::cout << "majorant group=" << group << " compiled host_wall_ms="
                  << std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count()
                  << std::endl;
        std::cout << "majorant group=" << group << " encode-start" << std::endl;
        CommandEncoder commands;
        require(commands.dispatch(pipeline(output), 64));
        std::cout << "majorant group=" << group << " encode-complete" << std::endl;
        std::cout << "majorant group=" << group << " submit-start" << std::endl;
        const auto submission = require(device.submit(std::move(commands)));
        std::cout << "majorant group=" << group << " submit-complete" << std::endl;
        std::cout << "majorant group=" << group << " wait-start" << std::endl;
        require(submission.wait());
        std::cout << "majorant group=" << group << " wait-complete" << std::endl;
    }
    std::cout << "majorant readback-start" << std::endl;
    const auto errors = require(output.download());
    std::cout << "majorant readback-complete values=" << errors.size() << std::endl;
    for (unsigned estimator = 0; estimator < cases; ++estimator) {
        unsigned failed = 0;
        const auto reason =
            estimator >= 7 ? NumericalFailure::VolumeResidualBounds : NumericalFailure::VolumeExtinctionBounds;
        for (unsigned i = 0; i < 64; ++i)
            failed += errors[i * cases + estimator] == (volume_failure_flag | failure_bit(reason));
        check(failed > 60, "tracking bound failure lost its classification, case " + std::to_string(estimator));
    }
    std::cout << "majorant classification-complete" << std::endl;
    host.camera = {{2, 2, 1}, {2, 2, 6}, {0, 1, 0}, .01f};
    RenderSettings settings{.seed = 42, .depth = 0, .volume_sampling = VolumeSamplingKind::Functional};
    std::cout << "majorant production geometry-upload-start" << std::endl;
    const auto geometry = upload_scene(device, host);
    std::cout << "majorant production geometry-upload-complete" << std::endl;
    std::cout << "majorant production resources-start" << std::endl;
    const auto resources = prepare_render_resources(device, host, settings);
    std::cout << "majorant production resources-complete" << std::endl;
    check(bool(resources.volumes.runtime), "renderer resources must use compact volume tables");
    static_assert(!test_has_legacy_volume_descriptors<GpuVolumes>,
                  "renderer resources retained legacy volume descriptors");
    std::cout << "majorant production constructor-start" << std::endl;
    MegaPathIntegrator invalid_render(device, geometry, resources, 1, 1, settings);
    std::cout << "majorant production constructor-complete" << std::endl;
    std::cout << "majorant production render-batch-start" << std::endl;
    (void)invalid_render.render_batch(64);
    std::cout << "majorant production render-batch-complete" << std::endl;
    std::cout << "majorant production film-readback-start" << std::endl;
    bool rejected = false;
    try {
        (void)invalid_render.film();
    } catch (const std::runtime_error &e) {
        rejected =
            std::string(e.what()).find("volume extinction outside conservative bounds at pixel 0") != std::string::npos;
    }
    std::cout << "majorant production film-readback-complete rejected=" << rejected << std::endl;
    check(rejected, "majorant failure did not reject the Film without opt-in numerical validation");
}
void tracking_contracts(Device &device) {
    auto host = slab();
    host.media[0].kind = MediumKind::Grid;
    host.media[0].grid = constant_grid();
    host.media[0].sigma_a = {};
    host.media[0].sigma_s = {};
    host.media[0].emission = {1, 1, 1};
    const auto source = test_upload_volumes(device, host.media, host.volumes);
    host.media.push_back({.kind = MediumKind::Homogeneous, .sigma_a = {.01f, .02f, .03f}});
    host.volumes.push_back({.medium_index = 1, .bounds = {{0, 0, 0}, {8, 8, 8}}});
    const auto mixed = test_upload_volumes(device, host.media, host.volumes);
    const auto scattering_host = slab();
    const auto scattering = test_upload_volumes(device, scattering_host.media, scattering_host.volumes);
    auto output = device.create_buffer<float3>(2);
    auto errors = device.create_buffer<std::uint32_t>(8);
    Kernel1D kernel = [=](BufferWrite<float3> out, BufferWrite<std::uint32_t> status) {
        using namespace sowilo::gpu;
        const Float3 origin = float3{2, 2, 2}, direction = float3{0, 0, 1};
        unsigned index = 0;
        for (const auto &volumes : {source, mixed}) {
            Var<std::uint32_t> invalid = 0u;
            volume::Walker walker(volumes, origin, direction, Float{2.f}, UInt{0u}, true);
            const auto interval = walker.interval(Float{0.f}, Float{2.f});
            const auto tracking = volume::tracking_segment(interval, TransmittanceKind::ResidualRatio,
                                                           volume::ResidualControl::Paper, invalid);
            out.write(index, make_float3(interval.extinction_majorant.load(), interval.candidate_rate.load(),
                                         tracking.candidate_rate.load()));
            status.write(index++, invalid.load());
        }
        Var<std::uint32_t> invalid = 0u;
        volume::check_interval(Float{1.f}, Float{1.f}, invalid);
        status.write(2u, invalid.load());
        // Accumulating a later arithmetic failure must preserve the first cause.
        const Float3 infinite = float3{std::numeric_limits<float>::infinity(), 0, 0};
        volume::check_tracking_weight(infinite, invalid);
        status.write(3u, invalid.load());
        invalid.store(0u);
        volume::check_extinction(infinite, Float3{float3{}}, Float3{float3{1, 1, 1}}, invalid);
        status.write(4u, invalid.load());
        invalid.store(0u);
        volume::check_tracking_rate(Float{-1.f}, invalid);
        status.write(5u, invalid.load());
        invalid.store(0u);
        Var<runes::float3> beta = float3{1, 1, 1};
        (void)volume::sample_functional(mixed, origin, direction, Float{2.f}, beta, UInt{17u}, invalid, UInt{0u},
                                        TransmittanceKind::ResidualRatio, Bool{true}, volume::UnitFluence{},
                                        Float3{float3{}});
        status.write(6u, invalid.load());
        invalid.store(0u);
        beta.store(float3{1, 1, 1});
        (void)volume::sample_functional(scattering, Float3{float3{0, 0, 1}}, direction, Float{.5f}, beta, UInt{19u},
                                        invalid, UInt{0u}, TransmittanceKind::ResidualRatio, Bool{true},
                                        [](F) { return Float{std::numeric_limits<float>::quiet_NaN()}; });
        status.write(7u, invalid.load());
    };
    const auto pipeline = require(device.compile(kernel));
    CommandEncoder commands;
    require(commands.dispatch(pipeline(output, errors), 1));
    require(require(device.submit(std::move(commands))).wait());
    const auto values = require(output.download());
    check(values[0][0] == 0.f && values[0][1] > 0.f && values[0][2] == 0.f,
          "source proposals invented extinction or residual events");
    near(values[1][0], .03f, 1e-7f, "pure extinction majorant includes source proposal");
    check(values[1][1] > values[1][0] && values[1][2] == 0.f, "homogeneous extinction inflated residual rate");
    const auto codes = require(errors.download());
    const std::array expected{0u,
                              0u,
                              volume_failure_flag | failure_bit(NumericalFailure::VolumeInterval),
                              volume_failure_flag | failure_bit(NumericalFailure::VolumeInterval) |
                                  failure_bit(NumericalFailure::VolumeWeightNonFinite),
                              volume_failure_flag | failure_bit(NumericalFailure::VolumeExtinctionNonFinite),
                              volume_failure_flag | failure_bit(NumericalFailure::VolumeProposal),
                              volume_failure_flag | failure_bit(NumericalFailure::VolumeProposal),
                              volume_failure_flag | failure_bit(NumericalFailure::VolumeProposal)};
    for (unsigned i = 0; i < expected.size(); ++i)
        check(codes[i] == (numerical_checks ? expected[i] : 0u),
              "tracking diagnostic classification " + std::to_string(i));
    const auto message = numerical_failure_description(expected[3]);
    check(message.find("interval") != std::string::npos && message.find("weight") != std::string::npos,
          "host diagnostics lost combined failure reasons");
    const auto legacy =
        numerical_failure_description(volume_failure_flag | failure_bit(NumericalFailure::PathArithmetic));
    check(legacy.find("path arithmetic") != std::string::npos && legacy.find("volume tracking") != std::string::npos,
          "legacy volume status was hidden by a path failure");
}
void traversal_intervals(Device &device) {
    // A controlled octree with two x cells: bounds [0,2]^3, majorants 1 and 2.
    // Interval traversal never reads density; no serialized grid is needed.
    std::vector<uint4> nodes{{std::bit_cast<std::uint32_t>(2.f), 1u, 0u, 0u}};
    for (unsigned child = 0; child < 8; ++child)
        nodes.push_back({std::bit_cast<std::uint32_t>(child < 4 ? 1.f : 2.f), 0u, 0u, 0u});
    GpuVolume region;
    region.grid = true;
    region.bounds = {{0, 0, 0}, {2, 2, 2}};
    region.sigma_a = {1, 1, 1};
    region.control_bounds = region.bounds;
    region.majorants = require(device.create_buffer<uint4>(nodes));
    region.residual_control = require(device.create_buffer<float3>(std::vector<float3>(nodes.size())));
    const LegacyGpuVolumes volumes{.regions = {region}};
    struct Case {
        float3 origin, direction;
        std::vector<float> ends, majorants;
    };
    const std::vector<Case> cases{
        {{-1, .5f, .5f}, {1, 0, 0}, {1, 2, 3, 4}, {0, 1, 2, 0}},
        {{3, .5f, .5f}, {-1, 0, 0}, {1, 2, 3, 4}, {0, 2, 1, 0}},
        {{1, .5f, .5f}, {1, 0, 0}, {1, 4}, {2, 0}},
        {{1, .5f, .5f}, {-1, 0, 0}, {1, 4}, {1, 0}},
        {{0, .5f, .5f}, {1, 0, 0}, {1, 2, 4}, {1, 2, 0}},
        {{0, .5f, .5f}, {-1, 0, 0}, {4}, {0}},
        {{2, .5f, .5f}, {-1, 0, 0}, {1, 2, 4}, {2, 1, 0}},
        {{2, .5f, .5f}, {1, 0, 0}, {4}, {0}},
        {{-1, 0, .5f}, {1, 0, 0}, {1, 2, 3, 4}, {0, 1, 2, 0}},
        {{-1, -.25f, .5f}, {1, 0, 0}, {4}, {0}},
    };
    std::vector<float3> rays;
    for (const auto &c : cases) {
        rays.push_back(c.origin);
        rays.push_back(c.direction);
    }
    auto input = require(device.create_buffer<float3>(rays));
    constexpr unsigned max_steps = 6;
    auto trace = device.create_buffer<float3>(cases.size() * max_steps);
    auto counts = device.create_buffer<std::uint32_t>(cases.size());
    Kernel1D kernel = [=](BufferRead<float3> rays, BufferWrite<float3> out, BufferWrite<std::uint32_t> count) {
        using namespace sowilo::gpu;
        const auto id = dispatch_id().x;
        volume::reference::Walker walker(volumes, rays.read(id * 2u), rays.read(id * 2u + 1u), Float{4.f});
        Var<float> t = 0.f;
        Var<std::uint32_t> step = 0u;
        while_([&] { return (t.load() < 4.f) & (step.load() < max_steps); },
               [&] {
                   const auto interval = walker.interval(t.load(), Float{4.f});
                   out.write(id * max_steps + step.load(),
                             make_float3(t.load(), interval.end.load(), interval.extinction_majorant.load()));
                   t.store(interval.end.load());
                   step.store(step.load() + (1u));
               });
        count.write(id, step.load());
    };
    const auto pipeline = require(device.compile(kernel));
    CommandEncoder commands;
    require(commands.dispatch(pipeline(input, trace, counts), static_cast<unsigned>(cases.size())));
    require(require(device.submit(std::move(commands))).wait());
    const auto intervals = require(trace.download());
    const auto steps = require(counts.download());
    for (unsigned i = 0; i < cases.size(); ++i) {
        check(steps[i] == cases[i].ends.size(), "region traversal did not finish in the expected number of intervals");
        for (unsigned j = 0; j < steps[i]; ++j) {
            const auto segment = intervals[i * max_steps + j];
            check(std::isfinite(segment[1]) && segment[1] > segment[0], "region interval failed to advance");
            near(segment[1], cases[i].ends[j], 0, "region interval endpoint");
            near(segment[2], cases[i].majorants[j], 1e-6f, "wrong side of majorant split plane");
        }
    }
}
void density_queries(Device &device) {
    auto host = slab();
    host.media[0].kind = MediumKind::Grid;
    host.media[0].grid = constant_grid();
    host.media[0].density_scale = 2;
    const auto volumes = upload_volumes(device, host.media, host.volumes);
    const std::vector<float3> points{{-.5f, 2, 2}, {0, 2, 2}, {7.5f, 2, 2}, {8, 2, 2}};
    const std::array<float, 4> expected{1, 2, 1, 0};
    auto input = require(device.create_buffer<float3>(points));
    auto output = device.create_buffer<float3>(points.size());
    Kernel1D kernel = [=](BufferRead<float3> positions, BufferWrite<float3> out) {
        using namespace sowilo::gpu;
        const auto id = dispatch_id().x;
        const auto p = positions.read(id);
        const auto &region = volumes.regions.front();
        NanoAccessor reader(region.density, region.root_byte);
        volume::reference::RegionRay ray(region, p, Float3{float3{0, 0, 1}}, Float{1.f});
        out.write(id, make_float3(volume::density_at(region, p, &reader), volume::density_at(region, p),
                                  ray.density(Float{0.f})));
    };
    const auto pipeline = require(device.compile(kernel));
    CommandEncoder commands;
    require(commands.dispatch(pipeline(input, output), static_cast<unsigned>(points.size())));
    require(require(device.submit(std::move(commands))).wait());
    const auto values = require(output.download());
    for (unsigned i = 0; i < points.size(); ++i)
        for (unsigned component = 0; component < 3; ++component)
            near(values[i][component], expected[i], 0,
                 "density query at point " + std::to_string(i) + " component " + std::to_string(component));
}
void inactive_regions(Device &device) {
    auto host = slab();
    Environment env;
    env.image = {1, 1, {{1, 1, 1}}};
    const auto environment = make_environment_distribution(env);
    const auto reference = make_light_set(HostScene{}, environment);
    const auto density = constant_grid();
    for (unsigned variant = 0; variant < 4; ++variant) {
        host = slab();
        if (variant == 0) host.media[0].kind = MediumKind::Vacuum;
        if (variant == 1) {
            host.media[0].sigma_a = {};
            host.media[0].sigma_s = {};
        }
        if (variant >= 2) {
            host.media[0].kind = MediumKind::Grid;
            host.media[0].grid = variant == 2 ? std::make_shared<DensityGrid>() : density;
            if (variant == 3) host.media[0].density_scale = 0.f;
        }
        const auto lights = make_light_set(host, environment);
        check(test_volume_region_count(test_upload_volumes(device, host.media, host.volumes)) == 0,
              "inactive region produced transport resources");
        near(lights.scene_lower.x, reference.scene_lower.x, 0, "inactive volume changed light bounds");
        near(lights.scene_upper.z, reference.scene_upper.z, 0, "inactive volume changed light bounds");
        check(lights.lights.back().power == reference.lights.back().power, "inactive volume changed light selection");
    }
}
void upload_contract(Device &device) {
    auto host = slab();
    const auto density = constant_grid();
    host.media[0].kind = MediumKind::Grid;
    host.media[0].grid = density;
    host.volumes.push_back(host.volumes.front());
    auto &matrix = host.volumes.back().object_to_world;
    matrix(0, 0) = 2;
    matrix(1, 1) = 3;
    matrix(2, 2) = .5f;
    matrix(0, 3) = 3;
    matrix(1, 3) = 4;
    matrix(2, 3) = 5;
    StartupMetrics metrics;
    const auto uploaded = upload_volumes(device, host.media, host.volumes, &metrics);
    check(uploaded.regions.size() == 2, "shared grid lost a region");
    check(uploaded.density_bytes == density->nano.words.size() * sizeof(std::uint32_t) &&
              uploaded.majorant_bytes == density->hierarchy.majorants.size() * sizeof(runes::uint4),
          "shared density buffers uploaded more than once");
    const auto counts = metrics.snapshot().counts;
    check(counts.at("volume_regions") == 2 && counts.at("volume_density_bytes") == uploaded.density_bytes &&
              counts.at("volume_majorant_bytes") == uploaded.majorant_bytes,
          "volume upload metrics changed");
    const auto local = transform_point(uploaded.regions.back().world_to_local, {5, 7, 6});
    near(local.x, 1, 1e-6f, "uploaded region x transform");
    near(local.y, 1, 1e-6f, "uploaded region y transform");
    near(local.z, 2, 1e-6f, "uploaded region z transform");

    auto rejects = [&](const char *message) {
        bool rejected = false;
        try {
            (void)test_upload_volumes(device, host.media, host.volumes);
        } catch (const std::invalid_argument &e) {
            rejected = std::string(e.what()).find(message) != std::string::npos;
        }
        check(rejected, std::string("missing upload rejection: ") + message);
    };
    host.media[0].grid.reset();
    rejects("no density asset");
    const auto lights = make_light_set(host, {});
    check(lights.scene_lower.x == -1 && lights.scene_upper.z == 1, "missing grid no longer skipped in light bounds");
    host = slab();
    host.volumes[0].medium_index = 1;
    rejects("medium index");
    host = slab();
    host.media[0].g = 1;
    rejects("coefficients");
    host = slab();
    host.media[0].density_scale = -1;
    rejects("coefficients");
    host = slab();
    host.volumes[0].bounds.max.x = host.volumes[0].bounds.min.x;
    rejects("positive extent");
}
void same_film(const Film &a, const Film &b, const std::string &message) {
    check(a.width() == b.width() && a.height() == b.height() && a.samples_per_pixel() == b.samples_per_pixel(),
          message + " shape/sample count");
    for (std::size_t i = 0; i < a.sums().size(); ++i) {
        const auto x = a.sums()[i], y = b.sums()[i];
        check(x.x == y.x && x.y == y.y && x.z == y.z, message + " leading sum");
        const auto rx = a.residual(i), ry = b.residual(i);
        check(rx.x == ry.x && rx.y == ry.y && rx.z == ry.z, message + " compensation");
        const auto ax = a.average(i), ay = b.average(i);
        check(ax.x == ay.x && ax.y == ay.y && ax.z == ay.z, message + " resolved average");
    }
}
Vec3 mean(const Film &film) {
    Vec3 sum{};
    for (std::size_t i = 0; i < film.sums().size(); ++i) sum = sum + film.average(i);
    return sum / float(film.sums().size());
}
void renders(Device &device, bool native) {
    auto host = slab();
    host.camera = {{0, 0, -1}, {0, 0, 1}, {0, 1, 0}, .01f};
    host.media[0].sigma_s = {};
    Environment env;
    env.image = {1, 1, {{1, 1, 1}}};
    host.environment = env;
    RenderSettings settings{.seed = 42, .depth = 0, .volume_sampling = VolumeSamplingKind::Functional};
    auto geometry = upload_scene(device, host);
    check(!geometry.accel.valid(), "pure volume scene built an acceleration structure");
    auto resources = prepare_render_resources(device, host, settings);
    check(bool(resources.volumes.runtime), "renderer resources must use compact volume tables");
    static_assert(!test_has_legacy_volume_descriptors<GpuVolumes>,
                  "renderer resources retained legacy volume descriptors");
    MegaPathIntegrator full(device, geometry, resources, 2, 2, settings);
    (void)full.render_batch(4);
    auto film = full.film();
    sowilo::test::snapshot_film("volume-render", film);
    const auto average = mean(film);
    near(average.x, std::exp(-.4f), 1e-5f, "pure absorption camera outside");
    near(average.y, std::exp(-.6f), 1e-5f, "pure absorption RGB green");
    MegaPathIntegrator split(device, geometry, resources, 2, 2, settings);
    (void)split.render_batch(1, {1, 1, 1});
    (void)split.render_batch(3, {2, 2, 1});
    const auto split_film = split.gpu_film().download();
    same_film(film, split_film, "volume batching/Film download changed samples");
    host.camera.position = {0, 0, 1};
    host.camera.target = {0, 0, 2};
    resources = prepare_render_resources(device, host, settings);
    check(bool(resources.volumes.runtime), "renderer resources must use compact volume tables");
    static_assert(!test_has_legacy_volume_descriptors<GpuVolumes>,
                  "renderer resources retained legacy volume descriptors");
    MegaPathIntegrator inside(device, geometry, resources, 1, 1, settings);
    (void)inside.render_batch(1);
    near(mean(inside.film()).x, std::exp(-.2f), 1e-5f, "camera inside volume");
    host.volumes[0].object_to_world(2, 2) = 2.f;
    resources = prepare_render_resources(device, host, settings);
    check(bool(resources.volumes.runtime), "renderer resources must use compact volume tables");
    static_assert(!test_has_legacy_volume_descriptors<GpuVolumes>,
                  "renderer resources retained legacy volume descriptors");
    MegaPathIntegrator scaled(device, geometry, resources, 1, 1, settings);
    (void)scaled.render_batch(1);
    near(mean(scaled.film()).x, std::exp(-.6f), 1e-5f, "nonuniform volume scale uses world metres");
    // Conservative homogeneous scattering under a constant environment is a furnace.
    host = slab();
    host.camera = {{0, 0, 1}, {0, 0, 2}, {0, 1, 0}, 30.f};
    host.environment = env;
    host.media[0].sigma_a = {};
    host.media[0].sigma_s = {.4f, .4f, .4f};
    host.media[0].g = .3f;
    settings.depth = 16;
    resources = prepare_render_resources(device, host, settings);
    check(bool(resources.volumes.runtime), "renderer resources must use compact volume tables");
    static_assert(!test_has_legacy_volume_descriptors<GpuVolumes>,
                  "renderer resources retained legacy volume descriptors");
    MegaPathIntegrator furnace(device, geometry, resources, 4, 4, settings);
    const auto timing = furnace.render_batch(native ? 512 : 32);
    const auto m = mean(furnace.film());
    near(m.x, 1.f, native ? .04f : .12f, "multiple scattering NEE/MIS furnace");
    std::cout << "furnace=" << m.x << " compile_ms=" << furnace.compile_ms() << " batch_ms=" << timing.cpu_ms << '\n';
    if (native) {
        // A real emissive surface clips medium integration to the closest intersection.
        host = slab();
        host.camera = {{0, 0, -1}, {0, 0, 1}, {0, 1, 0}, .01f};
        host.media[0].sigma_s = {};
        host.meshes.push_back(make_quad_mesh({-4, -4, 1}, {4, -4, 1}, {4, 4, 1}, {-4, 4, 1}));
        host.materials.push_back({.name = "matte", .kind = MaterialKind::Matte, .color = {.5f, .5f, .5f}});
        host.emitters.push_back({"emitter", {1, 1, 1}, true});
        host.instances.push_back({.name = "surface", .mesh_index = 0, .material_index = 0, .emitter_index = 0u});
        geometry = upload_scene(device, host);
        settings.depth = 0;
        resources = prepare_render_resources(device, host, settings);
        check(bool(resources.volumes.runtime), "renderer resources must use compact volume tables");
        static_assert(!test_has_legacy_volume_descriptors<GpuVolumes>,
                      "renderer resources retained legacy volume descriptors");
        MegaPathIntegrator mixed(device, geometry, resources, 2, 2, settings);
        (void)mixed.render_batch(2);
        near(mean(mixed.film()).x, std::exp(-.2f), 1e-5f, "surface clips volume distance");

        // Primary and non-unit area shadow segments each cross a one-metre slab.
        host = HostScene{};
        host.camera = {{0, 0, 5}, {0, 0, 0}, {0, 1, 0}, .01f};
        host.meshes.push_back(make_quad_mesh({-20, -20, 0}, {20, -20, 0}, {20, 20, 0}, {-20, 20, 0}));
        host.meshes.push_back(make_quad_mesh({-1, -1, 10}, {1, -1, 10}, {1, 1, 10}, {-1, 1, 10}));
        host.materials.push_back({.name = "matte", .kind = MaterialKind::Matte, .color = {.5f, .5f, .5f}});
        host.emitters.push_back({"light", {20, 20, 20}, true});
        host.instances.push_back({.name = "receiver", .mesh_index = 0, .material_index = 0});
        host.instances.push_back({.name = "light", .mesh_index = 1, .material_index = 0, .emitter_index = 0u});
        geometry = upload_scene(device, host);
        settings.depth = 1;
        resources = prepare_render_resources(device, host, settings);
        check(resources.volumes.empty() && !resources.volumes.runtime,
              "clear renderer allocated volume transport resources");
        static_assert(!test_has_legacy_volume_descriptors<GpuVolumes>,
                      "renderer resources retained legacy volume descriptors");
        MegaPathIntegrator clear(device, geometry, resources, 4, 4, settings);
        (void)clear.render_batch(256);
        const auto reference = mean(clear.film());
        host.media.push_back({.name = "filter", .kind = MediumKind::Homogeneous, .sigma_a = {.2f, .5f, .8f}});
        host.volumes.push_back({.name = "slab", .medium_index = 0, .bounds = {{-20, -20, 1}, {20, 20, 2}}});
        resources = prepare_render_resources(device, host, settings);
        check(bool(resources.volumes.runtime), "renderer resources must use compact volume tables");
        static_assert(!test_has_legacy_volume_descriptors<GpuVolumes>,
                      "renderer resources retained legacy volume descriptors");
        MegaPathIntegrator filtered(device, geometry, resources, 4, 4, settings);
        (void)filtered.render_batch(256);
        const auto actual = mean(filtered.film());
        check(reference.x > 0, "area shadow reference is black");
        near(actual.x / reference.x, std::exp(-.4f), .004f, "area shadow metric distance/red");
        near(actual.y / reference.y, std::exp(-1.f), .004f, "area shadow metric distance/green");
        near(actual.z / reference.z, std::exp(-1.6f), .004f, "area shadow metric distance/blue");
    }
}
void urm_batch_publication(Device &device, bool native, bool mapped = false) {
    auto host = slab();
    host.media[0].kind = MediumKind::Grid;
    host.media[0].grid = constant_grid();
    host.media[0].sigma_s = {};
    host.camera = {{2, 2, 2}, {2, 2, 5}, {0, 1, 0}, .01f};
    Environment environment;
    environment.image = {1, 1, {{1, 2, .5f}}};
    host.environment = environment;
    if (native) {
        host.meshes.push_back(make_quad_mesh({0, 0, 5}, {7, 0, 5}, {7, 7, 5}, {0, 7, 5}));
        host.materials.push_back({.name = "matte", .kind = MaterialKind::Matte});
        host.emitters.push_back({"light", {1, 2, .5f}, true});
        host.instances.push_back({.name = "surface", .mesh_index = 0, .material_index = 0, .emitter_index = 0u});
    }
    RenderSettings settings{.seed = 7541,
                            .depth = 0,
                            .aovs = 15u,
                            .transmittance = TransmittanceKind::UnbiasedRayMarching,
                            .volume_sampling = VolumeSamplingKind::Functional,
                            .volume_statistics = true};
    if (mapped) {
        // A real mapped caster outside the primary view selects the production
        // sample-prefix scheduler. Depth zero isolates URM scratch replay from
        // inverse trials, which are covered by the mapped SMS queue suite.
        const auto material = unsigned(host.materials.size()), mesh = unsigned(host.meshes.size());
        host.textures.push_back({.name = "flat normal", .value = {.5f, .5f, 1.f}});
        host.materials.push_back({.name = "offscreen mapped caster",
                                  .kind = MaterialKind::Dielectric,
                                  .normal_texture = ColorTextureRef{0u}});
        host.meshes.push_back(make_quad_mesh({100, 100, 1}, {101, 100, 1}, {101, 101, 1}, {100, 101, 1}));
        host.instances.push_back({.mesh_index = mesh, .material_index = material});
        settings.mnee = true;
        settings.manifold_method = ManifoldMethod::Sms;
    }
    const auto geometry = upload_scene(device, host);
    const auto resources = prepare_render_resources(device, host, settings);
    check(bool(resources.volumes.runtime), "renderer resources must use compact volume tables");
    static_assert(!test_has_legacy_volume_descriptors<GpuVolumes>,
                  "renderer resources retained legacy volume descriptors");
    MegaPathIntegrator whole(device, geometry, resources, 4, 4, settings);
    auto stream = require(device.default_stream());
    auto complete = [&](MegaPathIntegrator &integrator, unsigned count) {
        const auto first = integrator.completed_spp();
        integrator.submit_batch(count);
        for (unsigned stages = 1; stages <= (mapped ? 64u : 8u); ++stages) {
            // Finish queued GPU work before polling so the assertion observes
            // submission boundaries without relying on wall-clock latency.
            require(stream.synchronize());
            if (const auto result = integrator.poll_batch()) {
                check(stages >= 2, "URM polling waited internally for result publication");
                check(result->first_sample == first && result->sample_count == count &&
                          result->completed_spp == first + count,
                      "URM replay changed the sample range");
                return stages;
            }
            check(integrator.completed_spp() == first, "URM published an unfinished attempt");
        }
        throw std::runtime_error("URM batch did not finish after scratch replay and publication");
    };
    // Four mapped samples per dispatch need four ordinary submissions plus
    // publication. At least one additional submission must grow URM scratch.
    check(complete(whole, 16) >= (mapped ? 6u : 3u), "URM publication fixture did not exercise scratch growth");
    MegaPathIntegrator split(device, geometry, resources, 4, 4, settings);
    (void)complete(split, 5);
    (void)split.render_batch(11);
    auto same = [&](const Film &a, const Film &b) {
        check(a.samples_per_pixel() == 16 && b.samples_per_pixel() == 16, "URM film sample count");
        same_film(a, b, "URM replay accumulated an incomplete attempt");
    };
    same(whole.film(), split.gpu_film().download());
    sowilo::test::snapshot_film("volume-urm", whole.film());
    for (auto aov : {Aov::Shadow, Aov::Ng, Aov::Ns, Aov::NsRaw})
        sowilo::test::snapshot_film("volume-urm-" + std::to_string(static_cast<unsigned>(aov)), whole.aov(aov));
    check(mean(whole.film()).x > 0.f, "URM publication produced a black film");
    for (auto aov : {Aov::Shadow, Aov::Ng, Aov::Ns, Aov::NsRaw}) same(whole.aov(aov), split.aov(aov));
    if (native) check(mean(whole.aov(Aov::Ng)).x > 0.f, "URM publication lost surface AOVs");
    const auto a = whole.volume_statistics(), b = split.volume_statistics();
    check(a.coefficient_queries > 0 && a.coefficient_queries == b.coefficient_queries &&
              a.emission_queries == b.emission_queries && a.intervals == b.intervals,
          "URM statistics included discarded attempts");
    check(whole.numerical_failure_pixels() == 0 && split.numerical_failure_pixels() == 0, "URM batch numerical status");
}
void sms_urm_scattering(Device &device) {
    auto host = sowilo::test::manifold_fixture::mapped_glass_scene(0u);
    host.media.push_back(
        {.name = "absorbing grid", .kind = MediumKind::Grid, .sigma_a = {.2f, .3f, .4f}, .grid = constant_grid()});
    host.volumes.push_back({.name = "mapped caustic volume", .medium_index = 0u, .bounds = {{0, 0, 0}, {7, 7, 7}}});
    for (unsigned axis = 0; axis < 3; ++axis) host.volumes[0].object_to_world(axis, 3) = -3.f;
    RenderSettings settings{.seed = 92717,
                            .depth = 2,
                            .aovs = 15u,
                            .mnee = true,
                            .manifold_method = ManifoldMethod::Sms,
                            .sms_trial_batch = 1u};
    settings.transmittance = TransmittanceKind::UnbiasedRayMarching;
    settings.volume_sampling = VolumeSamplingKind::Functional;
    settings.volume_statistics = true;
    const auto geometry = upload_scene(device, host);
    const auto resources = prepare_render_resources(device, host, settings);
    MegaPathIntegrator whole(device, geometry, resources, 4, 4, settings);
    (void)whole.render_batch(32u);
    MegaPathIntegrator split(device, geometry, resources, 4, 4, settings);
    (void)split.render_batch(13u);
    (void)split.render_batch(19u);
    same_film(whole.film(), split.film(), "nonzero-depth mapped URM split replay");
    for (auto aov : {Aov::Shadow, Aov::Ng, Aov::Ns, Aov::NsRaw})
        same_film(whole.aov(aov), split.aov(aov), "nonzero-depth mapped URM AOV replay");
    check(mean(whole.film()).x > 0.f, "mapped URM scattering is black");
    const auto a = whole.volume_statistics(), b = split.volume_statistics();
    check(a.coefficient_queries > 0 && a.coefficient_queries == b.coefficient_queries &&
              a.emission_queries == b.emission_queries && a.intervals == b.intervals,
          "mapped scattering URM counts discarded attempts");
    check(whole.sms_statistics().inverse_resume_dispatches > 0u,
          "mapped scattering URM must resume actual inverse trials");
    check(whole.numerical_failure_pixels() == 0u && split.numerical_failure_pixels() == 0u,
          "mapped scattering URM numerical failure");
}
void absorption_primary(Device &device) {
    auto host = slab();
    host.media[0].kind = MediumKind::Grid;
    host.media[0].grid = constant_grid();
    host.media[0].sigma_a = {.2f, .3f, .4f};
    host.media[0].sigma_s = {};
    host.camera = {{2, 2, 2}, {2, 2, 5}, {0, 1, 0}, .001f};
    host.meshes.push_back(make_quad_mesh({0, 0, 5}, {7, 0, 5}, {7, 7, 5}, {0, 7, 5}));
    host.materials.push_back({.name = "matte", .kind = MaterialKind::Matte});
    host.emitters.push_back({"white", {1, 1, 1}, true});
    host.instances.push_back({.name = "surface", .mesh_index = 0, .material_index = 0, .emitter_index = 0u});
    const auto geometry = upload_scene(device, host);
    for (const auto estimator :
         {TransmittanceKind::Delta, TransmittanceKind::Ratio, TransmittanceKind::ResidualRatio}) {
        RenderSettings settings{
            .seed = 7541, .depth = 0, .transmittance = estimator, .volume_sampling = VolumeSamplingKind::Functional};
        const auto resources = prepare_render_resources(device, host, settings);
        check(bool(resources.volumes.runtime), "renderer resources must use compact volume tables");
        static_assert(!test_has_legacy_volume_descriptors<GpuVolumes>,
                      "renderer resources retained legacy volume descriptors");
        MegaPathIntegrator integrator(device, geometry, resources, 32, 32, settings);
        (void)integrator.render_batch(1);
        const auto film = integrator.film();
        bool fractional = false;
        for (std::size_t i = 0; i < film.sums().size(); ++i) {
            const auto v = film.average(i);
            fractional |= v.x > 0.f && v.x < 1.f;
            if (estimator == TransmittanceKind::Delta) check(v.x == 0.f || v.x == 1.f, "primary DT must be binary");
            if (estimator == TransmittanceKind::ResidualRatio) {
                near(v.x, std::exp(-.6f), 2e-6f, "primary RRT constant interior is exact per sample");
                near(v.y, std::exp(-.9f), 2e-6f, "primary RRT RGB attenuation");
            }
        }
        if (estimator == TransmittanceKind::Ratio) check(fractional, "primary RT must use fractional weights");
        near(mean(film).x, std::exp(-.6f), .055f, "primary absorption estimator mean");
    }
}
void mesh_boundaries(Device &device) {
    HostScene host;
    host.camera = {{0, 0, -1}, {0, 0, 6}, {0, 1, 0}, .001f};
    Environment env;
    env.image = {1, 1, {{1, 1, 1}}};
    host.environment = env;
    host.media.push_back({.name = "outer", .kind = MediumKind::Homogeneous, .sigma_a = {.2f, .3f, .4f}});
    host.media.push_back({.name = "inner", .kind = MediumKind::Homogeneous, .sigma_a = {.5f, .6f, .7f}});
    host.materials.push_back({.name = "boundary", .kind = MaterialKind::Interface});
    host.meshes.push_back(make_box_mesh({-10, -10, 0}, {10, 10, 4}));
    host.meshes.push_back(make_box_mesh({-8, -8, 1}, {8, 8, 3}));
    // The built-in box is wound inward for Cornell rooms; reverse it for solids.
    host.instances.push_back(
        {.name = "outer", .mesh_index = 0, .reverse_orientation = true, .medium_interface = MediumInterface{0u, ~0u}});
    host.instances.push_back(
        {.name = "inner", .mesh_index = 1, .reverse_orientation = true, .medium_interface = MediumInterface{1u, 0u}});
    RenderSettings settings{.seed = 53, .depth = 0, .volume_sampling = VolumeSamplingKind::Functional};
    auto geometry = upload_scene(device, host);
    auto render = [&] {
        auto resources = prepare_render_resources(device, host, settings);
        check(bool(resources.volumes.runtime), "renderer resources must use compact volume tables");
        static_assert(!test_has_legacy_volume_descriptors<GpuVolumes>,
                      "renderer resources retained legacy volume descriptors");
        MegaPathIntegrator integrator(device, geometry, resources, 2, 2, settings);
        (void)integrator.render_batch(2);
        return mean(integrator.film());
    };
    auto expected = [&](Vec3 actual, float outer, float inner, const char *label) {
        near(actual.x, std::exp(-outer * .2f - inner * .5f), 3e-5f, label);
        near(actual.y, std::exp(-outer * .3f - inner * .6f), 3e-5f, label);
        near(actual.z, std::exp(-outer * .4f - inner * .7f), 3e-5f, label);
    };
    expected(render(), 2, 2, "nested mesh absorption at zero scattering depth");
    host.camera.position = {0, 0, 2};
    host.camera.medium_index = 1u;
    expected(render(), 1, 1, "camera inside inner mesh medium");
    host.camera.position = {0, 0, .5f};
    host.camera.medium_index = 0u;
    expected(render(), 1.5f, 2, "camera inside outer mesh medium");
    host.camera.position = {0, 0, -1};
    host.camera.medium_index.reset();
    host.instances[0].object_to_world(0, 0) = -1.f;
    host.instances[0].source_orientation = true;
    // Deliberately reversed vertex normals must not redefine geometric sides.
    for (auto &v : host.meshes[0].vertices) {
        v.normal = {0, 0, 1};
        v.has_normal = true;
    }
    geometry = upload_scene(device, host);
    expected(render(), 2, 2, "mirrored boundary and misleading shading normals");
    auto resources = prepare_render_resources(device, host, settings);
    check(bool(resources.volumes.runtime), "renderer resources must use compact volume tables");
    static_assert(!test_has_legacy_volume_descriptors<GpuVolumes>,
                  "renderer resources retained legacy volume descriptors");
    auto out = device.create_buffer<float3>(3);
    auto errors = device.create_buffer<std::uint32_t>(3);
    Kernel1D shadows = [=](BufferWrite<float3> output, BufferWrite<std::uint32_t> error) {
        using namespace sowilo::gpu;
        const auto id = dispatch_id().x;
        Var<float> magnitude = 1.f;
        if_(id == 1u, [&] { magnitude.store(7.f); });
        Var<float> start = -1.f;
        Var<std::uint32_t> medium = 0u;
        if_(id == 2u, [&] {
            start.store(2.f);
            medium.store(2u);
        });
        Var<std::uint32_t> invalid = 0u;
        const Ray ray{make_float3(Float{0.f}, Float{0.f}, start.load()),
                      make_float3(Float{0.f}, Float{0.f}, magnitude.load()), Float{0.f},
                      (6.f - start.load()) / magnitude.load()};
        output.write(id, connection_transmittance(geometry, resources.materials, resources.volumes, ray, Float{0.f},
                                                  Float{0.f}, UInt{17u}, UInt{41u}, medium.load(), invalid));
        error.write(id, invalid.load());
    };
    auto pipeline = require(device.compile(shadows));
    CommandEncoder commands;
    require(commands.dispatch(pipeline(out, errors), 3));
    require(require(device.submit(std::move(commands))).wait());
    auto values = require(out.download());
    for (unsigned i = 0; i < 3; ++i)
        expected({values[i][0], values[i][1], values[i][2]}, i == 2 ? 1.f : 2.f, i == 2 ? 1.f : 2.f,
                 "segmented shadow transmission and metric length");
    for (auto status : require(errors.download())) check(status == 0, "boundary shadow numerical failure");

    // Refraction uses the two media, overriding the legacy surface-to-air IOR.
    host.instances.resize(1);
    host.meshes.resize(1);
    host.instances[0].object_to_world = {};
    host.instances[0].source_orientation = false;
    host.meshes[0] = make_box_mesh({-100, -100, 0}, {100, 100, 1});
    host.materials[0].kind = MaterialKind::Dielectric;
    host.materials[0].roughness = 0;
    host.materials[0].ior = 4.f;
    host.media[0].ior = 2.f;
    host.media[1] = {.name = "exterior", .kind = MediumKind::Vacuum, .ior = 1.3333333f};
    host.instances[0].medium_interface = MediumInterface{0u, 1u};
    host.camera.medium_index = 1u;
    settings.depth = 32;
    geometry = upload_scene(device, host);
    resources = prepare_render_resources(device, host, settings);
    check(bool(resources.volumes.runtime), "renderer resources must use compact volume tables");
    static_assert(!test_has_legacy_volume_descriptors<GpuVolumes>,
                  "renderer resources retained legacy volume descriptors");
    MegaPathIntegrator glass(device, geometry, resources, 4, 4, settings);
    (void)glass.render_batch(4096);
    const auto result = mean(glass.film());
    const float r = .04f;
    auto slab_reference = [&](float extinction) {
        const float t = std::exp(-extinction);
        // The constant environment illuminates both exits of the slab.
        return r + (1 - r) * (1 - r) * t / (1 - r * t);
    };
    near(result.x, slab_reference(.2f), .007f, "glass slab Fresnel and absorption/red");
    near(result.y, slab_reference(.3f), .007f, "glass slab Fresnel and absorption/green");
    near(result.z, slab_reference(.4f), .007f, "glass slab Fresnel and absorption/blue");

    // A 60-degree internal ray must reflect and keep its absorbing medium.
    host = HostScene{};
    host.camera = {{0, 0, .5f}, {.8660254f, 0, 1.f}, {0, 1, 0}, .001f};
    host.camera.medium_index = 0u;
    host.media.push_back({.name = "glass", .kind = MediumKind::Homogeneous, .sigma_a = {.2f, .3f, .4f}, .ior = 1.5f});
    host.materials.push_back({.name = "glass", .kind = MaterialKind::Dielectric, .roughness = 0});
    host.materials.push_back({.name = "receiver", .kind = MaterialKind::Matte, .color = {}});
    host.meshes.push_back(make_box_mesh({-100, -100, 0}, {100, 100, 1}));
    host.meshes.push_back(make_quad_mesh({-100, -100, .05f}, {100, -100, .05f}, {100, 100, .05f}, {-100, 100, .05f}));
    host.emitters.push_back({"target", {1, 1, 1}, true});
    host.instances.push_back({.name = "boundary",
                              .mesh_index = 0,
                              .reverse_orientation = true,
                              .medium_interface = MediumInterface{0u, ~0u}});
    host.instances.push_back({.name = "target", .mesh_index = 1, .material_index = 1, .emitter_index = 0u});
    settings.depth = 1;
    geometry = upload_scene(device, host);
    const auto reflected = render();
    near(reflected.x, std::exp(-.2f * 2.9f), 3e-5f, "total internal reflection preserves medium/red");
    near(reflected.y, std::exp(-.3f * 2.9f), 3e-5f, "total internal reflection preserves medium/green");
    near(reflected.z, std::exp(-.4f * 2.9f), 3e-5f, "total internal reflection preserves medium/blue");

    // The active mesh medium clips a grid even when its field extends outside.
    host = HostScene{};
    host.camera = {{3, 3, -1}, {3, 3, 7}, {0, 1, 0}, .001f};
    host.environment = env;
    host.media.push_back(
        {.name = "clipped", .kind = MediumKind::Grid, .sigma_a = {.2f, .2f, .2f}, .grid = constant_grid()});
    host.materials.push_back({.name = "boundary", .kind = MaterialKind::Interface});
    host.meshes.push_back(make_box_mesh({0, 0, 1}, {7, 7, 6}));
    host.instances.push_back({.name = "boundary",
                              .mesh_index = 0,
                              .reverse_orientation = true,
                              .medium_interface = MediumInterface{0u, ~0u}});
    settings.depth = 0;
    geometry = upload_scene(device, host);
    resources = prepare_render_resources(device, host, settings);
    check(bool(resources.volumes.runtime), "renderer resources must use compact volume tables");
    static_assert(!test_has_legacy_volume_descriptors<GpuVolumes>,
                  "renderer resources retained legacy volume descriptors");
    MegaPathIntegrator clipped(device, geometry, resources, 4, 4, settings);
    (void)clipped.render_batch(4096);
    near(mean(clipped.film()).x, std::exp(-1.f), .006f, "mesh clips density support at the boundary");
}
void volume_emission(Device &device, unsigned count) {
    // Independent 1 nm integration of the official CIE table and Planck law
    // with SI constants: https://doi.org/10.25039/CIE.DS.xvudnb9b
    // These source-scale values catch accidental reflectance normalization.
    const std::array temperatures{1500., 3000., 6500., 15000.};
    const std::array<Vec3, 4> spectra{{{1.18953834f, .15818192f, 0.f},
                                       {78.7258190f, 37.5311977f, 12.0948831f},
                                       {98.7700699f, 93.1080840f, 97.9736396f},
                                       {13.1955705f, 16.6787474f, 28.6600422f}}};
    for (unsigned i = 0; i < temperatures.size(); ++i) {
        const auto rgb = blackbody_rgb(temperatures[i]);
        near(rgb.x, spectra[i].x, .001f * std::max(spectra[i].x, 1.f), "blackbody source scale/red");
        near(rgb.y, spectra[i].y, .001f * std::max(spectra[i].y, 1.f), "blackbody source scale/green");
        near(rgb.z, spectra[i].z, .001f * std::max(spectra[i].z, 1.f), "blackbody source scale/blue");
    }
    auto host = slab();
    host.camera = {{0, 0, -1}, {0, 0, 3}, {0, 1, 0}, .001f};
    host.media[0].sigma_a = {};
    host.media[0].sigma_s = {};
    host.media[0].emission = {.4f, .2f, .1f};
    const auto geometry = upload_scene(device, host);
    RenderSettings settings{.seed = 7, .depth = 0, .volume_sampling = VolumeSamplingKind::Functional};
    auto render = [&] {
        const auto resources = prepare_render_resources(device, host, settings);
        check(bool(resources.volumes.runtime), "renderer resources must use compact volume tables");
        static_assert(!test_has_legacy_volume_descriptors<GpuVolumes>,
                      "renderer resources retained legacy volume descriptors");
        MegaPathIntegrator integrator(device, geometry, resources, 2, 2, settings);
        (void)integrator.render_batch(2);
        return mean(integrator.film());
    };
    auto value = render();
    near(value.x, .8f, 1e-6f, "zero-extinction source red");
    near(value.y, .4f, 1e-6f, "zero-extinction source green");
    near(value.z, .2f, 1e-6f, "zero-extinction source blue");
    host.media[0].sigma_a = {1e-8f, .3f, .4f};
    value = render();
    near(value.x, .8f, 1e-6f, "emission small-extinction limit");
    near(value.y, .2f * (1.f - std::exp(-.6f)) / .3f, 1e-6f, "absorbing source green");
    near(value.z, .1f * (1.f - std::exp(-.8f)) / .4f, 1e-6f, "absorbing source blue");

    // A sparse grid can overlap a homogeneous source while the ray only sees
    // empty majorant cells; no Poisson events exist to estimate that source.
    nanovdb::tools::build::FloatGrid sparse_source(0.f);
    auto accessor = sparse_source.getAccessor();
    accessor.setValue({-16, -16, -16}, 1.f);
    accessor.setValue({16, 16, 16}, 1.f);
    auto handle = nanovdb::tools::createNanoGrid(sparse_source, nanovdb::tools::StatsMode::Disable);
    host.media[0].sigma_a = {};
    host.media.push_back({.name = "sparse",
                          .kind = MediumKind::Grid,
                          .sigma_a = {1, 1, 1},
                          .grid = std::make_shared<DensityGrid>(prepare_density_grid(handle, {}))});
    host.volumes.push_back({.name = "sparse", .medium_index = 1});
    value = render();
    near(value.x, .8f, 1e-6f, "homogeneous emission survives empty heterogeneous cells");
    host.media.resize(1);
    host.volumes.resize(1);

    host.media[0].sigma_a = {.2f, .3f, .4f};
    host.media[0].sigma_s = {.4f, .2f, .1f};
    const auto scattering = test_upload_volumes(device, host.media, host.volumes);
    host.media[0].kind = MediumKind::Grid;
    host.media[0].grid = constant_grid();
    host.media[0].sigma_a = {};
    host.media[0].sigma_s = {};
    const auto grid = test_upload_volumes(device, host.media, host.volumes);
    auto shifted = std::make_shared<DensityGrid>(*constant_grid());
    shifted->index_to_object(0, 3) = 20;
    shifted->object_to_index = inverse_affine(shifted->index_to_object);
    host.media[0].emission_grid = shifted;
    host.media[0].density_scale = 0;
    const auto independent = test_upload_volumes(device, host.media, host.volumes);
    check(test_volume_region_count(independent) == 1 && independent.emissive,
          "independent emission support was culled with density");
    const auto light_bounds = make_light_set(host, {});
    check(light_bounds.scene_lower.x > 18.f && light_bounds.scene_upper.x >= 28.f,
          "emission support missing from scene light bounds");
    host.media[0].emission_grid.reset();
    host.media[0].density_scale = 1.f;
    host.media[0].emission = {};
    host.media[0].sigma_a = {.2f, .2f, .2f};
    host.media[0].temperature_grid = constant_grid();
    host.media[0].temperature_scale = 3000;
    host.media[0].emission_scale = 2;
    const auto thermal = test_upload_volumes(device, host.media, host.volumes);
    for (const bool functional : {false, true}) {
        auto output = device.create_buffer<float3>(count * 4);
        auto status = device.create_buffer<std::uint32_t>(count);
        Kernel1D kernel = [=](BufferWrite<float3> out, BufferWrite<std::uint32_t> errors) {
            using namespace sowilo::gpu;
            const auto id = dispatch_id().x;
            Var<std::uint32_t> invalid = 0u;
            const Float3 direction = float3{0, 0, 1};
            auto integrate = [&](const GpuVolumes &volumes, V3 origin, F distance) {
                Var<runes::float3> beta = float3{1, 1, 1}, emitted = float3{};
                if (functional)
                    return volume::sample_functional(volumes, origin, direction, distance, beta, sampling::pcg_hash(id),
                                                     invalid, UInt{0u}, TransmittanceKind::ResidualRatio, Bool{false})
                        .emission.load();
                (void)volume::sample(volumes, origin, direction, distance, beta, sampling::pcg_hash(id), invalid,
                                     UInt{0u}, &emitted);
                return emitted.load();
            };
            out.write(id * 4u, integrate(scattering, Float3{float3{0, 0, -1}}, Float{4.f}));
            out.write(id * 4u + 1u, integrate(grid, Float3{float3{3, 3, -2}}, Float{12.f}));
            out.write(id * 4u + 2u, integrate(independent, Float3{float3{23, 3, -2}}, Float{12.f}));
            out.write(id * 4u + 3u, integrate(thermal, Float3{float3{3, 3, 1}}, Float{5.f}));
            errors.write(id, invalid.load());
        };
        auto pipeline = require(device.compile(kernel));
        CommandEncoder commands;
        require(commands.dispatch(pipeline(output, status), count));
        require(require(device.submit(std::move(commands))).wait());
        std::array<Vec3, 4> sums{};
        const auto pixels = require(output.download());
        for (unsigned i = 0; i < count; ++i)
            for (unsigned j = 0; j < 4; ++j) {
                const auto p = pixels[i * 4 + j];
                sums[j] = sums[j] + Vec3{p[0], p[1], p[2]} / float(count);
            }
        for (auto error : require(status.download())) check(error == 0, "emission numerical failure");
        near(sums[0].x, .4f * (1 - std::exp(-1.2f)) / .6f, .015f, "source before first scattering");
        near(sums[1].x, 3.2f, .10f, "pure-emission grid integral includes interpolation halo");
        near(sums[2].x, 3.2f, .10f, "emission outside density support");
        const auto reference = blackbody_rgb(3000) * float(2 * (1 - std::exp(-1.)));
        near(sums[3].x, reference.x, .025f * reference.x, "temperature field emission/red");
        near(sums[3].y, reference.y, .025f * reference.y, "temperature field emission/green");
        near(sums[3].z, reference.z, .025f * reference.z, "temperature field emission/blue");
    }
}
void emission_independent_transport(Device &device) {
    auto host = slab();
    host.media[0].kind = MediumKind::Grid;
    host.media[0].grid = constant_grid();
    const auto reference = test_upload_volumes(device, host.media, host.volumes);
    host.media[0].temperature_grid = host.media[0].grid;
    host.media[0].temperature_scale = 3000;
    host.media.push_back(
        {.name = "source", .kind = MediumKind::Grid, .grid = host.media[0].grid, .emission = {1, 2, 3}});
    host.volumes.push_back({.name = "source", .medium_index = 1});
    const auto emissive = test_upload_volumes(device, host.media, host.volumes);
    constexpr unsigned count = 64, fields = 4;
    auto output = device.create_buffer<float3>(count * fields * 2);
    auto status = device.create_buffer<std::uint32_t>(count);
    Kernel1D kernel = [=](BufferWrite<float3> out, BufferWrite<std::uint32_t> errors) {
        using namespace sowilo::gpu;
        const auto id = dispatch_id().x;
        Var<std::uint32_t> invalid = 0u;
        const Float3 origin = float3{3, 3, 1}, direction = float3{0, 0, 1};
        auto evaluate = [&](const GpuVolumes &volumes, unsigned side) {
            const auto index = (id * 2u + side) * fields;
            const auto seed = sampling::pcg_hash(id);
            out.write(index, volume::transmittance(volumes, origin, direction, Float{5.f}, seed, invalid));
            Var<runes::float3> beta = float3{1, 1, 1};
            const auto event = volume::sample(volumes, origin, direction, Float{5.f}, beta, seed, invalid);
            out.write(index + 1u, beta.load());
            out.write(index + 2u, make_float3(cast<float>(event.scattered.load()), event.distance.load(), Float{0.f}));
            volume::PhaseMixture phase(volumes, origin);
            out.write(index + 3u, phase.evaluate(direction, direction).value);
        };
        evaluate(reference, 0);
        evaluate(emissive, 1);
        errors.write(id, invalid.load());
    };
    auto pipeline = require(device.compile(kernel));
    CommandEncoder commands;
    require(commands.dispatch(pipeline(output, status), count));
    require(require(device.submit(std::move(commands))).wait());
    const auto values = require(output.download());
    for (unsigned i = 0; i < count; ++i)
        for (unsigned field = 0; field < fields; ++field)
            for (unsigned c = 0; c < 3; ++c)
                near(values[(i * 2 + 1) * fields + field][c], values[i * 2 * fields + field][c], 0,
                     "emission changed shadow, free-flight or phase sampling without source output");
    for (auto error : require(status.download())) check(error == 0, "emission-independent transport failed");

    // Finite world-space lengths must not overflow or underflow when squared.
    host.media.erase(host.media.begin());
    host.volumes.resize(1);
    for (float scale : {1e-25f, 1e20f}) {
        auto &matrix = host.volumes[0].object_to_world;
        matrix(0, 0) = scale;
        matrix(1, 1) = scale;
        matrix(2, 2) = scale;
        const auto volumes = upload_volumes(device, host.media, host.volumes);
        const auto extent = host.media[0].grid->hierarchy.bounds.max - host.media[0].grid->hierarchy.bounds.min;
        const auto expected = float(4. / ((double(extent.x) + extent.y + extent.z) * scale));
        near(volumes.regions[0].emission_sampling_rate / expected, 1.f, 2e-6f, "scaled emission proposal rate");
    }
}
void poisson_cmf_orders(Device &device) {
    constexpr std::array<double, 4> means{.1, 1., 8., 128.};
    auto output = device.create_buffer<std::uint32_t>(means.size());
    Kernel1D kernel = [=](BufferWrite<std::uint32_t> out) {
        using namespace sowilo::gpu;
        const auto id = dispatch_id().x;
        Var<float> mean = 0.f;
        for (unsigned i = 0; i < means.size(); ++i) if_(id == i, [&] { mean.store(float(means[i])); });
        out.write(id, volume::poisson_cmf_99(mean.load()));
    };
    const auto pipeline = require(device.compile(kernel));
    CommandEncoder commands;
    require(commands.dispatch(pipeline(output), means.size()));
    require(require(device.submit(std::move(commands))).wait());
    const auto orders = require(output.download());
    for (unsigned i = 0; i < means.size(); ++i) {
        const auto lambda = means[i];
        double probability = std::exp(-lambda), cdf = probability;
        unsigned expected = 0;
        while (cdf < .99) {
            ++expected;
            probability *= lambda / expected;
            cdf += probability;
        }
        check(orders[i] == expected, "Poisson CMF 99% order differs from FP64 reference");
    }
}
void loose_majorant_series(Device &device) {
    auto host = slab();
    auto density = constant_grid();
    density->hierarchy.majorants = {{64.f, 0u, 0.f, 1.f}};
    host.media[0].kind = MediumKind::Grid;
    host.media[0].grid = density;
    host.media[0].sigma_a = {1.f, 1.f, 1.f};
    host.media[0].sigma_s = {};
    const auto volumes = test_upload_volumes(device, host.media, host.volumes);
    constexpr unsigned count = 256, fields = 3;
    auto output = device.create_buffer<float3>(count * fields);
    auto status = device.create_buffer<std::uint32_t>(count);
    Kernel1D kernel = [=](BufferWrite<float3> out, BufferWrite<std::uint32_t> error) {
        using namespace sowilo::gpu;
        const auto id = dispatch_id().x, seed = sampling::pcg_hash(id + 901u);
        Var<std::uint32_t> invalid = 0u;
        const Float3 origin = float3{2, 2, 2}, direction = float3{0, 0, 1};
        out.write(id * fields, volume::transmittance(volumes, origin, direction, Float{2.f}, seed, invalid, UInt{0u},
                                                     TransmittanceKind::PowerSeriesSingle));
        out.write(id * fields + 1u, volume::transmittance(volumes, origin, direction, Float{2.f}, seed, invalid,
                                                          UInt{0u}, TransmittanceKind::PowerSeriesSingle,
                                                          {.series_order = SeriesOrderDistribution::Geometric}));
        out.write(id * fields + 2u, volume::transmittance(volumes, origin, direction, Float{2.f}, seed, invalid,
                                                          UInt{0u}, TransmittanceKind::PowerSeriesCmf));
        error.write(id, invalid.load());
    };
    const auto pipeline = require(device.compile(kernel));
    CommandEncoder commands;
    require(commands.dispatch(pipeline(output, status), count));
    require(require(device.submit(std::move(commands))).wait());
    const auto values = require(output.download());
    const auto errors = require(status.download());
    std::array<double, fields> sums{};
    for (unsigned i = 0; i < count; ++i) {
        check(errors[i] == 0, "high-depth series numerical failure");
        for (unsigned field = 0; field < fields; ++field) {
            const auto value = values[i * fields + field][0];
            check(std::isfinite(value) && value >= 0, "high-depth series produced nonfinite estimate");
            sums[field] += value;
        }
    }
    near(float(sums[0] / count), std::exp(-2.f), .035f, "high-depth Poisson series mean");
    near(float(sums[2] / count), std::exp(-2.f), .035f, "high-depth CMF series mean");
}
void paper_series_statistics(Device &device, unsigned count) {
    auto host = slab();
    auto density = constant_grid();
    density->hierarchy.majorants = {{2.f, 0u, 0.f, 1.f}};
    host.media[0].kind = MediumKind::Grid;
    host.media[0].grid = density;
    host.media[0].sigma_a = {.5f, .5f, .5f};
    host.media[0].sigma_s = {};
    const auto volumes = test_upload_volumes(device, host.media, host.volumes);
    constexpr std::array methods{TransmittanceKind::PowerSeriesTruncated, TransmittanceKind::PowerSeriesRecursive,
                                 TransmittanceKind::PowerSeriesCmf};
    auto output = device.create_buffer<float3>(count);
    auto queries = device.create_buffer<uint3>(count);
    auto errors = device.create_buffer<std::uint32_t>(count);
    Kernel1D kernel = [=](BufferWrite<float3> out, BufferWrite<uint3> cost, BufferWrite<std::uint32_t> status) {
        using namespace sowilo::gpu;
        const auto id = dispatch_id().x;
        Var<std::uint32_t> invalid = 0u;
        std::array<Var<float>, 3> values{0.f, 0.f, 0.f};
        std::array<Var<unsigned>, 3> counts{0u, 0u, 0u};
        for (unsigned m = 0; m < 3; ++m) {
            volume::TrackingStatistics statistics;
            values[m].store(
                extract<0>(volume::transmittance(volumes, Float3{float3{2, 2, 2}}, Float3{float3{0, 0, 1}}, Float{1.f},
                                                 sampling::pcg_hash(id + 713u + 7919u * m), invalid, UInt{0u},
                                                 methods[m], {.statistics = &statistics})));
            counts[m].store(statistics.extinction_queries.load());
        }
        out.write(id, make_float3(values[0].load(), values[1].load(), values[2].load()));
        cost.write(id, make_uint3(counts[0].load(), counts[1].load(), counts[2].load()));
        status.write(id, invalid.load());
    };
    const auto pipeline = require(device.compile(kernel));
    CommandEncoder commands;
    require(commands.dispatch(pipeline(output, queries, errors), count));
    require(require(device.submit(std::move(commands))).wait());
    const auto values = require(output.download());
    const auto costs = require(queries.download());
    for (auto error : require(errors.download())) check(error == 0, "paper series numerical failure");
    std::array<double, 3> sums{}, squares{}, query_sums{};
    std::array<unsigned, 5> histogram{};
    for (unsigned i = 0; i < count; ++i) {
        if (costs[i][0] < histogram.size()) ++histogram[costs[i][0]];
        check(costs[i][2] >= 5, "CMF omitted the compulsory post-crossing term");
        for (unsigned m = 0; m < 3; ++m) {
            sums[m] += values[i][m];
            squares[m] += double(values[i][m]) * values[i][m];
            query_sums[m] += costs[i][m];
        }
    }
    for (unsigned m = 0; m < 3; ++m) {
        const double mean = sums[m] / count, variance = (squares[m] - sums[m] * mean) / (count - 1);
        near(float(mean), std::exp(-.5f), float(6 * std::sqrt(variance / count) + 2e-5), "paper series analytic mean");
    }
    double probability = std::exp(-1.);
    for (unsigned k = 0; k < histogram.size(); ++k) {
        if (k) probability /= k;
        near(float(histogram[k]) / count, float(probability),
             float(6 * std::sqrt(probability * (1 - probability) / count)), "Poisson prefix query PMF");
    }
    constexpr double a = .5;
    const auto expected_variance = std::exp(-2.) * ((2 * a + 1) * std::exp(a) - std::exp(2 * a));
    const auto variance = (squares[1] - sums[1] * sums[1] / count) / (count - 1);
    near(float(variance / expected_variance), 1.f, .18f, "cumulative roulette uniform-medium variance");
    near(float(query_sums[0] / count), 1.f, float(6 / std::sqrt(double(count))), "Poisson prefix expected cost");
    near(float(query_sums[1] / count), float(std::exp(a)), .08f, "cumulative roulette expected cost");
    near(float(query_sums[2] / count), 5.1938194f, .08f, "CMF expected cost including compulsory term");
}
void voxel_aligned_controls(Device &device) {
    const auto grid = constant_grid();
    const std::array media{Medium{.kind = MediumKind::Grid, .sigma_a = {1, 1, 1}, .grid = grid}};
    const std::array regions{Volume{.medium_index = 0}};
    for (const auto kind : {VolumeControlKind::Constant, VolumeControlKind::TrilinearContinuous}) {
        const auto volumes =
            upload_volumes(device, media, regions, nullptr, {.kind = kind, .grid = VolumeControlGrid::Voxel8});
        const auto &v = volumes.regions[0];
        check(v.bounds.min.z == -1.f && v.bounds.max.z == 8.f, "control padding changed physical support");
        check(v.control_bounds.min.z == -8.f && v.control_bounds.max.z == 8.f, "uploaded control bounds mismatch");
        auto output = device.create_buffer<float3>(4);
        Kernel1D kernel = [=](BufferWrite<float3> out) {
            using namespace sowilo::gpu;
            for (unsigned i = 0; i < 4; ++i) {
                const float z = i % 2 ? 2.f : -.5f;
                volume::reference::RegionRay ray(volumes.regions[0], Float3{float3{2, 2, z}},
                                                 Float3{float3{0, 0, i < 2 ? 1.f : -1.f}}, Float{32.f});
                volume::Interval interval;
                interval.end.store(32.f);
                ray.interval(Float{0.f}, interval, false);
                out.write(i, make_float3(extract<0>(interval.heterogeneous_extinction_average.load()),
                                         extract<0>(interval.heterogeneous_extinction_bound.load()),
                                         ray.density(Float{0.f})));
            }
        };
        const auto pipeline = require(device.compile(kernel));
        CommandEncoder commands;
        require(commands.dispatch(pipeline(output), 1));
        require(require(device.submit(std::move(commands))).wait());
        const auto values = require(output.download());
        for (unsigned i = 0; i < 4; ++i) {
            near(values[i][0], i % 2 ? 1.f : 0.f, 1e-6f, "aligned control traversal mean");
            check(values[i][1] >= 1.f, "aligned boundary lost conservative halo");
            near(values[i][2], i % 2 ? 1.f : .5f, 1e-6f, "control padding changed density interpolation");
        }
    }
}
void urm_physical_endpoints(Device &device) {
    auto grid = constant_grid();
    grid->hierarchy.majorants = {{2.f, 1u, 0.f, 1.f}};
    for (unsigned child = 0; child < 8; ++child)
        grid->hierarchy.majorants.push_back({2.f, 0u, 0.f, child & 1u ? 1e-9f : 2.f});
    const std::array media{Medium{.kind = MediumKind::Grid, .sigma_a = {1, 1, 1}, .grid = grid}};
    const std::array regions{Volume{.medium_index = 0}};
    const auto volumes = test_upload_volumes(device, media, regions);
    auto output = device.create_buffer<float3>(3);
    auto status = device.create_buffer<std::uint32_t>(3);
    Kernel1D kernel = [=](BufferWrite<float3> out, BufferWrite<std::uint32_t> errors) {
        using namespace sowilo::gpu;
        for (unsigned i = 0; i < 3; ++i) {
            const Float3 origin = float3{2, 2, i == 0 ? 2.f : i == 1 ? 7.f : -2.f};
            const Float3 direction = float3{0, 0, i == 1 ? -1.f : 1.f};
            const Float limit = i < 2 ? 5.f : 12.f;
            Var<std::uint32_t> invalid = 0u;
            volume::Walker walker(volumes, origin, direction, limit, UInt{0u}, false, nullptr, false);
            const auto ray = volume::measure_optical_depth(walker, limit, invalid);
            const auto difference = volume::urm_endpoint_difference(walker, limit, ray.mean_mass.load(), invalid);
            const auto expected = i < 2 ? (i == 0 ? 1.f : -1.f) * (1e9f - .5f) : 0.f;
            out.write(
                i, make_float3(extract<0>(difference) / ray.mean_mass.load(), Float{expected}, extract<0>(difference)));
            errors.write(i, invalid.load());
        }
    };
    const auto pipeline = require(device.compile(kernel));
    CommandEncoder commands;
    require(commands.dispatch(pipeline(output, status), 1));
    require(require(device.submit(std::move(commands))).wait());
    const auto values = require(output.download());
    for (auto code : require(status.download())) check(code == 0, "endpoint traversal failure");
    for (unsigned i = 0; i < 2; ++i)
        near(values[i][0] / values[i][1], 1.f, 2e-6f, "warped endpoint missed low-mass terminal cell");
    near(values[2][2], 0.f, 0.f, "complete compact support has nonzero endpoint correction");
}
void cmf_guiding(Device &device, unsigned count) {
    // Exact constant extinction, but different conservative bounds and guide
    // proxies in the two cells. This isolates the CDF and 1/p compensation.
    for (const auto estimator : {TransmittanceKind::PowerSeriesCmf, TransmittanceKind::PowerSeriesCmfMajorant})
        for (bool zero_mean : {false, true}) {
            const bool mean_guide = estimator == TransmittanceKind::PowerSeriesCmf;
            auto grid = constant_grid();
            grid->hierarchy.majorants = {{4.f, 1u, 0.f, 1.f}};
            for (unsigned child = 0; child < 8; ++child)
                grid->hierarchy.majorants.push_back(child & 1u ? MajorantNode{4.f, 0u, 0.f, 1.5f}
                                                               : MajorantNode{1.f, 0u, 0.f, zero_mean ? 0.f : .25f});
            const float split = (grid->hierarchy.bounds.min.z + grid->hierarchy.bounds.max.z) * .5f;
            const std::array media{Medium{.kind = MediumKind::Grid, .sigma_a = {.1f, .25f, .5f}, .grid = grid},
                                   Medium{.kind = MediumKind::Homogeneous, .sigma_a = {.02f, .03f, .04f}}};
            const std::array regions{Volume{.medium_index = 0},
                                     Volume{.medium_index = 1, .bounds = {{0, 0, 0}, {7, 7, 7}}}};
            const auto volumes = test_upload_volumes(device, media, regions);
            constexpr unsigned fields = 4;
            auto output = device.create_buffer<float3>(count * fields);
            auto errors = device.create_buffer<std::uint32_t>(count);
            Kernel1D kernel = [=](BufferWrite<float3> out, BufferWrite<std::uint32_t> status) {
                using namespace sowilo::gpu;
                const auto id = dispatch_id().x;
                const Float3 origin = float3{2, 2, split - 1.5f}, direction = float3{0, 0, 1};
                Var<std::uint32_t> invalid = 0u;
                volume::Walker walker(volumes, origin, direction, Float{3.f}, UInt{0u}, false, nullptr, false);
                const auto ray = volume::measure_optical_depth(walker, Float{3.f}, invalid);
                const auto u = (cast<float>(id % 4u) + .5f) / 4.f;
                out.write(id * fields,
                          volume::optical_depth_sample(
                              walker, Float{3.f}, mean_guide ? ray.mean_mass.load() : ray.majorant.load(), u,
                              mean_guide ? volume::OpticalDepthMeasure::Mean : volume::OpticalDepthMeasure::Majorant,
                              invalid, volume::OpticalDepthIntegrand::MajorantResidual));
                out.write(id * fields + 1u,
                          make_float3(ray.majorant.load(), ray.mean_mass.load(), extract<2>(ray.homogeneous.load())));
                const auto seed = sampling::pcg_hash(id + 947u);
                const auto full =
                    volume::transmittance(volumes, origin, direction, Float{3.f}, seed, invalid, UInt{0u}, estimator);
                out.write(id * fields + 2u, full);
                const auto prepared = volume::transmittance(volumes, origin, direction, Float{3.f}, seed, invalid,
                                                            UInt{0u}, estimator, {.optical_depth = &ray});
                const auto reverse =
                    volume::transmittance(volumes, Float3{float3{2, 2, split + 1.5f}}, Float3{float3{0, 0, -1}},
                                          Float{3.f}, seed, invalid, UInt{0u}, estimator);
                out.write(id * fields + 3u, make_float3(volume::absolute_max_component(prepared - full),
                                                        extract<0>(reverse), extract<2>(reverse)));
                status.write(id, invalid.load());
            };
            const auto pipeline = require(device.compile(kernel));
            CommandEncoder commands;
            require(commands.dispatch(pipeline(output, errors), count));
            require(require(device.submit(std::move(commands))).wait());
            for (auto error : require(errors.download())) check(error == 0, "CMF numerical failure");
            const auto values = require(output.download());
            const double low_rate = mean_guide ? (zero_mean ? .5 : .125) : .5, high_rate = mean_guide ? .75 : 2.;
            const double mass = 1.5 * (low_rate + high_rate);
            const std::array<double, 3> sigma{.1, .25, .5}, homogeneous{.02, .03, .04};
            std::array<double, 5> sums{}, squares{};
            unsigned zeroth_only = 0;
            for (unsigned i = 0; i < count; ++i) {
                const double u = (i % 4 + .5) / 4;
                const bool low = u < low_rate / (low_rate + high_rate);
                for (unsigned c = 0; c < 3; ++c) {
                    const double expected = ((low ? .5 : 2.) - sigma[c]) * mass / (low ? low_rate : high_rate);
                    near(values[i * fields][c], float(expected), 4e-6f, "CMF local residual / guide PDF");
                    if (!mean_guide)
                        check(values[i * fields][c] <= values[i * fields + 1][0],
                              "majorant-guided residual exceeded the roulette scale");
                    const auto v = values[i * fields + 2][c];
                    check(v >= 0, "majorant-residual CMF must stay nonnegative");
                    sums[c] += v;
                    squares[c] += double(v) * v;
                }
                near(values[i * fields + 1][0], 3.75f, 2e-6f, "CMF pivot must remain integrated majorant");
                near(values[i * fields + 1][1], float(1.5 * ((zero_mean ? .5 : .125) + .75)), 2e-6f,
                     "CMF mean guide mass / zero-mean support");
                near(values[i * fields + 1][2], .12f, 2e-6f, "CMF homogeneous overlap");
                near(values[i * fields + 3][0], 0.f, 0.f, "CMF prepared interval changed the random function");
                // In blue the low cell has zero residual (up to outward rounding).
                // The whole series collapses iff its first lookup picks that cell.
                // Distinguish the selected CDF through the production estimator.
                if (std::abs(values[i * fields + 2][2] - std::exp(-3.87)) < 2e-6) ++zeroth_only;
                for (unsigned c = 0; c < 2; ++c) {
                    const auto v = values[i * fields + 3][c + 1];
                    sums[c + 3] += v;
                    squares[c + 3] += double(v) * v;
                }
            }
            const double probability = low_rate / (low_rate + high_rate);
            near(float(zeroth_only) / count, float(probability),
                 float(6 * std::sqrt(probability * (1 - probability) / count)),
                 "CMF did not use the selected CDF for its first residual sample");
            for (unsigned c = 0; c < 5; ++c) {
                const unsigned channel = c < 3 ? c : (c - 3) * 2;
                const double mean = sums[c] / count, variance = (squares[c] - sums[c] * mean) / (count - 1);
                near(float(mean), float(std::exp(-3 * (sigma[channel] + homogeneous[channel]))),
                     float(6 * std::sqrt(variance / count) + 2e-5), "CMF analytic RGB mean");
            }
        }
}
void marching_common_shift(Device &device, unsigned count) {
    nanovdb::tools::build::FloatGrid source(0.f);
    auto access = source.getAccessor();
    for (int x = 0; x < 8; ++x)
        for (int y = 0; y < 8; ++y)
            for (int z = 0; z < 8; ++z) access.setValue({x, y, z}, .2f + .2f * x);
    auto handle = nanovdb::tools::createNanoGrid(source, nanovdb::tools::StatsMode::Disable);
    auto grid = std::make_shared<DensityGrid>(prepare_density_grid(handle, {}));
    auto host = slab();
    host.media[0].kind = MediumKind::Grid;
    host.media[0].grid = grid;
    host.media[0].sigma_a = {1, 1, 1};
    host.media[0].sigma_s = {};
    const auto volumes = test_upload_volumes(device, host.media, host.volumes);
    auto output = device.create_buffer<float3>(count);
    auto errors = device.create_buffer<std::uint32_t>(count);
    Kernel1D kernel = [=](BufferWrite<float3> out, BufferWrite<std::uint32_t> status) {
        using namespace sowilo::gpu;
        const auto id = dispatch_id().x;
        const auto seed = sampling::pcg_hash(id + 1337u);
        Var<std::uint32_t> invalid = 0u, state = seed;
        const auto offset = volume::open_random(state);
        const auto result = volume::ray_marching(volumes, Float3{float3{0, 3, 3}}, Float3{float3{1, 0, 0}}, Float{7.f},
                                                 seed, invalid, UInt{0u}, 4, true);
        out.write(
            id, make_float3(extract<0>(result.optical_depth.load()), extract<0>(result.transmittance.load()), offset));
        status.write(id, invalid.load());
    };
    const auto pipeline = require(device.compile(kernel));
    CommandEncoder commands;
    require(commands.dispatch(pipeline(output, errors), count));
    require(require(device.submit(std::move(commands))).wait());
    double sum = 0., squares = 0., sum_t = 0.;
    for (const auto value : require(output.download())) {
        near(value[0], 6.3f + 2.45f * (value[2] - .5f), 5e-6f, "ray marching did not reuse a common shift");
        sum += value[0];
        squares += double(value[0]) * value[0];
        sum_t += value[1];
    }
    for (auto error : require(errors.download())) check(error == 0, "common-shift marching numerical failure");
    const double variance = (squares - sum * sum / count) / (count - 1), expected = 2.45 * 2.45 / 12;
    near(float(variance / expected), 1.f, .12f, "common-shift optical-depth variance");
    const double t = std::exp(-6.3) * std::sinh(1.225) / 1.225;
    near(float(sum_t / count), float(t), float(.12 * t), "common-shift exponential bias");
}
void optical_depth_reuse(Device &device) {
    nanovdb::tools::build::FloatGrid source(0.f);
    auto access = source.getAccessor();
    for (int x = 0; x < 16; ++x)
        for (int y = 0; y < 8; ++y)
            for (int z = 0; z < 8; ++z)
                if (x < 4 || x >= 12) access.setValue({x, y, z}, .2f + .05f * x);
    auto handle = nanovdb::tools::createNanoGrid(source, nanovdb::tools::StatsMode::Disable);
    auto grid = std::make_shared<DensityGrid>(prepare_density_grid(handle, {}));
    const std::array media{Medium{.kind = MediumKind::Grid, .sigma_a = {.1f, .2f, .3f}, .grid = grid},
                           Medium{.kind = MediumKind::Homogeneous, .sigma_a = {.03f, .07f, .11f}},
                           Medium{.kind = MediumKind::Homogeneous, .emission = {1, 1, 1}}};
    const std::array regions{Volume{.medium_index = 0, .bounds = {{-1, -1, -1}, {16, 8, 8}}},
                             Volume{.medium_index = 1, .bounds = {{1.125f, 0, 0}, {14.375f, 7, 7}}},
                             Volume{.medium_index = 2, .bounds = {{4.125f, 0, 0}, {10.25f, 7, 7}}}};
    const auto volumes = test_upload_volumes(device, media, regions, nullptr, {VolumeControlKind::Constant, 8});
    constexpr unsigned count = 8, taps = 32;
    auto output = device.create_buffer<float3>(count * 4);
    auto costs = device.create_buffer<uint3>(count * 3);
    auto errors = device.create_buffer<std::uint32_t>(count);
    Kernel1D kernel = [=](BufferWrite<float3> out, BufferWrite<uint3> queries, BufferWrite<std::uint32_t> status) {
        using namespace sowilo::gpu;
        const auto id = dispatch_id().x;
        Var<runes::float3> origin = float3{-2, 3, 3}, direction = float3{1, 0, 0};
        if_((id & 1u) != 0u, [&] {
            origin.store(float3{18, 3, 3});
            direction.store(float3{-1, 0, 0});
        });
        const Float limit = 20.f;
        Var<std::uint32_t> invalid = 0u;
        volume::Walker measure(volumes, origin.load(), direction.load(), limit, UInt{0u}, false, nullptr, false);
        const auto ray = volume::measure_optical_depth(measure, limit, invalid);
        for (unsigned mode = 0; mode < 3; ++mode) {
            volume::TrackingStatistics slow_cost, fast_cost;
            volume::Walker slow(volumes, origin.load(), direction.load(), limit, UInt{0u}, false, &slow_cost, false);
            volume::Walker fast(volumes, origin.load(), direction.load(), limit, UInt{0u}, false, &fast_cost, false);
            volume::OpticalDepthCursor cursor;
            const auto total = mode == 0   ? ray.heterogeneous_length.load()
                               : mode == 1 ? ray.majorant.load()
                                           : ray.mean_mass.load();
            const auto measure = mode == 0   ? volume::OpticalDepthMeasure::Length
                                 : mode == 1 ? volume::OpticalDepthMeasure::Majorant
                                             : volume::OpticalDepthMeasure::Mean;
            Var<float> error = 0.f;
            for_(taps, [&](UInt i) {
                // Include the exact lower endpoint and approach the upper one.
                const auto u =
                    minimum((cast<float>(i) + cast<float>(id) / 8.f) / float(taps - 1), next_float_down(Float{1.f}));
                const auto expected = volume::optical_depth_sample(slow, limit, total, u, measure, invalid);
                const auto actual = cursor.sample(fast, limit, total, u, measure, invalid);
                error.store(
                    maximum(error.load(), maximum_component(volume::absolute_components(actual - expected)) /
                                              (1.f + maximum_component(volume::absolute_components(expected)))));
            });
            out.write(id * 4u + mode, make_float3(error.load(), cast<float>(slow_cost.extinction_queries.load()),
                                                  cast<float>(fast_cost.extinction_queries.load())));
            queries.write(id * 3u + mode,
                          make_uint3(slow_cost.intervals.load(), fast_cost.intervals.load(), invalid.load()));
        }
        volume::Walker walk(volumes, origin.load(), direction.load(), limit, UInt{0u}, true, nullptr, false);
        volume::RayOpticalDepth prefix;
        Var<float> t = 0.f, error = 0.f;
        while_([&] { return (t.load() < limit) & (invalid.load() == 0u); },
               [&] {
                   const auto segment = walk.interval(t.load(), limit, false);
                   volume::check_interval(t.load(), segment.end.load(), invalid);
                   if_(invalid.load() != 0u, [&] { break_(); });
                   // Emission-only boundaries subdivide this traversal, but not the
                   // independent visibility traversal. Check interior and boundary prefixes.
                   for_(2u, [&](UInt endpoint) {
                       Var<float> position = t.load() + .37f * (segment.end.load() - t.load());
                       if_(endpoint == 1u, [&] { position.store(segment.end.load()); });
                       auto prepared = prefix.clone();
                       volume::accumulate_optical_depth(prepared, segment, position.load() - t.load());
                       volume::Walker fresh(volumes, origin.load(), direction.load(), position.load(), UInt{0u}, false,
                                            nullptr, false);
                       const auto expected = volume::measure_optical_depth(fresh, position.load(), invalid);
                       auto compare = [&](F a, F b) {
                           error.store(maximum(error.load(), absolute(a - b) / (1.f + absolute(b))));
                       };
                       compare(prepared.majorant.load(), expected.majorant.load());
                       compare(prepared.mean_mass.load(), expected.mean_mass.load());
                       compare(prepared.residual_mass.load(), expected.residual_mass.load());
                       compare(prepared.heterogeneous_length.load(), expected.heterogeneous_length.load());
                       compare(maximum_component(volume::absolute_components(prepared.homogeneous.load() -
                                                                             expected.homogeneous.load())),
                               Float{0.f});
                   });
                   volume::accumulate_optical_depth(prefix, segment, segment.end.load() - t.load());
                   t.store(segment.end.load());
               });
        out.write(id * 4u + 3u, make_float3(error.load(), prefix.majorant.load(), ray.majorant.load()));
        status.write(id, invalid.load());
    };
    const auto pipeline = require(device.compile(kernel));
    CommandEncoder commands;
    require(commands.dispatch(pipeline(output, costs, errors), count));
    require(require(device.submit(std::move(commands))).wait());
    const auto values = require(output.download());
    for (auto error : require(errors.download())) check(error == 0, "reused optical-depth traversal numerical failure");
    for (unsigned i = 0; i < count; ++i) {
        for (unsigned mode = 0; mode < 3; ++mode) {
            near(values[i * 4 + mode][0], 0.f, 2e-5f, "ordered optical-depth lookup differs from independent lookup");
            near(values[i * 4 + mode][1], float(taps), 0.f, "independent lookup missed an endpoint sample");
            near(values[i * 4 + mode][2], float(taps), 0.f, "ordered lookup missed an endpoint sample");
        }
        near(values[i * 4 + 3][0], 0.f, 2e-6f, "cached prefix differs from full traversal");
        near(values[i * 4 + 3][1], values[i * 4 + 3][2], 2e-6f, "partial prefix queries changed the running integral");
    }
    for (auto cost : require(costs.download())) {
        check(cost[2] == 0, "ordered optical-depth bounds failure");
        check(cost[1] * 4 < cost[0], "ordered sampling still repeats prefix interval traversal");
    }
}
void physical_optical_depth_range(Device &device) {
    constexpr std::array depths{0.f, .01f, .1f, 1.f, 8.f, 64.f, 128.f};
    constexpr unsigned count = 16, capacity = 16;
    auto host = slab();
    host.media[0].kind = MediumKind::Grid;
    host.media[0].grid = constant_grid();
    host.media[0].sigma_s = {};
    std::vector<GpuVolumes> volumes;
    for (float tau : depths) {
        host.media[0].sigma_a = {tau, tau, tau};
        volumes.push_back(test_upload_volumes(device, host.media, host.volumes));
    }
    auto output = device.create_buffer<float3>(count * depths.size() * 3);
    auto status = device.create_buffer<std::uint32_t>(count), required = device.create_buffer<std::uint32_t>(count);
    auto samples = device.create_buffer<float3>(count * capacity),
         means = device.create_buffer<float3>(count * capacity);
    // Keep the original depth-major method order, workspace and sticky status.
    // Each depth records the original three method calls independently.
    for (unsigned d = 0; d < depths.size(); ++d) {
        std::cout << "physical depth_index=" << d << " tau=" << depths[d] << " recording" << std::endl;
        Kernel1D kernel = [=](BufferWrite<float3> out, BufferReadWrite<std::uint32_t> errors,
                              BufferReadWrite<float3> tuples, BufferReadWrite<float3> symmetric,
                              BufferReadWrite<std::uint32_t> needed) {
            using namespace sowilo::gpu;
            const auto id = dispatch_id().x;
            Var<std::uint32_t> invalid = 0u;
            if (d != 0u) invalid.store(errors.read(id));
            if (d == 0u) needed.write(id, 0u);
            volume::UrmWorkspace workspace{tuples, symmetric, needed, id, UInt{capacity}};
            unsigned method = 0;
            for (auto kind : {TransmittanceKind::RayMarchingMidpoint, TransmittanceKind::PowerSeriesCmf,
                              TransmittanceKind::UnbiasedRayMarching}) {
                out.write((id * unsigned(depths.size()) + d) * 3u + method++,
                          volume::transmittance(volumes[d], Float3{float3{2, 2, 2}}, Float3{float3{0, 0, 1}},
                                                Float{1.f}, sampling::pcg_hash(id + 17u), invalid, UInt{0u},
                                                kind == TransmittanceKind::UnbiasedRayMarching
                                                    ? volume::TransmittanceMethod{workspace}
                                                    : volume::TransmittanceMethod{kind}));
            }
            errors.write(id, invalid.load());
        };
        if (kernel.build_error()) {
            std::cout << "physical depth_index=" << d << " recording failed: " << kernel.build_error()->describe()
                      << std::endl;
            throw std::runtime_error(kernel.build_error()->describe());
        }
        std::cout << "physical depth_index=" << d << " compiling IR_nodes=" << kernel.ir_function().nodes.size()
                  << std::endl;
        const auto started = std::chrono::steady_clock::now();
        const auto pipeline = require(device.compile(kernel, {.initial_threadgroup = {64, 1, 1}}));
        std::cout << "physical depth_index=" << d << " compiled host_wall_ms="
                  << std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count()
                  << std::endl;
        CommandEncoder commands;
        require(commands.dispatch(pipeline(output, status, samples, means, required), count));
        require(require(device.submit(std::move(commands))).wait());
    }
    for (auto error : require(status.download())) check(error == 0, "physical optical-depth range numerical failure");
    for (auto n : require(required.download())) check(n == 0, "physical-depth fixture needs scratch replay");
    const auto values = require(output.download());
    for (unsigned i = 0; i < count; ++i)
        for (unsigned d = 0; d < depths.size(); ++d)
            for (unsigned m = 0; m < 3; ++m)
                for (unsigned c = 0; c < 3; ++c) {
                    const double exact = std::exp(-double(depths[d]));
                    const auto value = values[(i * depths.size() + d) * 3 + m][c];
                    // exp(-128) is below even the smallest FP32 subnormal. Do not
                    // mistake an absolute-tolerance pass for a relative-accuracy test.
                    if (exact < std::numeric_limits<float>::denorm_min())
                        near(value, 0.f, 0.f, "FP32 underflow classification");
                    else
                        near(float(value / exact), 1.f, 3e-4f,
                             "physical-depth relative accuracy tau=" + std::to_string(depths[d]) +
                                 " method=" + std::to_string(m) + " channel=" + std::to_string(c));
                }
}
void urm_tail_and_polynomial(Device &device) {
    constexpr unsigned capacity = 65;
    auto samples = device.create_buffer<float3>(2 * capacity);
    auto means = device.create_buffer<float3>(2 * capacity);
    auto required = device.create_buffer<std::uint32_t>(2);
    auto output = device.create_buffer<float3>(2);
    auto orders = device.create_buffer<uint2>(2);
    Kernel1D tail = [=](BufferReadWrite<float3> tuples, BufferReadWrite<float3> symmetric,
                        BufferReadWrite<std::uint32_t> needed, BufferWrite<float3> out, BufferWrite<uint2> counts) {
        using namespace sowilo::gpu;
        const auto id = dispatch_id().x;
        Var<std::uint32_t> target = 14u;
        if_(id == 1u, [&] { target.store(64u); });
        Var<std::uint32_t> draw = 0u;
        const auto order = volume::urm_order_from_bits([&] {
            Var<std::uint32_t> bits = draw.load();
            if_(draw.load() == 1u, [&] { bits.store(5u); });
            if_(draw.load() == 2u, [&] { bits.store(10u); });
            if_(draw.load() == target.load() + 1u, [&] { bits.store(draw.load() + 2u); });
            draw.store(draw.load() + (1u));
            return bits.load();
        });
        volume::UrmWorkspace workspace{tuples, symmetric, needed, id, UInt{capacity}};
        for_(order + 1u, [&](UInt i) { tuples.write(id * capacity + i, Float3{float3{-1, -1, -1}}); });
        out.write(id, volume::urm_series(workspace, order));
        counts.write(id, make_uint2(order, draw.load()));
    };
    const auto tail_pipeline = require(device.compile(tail));
    CommandEncoder tail_commands;
    require(tail_commands.dispatch(tail_pipeline(samples, means, required, output, orders), 2));
    require(require(device.submit(std::move(tail_commands))).wait());
    const auto actual_orders = require(orders.download());
    const auto values = require(output.download());
    for (unsigned i = 0; i < 2; ++i) {
        const unsigned expected = i == 0 ? 14 : 64;
        check(actual_orders[i][0] == expected && actual_orders[i][1] == expected + 2,
              "URM deep roulette tail or rejected random-word replay failed");
        near(values[i][0], std::exp(-1.f), 2e-6f, "URM deep-order coefficient became nonfinite");
    }

    const std::array<float, 5> points{-.2f, -.8f, -1.6f, -.4f, -1.1f};
    auto polynomial = device.create_buffer<float3>(6);
    Kernel1D finite = [=](BufferReadWrite<float3> tuples, BufferReadWrite<float3> symmetric,
                          BufferReadWrite<std::uint32_t> needed, BufferWrite<float3> out) {
        using namespace sowilo::gpu;
        volume::UrmWorkspace workspace{tuples, symmetric, needed, UInt{0u}, UInt{capacity}};
        symmetric.write(0u, Float3{float3{1, 1, 1}});
        for (unsigned k = 1; k <= 3; ++k) symmetric.write(k, Float3{float3{}});
        unsigned n = 0;
        for (float value : {.5f, 1.f, -2.f})
            volume::urm_update_means(workspace, UInt{0u}, UInt{++n}, splat(Float{value}));
        for (unsigned k = 0; k <= 3; ++k) out.write(k, symmetric.read(k));
        for (unsigned i = 0; i < points.size(); ++i) tuples.write(i, splat(Float{points[i]}));
        out.write(4u, volume::urm_series(workspace, UInt{2u}));
        out.write(5u, volume::urm_series(workspace, UInt{4u}));
    };
    const auto finite_pipeline = require(device.compile(finite));
    CommandEncoder finite_commands;
    require(finite_commands.dispatch(finite_pipeline(samples, means, required, polynomial), 1));
    require(require(device.submit(std::move(finite_commands))).wait());
    const auto actual = require(polynomial.download());
    constexpr std::array expected_means{1.f, -1.f / 6.f, -5.f / 6.f, -1.f};
    for (unsigned k = 0; k < 4; ++k)
        near(actual[k][0], expected_means[k], 2e-6f, "URM elementary means subset enumeration");
    // Enumerate every subset of these tiny fixed arrays, not a second estimator.
    for (unsigned count : {3u, 5u}) {
        double expected = 0;
        for (unsigned pivot = 0; pivot < count; ++pivot) {
            std::vector<double> residual;
            for (unsigned i = 0; i < count; ++i)
                if (i != pivot) residual.push_back(double(points[i]) - points[pivot]);
            double series = 1.;
            for (unsigned k = 1; k < count; ++k) {
                double sum = 0.;
                unsigned subsets = 0;
                for (unsigned mask = 1; mask < (1u << residual.size()); ++mask)
                    if (std::popcount(mask) == int(k)) {
                        double product = 1.;
                        for (unsigned i = 0; i < residual.size(); ++i)
                            if (mask & (1u << i)) product *= residual[i];
                        sum += product;
                        ++subsets;
                    }
                series += std::ldexp(10., 1 - int(k)) * sum / subsets;
            }
            expected += std::exp(double(points[pivot])) * series / count;
        }
        near(actual[count == 3 ? 4 : 5][0], float(expected), 3e-6f, "URM leave-one-out pivot subset enumeration");
    }
    check(actual[4][0] < 0.f, "URM negative finite series was clipped");
}
void urm_scratch_replay(Device &device, unsigned count) {
    auto host = slab();
    host.media[0].kind = MediumKind::Grid;
    host.media[0].grid = constant_grid();
    const auto volumes = test_upload_volumes(device, host.media, host.volumes);
    Kernel1D missing_workspace = [=](BufferWrite<float3> out) {
        using namespace sowilo::gpu;
        Var<std::uint32_t> invalid = 0u;
        out.write(0u, volume::transmittance(volumes, Float3{float3{2, 2, 2}}, Float3{float3{0, 0, 1}}, Float{2.f},
                                            UInt{911u}, invalid, UInt{0u}, TransmittanceKind::UnbiasedRayMarching));
    };
    const auto rejected = device.compile(missing_workspace);
    check(!rejected && rejected.error().describe().find("workspace") != std::string::npos,
          "URM without its required workspace was not rejected at recording");
    auto output = device.create_buffer<float3>(count);
    auto required = device.create_buffer<std::uint32_t>(count);
    auto errors = device.create_buffer<std::uint32_t>(count);
    auto capacity = device.create_uniform(std::uint32_t{1});
    Kernel1D kernel = [=](BufferWrite<float3> out, BufferReadWrite<std::uint32_t> need, BufferReadWrite<float3> samples,
                          BufferReadWrite<float3> means, BufferWrite<std::uint32_t> error, Uniform<std::uint32_t> cap) {
        using namespace sowilo::gpu;
        const auto id = dispatch_id().x;
        need.write(id, 0u);
        Var<std::uint32_t> invalid = 0u;
        volume::UrmWorkspace workspace{samples, means, need, id, cap.value()};
        const auto value = volume::transmittance(volumes, Float3{float3{2, 2, 2}}, Float3{float3{0, 0, 1}}, Float{2.f},
                                                 sampling::pcg_hash(id + 911u), invalid, UInt{0u},
                                                 volume::TransmittanceMethod{workspace});
        out.write(id, value);
        error.write(id, invalid.load());
    };
    const auto pipeline = require(device.compile(kernel));
    auto evaluate = [&](unsigned size) {
        auto samples = device.create_buffer<float3>(std::size_t(count) * size);
        auto means = device.create_buffer<float3>(std::size_t(count) * size);
        CommandEncoder commands;
        require(commands.update(capacity, size));
        require(commands.dispatch(pipeline(output, required, samples, means, errors, capacity), count));
        require(require(device.submit(std::move(commands))).wait());
        for (const auto value : require(errors.download())) check(value == 0u, "URM numerical status");
        unsigned needed = 0;
        for (const auto value : require(required.download())) needed = std::max(needed, value);
        return std::pair{require(output.download()), needed};
    };
    const auto [insufficient, needed] = evaluate(1);
    check(needed >= 3u, "URM test did not sample a nonzero correction order");
    const auto [replayed, replay_needed] = evaluate(needed);
    check(replay_needed == 0u, "URM workspace did not grow to the sampled order");
    const auto [ample, ample_needed] = evaluate(needed + 8u);
    check(ample_needed == 0u, "ample URM workspace overflowed");
    for (unsigned i = 0; i < count; ++i)
        for (unsigned channel = 0; channel < 3; ++channel) {
            near(replayed[i][channel], ample[i][channel], 1e-6f, "URM replay differs from ample workspace");
            near(replayed[i][channel], std::exp(-(channel == 0 ? 1.2f : 1.f)), 2e-5f, "uniform URM transmittance");
        }
}
void signed_collision_and_emission(Device &device) {
    auto host = slab();
    host.media[0].kind = MediumKind::Grid;
    host.media[0].grid = constant_grid();
    host.media[0].emission = {.3f, .2f, .1f};
    const auto volumes = test_upload_volumes(device, host.media, host.volumes);
    constexpr unsigned count = 256, fields = 4;
    auto output = device.create_buffer<float3>(count * fields);
    auto status = device.create_buffer<uint2>(count);
    Kernel1D kernel = [=](BufferWrite<float3> out, BufferWrite<uint2> flags) {
        using namespace sowilo::gpu;
        const auto id = dispatch_id().x;
        Var<std::uint32_t> invalid = 0u;
        const Float3 origin = float3{2, 2, 2}, direction = float3{0, 0, 1};
        Var<runes::float3> positive = float3{1, 2, 3}, negative = float3{-1, -2, -3};
        const auto seed = sampling::pcg_hash(id + 1861u);
        const auto a = volume::sample(volumes, origin, direction, Float{2.f}, positive, seed, invalid);
        const auto b = volume::sample(volumes, origin, direction, Float{2.f}, negative, seed, invalid);
        if_((a.scattered.load() != b.scattered.load()) | (a.distance.load() != b.distance.load()),
            [&] { invalid.store(1u); });
        out.write(id * fields, positive.load());
        out.write(id * fields + 1u, negative.load());
        positive.store(float3{1, 2, 3});
        negative.store(float3{-1, -2, -3});
        out.write(id * fields + 2u,
                  volume::emission_integral(volumes, origin, direction, Float{2.f}, positive, seed, invalid));
        out.write(id * fields + 3u,
                  volume::emission_integral(volumes, origin, direction, Float{2.f}, negative, seed, invalid));
        flags.write(id, make_uint2(invalid.load(), cast<unsigned>(a.scattered.load())));
    };
    const auto pipeline = require(device.compile(kernel));
    CommandEncoder commands;
    require(commands.dispatch(pipeline(output, status), count));
    require(require(device.submit(std::move(commands))).wait());
    const auto values = require(output.download());
    const auto flags = require(status.download());
    unsigned scattered = 0;
    for (unsigned i = 0; i < count; ++i) {
        check(flags[i][0] == 0, "signed collision/emission numerical failure");
        scattered += flags[i][1];
        for (unsigned channel = 0; channel < 3; ++channel) {
            near(values[i * fields][channel] + values[i * fields + 1u][channel], 0.f, 1e-6f,
                 "signed collision weight lost");
            near(values[i * fields + 2u][channel] + values[i * fields + 3u][channel], 0.f, 1e-6f,
                 "signed emission integral lost");
        }
    }
    check(scattered > 0, "signed collision fixture did not scatter");
}
} // namespace
int main(int argc, char **argv) {
    try {
        const std::string backend = argc > 1 ? argv[1] : "interpreter";
        auto device = sowilo::test::device(backend);
        const bool native = backend != "interpreter";
        auto run = [&](const char *name, auto test) {
            if (argc > 2) {
                const std::string_view selection{argv[2]};
                const bool production =
                    std::string_view{name} == "urm_batch_publication" ||
                    std::string_view{name} == "sms_urm_publication" || std::string_view{name} == "sms_urm_scattering" ||
                    std::string_view{name} == "renders" || std::string_view{name} == "mesh_boundaries" ||
                    std::string_view{name} == "absorption_primary";
                if (selection == "core" ? production : selection != name) return;
            }
            std::cout << name << " started" << std::endl;
            const auto start = std::chrono::steady_clock::now();
            test();
            std::cout << name << " passed in "
                      << std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count() << " s"
                      << std::endl;
        };
        run("transport", [&] { transport(device, native ? 32768 : 4096); });
        run("stratified_distance", [&] { stratified_distance(device); });
        run("residual_tracking", [&] { residual_tracking(device, native ? 32768 : 4096); });
        run("poisson_cmf_orders", [&] { poisson_cmf_orders(device); });
        run("loose_majorant_series", [&] { loose_majorant_series(device); });
        run("paper_series_statistics", [&] { paper_series_statistics(device, native ? 32768 : 4096); });
        run("cmf_guiding", [&] { cmf_guiding(device, native ? 32768 : 4096); });
        run("voxel_aligned_controls", [&] { voxel_aligned_controls(device); });
        run("urm_physical_endpoints", [&] { urm_physical_endpoints(device); });
        run("marching_common_shift", [&] { marching_common_shift(device, native ? 16384 : 2048); });
        run("optical_depth_reuse", [&] { optical_depth_reuse(device); });
        run("physical_optical_depth_range", [&] { physical_optical_depth_range(device); });
        run("urm_tail_and_polynomial", [&] { urm_tail_and_polynomial(device); });
        run("urm_scratch_replay", [&] { urm_scratch_replay(device, native ? 4096 : 256); });
        run("urm_batch_publication", [&] { urm_batch_publication(device, native); });
        if (native) run("sms_urm_publication", [&] { urm_batch_publication(device, native, true); });
        if (native) run("sms_urm_scattering", [&] { sms_urm_scattering(device); });
        run("signed_collision_and_emission", [&] { signed_collision_and_emission(device); });
        run("shadow_roulette", [&] { shadow_roulette(device, native ? 32768 : 4096); });
        run("paper_control", [&] { paper_control(device, native ? 32768 : 4096); });
        run("hg", [&] { hg(device, native ? 65536 : 4096); });
        run("phase_mixture", [&] { phase_mixture(device, native ? 32768 : 4096); });
        run("renders", [&] { renders(device, native); });
        run("majorant_violation", [&] { majorant_violation(device); });
        run("tracking_contracts", [&] { tracking_contracts(device); });
        run("inactive_regions", [&] { inactive_regions(device); });
        run("upload_contract", [&] { upload_contract(device); });
        run("traversal_intervals", [&] { traversal_intervals(device); });
        run("density_queries", [&] { density_queries(device); });
        if (native) run("mesh_boundaries", [&] { mesh_boundaries(device); });
        if (native) run("absorption_primary", [&] { absorption_primary(device); });
        run("volume_emission", [&] { volume_emission(device, native ? 32768 : 4096); });
        run("emission_independent_transport", [&] { emission_independent_transport(device); });
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
