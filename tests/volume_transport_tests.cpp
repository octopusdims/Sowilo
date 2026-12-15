#include "scene/build_lights.hpp"
#include "geometry/mesh.hpp"
#include "scene/upload_geometry.hpp"
#include "scene/scene.hpp"
#include "film_snapshot.hpp"
#include "reference/volumes.hpp"
#include "reference/density_sampling.hpp"
#include "transport/delta_tracking.hpp"
#include "transport/transmittance.hpp"
#include "transport/phase_mixture.hpp"
#include "transport/emission_tracking.hpp"
#include "medium/density_grid.hpp"
#include "medium/blackbody.hpp"
#include "transport/residual_control.hpp"
#include "renderer/path_renderer.hpp"
#include "integrator/medium_boundary.hpp"
#include "renderer/resources.hpp"
#include "test_device.hpp"
#include "volume_test_upload.hpp"
#include "scene/volume_arena.hpp"
#include "reference/volume_traversal.hpp"
#include "scene/volumes_runtime.hpp"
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
    return std::make_shared<DensityGrid>(prepare_density_grid(handle, runes::identity_matrix<4>()));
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
        using namespace sowilo::dsl;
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
        using namespace sowilo::dsl;
        const auto id = dispatch_id().x;
        Var<std::uint32_t> invalid = 0u;
        Var<runes::float3> beta = float3{1, 1, 1};
        const auto event = volume::sample(volumes, Float3{float3{0, 0, .5f}}, Float3{float3{0, 0, 1}}, Float{1.f}, beta,
                                          raw.read(id), invalid, UInt{0u}, nullptr, nullptr, nullptr, true);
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
    auto density = std::make_shared<DensityGrid>(prepare_density_grid(handle, runes::identity_matrix<4>()));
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
    constexpr unsigned fields = 12;
    auto output = device.create_buffer<float3>(count * fields);
    auto status = device.create_buffer<std::uint32_t>(count);
    // Each group records only four original row expressions. The host selection
    // bounds Callable expansion for both upload adapters without a runtime mode branch.
    // Keep invalid sticky across dispatches, exactly as in the original one-kernel
    // call order; group zero initializes it before any status-buffer read.
    for (unsigned group = 0; group < 3u; ++group) {
        std::cout << "residual group=" << group << " rows=" << group * 4u << ".." << group * 4u + 3u << " recording"
                  << std::endl;
        Kernel1D kernel = [=](BufferWrite<float3> out, BufferReadWrite<std::uint32_t> errors) {
            using namespace sowilo::dsl;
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

            errors.write(id, invalid.load());
        };
        std::cout << "residual group=" << group << " rows=" << group * 4u << ".." << group * 4u + 3u
                  << " compiling IR_nodes=" << sowilo::test::executable(kernel).nodes.size() << std::endl;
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

                if (j == 10) check(value == 0.f || value == 1.f, "delta transmittance must be binary per channel");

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
        for (unsigned j : {1u, 2u, 5u, 6u, 8u, 9u, 10u, 11u})
            near(float(sums[j][c] / count), float(expected), .018f, "linear density estimator mean");
        near(float(sums[3][c] / count), float(expected) * std::exp(-float(c + 1) * .03f * 7), .018f,
             "homogeneous overlap preserves expected transmittance with roulette");
        const double variance = squares[0][c] / count - std::pow(sums[0][c] / count, 2);
        check(variance < 1e-10, "constant grid residual variance exceeds rounding noise");
    }
    std::cout << "residual samples=" << count
              << " constant_variance=" << squares[0][0] / count - std::pow(sums[0][0] / count, 2)
              << " ramp_mean=" << sums[1][0] / count << ',' << sums[1][1] / count << ',' << sums[1][2] / count << '\n';
    for (unsigned j : {10u, 9u, 1u}) {
        const double mean = sums[j][0] / count;
        const double variance = std::max(0., squares[j][0] / count - mean * mean);
        std::cout << "ramp red "
                  << (j == 10  ? "DT"
                      : j == 9 ? "RT"
                               : "RRT")
                  << " expected=" << std::exp(-.63) << " mean=" << mean << " stderr=" << std::sqrt(variance / count)
                  << '\n';
    }
}
void shadow_roulette(Device &device, unsigned count) {
    auto host = slab();
    host.media[0].sigma_a = {2.f, 2.f, 2.f};
    host.media[0].sigma_s = {};
    const auto homogeneous = test_upload_volumes(device, host.media, host.volumes);
    auto density = constant_grid();
    density->hierarchy.majorants = {{2.f, 0u, 0.f, .5f}}; // Deliberately loose but valid bounds.
    host.media[0].kind = MediumKind::Grid;
    host.media[0].grid = density;
    host.media[0].sigma_a = {.5f, .6f, .7f};
    host.media[0].sigma_s = {};
    const auto volumes = test_upload_volumes(device, host.media, host.volumes);
    auto output = device.create_buffer<float3>(count * 4);
    auto status = device.create_buffer<std::uint32_t>(count);
    Kernel1D kernel = [=](BufferWrite<float3> out, BufferWrite<std::uint32_t> errors) {
        using namespace sowilo::dsl;
        const auto id = dispatch_id().x;
        Var<std::uint32_t> invalid = 0u;
        for (unsigned method = 0; method < 2; ++method) {
            const auto estimator = method == 0 ? TransmittanceKind::Ratio : TransmittanceKind::ResidualRatio;
            out.write(id * 2u + method,
                      volume::transmittance(volumes, Float3{float3{0, 3, 3}}, Float3{float3{1, 0, 0}}, Float{7.f},
                                            sampling::pcg_hash(id + 9187u), invalid, UInt{0u}, estimator));
            // The slab ends at z=2, before the ray limit. The remaining metre is vacuum.
            out.write(count * 2u + id * 2u + method,
                      volume::transmittance(homogeneous, Float3{float3{0, 0, 0}}, Float3{float3{0, 0, 1}}, Float{3.f},
                                            sampling::pcg_hash(id + 9187u), invalid, UInt{0u}, estimator));
        }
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
                near(values[count * 2 + i * 2 + method][c], std::exp(-4.f), 1e-7f,
                     "roulette must preserve analytic slab transmittance before vacuum");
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
    // Analytic attenuation can trigger roulette even when no candidate falls in a cell.
    for (const auto estimator : {TransmittanceKind::ResidualRatio, TransmittanceKind::Ratio}) {
        auto segmented_density = constant_grid();
        segmented_density->hierarchy.majorants.assign(73, {1.f, 0u, 1.f, 1.f});
        segmented_density->hierarchy.majorants[0].children = 1u;
        for (unsigned c = 0; c < 8u; ++c) segmented_density->hierarchy.majorants[1u + c].children = 9u + c * 8u;
        auto seg_host = slab();
        seg_host.media[0].kind = MediumKind::Grid;
        seg_host.media[0].grid = segmented_density;
        const float3 seg_sigma{2.f, 2.1f, 2.2f};
        seg_host.media[0].sigma_a = seg_sigma;
        seg_host.media[0].sigma_s = {};
        if (estimator == TransmittanceKind::Ratio) {
            // RT integrates only the homogeneous part analytically. Keep a nonzero
            // grid rate small enough that these fixed seeds never sample an event.
            seg_host.media[0].sigma_a = {1e-10f, 1e-10f, 1e-10f};
            seg_host.media.push_back({.kind = MediumKind::Homogeneous, .sigma_a = seg_sigma});
            seg_host.volumes.push_back({.medium_index = 1, .bounds = {{-1, -1, -1}, {9, 9, 9}}});
        }
        const auto seg_volumes = test_upload_volumes(device, seg_host.media, seg_host.volumes);
        auto seg_out = device.create_buffer<float3>(count * 2);
        auto seg_stats = device.create_buffer<uint3>(count * 2);
        Kernel1D seg_kernel = [=](BufferWrite<float3> out, BufferWrite<uint3> stats) {
            using namespace sowilo::dsl;
            const auto id = dispatch_id().x;
            for (unsigned mode = 0; mode < 2u; ++mode) {
                Var<std::uint32_t> invalid = 0u;
                volume::QueryStatistics queries;
                volume::TransmittanceOptions options{.roulette = mode == 0u, .statistics = &queries};
                const auto value =
                    volume::transmittance(seg_volumes, Float3{float3{0, 3, 3}}, Float3{float3{1, 0, 0}}, Float{7.f},
                                          sampling::pcg_hash(id + 14411u), invalid, UInt{0u}, estimator, options);
                out.write(id * 2u + mode, value);
                stats.write(id * 2u + mode, runes::dsl::make_uint3(queries.extinction_queries.load(),
                                                                   queries.intervals.load(), invalid.load()));
            }
        };
        const auto seg_pipe = require(device.compile(seg_kernel));
        CommandEncoder seg_cmd;
        require(seg_cmd.dispatch(seg_pipe(seg_out, seg_stats), count));
        require(require(device.submit(std::move(seg_cmd))).wait());
        const auto seg_vals = require(seg_out.download());
        const auto seg_counts = require(seg_stats.download());
        std::uint64_t intervals_rr = 0, intervals_plain = 0;
        unsigned rr_zeros = 0;
        for (unsigned i = 0; i < count; ++i) {
            check(seg_counts[i * 2][2] == 0 && seg_counts[i * 2 + 1][2] == 0, "event-free roulette numerical failure");
            check(seg_counts[i * 2][0] == 0 && seg_counts[i * 2 + 1][0] == 0,
                  "cell-exit roulette fixture must use zero stochastic queries");
            intervals_rr += seg_counts[i * 2][1];
            intervals_plain += seg_counts[i * 2 + 1][1];
            if (seg_vals[i * 2][0] == 0.f) ++rr_zeros;
        }
        check(rr_zeros > count / 2 && rr_zeros < count,
              "event-free opaque cells must terminate early via cell-exit roulette");
        check(intervals_rr * 4 < intervals_plain * 3,
              "event-free cell-exit roulette must substantially cut traversed intervals");
        for (unsigned c = 0; c < 3; ++c) {
            const double expected = std::exp(-double(seg_sigma[c]) * 7.);
            double sum = 0., squares = 0.;
            for (unsigned i = 0; i < count; ++i) {
                near(seg_vals[i * 2 + 1][c], float(expected), float(1e-5 * expected),
                     "disabling roulette must preserve analytic attenuation across cells");
                const double v = seg_vals[i * 2][c];
                sum += v;
                squares += v * v;
            }
            const double mean = sum / count, variance = std::max(0., squares / count - mean * mean);
            check(std::abs(mean - expected) < 6 * std::sqrt(variance / count) + 1e-5 * expected,
                  "event-free cell-exit roulette must preserve unbiased transmittance");
        }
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
    const auto diagonal = std::hypot(double(extent[0]) * 2, extent[1], extent[2]);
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
            using namespace sowilo::dsl;
            const auto id = dispatch_id().x, seed = sampling::pcg_hash(id + 34819u);
            {
                Var<std::uint32_t> invalid = 0u;
                volume::QueryStatistics queries;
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
                    runes::dsl::make_uint3(queries.extinction_queries.load(), queries.intervals.load(),
                                    invalid.load() + cast<unsigned>(maximum_component(abs(value - plain)) > 0.f)));
            }
        };
        if (kernel.build_error()) {
            std::cout << stage << " recording failed: " << kernel.build_error()->describe() << std::endl;
            throw std::runtime_error(kernel.build_error()->describe());
        }
        std::cout << stage << " compiling IR_nodes=" << sowilo::test::executable(kernel).nodes.size() << std::endl;
        const auto compile_started = std::chrono::steady_clock::now();
        const auto pipeline = require(device.compile(kernel));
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
        using namespace sowilo::dsl;
        const auto id = dispatch_id().x;
        Var<std::uint32_t> state = sampling::pcg_hash(id);
        const auto u = sowilo::dsl::random(state), v = sowilo::dsl::random(state);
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
        using namespace sowilo::dsl;
        const auto id = dispatch_id().x;
        Var<std::uint32_t> state = sampling::pcg_hash(id);
        volume::PhaseMixture mixture(volumes, Float3{float3{0, 0, 1}});
        const auto component = sowilo::dsl::random(state), u = sowilo::dsl::random(state), v = sowilo::dsl::random(state);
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
    constexpr unsigned cases = 5;
    auto output = device.create_buffer<std::uint32_t>(64 * cases);
    std::cout << "majorant fixture-ready" << std::endl;
    // Host selection records each original row in exactly one three-case group.
    // Each case keeps its independent status reset; no state crosses groups.
    for (unsigned group = 0; group < 2u; ++group) {
        std::cout << "majorant group=" << group << " rows=" << group * 3u << ".." << group * 3u + 2u << " recording"
                  << std::endl;
        Kernel1D kernel = [=](BufferWrite<std::uint32_t> out) {
            using namespace sowilo::dsl;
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
        };
        if (kernel.build_error()) {
            std::cout << "majorant group=" << group << " recording failed: " << kernel.build_error()->describe()
                      << std::endl;
            throw std::runtime_error(kernel.build_error()->describe());
        }
        std::cout << "majorant group=" << group
                  << " compiling IR_nodes=" << sowilo::test::executable(kernel).nodes.size() << std::endl;
        const auto started = std::chrono::steady_clock::now();
        const auto pipeline = require(device.compile(kernel));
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
        const auto reason = NumericalFailure::VolumeExtinctionBounds;
        for (unsigned i = 0; i < 64; ++i)
            failed += errors[i * cases + estimator] == (volume_failure_flag | failure_bit(reason));
        check(failed > 60, "tracking bound failure lost its classification, case " + std::to_string(estimator));
    }
    std::cout << "majorant classification-complete" << std::endl;
    host.camera = {{2, 2, 1}, {2, 2, 6}, {0, 1, 0}, .01f};
    RenderSettings settings{.seed = 42, .depth = 0};
    std::cout << "majorant production geometry-upload-start" << std::endl;
    const auto geometry = upload_scene(device, host);
    std::cout << "majorant production geometry-upload-complete" << std::endl;
    std::cout << "majorant production resources-start" << std::endl;
    const auto resources = prepare_render_resources(device, host, settings);
    std::cout << "majorant production resources-complete" << std::endl;
    check(bool(resources.volumes.runtime), "renderer resources must use compact volume tables");
    static_assert(!test_has_legacy_volume_descriptors<VolumeResources>,
                  "renderer resources retained legacy volume descriptors");
    std::cout << "majorant production constructor-start" << std::endl;
    PathRenderer invalid_render(device, geometry, resources, 1, 1, settings);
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
    auto output = device.create_buffer<float3>(4);
    auto errors = device.create_buffer<std::uint32_t>(8);
    Kernel1D kernel = [=](BufferWrite<float3> out, BufferWrite<std::uint32_t> status) {
        using namespace sowilo::dsl;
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
        // Traversal rounds grid bounds outwards, even for uniform density.
        // Exercise exact zero and subnormal residuals directly at the estimator.
        for (bool exact : {true, false}) {
            Var<std::uint32_t> invalid = 0u;
            volume::Interval interval{{Float{1.f}}};
            if (exact) {
                const Float3 extinction = float3{.1f, .25f, 0.f};
                interval.heterogeneous_extinction_minimum = extinction;
                interval.heterogeneous_extinction_bound = extinction;
                interval.heterogeneous_extinction_control = extinction;
            } else {
                interval.heterogeneous_extinction_bound = Float3{bitcast<float>(UInt{1u})};
            }
            const auto ratio =
                volume::tracking_segment(interval, TransmittanceKind::Ratio, volume::ResidualControl::Paper, invalid);
            const auto rrt = volume::tracking_segment(interval, TransmittanceKind::ResidualRatio,
                                                      volume::ResidualControl::Paper, invalid);
            const auto scaled = volume::tracking_segment(interval, TransmittanceKind::ResidualRatio,
                                                         volume::ResidualControl::Paper, invalid, 2.f);
            out.write(index, make_float3(ratio.candidate_rate.load(), rrt.candidate_rate.load(),
                                         scaled.candidate_rate.load()));
            status.write(index++, invalid.load());
        }
        Var<std::uint32_t> invalid = 0u;
        volume::check_interval(Float{1.f}, Float{1.f}, invalid);
        status.write(4u, invalid.load());
        // Accumulating a later arithmetic failure must preserve the first cause.
        const Float3 infinite = float3{std::numeric_limits<float>::infinity(), 0, 0};
        volume::check_tracking_weight(infinite, invalid);
        status.write(5u, invalid.load());
        invalid.store(0u);
        volume::check_extinction(infinite, Float3{float3{}}, Float3{float3{1, 1, 1}}, invalid);
        status.write(6u, invalid.load());
        invalid.store(0u);
        volume::check_tracking_rate(Float{-1.f}, invalid);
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
    check(values[2][0] == .25f && values[2][1] == 0.f && values[2][2] == 0.f,
          "equal nonzero bounds must keep the residual rate zero even when scaled");
    check(values[3][0] == std::numeric_limits<float>::min(), "subnormal ratio rate must round up to a normal float");
    check(values[3][1] == std::numeric_limits<float>::min() && values[3][2] > values[3][1],
          "subnormal residual rate must round up to a normal float before scaling");
    const auto codes = require(errors.download());
    const std::array expected{0u,
                              0u,
                              0u,
                              0u,
                              volume_failure_flag | failure_bit(NumericalFailure::VolumeInterval),
                              volume_failure_flag | failure_bit(NumericalFailure::VolumeInterval) |
                                  failure_bit(NumericalFailure::VolumeWeightNonFinite),
                              volume_failure_flag | failure_bit(NumericalFailure::VolumeExtinctionNonFinite),
                              volume_failure_flag | failure_bit(NumericalFailure::VolumeProposal)};
    for (unsigned i = 0; i < expected.size(); ++i)
        check(codes[i] == (numerical_checks ? expected[i] : 0u),
              "tracking diagnostic classification " + std::to_string(i));
    const auto message = numerical_failure_description(expected[5]);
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
    ReferenceVolume region;
    region.grid = true;
    region.bounds = {{0, 0, 0}, {2, 2, 2}};
    region.sigma_a = {1, 1, 1};
    region.control_bounds = region.bounds;
    region.majorants = require(device.create_buffer<uint4>(nodes));
    region.residual_control = require(device.create_buffer<float3>(std::vector<float3>(nodes.size())));
    const ReferenceVolumes volumes{.regions = {region}};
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
        using namespace sowilo::dsl;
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
        using namespace sowilo::dsl;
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
    const auto reference = make_scene_light_set(HostScene{}, environment);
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
        const auto lights = make_scene_light_set(host, environment);
        check(test_volume_region_count(test_upload_volumes(device, host.media, host.volumes)) == 0,
              "inactive region produced transport resources");
        near(lights.scene_lower[0], reference.scene_lower[0], 0, "inactive volume changed light bounds");
        near(lights.scene_upper[2], reference.scene_upper[2], 0, "inactive volume changed light bounds");
        check(lights.lights.back().power == reference.lights.back().power, "inactive volume changed light selection");
    }
}
void upload_contract(Device &device) {
    VolumeResources handle;
    check(handle.empty() && !handle.emissive() && !handle.scattering(), "default handle capabilities");
    {
        auto source = slab();
        source.media[0].emission = {1.f, 2.f, 3.f};
        handle = test_upload_volumes(device, source.media, source.volumes);
    }
    const auto original_owner = handle.runtime;
    auto copy = handle;
    auto moved = std::move(handle);
    check(handle.empty() && !handle.emissive() && !handle.scattering(), "moved handle capabilities");
    check(copy.runtime == original_owner && moved.runtime == original_owner &&
              copy.emissive() == original_owner->emissive && moved.scattering() == original_owner->scattering,
          "capabilities must follow the immutable resource owner");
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
    near(local[0], 1, 1e-6f, "uploaded region x transform");
    near(local[1], 1, 1e-6f, "uploaded region y transform");
    near(local[2], 2, 1e-6f, "uploaded region z transform");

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
    const auto lights = make_scene_light_set(host, {});
    check(lights.scene_lower[0] == -1 && lights.scene_upper[2] == 1, "missing grid no longer skipped in light bounds");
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
    host.volumes[0].bounds.max[0] = host.volumes[0].bounds.min[0];
    rejects("positive extent");
}
void same_film(const Film &a, const Film &b, const std::string &message) {
    check(a.width() == b.width() && a.height() == b.height() && a.samples_per_pixel() == b.samples_per_pixel(),
          message + " shape/sample count");
    for (std::size_t i = 0; i < a.sums().size(); ++i) {
        const auto x = a.sums()[i], y = b.sums()[i];
        check(x[0] == y[0] && x[1] == y[1] && x[2] == y[2], message + " leading sum");
        const auto rx = a.residual(i), ry = b.residual(i);
        check(rx[0] == ry[0] && rx[1] == ry[1] && rx[2] == ry[2], message + " compensation");
        const auto ax = a.average(i), ay = b.average(i);
        check(ax[0] == ay[0] && ax[1] == ay[1] && ax[2] == ay[2], message + " resolved average");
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
    RenderSettings settings{.seed = 42, .depth = 0};
    auto geometry = upload_scene(device, host);
    check(!geometry.accel.valid(), "pure volume scene built an acceleration structure");
    auto resources = prepare_render_resources(device, host, settings);
    check(bool(resources.volumes.runtime), "renderer resources must use compact volume tables");
    static_assert(!test_has_legacy_volume_descriptors<VolumeResources>,
                  "renderer resources retained legacy volume descriptors");
    PathRenderer full(device, geometry, resources, 2, 2, settings);
    (void)full.render_batch(4);
    auto film = full.film();
    sowilo::test::snapshot_film("volume-render", film);
    const auto average = mean(film);
    near(average[0], std::exp(-.4f), 1e-5f, "pure absorption camera outside");
    near(average[1], std::exp(-.6f), 1e-5f, "pure absorption RGB green");
    PathRenderer split(device, geometry, resources, 2, 2, settings, {}, {2, 2, 1});
    (void)split.render_batch(1);
    (void)split.render_batch(3);
    const auto split_film = split.film_view().download();
    same_film(film, split_film, "volume batching/Film download changed samples");
    host.camera.position = {0, 0, 1};
    host.camera.target = {0, 0, 2};
    resources = prepare_render_resources(device, host, settings);
    check(bool(resources.volumes.runtime), "renderer resources must use compact volume tables");
    static_assert(!test_has_legacy_volume_descriptors<VolumeResources>,
                  "renderer resources retained legacy volume descriptors");
    PathRenderer inside(device, geometry, resources, 1, 1, settings);
    (void)inside.render_batch(1);
    near(mean(inside.film())[0], std::exp(-.2f), 1e-5f, "camera inside volume");
    host.volumes[0].object_to_world(2, 2) = 2.f;
    resources = prepare_render_resources(device, host, settings);
    check(bool(resources.volumes.runtime), "renderer resources must use compact volume tables");
    static_assert(!test_has_legacy_volume_descriptors<VolumeResources>,
                  "renderer resources retained legacy volume descriptors");
    PathRenderer scaled(device, geometry, resources, 1, 1, settings);
    (void)scaled.render_batch(1);
    near(mean(scaled.film())[0], std::exp(-.6f), 1e-5f, "nonuniform volume scale uses world metres");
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
    static_assert(!test_has_legacy_volume_descriptors<VolumeResources>,
                  "renderer resources retained legacy volume descriptors");
    PathRenderer furnace(device, geometry, resources, 4, 4, settings);
    const auto timing = furnace.render_batch(native ? 512 : 32);
    const auto m = mean(furnace.film());
    near(m[0], 1.f, native ? .04f : .12f, "multiple scattering NEE/MIS furnace");
    std::cout << "furnace=" << m[0] << " compile_ms=" << furnace.compile_ms() << " batch_ms=" << timing.cpu_ms << '\n';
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
        static_assert(!test_has_legacy_volume_descriptors<VolumeResources>,
                      "renderer resources retained legacy volume descriptors");
        PathRenderer mixed(device, geometry, resources, 2, 2, settings);
        (void)mixed.render_batch(2);
        near(mean(mixed.film())[0], std::exp(-.2f), 1e-5f, "surface clips volume distance");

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
        static_assert(!test_has_legacy_volume_descriptors<VolumeResources>,
                      "renderer resources retained legacy volume descriptors");
        PathRenderer clear(device, geometry, resources, 4, 4, settings);
        (void)clear.render_batch(256);
        const auto reference = mean(clear.film());
        host.media.push_back({.name = "filter", .kind = MediumKind::Homogeneous, .sigma_a = {.2f, .5f, .8f}});
        host.volumes.push_back({.name = "slab", .medium_index = 0, .bounds = {{-20, -20, 1}, {20, 20, 2}}});
        resources = prepare_render_resources(device, host, settings);
        check(bool(resources.volumes.runtime), "renderer resources must use compact volume tables");
        static_assert(!test_has_legacy_volume_descriptors<VolumeResources>,
                      "renderer resources retained legacy volume descriptors");
        PathRenderer filtered(device, geometry, resources, 4, 4, settings);
        (void)filtered.render_batch(256);
        const auto actual = mean(filtered.film());
        check(reference[0] > 0, "area shadow reference is black");
        near(actual[0] / reference[0], std::exp(-.4f), .004f, "area shadow metric distance/red");
        near(actual[1] / reference[1], std::exp(-1.f), .004f, "area shadow metric distance/green");
        near(actual[2] / reference[2], std::exp(-1.6f), .004f, "area shadow metric distance/blue");
    }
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
            .seed = 7541, .depth = 0, .transmittance = estimator};
        const auto resources = prepare_render_resources(device, host, settings);
        check(bool(resources.volumes.runtime), "renderer resources must use compact volume tables");
        static_assert(!test_has_legacy_volume_descriptors<VolumeResources>,
                      "renderer resources retained legacy volume descriptors");
        PathRenderer integrator(device, geometry, resources, 32, 32, settings);
        (void)integrator.render_batch(1);
        const auto film = integrator.film();
        bool fractional = false;
        for (std::size_t i = 0; i < film.sums().size(); ++i) {
            const auto v = film.average(i);
            fractional |= v[0] > 0.f && v[0] < 1.f;
            if (estimator == TransmittanceKind::Delta) check(v[0] == 0.f || v[0] == 1.f, "primary DT must be binary");
            if (estimator == TransmittanceKind::ResidualRatio) {
                near(v[0], std::exp(-.6f), 2e-6f, "primary RRT constant interior is exact per sample");
                near(v[1], std::exp(-.9f), 2e-6f, "primary RRT RGB attenuation");
            }
        }
        if (estimator == TransmittanceKind::Ratio) check(fractional, "primary RT must use fractional weights");
        near(mean(film)[0], std::exp(-.6f), .055f, "primary absorption estimator mean");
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
    RenderSettings settings{.seed = 53, .depth = 0};
    auto geometry = upload_scene(device, host);
    auto render = [&] {
        auto resources = prepare_render_resources(device, host, settings);
        check(bool(resources.volumes.runtime), "renderer resources must use compact volume tables");
        static_assert(!test_has_legacy_volume_descriptors<VolumeResources>,
                      "renderer resources retained legacy volume descriptors");
        PathRenderer integrator(device, geometry, resources, 2, 2, settings);
        (void)integrator.render_batch(2);
        return mean(integrator.film());
    };
    auto expected = [&](Vec3 actual, float outer, float inner, const char *label) {
        near(actual[0], std::exp(-outer * .2f - inner * .5f), 3e-5f, label);
        near(actual[1], std::exp(-outer * .3f - inner * .6f), 3e-5f, label);
        near(actual[2], std::exp(-outer * .4f - inner * .7f), 3e-5f, label);
    };
    expected(render(), 2, 2, "nested mesh absorption at zero scattering depth");
    // The camera is at z=-1. The outer shell spans [0,4] and the inner [1,3].
    host.camera.clipping_range = std::array{0.f, 6.f};
    expected(render(), 2, 2, "zero near distance preserves the camera medium");
    host.camera.clipping_range = std::array{1.5f, 4.5f};
    expected(render(), 1, 2, "clipped outer medium retains the far plane across inner interfaces");
    host.camera.clipping_range = std::array{2.5f, 6.f};
    expected(render(), 1, 1.5f, "near plane inside nested medium excludes clipped absorption");
    host.camera.clipping_range = std::array{4.5f, 6.f};
    expected(render(), .5f, 0, "near plane after inner exit restores the outer medium");
    host.camera.clipping_range.reset();
    host.camera.position = {0, 0, 2};
    host.camera.medium_index = 1u;
    expected(render(), 1, 1, "camera inside inner mesh medium");
    host.camera.clipping_range = std::array{2.5f, 4.f};
    expected(render(), 0, 0, "near plane beyond both exits starts in vacuum");
    host.camera.clipping_range.reset();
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
    static_assert(!test_has_legacy_volume_descriptors<VolumeResources>,
                  "renderer resources retained legacy volume descriptors");
    auto out = device.create_buffer<float3>(3);
    auto errors = device.create_buffer<std::uint32_t>(3);
    Kernel1D shadows = [=](BufferWrite<float3> output, BufferWrite<std::uint32_t> error) {
        using namespace sowilo::dsl;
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
    host.instances[0].object_to_world = runes::identity_matrix<4>();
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
    static_assert(!test_has_legacy_volume_descriptors<VolumeResources>,
                  "renderer resources retained legacy volume descriptors");
    PathRenderer glass(device, geometry, resources, 4, 4, settings);
    (void)glass.render_batch(4096);
    const auto result = mean(glass.film());
    const float r = .04f;
    auto slab_reference = [&](float extinction) {
        const float t = std::exp(-extinction);
        // The constant environment illuminates both exits of the slab.
        return r + (1 - r) * (1 - r) * t / (1 - r * t);
    };
    near(result[0], slab_reference(.2f), .007f, "glass slab Fresnel and absorption/red");
    near(result[1], slab_reference(.3f), .007f, "glass slab Fresnel and absorption/green");
    near(result[2], slab_reference(.4f), .007f, "glass slab Fresnel and absorption/blue");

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
    near(reflected[0], std::exp(-.2f * 2.9f), 3e-5f, "total internal reflection preserves medium/red");
    near(reflected[1], std::exp(-.3f * 2.9f), 3e-5f, "total internal reflection preserves medium/green");
    near(reflected[2], std::exp(-.4f * 2.9f), 3e-5f, "total internal reflection preserves medium/blue");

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
    static_assert(!test_has_legacy_volume_descriptors<VolumeResources>,
                  "renderer resources retained legacy volume descriptors");
    PathRenderer clipped(device, geometry, resources, 4, 4, settings);
    (void)clipped.render_batch(4096);
    near(mean(clipped.film())[0], std::exp(-1.f), .006f, "mesh clips density support at the boundary");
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
        near(rgb[0], spectra[i][0], .001f * std::max(spectra[i][0], 1.f), "blackbody source scale/red");
        near(rgb[1], spectra[i][1], .001f * std::max(spectra[i][1], 1.f), "blackbody source scale/green");
        near(rgb[2], spectra[i][2], .001f * std::max(spectra[i][2], 1.f), "blackbody source scale/blue");
    }
    auto host = slab();
    host.camera = {{0, 0, -1}, {0, 0, 3}, {0, 1, 0}, .001f};
    host.media[0].sigma_a = {};
    host.media[0].sigma_s = {};
    host.media[0].emission = {.4f, .2f, .1f};
    const auto geometry = upload_scene(device, host);
    RenderSettings settings{.seed = 7, .depth = 0};
    auto render = [&] {
        const auto resources = prepare_render_resources(device, host, settings);
        check(bool(resources.volumes.runtime), "renderer resources must use compact volume tables");
        static_assert(!test_has_legacy_volume_descriptors<VolumeResources>,
                      "renderer resources retained legacy volume descriptors");
        PathRenderer integrator(device, geometry, resources, 2, 2, settings);
        (void)integrator.render_batch(2);
        return mean(integrator.film());
    };
    auto value = render();
    near(value[0], .8f, 1e-6f, "zero-extinction source red");
    near(value[1], .4f, 1e-6f, "zero-extinction source green");
    near(value[2], .2f, 1e-6f, "zero-extinction source blue");
    host.media[0].sigma_a = {1e-8f, .3f, .4f};
    value = render();
    near(value[0], .8f, 1e-6f, "emission small-extinction limit");
    near(value[1], .2f * (1.f - std::exp(-.6f)) / .3f, 1e-6f, "absorbing source green");
    near(value[2], .1f * (1.f - std::exp(-.8f)) / .4f, 1e-6f, "absorbing source blue");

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
                          .grid = std::make_shared<DensityGrid>(prepare_density_grid(handle, runes::identity_matrix<4>()))});
    host.volumes.push_back({.name = "sparse", .medium_index = 1});
    value = render();
    near(value[0], .8f, 1e-6f, "homogeneous emission survives empty heterogeneous cells");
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
    check(test_volume_region_count(independent) == 1 && independent.emissive(),
          "independent emission support was culled with density");
    const auto light_bounds = make_scene_light_set(host, {});
    check(light_bounds.scene_lower[0] > 18.f && light_bounds.scene_upper[0] >= 28.f,
          "emission support missing from scene light bounds");
    host.media[0].emission_grid.reset();
    host.media[0].density_scale = 1.f;
    host.media[0].emission = {};
    host.media[0].sigma_a = {.2f, .2f, .2f};
    host.media[0].temperature_grid = constant_grid();
    host.media[0].temperature_scale = 3000;
    host.media[0].emission_scale = 2;
    const auto thermal = test_upload_volumes(device, host.media, host.volumes);
    {
        auto output = device.create_buffer<float3>(count * 4);
        auto status = device.create_buffer<std::uint32_t>(count);
        Kernel1D kernel = [=](BufferWrite<float3> out, BufferWrite<std::uint32_t> errors) {
            using namespace sowilo::dsl;
            const auto id = dispatch_id().x;
            Var<std::uint32_t> invalid = 0u;
            const Float3 direction = float3{0, 0, 1};
            auto integrate = [&](const VolumeResources &volumes, Float3 origin, Float distance) {
                Var<runes::float3> beta = float3{1, 1, 1}, emitted = float3{};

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
        near(sums[0][0], .4f * (1 - std::exp(-1.2f)) / .6f, .015f, "source before first scattering");
        near(sums[1][0], 3.2f, .10f, "pure-emission grid integral includes interpolation halo");
        near(sums[2][0], 3.2f, .10f, "emission outside density support");
        const auto reference = blackbody_rgb(3000) * float(2 * (1 - std::exp(-1.)));
        near(sums[3][0], reference[0], .025f * reference[0], "temperature field emission/red");
        near(sums[3][1], reference[1], .025f * reference[1], "temperature field emission/green");
        near(sums[3][2], reference[2], .025f * reference[2], "temperature field emission/blue");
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
        using namespace sowilo::dsl;
        const auto id = dispatch_id().x;
        Var<std::uint32_t> invalid = 0u;
        const Float3 origin = float3{3, 3, 1}, direction = float3{0, 0, 1};
        auto evaluate = [&](const VolumeResources &volumes, unsigned side) {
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
        const auto expected = float(4. / ((double(extent[0]) + extent[1] + extent[2]) * scale));
        near(volumes.regions[0].emission_sampling_rate / expected, 1.f, 2e-6f, "scaled emission proposal rate");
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
        using namespace sowilo::dsl;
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
                const bool production = std::string_view{name} == "renders" ||
                                        std::string_view{name} == "mesh_boundaries" ||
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
