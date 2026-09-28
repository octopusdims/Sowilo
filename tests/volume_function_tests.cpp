#include "volume/functional_sampling.hpp"
#include "volume/density_grid.hpp"
#include "test_device.hpp"
#include <nanovdb/tools/CreateNanoGrid.h>
#include <array>
#include <cmath>
#include <iostream>
#include <limits>
using namespace sowilo;
using namespace runes;
using sowilo::test::require;
namespace {
void check(bool ok, const std::string &why) {
    if (!ok) throw std::runtime_error(why);
}
void near(double a, double b, double tolerance, const std::string &why) {
    check(std::isfinite(a) && std::abs(a - b) <= tolerance,
          why + ": " + std::to_string(a) + " != " + std::to_string(b));
}
void tiny_proposal_test(Device &device) {
    constexpr unsigned count = 256;
    auto output = device.create_buffer<float3>(count);
    Kernel1D kernel = [=](BufferWrite<float3> out) {
        using namespace sowilo::gpu;
        const auto id = dispatch_id().x;
        UInt state = sampling::pcg_hash(id + 71u), invalid = 0u;
        volume::ControlPolynomial control;
        control.c[0] = float3{4, 4, 4};
        const volume::TransmittancePiece piece{Float{0.f}, Float{1.f}, Float3{float3{4e-38f, 4e-38f, 4e-38f}},
                                               Float3{float3{4, 4, 4}}, control};
        volume::DistanceReservoir reservoir;
        reservoir.observe_scattering(
            piece, Float3{float3{1, 1, 1}}, state, invalid, [](F) { return Float3{float3{1, 1, 1}}; },
            volume::UnitFluence{}, 1);
        out.write(id, make_float3(cast<float>(invalid), reservoir.mass / 4e-38f, reservoir.distance));
    };
    const auto pipeline = require(device.compile(kernel));
    CommandEncoder commands;
    require(commands.dispatch(pipeline(output), count));
    require(require(device.submit(std::move(commands))).wait());
    unsigned positive = 0;
    for (const auto value : require(output.download())) {
        check(value[0] == 0, "tiny absolute transmittance must not invalidate a normalized distance proposal");
        check(std::isfinite(value[1]) && value[1] >= 0,
              "tiny proposal contribution must remain finite and nonnegative");
        if (value[1] > 0) {
            ++positive;
            near(value[1], 3 * (1 - std::exp(-4.)) / 4, .001, "proposal must retain absolute scattering mass");
            check(value[2] >= 0 && value[2] < 1, "proposal distance must remain in the piece");
        }
    }
    check(positive > count / 2, "tiny proposals must retain representable contributions");
    std::cout << "tiny transmittance proposal passed\n";
}
void sampling_test(Device &device, unsigned count, bool grid, bool emission_only, bool emit = true,
                   FunctionalSamplingSettings settings = {}, VolumeControlSettings controls = {}) {
    Medium medium{.name = "test",
                  .kind = grid ? MediumKind::Grid : MediumKind::Homogeneous,
                  .sigma_a = {.12f, .24f, .36f},
                  .sigma_s = {.18f, .16f, .14f},
                  .emission = {.4f, .2f, .1f}};
    if (emission_only) {
        medium.sigma_a = {};
        medium.sigma_s = {};
    }
    if (!emit) medium.emission = {};
    if (grid) {
        nanovdb::tools::build::FloatGrid source(0.f);
        auto access = source.getAccessor();
        for (int x = 0; x < 8; ++x)
            for (int y = 0; y < 8; ++y)
                for (int z = 0; z < 8; ++z) access.setValue({x, y, z}, .2f + .2f * x);
        auto handle = nanovdb::tools::createNanoGrid(source, nanovdb::tools::StatsMode::Disable);
        auto density = std::make_shared<DensityGrid>(prepare_density_grid(handle, {}));
        // One loose cell forces both positive and negative residuals.
        density->hierarchy.majorants.resize(1);
        density->hierarchy.majorants[0].children = 0;
        density->hierarchy.majorants[0].average = .9f;
        medium.grid = density;
    }
    const std::array media{medium};
    const std::array regions{Volume{.name = "slab", .medium_index = 0, .bounds = {{0, 0, 0}, {7, 7, 7}}}};
    const auto volumes = upload_volumes(device, media, regions, nullptr, controls);
    constexpr unsigned fields = 7;
    auto output = device.create_buffer<float3>(count * fields);
    auto errors = device.create_buffer<std::uint32_t>(count);
    std::vector<float3> proposal, guide;
    for (auto mode : {TransmittanceKind::ResidualRatio, TransmittanceKind::Ratio, TransmittanceKind::Delta}) {
        Kernel1D kernel = [=](BufferWrite<float3> out, BufferWrite<std::uint32_t> status) {
            using namespace sowilo::gpu;
            const auto id = dispatch_id().x;
            UInt invalid = 0u;
            Float3 beta = float3{1, 1, 1};
            const auto result = volume::sample_functional(
                volumes, Float3{float3{-2, 3, 3}}, Float3{float3{1, 0, 0}}, Float{9.f}, beta,
                sampling::pcg_hash(id + 5297u), invalid, UInt{0u}, mode, Bool{true}, [](F t) { return 1.f + .25f * t; },
                Float3{float3{.01f, .5f, 1.f}}, settings);
            Float3 escape = float3{}, scatter = float3{};
            if_else(result.collision.scattered, [&] { scatter = beta; }, [&] { escape = beta; });
            out.write(id * fields, escape);
            out.write(id * fields + 1u, scatter);
            out.write(id * fields + 2u, result.emission);
            out.write(id * fields + 3u, make_float3(result.collision.distance, result.joint_distance_denominator,
                                                    result.escape_probability));
            // Independent functional evaluation must match endpoint tracking for
            // the same realization, including overlapping analytic attenuation.
            volume::Walker walker(volumes, Float3{float3{-2, 3, 3}}, Float3{float3{1, 0, 0}}, Float{9.f});
            const auto seed = sampling::pcg_hash(id + 1309u);
            const auto values =
                volume::evaluate_function(walker, Float{9.f}, seed, invalid, mode, Float{2.1f}, Float{9.f});
            const auto terminal = volume::transmittance(volumes, Float3{float3{-2, 3, 3}}, Float3{float3{1, 0, 0}},
                                                        Float{9.f}, seed, invalid, UInt{0u}, mode, {.roulette = false});
            out.write(id * fields + 4u, values.second - terminal);
            const auto prefix = volume::transmittance(volumes, Float3{float3{-2, 3, 3}}, Float3{float3{1, 0, 0}},
                                                      Float{2.1f}, seed, invalid, UInt{0u}, mode, {.roulette = false});
            out.write(id * fields + 5u, values.first - prefix);
            out.write(id * fields + 6u, result.guide_factor);
            status.write(id, invalid);
        };
        const auto pipeline = require(device.compile(kernel));
        CommandEncoder commands;
        require(commands.dispatch(pipeline(output, errors), count));
        require(require(device.submit(std::move(commands))).wait());
        const auto pixels = require(output.download());
        const auto flags = require(errors.download());
        std::array<std::array<double, 3>, 3> sums{}, squares{};
        if (proposal.empty()) {
            proposal.resize(count);
            guide.resize(count);
        }
        for (unsigned i = 0; i < count; ++i) {
            check(flags[i] == 0, "functional sampling numerical failure at " + std::to_string(i));
            for (unsigned c = 0; c < 3; ++c) {
                near(pixels[i * fields + 4][c], 0, 5e-6, "functional endpoint agrees with canonical tracking");
                near(pixels[i * fields + 5][c], 0, 5e-6, "functional interior agrees with canonical tracking");
                if (mode == TransmittanceKind::ResidualRatio) {
                    proposal[i][c] = pixels[i * fields + 3][c];
                    guide[i][c] = pixels[i * fields + 6][c];
                } else {
                    near(pixels[i * fields + 3][c], proposal[i][c], 0,
                         "all modes must use exactly the same distance PDF/sample");
                    near(pixels[i * fields + 6][c], guide[i][c], 0,
                         "guide spectral propagation must be estimator independent");
                }
                for (unsigned f = 0; f < 3; ++f) {
                    const auto value = pixels[i * fields + f][c];
                    check(std::isfinite(value) && value >= 0, "invalid contribution");
                    sums[f][c] += value;
                    squares[f][c] += double(value) * value;
                }
            }
        }
        for (unsigned c = 0; c < 3; ++c) {
            const double extinction = emission_only ? 0 : std::array{.3, .4, .5}[c], optical = grid ? 6.4 : 7.;
            const double tr = std::exp(-extinction * optical),
                         integral = extinction > 0 ? (1 - tr) / extinction : optical;
            const std::array expected{tr, (emission_only ? 0 : std::array{.18, .16, .14}[c]) * integral,
                                      (emit ? std::array{.4, .2, .1}[c] : 0) * integral};
            for (unsigned f = 0; f < 3; ++f) {
                const auto mean = sums[f][c] / count, variance = std::max(0., squares[f][c] / count - mean * mean);
                near(mean, expected[f], 6 * std::sqrt(variance / count) + 2e-4,
                     "analytic mean mode=" + std::string(transmittance_name(mode)) + " field=" + std::to_string(f));
            }
        }
        std::cout << "functional grid=" << grid << " source_only=" << emission_only << " emit=" << emit
                  << " mode=" << transmittance_name(mode) << " samples=" << count << " passed\n";
    }
}
void phase_position_test(Device &device, unsigned count, bool functional) {
    nanovdb::tools::build::FloatGrid source(0.f);
    auto access = source.getAccessor();
    for (int x = 0; x < 8; ++x)
        for (int y = 0; y < 8; ++y)
            for (int z = 0; z < 8; ++z) access.setValue({x, y, z}, 1.f);
    auto handle = nanovdb::tools::createNanoGrid(source, nanovdb::tools::StatsMode::Disable);
    auto density = std::make_shared<DensityGrid>(prepare_density_grid(handle, {}));
    density->hierarchy.majorants.resize(1);
    density->hierarchy.majorants[0].children = 0;
    density->hierarchy.majorants[0].average = .9f;
    const std::array media{
        Medium{.name = "thin translated slab", .kind = MediumKind::Grid, .sigma_s = {333, 333, 333}, .grid = density}};
    Volume region{.medium_index = 0};
    region.object_to_world(0, 0) = .001f;
    region.object_to_world(0, 3) = 2048.f;
    const std::array regions{region};
    const auto volumes = upload_volumes(device, media, regions);
    auto output = device.create_buffer<uint2>(count);
    Kernel1D kernel = [=](BufferWrite<uint2> out) {
        using namespace sowilo::gpu;
        const auto id = dispatch_id().x;
        UInt invalid = 0u, witness = 0u;
        const Float3 origin = float3{2048.f - .002f, 3, 3}, direction = float3{1, 0, 0};
        Float3 beta = float3{1, 1, 1};
        const auto collision = functional ? volume::sample_functional(volumes, origin, direction, Float{.02f}, beta,
                                                                      sampling::pcg_hash(id + 389u), invalid)
                                                .collision
                                          : volume::sample(volumes, origin, direction, Float{.02f}, beta,
                                                           sampling::pcg_hash(id + 389u), invalid);
        if_(collision.scattered, [&] {
            volume::PhaseMixture phase(volumes, volume::RayPoint{origin, direction, collision.distance, Float{.02f}});
            const auto pdf = phase.evaluate(direction, direction).pdf;
            if_((maximum_component(beta) > 0.f) & !has_measure(pdf, PdfMeasure::SolidAngle), [&] { invalid = 4u; });
            volume::Walker event(volumes, origin, direction, Float{.02f});
            if_(maximum_component(
                    abs(phase.scattering_coefficient() - event.coefficients(collision.distance).scattering)) > 0.f,
                [&] { invalid = 4u; });
        });
        const auto t = .02f * (cast<float>(id) + .5f) / float(count);
        volume::PhaseMixture probe(volumes, origin + scale(direction, t));
        volume::Walker ray(volumes, origin, direction, Float{.02f});
        const auto local = ray.coefficients(t).scattering;
        if_((maximum_component(local) > 0.f) & (maximum_component(probe.scattering_coefficient()) == 0.f),
            [&] { witness = 1u; });
        out.write(id, make_uint2(invalid, witness));
    };
    const auto pipeline = require(device.compile(kernel));
    CommandEncoder commands;
    require(commands.dispatch(pipeline(output), count));
    require(require(device.submit(std::move(commands))).wait());
    unsigned witnesses = 0;
    for (const auto value : require(output.download())) {
        check(value[0] == 0, "positive distance weight with an empty phase distribution");
        witnesses += value[1];
    }
    check(witnesses > 0, "translated fixture did not expose local/world coordinate rounding disagreement");
    std::cout << "phase position consistency functional=" << functional << " witnesses=" << witnesses << '\n';
}
void trilinear_integral_test(Device &device, bool tiny = false) {
    const float density_unit = tiny ? 1e-20f : 1.f, world_unit = tiny ? 1e-20f : 1.f;
    auto density = [](Vec3 p) { return 1. + .05 * p.x + .1 * p.y + .02 * p.z + .03 * p.x * p.y * p.z; };
    nanovdb::tools::build::FloatGrid source(0.f);
    auto accessor = source.getAccessor();
    for (int x = 0; x < 8; ++x)
        for (int y = 0; y < 8; ++y)
            for (int z = 0; z < 8; ++z)
                accessor.setValue({x, y, z}, density_unit * float(density({float(x), float(y), float(z)})));
    auto handle = nanovdb::tools::createNanoGrid(source, nanovdb::tools::StatsMode::Disable);
    auto grid = std::make_shared<DensityGrid>(prepare_density_grid(handle, {}));
    const std::array media{Medium{.kind = MediumKind::Grid,
                                  .sigma_a = Vec3{.1f, .2f, .3f} / world_unit,
                                  .density_scale = 1.f / density_unit,
                                  .grid = grid},
                           Medium{.kind = MediumKind::Homogeneous, .sigma_a = Vec3{.01f, .02f, .03f} / world_unit}};
    Volume transformed{.medium_index = 0};
    transformed.object_to_world(0, 0) = 2.f;
    transformed.object_to_world(0, 1) = .3f;
    transformed.object_to_world(1, 1) = .5f;
    transformed.object_to_world(2, 2) = 1.5f;
    transformed.object_to_world(0, 3) = 7.f;
    for (unsigned row = 0; row < 3; ++row)
        for (unsigned column = 0; column < 4; ++column) transformed.object_to_world(row, column) *= world_unit;
    const std::array regions{transformed, transformed,
                             Volume{.medium_index = 1, .bounds = {{-20, -20, -20}, {20, 20, 20}}}};
    const Vec3 local_origin{1.5f, 1.6f, 1.7f}, local_direction = normalize(Vec3{.7f, .5f, .4f});
    constexpr float local_length = 1.8f;
    const auto world_delta = transform_vector(transformed.object_to_world, local_direction);
    const auto world_origin = transform_point(transformed.object_to_world, local_origin);
    const auto world_direction = normalize(world_delta);
    const float limit = local_length * length(world_delta);
    // Simpson integrates the cubic restriction of the trilinear field exactly.
    const double integral =
        limit *
        (density(local_origin) + 4 * density(local_origin + local_direction * (local_length * .5f)) +
         density(local_origin + local_direction * local_length)) /
        6.;
    for (auto kind : {VolumeControlKind::TrilinearContinuous, VolumeControlKind::TrilinearDiscontinuous}) {
        const auto volumes = upload_volumes(device, media, regions, nullptr, {kind, 4});
        auto output = device.create_buffer<float3>(1024);
        auto errors = device.create_buffer<std::uint32_t>(1024);
        Kernel1D kernel = [=](BufferWrite<float3> out, BufferWrite<std::uint32_t> status) {
            using namespace sowilo::gpu;
            const auto id = dispatch_id().x;
            UInt invalid = 0u;
            out.write(id,
                      volume::transmittance(volumes, Float3{to_runes(world_origin)}, Float3{to_runes(world_direction)},
                                            Float{limit}, sampling::pcg_hash(id + 671u), invalid, UInt{0u},
                                            TransmittanceKind::ResidualRatio, {.roulette = false}));
            status.write(id, invalid);
        };
        const auto pipeline = require(device.compile(kernel));
        CommandEncoder commands;
        require(commands.dispatch(pipeline(output, errors), 1024));
        require(require(device.submit(std::move(commands))).wait());
        for (auto code : require(errors.download())) check(code == 0, "trilinear residual bound violated");
        for (const auto value : require(output.download()))
            for (unsigned c = 0; c < 3; ++c)
                near(value[c], std::exp(-double(c + 1) * (.2 * integral + .01 * limit) / world_unit), 3e-6,
                     "trilinear exact integral with transformed overlap");
    }
    std::cout << "trilinear cubic integration and transformed overlap passed\n";
}
void homogeneous_source_test(Device &device, unsigned count) {
    nanovdb::tools::build::FloatGrid source(0.f);
    auto accessor = source.getAccessor();
    for (int x = 0; x < 8; ++x)
        for (int y = 0; y < 8; ++y)
            for (int z = 0; z < 8; ++z) accessor.setValue({x, y, z}, .2f + .2f * x);
    auto handle = nanovdb::tools::createNanoGrid(source, nanovdb::tools::StatsMode::Disable);
    auto grid = std::make_shared<DensityGrid>(prepare_density_grid(handle, {}));
    const std::array media{Medium{.kind = MediumKind::Grid, .sigma_a = {.1f, .2f, .3f}, .grid = grid},
                           Medium{.kind = MediumKind::Homogeneous, .emission = {.4f, .2f, .1f}}};
    const std::array regions{Volume{.medium_index = 0}, Volume{.medium_index = 1, .bounds = {{0, 0, 0}, {7, 7, 7}}}};
    const auto volumes = upload_volumes(device, media, regions, nullptr, {VolumeControlKind::TrilinearContinuous, 4});
    auto output = device.create_buffer<float3>(count);
    auto flags = device.create_buffer<std::uint32_t>(count);
    Kernel1D kernel = [=](BufferWrite<float3> out, BufferWrite<std::uint32_t> errors) {
        using namespace sowilo::gpu;
        const auto id = dispatch_id().x;
        UInt invalid = 0u;
        Float3 beta = float3{1, 1, 1};
        const auto result = volume::sample_functional(volumes, Float3{float3{-2, 3, 3}}, Float3{float3{1, 0, 0}},
                                                      Float{0x1.fffffep127f}, beta, sampling::pcg_hash(id + 313u),
                                                      invalid, UInt{0u}, TransmittanceKind::ResidualRatio, Bool{false});
        volume::ControlPolynomial control;
        for (bool varying : {false, true}) {
            control.varying = varying;
            control.length = 0x1.fffffep127f;
            const volume::TransmittancePiece empty{Float{0.f}, Float{0x1.fffffep127f}, Float3{float3{2, 2, 2}},
                                                   Float3{float3{}}, control};
            UInt source_state = 13u;
            const auto value = empty.source_integral(Float3{float3{}}, source_state);
            if_(!finite3(value) | (maximum_component(value) != 0.f), [&] { invalid = 2u; });
        }
        out.write(id, result.emission);
        errors.write(id, invalid);
    };
    const auto pipeline = require(device.compile(kernel));
    CommandEncoder commands;
    require(commands.dispatch(pipeline(output, flags), count));
    require(require(device.submit(std::move(commands))).wait());
    for (auto v : require(flags.download())) check(v == 0, "polynomial homogeneous-source numerical failure");
    const auto values = require(output.download());
    for (unsigned c = 0; c < 3; ++c) {
        double expected = 0., sum = 0., squares = 0.;
        constexpr unsigned steps = 65536;
        for (unsigned i = 0; i < steps; ++i) {
            const double x = 7. * (i + .5) / steps;
            expected += std::exp(-(.1 * (c + 1)) * (.1 + .2 * x + .1 * x * x)) * 7. / steps;
        }
        expected *= std::array{.4, .2, .1}[c];
        for (auto v : values) {
            sum += v[c];
            squares += double(v[c]) * v[c];
        }
        const double mean = sum / count, variance = squares / count - mean * mean;
        near(mean, expected, 6 * std::sqrt(variance / count) + 2e-5, "homogeneous emission under varying control");
    }
    std::cout << "homogeneous source under trilinear attenuation passed\n";
}
void estimator_guided_sampling_test(Device &device, unsigned count) {
    nanovdb::tools::build::FloatGrid source(0.f);
    auto access = source.getAccessor();
    for (int x = 0; x < 8; ++x)
        for (int y = 0; y < 8; ++y)
            for (int z = 0; z < 8; ++z) access.setValue({x, y, z}, .2f + .2f * x);
    auto handle = nanovdb::tools::createNanoGrid(source, nanovdb::tools::StatsMode::Disable);
    auto density = std::make_shared<DensityGrid>(prepare_density_grid(handle, {}));
    const std::array media{Medium{.kind = MediumKind::Grid,
                                  .sigma_a = {.12f, .24f, .36f},
                                  .sigma_s = {.18f, .16f, .14f},
                                  .grid = density,
                                  .emission = {.4f, .2f, .1f}}};
    const std::array regions{Volume{.medium_index = 0, .bounds = {{0, 0, 0}, {7, 7, 7}}}};
    const auto volumes = upload_volumes(device, media, regions);
    constexpr unsigned fields = 3;
    for (const auto estimator : {TransmittanceKind::PowerSeriesCmf, TransmittanceKind::PowerSeriesCmfMajorant,
                                 TransmittanceKind::UnbiasedRayMarching})
        for (const auto guide : {FunctionalGuideKind::Estimator, FunctionalGuideKind::Rrt}) {
            unsigned capacity = 1;
            auto output = device.create_buffer<float3>(count * fields);
            auto errors = device.create_buffer<std::uint32_t>(count);
            for (;;) {
                auto samples = device.create_buffer<float3>(count * capacity);
                auto means = device.create_buffer<float3>(count * capacity);
                auto required = device.create_buffer<std::uint32_t>(count);
                Kernel1D kernel = [=](BufferWrite<float3> out, BufferWrite<std::uint32_t> status,
                                      BufferReadWrite<float3> tuples, BufferReadWrite<float3> symmetric,
                                      BufferReadWrite<std::uint32_t> needed) {
                    using namespace sowilo::gpu;
                    const auto id = dispatch_id().x;
                    needed.write(id, 0u);
                    volume::UrmWorkspace workspace{tuples, symmetric, needed, id, capacity};
                    const auto method = estimator == TransmittanceKind::UnbiasedRayMarching
                                            ? volume::TransmittanceMethod{workspace}
                                            : volume::TransmittanceMethod{estimator};
                    UInt invalid = 0u;
                    Float3 beta = float3{1, 1, 1};
                    const auto result = volume::sample_functional(
                        volumes, Float3{float3{-2, 3, 3}}, Float3{float3{1, 0, 0}}, Float{9.f}, beta,
                        sampling::pcg_hash(id + 1531u), invalid, UInt{0u}, method, Bool{true}, volume::UnitFluence{},
                        Float3{float3{1, 1, 1}}, FunctionalSamplingSettings{1, 2, guide});
                    Float3 escape = float3{}, scatter = float3{};
                    if_else(result.collision.scattered, [&] { scatter = beta; }, [&] { escape = beta; });
                    out.write(id * fields, escape);
                    out.write(id * fields + 1u, scatter);
                    out.write(id * fields + 2u, result.emission);
                    status.write(id, invalid);
                };
                const auto pipeline = require(device.compile(kernel));
                CommandEncoder commands;
                require(commands.dispatch(pipeline(output, errors, samples, means, required), count));
                require(require(device.submit(std::move(commands))).wait());
                unsigned next = capacity;
                for (const auto value : require(required.download())) next = std::max(next, value);
                if (next == capacity) break;
                capacity = next;
            }
            const auto values = require(output.download());
            const auto flags = require(errors.download());
            std::array<std::array<double, 3>, fields> sums{}, squares{};
            for (unsigned i = 0; i < count; ++i) {
                check(flags[i] == 0, "estimator-guided functional numerical failure");
                for (unsigned f = 0; f < fields; ++f)
                    for (unsigned c = 0; c < 3; ++c) {
                        const auto value = values[i * fields + f][c];
                        check(std::isfinite(value), "nonfinite estimator-guided contribution");
                        sums[f][c] += value;
                        squares[f][c] += double(value) * value;
                    }
            }
            for (unsigned c = 0; c < 3; ++c) {
                const double extinction = std::array{.3, .4, .5}[c];
                const double tr = std::exp(-extinction * 6.4);
                const double integral = (1 - tr) / extinction;
                const std::array expected{tr, std::array{.18, .16, .14}[c] * integral,
                                          std::array{.4, .2, .1}[c] * integral};
                for (unsigned f = 0; f < fields; ++f) {
                    const double mean = sums[f][c] / count;
                    const double variance = std::max(0., squares[f][c] / count - mean * mean);
                    near(mean, expected[f], 6 * std::sqrt(variance / count) + .002,
                         "estimator-guided functional analytic mean");
                }
            }
            std::cout << "estimator-guided functional estimator=" << transmittance_name(estimator)
                      << " guide=" << functional_guide_name(guide) << " samples=" << count << " passed\n";
        }
}
void functional_parameters_test(Device &device) {
    nanovdb::tools::build::FloatGrid source(0.f);
    auto access = source.getAccessor();
    for (int x = 0; x < 8; ++x)
        for (int y = 0; y < 8; ++y)
            for (int z = 0; z < 8; ++z) access.setValue({x, y, z}, .2f + .2f * x);
    const auto handle = nanovdb::tools::createNanoGrid(source, nanovdb::tools::StatsMode::Disable);
    auto grid = std::make_shared<DensityGrid>(prepare_density_grid(handle, {}));
    const std::array media{
        Medium{.kind = MediumKind::Grid, .sigma_a = {.12f, .24f, .36f}, .sigma_s = {.18f, .16f, .14f}, .grid = grid}};
    const std::array regions{Volume{.medium_index = 0}};
    const auto volumes = upload_volumes(device, media, regions);
    // Baseline, guide rate, fluence, control, then invalid callback values.
    constexpr std::array fluence_values{1.f, 1.f, 10.f, 1.f, std::numeric_limits<float>::quiet_NaN(), -1.f};
    constexpr unsigned count = 16, variants = fluence_values.size();
    auto output = device.create_buffer<float3>(count * variants);
    for (auto method : {TransmittanceKind::ResidualRatio, TransmittanceKind::PowerSeriesCmf})
        for (auto guide : {FunctionalGuideKind::Rrt, FunctionalGuideKind::Estimator}) {
            unsigned fluence_calls = 0;
            Kernel1D kernel = [=, &fluence_calls](BufferWrite<float3> out) {
                using namespace sowilo::gpu;
                const auto id = dispatch_id().x;
                for (unsigned variant = 0; variant < variants; ++variant) {
                    UInt invalid = 0u;
                    Float3 beta = float3{1, 1, 1};
                    const auto sample = volume::sample_functional(
                        volumes, Float3{float3{-2, 3, 3}}, Float3{float3{1, 0, 0}}, Float{9.f}, beta,
                        sampling::pcg_hash(id + 1531u), invalid, UInt{0u}, method, Bool{true},
                        [&](F) {
                            ++fluence_calls;
                            return Float{fluence_values[variant]};
                        },
                        Float3{float3{1, 1, 1}}, FunctionalSamplingSettings{variant == 1 ? 4u : 1u, 2, guide},
                        {.control = variant == 3 ? volume::ResidualControl::Minimum : volume::ResidualControl::Paper});
                    out.write(id * variants + variant,
                              make_float3(sample.collision.distance, extract<0>(beta), cast<float>(invalid)));
                }
            };
            const auto pipeline = require(device.compile(kernel));
            CommandEncoder commands;
            require(commands.dispatch(pipeline(output), count));
            require(require(device.submit(std::move(commands))).wait());
            check(fluence_calls > 0, "functional method discarded the fluence callback");
            const auto values = require(output.download());
            bool rate_changed = false, fluence_changed = false, control_changed = false;
            for (unsigned i = 0; i < count; ++i) {
                auto differs = [&](unsigned v) {
                    return values[i * variants][0] != values[i * variants + v][0] ||
                           values[i * variants][1] != values[i * variants + v][1];
                };
                rate_changed |= differs(1);
                fluence_changed |= differs(2);
                control_changed |= differs(3);
                for (unsigned v = 0; v < 4; ++v)
                    check(values[i * variants + v][2] == 0, "functional parameters numerical failure");
                for (unsigned v = 4; v < variants; ++v)
                    check(values[i * variants + v][2] ==
                              float(volume_failure_flag | failure_bit(NumericalFailure::VolumeProposal)),
                          "functional method swallowed invalid fluence");
            }
            if (guide == FunctionalGuideKind::Rrt) check(rate_changed, "functional method ignored guide rate");
            if (guide == FunctionalGuideKind::Rrt || method == TransmittanceKind::ResidualRatio)
                check(control_changed, "functional method ignored residual control");
            check(fluence_changed, "functional method ignored fluence");
        }
}
void homogeneous_estimator_extension_test(Device &device) {
    nanovdb::tools::build::FloatGrid source(0.f);
    auto access = source.getAccessor();
    for (int x = 0; x < 8; ++x)
        for (int y = 0; y < 8; ++y)
            for (int z = 0; z < 8; ++z) access.setValue({x, y, z}, 1.f);
    auto handle = nanovdb::tools::createNanoGrid(source, nanovdb::tools::StatsMode::Disable);
    auto grid = std::make_shared<DensityGrid>(prepare_density_grid(handle, {}));
    const std::array media{Medium{.kind = MediumKind::Homogeneous, .sigma_s = {1, 1, 1}, .emission = {1, 1, 1}},
                           Medium{.kind = MediumKind::Grid, .sigma_s = {.1f, .1f, .1f}, .grid = grid}};
    Volume remote_grid{.medium_index = 1};
    remote_grid.object_to_world(1, 3) = 1000.f;
    const std::array regions{Volume{.medium_index = 0, .bounds = {{0, -1, -1}, {1e10f, 1, 1}}}, remote_grid};
    auto inert_media = media;
    inert_media[1].sigma_s = {};
    auto inert_regions = regions;
    inert_regions[1].object_to_world = Mat4{};
    inert_regions[1].object_to_world(0, 0) = 1e10f;
    auto source_media = inert_media;
    source_media[1].emission = {1, 1, 1};
    const std::array configurations{upload_volumes(device, media, regions),
                                    upload_volumes(device, inert_media, inert_regions),
                                    upload_volumes(device, source_media, inert_regions)};
    constexpr unsigned count = 16;
    auto output = device.create_buffer<float3>(count * 3);
    auto errors = device.create_buffer<std::uint32_t>(count);
    auto samples = device.create_buffer<float3>(count), means = device.create_buffer<float3>(count);
    auto needed = device.create_buffer<std::uint32_t>(count);
    for (unsigned configuration = 0; configuration < configurations.size(); ++configuration)
        for (auto estimator : {TransmittanceKind::Ratio, TransmittanceKind::UnbiasedRayMarching})
            for (auto guide : {FunctionalGuideKind::Estimator, FunctionalGuideKind::Rrt}) {
                const auto volumes = configurations[configuration];
                Kernel1D kernel = [=](BufferWrite<float3> out, BufferWrite<std::uint32_t> status,
                                      BufferReadWrite<float3> tuples, BufferReadWrite<float3> symmetric,
                                      BufferReadWrite<std::uint32_t> required) {
                    using namespace sowilo::gpu;
                    const auto id = dispatch_id().x;
                    UInt invalid = 0u;
                    required.write(id, 0u);
                    volume::UrmWorkspace workspace{tuples, symmetric, required, id, UInt{1u}};
                    const auto method = estimator == TransmittanceKind::UnbiasedRayMarching
                                            ? volume::TransmittanceMethod{workspace}
                                            : volume::TransmittanceMethod{estimator};
                    Float3 beta = float3{-1, 2, -3};
                    const auto result = volume::sample_functional(
                        volumes, Float3{float3{0, 0, 0}}, Float3{float3{1, 0, 0}}, Float{1e10f}, beta,
                        sampling::pcg_hash(id + 71u), invalid, UInt{0u}, method, Bool{true}, volume::UnitFluence{},
                        Float3{float3{1, 1, 1}}, FunctionalSamplingSettings{1, 1, guide});
                    out.write(id * 3u, beta);
                    out.write(id * 3u + 1u, result.emission);
                    if_(!result.collision.scattered, [&] { invalid = 1u; });
                    volume::sample_functional(volumes, Float3{float3{0, 0, 0}}, Float3{float3{1, 0, 0}}, Float{0.f},
                                              beta, sampling::pcg_hash(id + 71u), invalid, UInt{0u}, method, Bool{true},
                                              volume::UnitFluence{}, Float3{float3{1, 1, 1}},
                                              FunctionalSamplingSettings{1, 1, guide});
                    out.write(id * 3u + 2u, beta);
                    status.write(id, invalid);
                };
                const auto pipeline = require(device.compile(kernel));
                CommandEncoder commands;
                require(commands.dispatch(pipeline(output, errors, samples, means, needed), count));
                require(require(device.submit(std::move(commands))).wait());
                for (auto code : require(errors.download()))
                    check(code == 0, "homogeneous estimator extension numerical failure");
                for (auto value : require(needed.download()))
                    check(value == 0, "irrelevant grid consumed URM workspace");
                const auto values = require(output.download());
                for (unsigned i = 0; i < values.size(); ++i)
                    for (unsigned c = 0; c < 3; ++c)
                        near(values[i][c], std::array{-1., 2., -3.}[c] * (configuration == 2 && i % 3 == 1 ? 2 : 1),
                             1e-5, "homogeneous signed scatter/emission or empty segment changed with unrelated grid");
            }
    std::cout << "homogeneous estimator-guided segments with unrelated grid passed\n";
}
void long_homogeneous_source_test(Device &device) {
    constexpr float distance = 1e10f;
    const std::array media{Medium{.kind = MediumKind::Homogeneous, .sigma_a = {1, 1, 1}, .emission = {1, 1, 1}}};
    const std::array regions{Volume{.medium_index = 0, .bounds = {{0, 0, 0}, {distance, 1, 1}}}};
    constexpr unsigned count = 16;
    for (auto kind : {VolumeControlKind::TrilinearContinuous, VolumeControlKind::TrilinearDiscontinuous}) {
        const auto volumes = upload_volumes(device, media, regions, nullptr, {kind, 4});
        auto output = device.create_buffer<float3>(count);
        auto errors = device.create_buffer<std::uint32_t>(count);
        Kernel1D kernel = [=](BufferWrite<float3> out, BufferWrite<std::uint32_t> status) {
            using namespace sowilo::gpu;
            const auto id = dispatch_id().x;
            UInt invalid = 0u;
            Float3 beta = float3{1, 1, 1};
            const auto result = volume::sample_functional(volumes, Float3{float3{0, .5f, .5f}}, Float3{float3{1, 0, 0}},
                                                          Float{distance}, beta, sampling::pcg_hash(id + 421u), invalid,
                                                          UInt{0u}, TransmittanceKind::ResidualRatio, Bool{false});
            out.write(id, result.emission);
            status.write(id, invalid);
        };
        const auto pipeline = require(device.compile(kernel));
        CommandEncoder commands;
        require(commands.dispatch(pipeline(output, errors), count));
        require(require(device.submit(std::move(commands))).wait());
        for (const auto code : require(errors.download()))
            check(code == 0, "long homogeneous source numerical failure");
        for (const auto value : require(output.download()))
            for (unsigned c = 0; c < 3; ++c)
                near(value[c], 1., 1e-6, "long homogeneous source integral with trilinear control");
    }
    std::cout << "long homogeneous source with trilinear control passed\n";
}
} // namespace
int main(int argc, char **argv) {
    try {
        const std::string backend = argc > 1 ? argv[1] : "interpreter";
        auto device = sowilo::test::device(backend);
        const unsigned count = backend == "interpreter" ? 2048 : 32768;
        tiny_proposal_test(device);
        sampling_test(device, count, false, false);
        sampling_test(device, count, true, false);
        sampling_test(device, count, true, true);
        sampling_test(device, count, true, false, false);
        sampling_test(device, count, true, false, true, {4, 3});
        sampling_test(device, count, true, false, true, {2, 1}, {VolumeControlKind::TrilinearContinuous, 4});
        sampling_test(device, count, true, false, true, {2, 1}, {VolumeControlKind::TrilinearDiscontinuous, 4});
        phase_position_test(device, count, false);
        phase_position_test(device, count, true);
        trilinear_integral_test(device);
        trilinear_integral_test(device, true);
        homogeneous_source_test(device, count);
        estimator_guided_sampling_test(device, backend == "interpreter" ? 512 : 4096);
        functional_parameters_test(device);
        homogeneous_estimator_extension_test(device);
        long_homogeneous_source_test(device);
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
