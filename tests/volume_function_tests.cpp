#include "volume/functional_sampling.hpp"
#include "volume/density_grid.hpp"
#include "test_device.hpp"
#include "volume_test_upload.hpp"
#include "volume/runtime_volumes.hpp"
#include <nanovdb/tools/CreateNanoGrid.h>
#include <array>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstring>
#include <iostream>
#include <limits>
#include <string>
#include <string_view>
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
template <class Kernel> auto compile_with_progress(Device &device, const Kernel &kernel, std::string_view stage) {
    if (kernel.build_error()) {
        std::cout << stage << " recording failed: " << kernel.build_error()->describe() << std::endl;
        throw std::runtime_error(kernel.build_error()->describe());
    }
    std::cout << stage << " compiling IR_nodes=" << kernel.ir_function().nodes.size() << std::endl;
    const auto started = std::chrono::steady_clock::now();
    auto pipeline = require(device.compile(kernel, {.initial_threadgroup = {64, 1, 1}}));
    std::cout << stage << " compiled host_wall_ms="
              << std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count()
              << std::endl;
    return pipeline;
}
void tiny_proposal_test(Device &device) {
    constexpr unsigned count = 256;
    auto output = device.create_buffer<float3>(count);
    Kernel1D kernel = [=](BufferWrite<float3> out) {
        using namespace sowilo::gpu;
        const auto id = dispatch_id().x;
        Var<std::uint32_t> state = sampling::pcg_hash(id + 71u), invalid = 0u;
        volume::ControlPolynomial control;
        control.c[0].store(float3{4, 4, 4});
        const volume::TransmittancePiece piece{Float{0.f}, Float{1.f}, Float3{float3{4e-38f, 4e-38f, 4e-38f}},
                                               Float3{float3{4, 4, 4}}, control.clone()};
        volume::DistanceReservoir reservoir;
        reservoir.observe_scattering(
            piece, Float3{float3{1, 1, 1}}, state, invalid, [](F) { return Float3{float3{1, 1, 1}}; },
            volume::UnitFluence{}, 1);
        out.write(id,
                  make_float3(cast<float>(invalid.load()), reservoir.mass.load() / 4e-38f, reservoir.distance.load()));
    };
    const auto pipeline = compile_with_progress(device, kernel, "tiny_proposal");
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
    const auto volumes = test_upload_volumes(device, media, regions, nullptr, controls);
    constexpr unsigned fields = 7;
    auto output = device.create_buffer<float3>(count * fields);
    auto errors = device.create_buffer<std::uint32_t>(count);
    std::vector<float3> proposal, guide;
    for (auto mode : {TransmittanceKind::ResidualRatio, TransmittanceKind::Ratio, TransmittanceKind::Delta}) {
        Kernel1D kernel = [=](BufferWrite<float3> out, BufferWrite<std::uint32_t> status) {
            using namespace sowilo::gpu;
            const auto id = dispatch_id().x;
            Var<std::uint32_t> invalid = 0u;
            Var<runes::float3> beta = float3{1, 1, 1};
            const auto result = volume::sample_functional(
                volumes, Float3{float3{-2, 3, 3}}, Float3{float3{1, 0, 0}}, Float{9.f}, beta,
                sampling::pcg_hash(id + 5297u), invalid, UInt{0u}, mode, Bool{true}, [](F t) { return 1.f + .25f * t; },
                Float3{float3{.01f, .5f, 1.f}}, settings);
            Var<runes::float3> escape = float3{}, scatter = float3{};
            if_else(
                result.collision.scattered.load(), [&] { scatter.store(beta.load()); },
                [&] { escape.store(beta.load()); });
            out.write(id * fields, escape.load());
            out.write(id * fields + 1u, scatter.load());
            out.write(id * fields + 2u, result.emission.load());
            out.write(id * fields + 3u,
                      make_float3(result.collision.distance.load(), result.joint_distance_denominator.load(),
                                  result.escape_probability.load()));
            // Independent functional evaluation must match endpoint tracking for
            // the same realization, including overlapping analytic attenuation.
            volume::Walker walker(volumes, Float3{float3{-2, 3, 3}}, Float3{float3{1, 0, 0}}, Float{9.f});
            const auto seed = sampling::pcg_hash(id + 1309u);
            const auto values =
                volume::evaluate_function(walker, Float{9.f}, seed, invalid, mode, Float{2.1f}, Float{9.f});
            const auto terminal = volume::transmittance(volumes, Float3{float3{-2, 3, 3}}, Float3{float3{1, 0, 0}},
                                                        Float{9.f}, seed, invalid, UInt{0u}, mode, {.roulette = false});
            out.write(id * fields + 4u, values.second.load() - terminal);
            const auto prefix = volume::transmittance(volumes, Float3{float3{-2, 3, 3}}, Float3{float3{1, 0, 0}},
                                                      Float{2.1f}, seed, invalid, UInt{0u}, mode, {.roulette = false});
            out.write(id * fields + 5u, values.first.load() - prefix);
            out.write(id * fields + 6u, result.guide_factor.load());
            status.write(id, invalid.load());
        };
        const auto pipeline =
            compile_with_progress(device, kernel, "sampling mode=" + std::string{transmittance_name(mode)});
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
    const auto volumes = test_upload_volumes(device, media, regions);
    auto output = device.create_buffer<uint2>(count);
    Kernel1D kernel = [=](BufferWrite<uint2> out) {
        using namespace sowilo::gpu;
        const auto id = dispatch_id().x;
        Var<std::uint32_t> invalid = 0u, witness = 0u;
        const Float3 origin = float3{2048.f - .002f, 3, 3}, direction = float3{1, 0, 0};
        Var<runes::float3> beta = float3{1, 1, 1};
        const auto collision = functional ? volume::sample_functional(volumes, origin, direction, Float{.02f}, beta,
                                                                      sampling::pcg_hash(id + 389u), invalid)
                                                .collision
                                          : volume::sample(volumes, origin, direction, Float{.02f}, beta,
                                                           sampling::pcg_hash(id + 389u), invalid);
        if_(collision.scattered.load(), [&] {
            volume::PhaseMixture phase(volumes,
                                       volume::RayPoint{origin, direction, collision.distance.load(), Float{.02f}});
            const auto pdf = phase.evaluate(direction, direction).pdf;
            if_((maximum_component(beta.load()) > 0.f) & !has_measure(pdf, PdfMeasure::SolidAngle),
                [&] { invalid.store(4u); });
            volume::Walker event(volumes, origin, direction, Float{.02f});
            if_(maximum_component(abs(phase.scattering_coefficient() -
                                      event.coefficients(collision.distance.load()).scattering.load())) > 0.f,
                [&] { invalid.store(4u); });
        });
        const auto t = .02f * (cast<float>(id) + .5f) / float(count);
        volume::PhaseMixture probe(volumes, origin + scale(direction, t));
        volume::Walker ray(volumes, origin, direction, Float{.02f});
        const auto local = ray.coefficients(t).scattering.load();
        if_((maximum_component(local) > 0.f) & (maximum_component(probe.scattering_coefficient()) == 0.f),
            [&] { witness.store(1u); });
        out.write(id, make_uint2(invalid.load(), witness.load()));
    };
    const auto pipeline =
        compile_with_progress(device, kernel, "phase_position functional=" + std::to_string(functional));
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
        const auto volumes = test_upload_volumes(device, media, regions, nullptr, {kind, 4});
        auto output = device.create_buffer<float3>(1024);
        auto errors = device.create_buffer<std::uint32_t>(1024);
        Kernel1D kernel = [=](BufferWrite<float3> out, BufferWrite<std::uint32_t> status) {
            using namespace sowilo::gpu;
            const auto id = dispatch_id().x;
            Var<std::uint32_t> invalid = 0u;
            out.write(id,
                      volume::transmittance(volumes, Float3{to_runes(world_origin)}, Float3{to_runes(world_direction)},
                                            Float{limit}, sampling::pcg_hash(id + 671u), invalid, UInt{0u},
                                            TransmittanceKind::ResidualRatio, {.roulette = false}));
            status.write(id, invalid.load());
        };
        const auto pipeline = compile_with_progress(device, kernel,
                                                    "trilinear_integral tiny=" + std::to_string(tiny) +
                                                        " control=" + std::to_string(unsigned(kind)));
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
    const auto volumes =
        test_upload_volumes(device, media, regions, nullptr, {VolumeControlKind::TrilinearContinuous, 4});
    auto output = device.create_buffer<float3>(count);
    auto flags = device.create_buffer<std::uint32_t>(count);
    Kernel1D kernel = [=](BufferWrite<float3> out, BufferWrite<std::uint32_t> errors) {
        using namespace sowilo::gpu;
        const auto id = dispatch_id().x;
        Var<std::uint32_t> invalid = 0u;
        Var<runes::float3> beta = float3{1, 1, 1};
        const auto result = volume::sample_functional(volumes, Float3{float3{-2, 3, 3}}, Float3{float3{1, 0, 0}},
                                                      Float{0x1.fffffep127f}, beta, sampling::pcg_hash(id + 313u),
                                                      invalid, UInt{0u}, TransmittanceKind::ResidualRatio, Bool{false});
        volume::ControlPolynomial control;
        for (bool varying : {false, true}) {
            control.varying = varying;
            control.length.store(0x1.fffffep127f);
            const volume::TransmittancePiece empty{Float{0.f}, Float{0x1.fffffep127f}, Float3{float3{2, 2, 2}},
                                                   Float3{float3{}}, control.clone()};
            Var<std::uint32_t> source_state = 13u;
            const auto value = empty.source_integral(Float3{float3{}}, source_state);
            if_(!finite3(value) | (maximum_component(value) != 0.f), [&] { invalid.store(2u); });
        }
        out.write(id, result.emission.load());
        errors.write(id, invalid.load());
    };
    const auto pipeline = compile_with_progress(device, kernel, "homogeneous_source");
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
void estimator_guided_sampling_test(Device &device, unsigned count, unsigned selected_configuration = ~0u) {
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
    const auto volumes = test_upload_volumes(device, media, regions);
    constexpr unsigned fields = 3;
    unsigned configuration_index = 0;
    for (const auto estimator : {TransmittanceKind::PowerSeriesCmf, TransmittanceKind::PowerSeriesCmfMajorant,
                                 TransmittanceKind::UnbiasedRayMarching})
        for (const auto guide : {FunctionalGuideKind::Estimator, FunctionalGuideKind::Rrt}) {
            const auto configuration = configuration_index++;
            if (selected_configuration != ~0u && selected_configuration != configuration) continue;
            std::cout << "estimator_guided_sampling configuration=" << configuration
                      << " estimator=" << transmittance_name(estimator) << " guide=" << functional_guide_name(guide)
                      << " samples=" << count << " started" << std::endl;
            unsigned capacity = 1;
            auto output = device.create_buffer<float3>(count * fields);
            auto errors = device.create_buffer<std::uint32_t>(count);
            auto capacity_uniform = device.create_uniform(std::uint32_t{capacity});
            const auto compile_stage = "estimator_guided_sampling configuration=" + std::to_string(configuration) +
                                       " estimator=" + std::string{transmittance_name(estimator)} +
                                       " guide=" + std::string{functional_guide_name(guide)} + " capacity=runtime";
            std::cout << compile_stage << " recording started" << std::endl;
            Kernel1D kernel = [=](BufferWrite<float3> out, BufferWrite<std::uint32_t> status,
                                  BufferReadWrite<float3> tuples, BufferReadWrite<float3> symmetric,
                                  BufferReadWrite<std::uint32_t> needed, Uniform<std::uint32_t> cap) {
                using namespace sowilo::gpu;
                const auto id = dispatch_id().x;
                needed.write(id, 0u);
                volume::UrmWorkspace workspace{tuples, symmetric, needed, id, cap.value()};
                const auto method = estimator == TransmittanceKind::UnbiasedRayMarching
                                        ? volume::TransmittanceMethod{workspace}
                                        : volume::TransmittanceMethod{estimator};
                Var<std::uint32_t> invalid = 0u;
                Var<runes::float3> beta = float3{1, 1, 1};
                const auto result = volume::sample_functional(
                    volumes, Float3{float3{-2, 3, 3}}, Float3{float3{1, 0, 0}}, Float{9.f}, beta,
                    sampling::pcg_hash(id + 1531u), invalid, UInt{0u}, method, Bool{true}, volume::UnitFluence{},
                    Float3{float3{1, 1, 1}}, FunctionalSamplingSettings{1, 2, guide});
                Var<runes::float3> escape = float3{}, scatter = float3{};
                if_else(
                    result.collision.scattered.load(), [&] { scatter.store(beta.load()); },
                    [&] { escape.store(beta.load()); });
                out.write(id * fields, escape.load());
                out.write(id * fields + 1u, scatter.load());
                out.write(id * fields + 2u, result.emission.load());
                status.write(id, invalid.load());
            };
            const auto pipeline = compile_with_progress(device, kernel, compile_stage);
            for (;;) {
                auto samples = device.create_buffer<float3>(count * capacity);
                auto means = device.create_buffer<float3>(count * capacity);
                auto required = device.create_buffer<std::uint32_t>(count);
                const auto stage = "estimator_guided_sampling configuration=" + std::to_string(configuration) +
                                   " estimator=" + std::string{transmittance_name(estimator)} +
                                   " guide=" + std::string{functional_guide_name(guide)} +
                                   " capacity=" + std::to_string(capacity);
                CommandEncoder commands;
                std::cout << stage << " dispatch recording started" << std::endl;
                const auto dispatch_started = std::chrono::steady_clock::now();
                require(commands.update(capacity_uniform, capacity));
                require(commands.dispatch(pipeline(output, errors, samples, means, required, capacity_uniform), count));
                std::cout << stage << " dispatch recording ended host_wall_ms="
                          << std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() -
                                                                       dispatch_started)
                                 .count()
                          << std::endl;
                {
                    std::cout << stage << " submit started" << std::endl;
                    const auto submit_started = std::chrono::steady_clock::now();
                    const auto submission = require(device.submit(std::move(commands)));
                    std::cout << stage << " submit ended host_wall_ms="
                              << std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() -
                                                                           submit_started)
                                     .count()
                              << std::endl;
                    std::cout << stage << " wait started" << std::endl;
                    const auto wait_started = std::chrono::steady_clock::now();
                    require(submission.wait());
                    std::cout << stage << " wait ended host_wall_ms="
                              << std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() -
                                                                           wait_started)
                                     .count()
                              << std::endl;
                }
                unsigned next = capacity;
                {
                    std::cout << stage << " needed download started" << std::endl;
                    const auto download_started = std::chrono::steady_clock::now();
                    const auto required_values = require(required.download());
                    std::cout << stage << " needed download ended host_wall_ms="
                              << std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() -
                                                                           download_started)
                                     .count()
                              << " values=" << required_values.size() << std::endl;
                    for (const auto value : required_values) next = std::max(next, value);
                }
                if (next == capacity) break;
                std::cout << stage << " scratch growth next_capacity=" << next << std::endl;
                capacity = next;
            }
            const auto final_stage = "estimator_guided_sampling configuration=" + std::to_string(configuration) +
                                     " estimator=" + std::string{transmittance_name(estimator)} +
                                     " guide=" + std::string{functional_guide_name(guide)} +
                                     " capacity=" + std::to_string(capacity);
            std::cout << final_stage << " output download started" << std::endl;
            const auto output_download_started = std::chrono::steady_clock::now();
            const auto values = require(output.download());
            std::cout << final_stage << " output download ended host_wall_ms="
                      << std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() -
                                                                   output_download_started)
                             .count()
                      << " values=" << values.size() << std::endl;
            std::cout << final_stage << " status download started" << std::endl;
            const auto status_download_started = std::chrono::steady_clock::now();
            const auto flags = require(errors.download());
            std::cout << final_stage << " status download ended host_wall_ms="
                      << std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() -
                                                                   status_download_started)
                             .count()
                      << " values=" << flags.size() << std::endl;
            if (estimator == TransmittanceKind::UnbiasedRayMarching) {
                check(capacity <= std::numeric_limits<unsigned>::max() - 8u,
                      "estimator-guided ample replay capacity overflow");
                const auto ample_capacity = capacity + 8u;
                const auto ample_stage = "estimator_guided_sampling configuration=" + std::to_string(configuration) +
                                         " estimator=" + std::string{transmittance_name(estimator)} +
                                         " guide=" + std::string{functional_guide_name(guide)} +
                                         " ample capacity=" + std::to_string(ample_capacity);
                std::cout << ample_stage << " comparison replay samples=" << count << std::endl;
                auto ample_output = device.create_buffer<float3>(count * fields);
                auto ample_errors = device.create_buffer<std::uint32_t>(count);
                auto ample_samples = device.create_buffer<float3>(std::size_t(count) * ample_capacity);
                auto ample_means = device.create_buffer<float3>(std::size_t(count) * ample_capacity);
                auto ample_required = device.create_buffer<std::uint32_t>(count);
                CommandEncoder commands;
                std::cout << ample_stage << " dispatch recording started" << std::endl;
                const auto dispatch_started = std::chrono::steady_clock::now();
                require(commands.update(capacity_uniform, ample_capacity));
                require(commands.dispatch(
                    pipeline(ample_output, ample_errors, ample_samples, ample_means, ample_required, capacity_uniform),
                    count));
                std::cout << ample_stage << " dispatch recording ended host_wall_ms="
                          << std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() -
                                                                       dispatch_started)
                                 .count()
                          << std::endl;
                {
                    std::cout << ample_stage << " submit started" << std::endl;
                    const auto submit_started = std::chrono::steady_clock::now();
                    const auto submission = require(device.submit(std::move(commands)));
                    std::cout << ample_stage << " submit ended host_wall_ms="
                              << std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() -
                                                                           submit_started)
                                     .count()
                              << std::endl;
                    std::cout << ample_stage << " wait started" << std::endl;
                    const auto wait_started = std::chrono::steady_clock::now();
                    require(submission.wait());
                    std::cout << ample_stage << " wait ended host_wall_ms="
                              << std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() -
                                                                           wait_started)
                                     .count()
                              << std::endl;
                }
                std::cout << ample_stage << " needed download started" << std::endl;
                const auto needed_download_started = std::chrono::steady_clock::now();
                const auto ample_needed = require(ample_required.download());
                std::cout << ample_stage << " needed download ended host_wall_ms="
                          << std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() -
                                                                       needed_download_started)
                                 .count()
                          << " values=" << ample_needed.size() << std::endl;
                for (const auto value : ample_needed)
                    check(value == 0u, "estimator-guided ample replay still needs scratch growth");
                std::cout << ample_stage << " output download started" << std::endl;
                const auto output_download_started = std::chrono::steady_clock::now();
                const auto ample_values = require(ample_output.download());
                std::cout << ample_stage << " output download ended host_wall_ms="
                          << std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() -
                                                                       output_download_started)
                                 .count()
                          << " values=" << ample_values.size() << std::endl;
                std::cout << ample_stage << " status download started" << std::endl;
                const auto status_download_started = std::chrono::steady_clock::now();
                const auto ample_flags = require(ample_errors.download());
                std::cout << ample_stage << " status download ended host_wall_ms="
                          << std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() -
                                                                       status_download_started)
                                 .count()
                          << " values=" << ample_flags.size() << std::endl;
                check(ample_values.size() == values.size() && ample_flags.size() == flags.size(),
                      "estimator-guided ample replay changed output/status dimensions");
                for (const auto value : ample_flags)
                    check(value == 0u, "estimator-guided ample replay numerical failure");
                for (unsigned i = 0; i < values.size(); ++i)
                    check(std::memcmp(ample_values[i].data.data(), values[i].data.data(), 3u * sizeof(float)) == 0,
                          "estimator-guided ample replay changed escape/scatter/emission bits");
                check(std::memcmp(ample_flags.data(), flags.data(), flags.size() * sizeof(std::uint32_t)) == 0,
                      "estimator-guided ample replay changed numerical status bits");
                std::cout << ample_stage << " comparison replay passed samples=" << count << std::endl;
            }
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
                      << " guide=" << functional_guide_name(guide) << " samples=" << count
                      << " configuration=" << configuration << " passed" << std::endl;
        }
}
void functional_parameters_test(Device &device, unsigned selected_configuration = ~0u) {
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
    const auto volumes = test_upload_volumes(device, media, regions);
    // Baseline, guide rate, fluence, control, then invalid callback values.
    // Release leaves numerical diagnostics unrecorded, so those variants are not built.
    constexpr std::array fluence_values{1.f, 1.f, 10.f, 1.f, std::numeric_limits<float>::quiet_NaN(), -1.f};
    constexpr unsigned count = 16;
    constexpr unsigned variants = numerical_checks ? unsigned(fluence_values.size()) : 4u;
    auto output = device.create_buffer<float3>(count * variants);
    unsigned parameter_configuration_index = 0;
    for (auto method : {TransmittanceKind::ResidualRatio, TransmittanceKind::PowerSeriesCmf})
        for (auto guide : {FunctionalGuideKind::Rrt, FunctionalGuideKind::Estimator}) {
            const auto configuration_index = parameter_configuration_index++;
            if (selected_configuration != ~0u && selected_configuration != configuration_index) continue;
            unsigned fluence_calls = 0;
            // Each variant has independent beta, failure state and the same seed.
            // Retain the shared output and compare all six variants after all six dispatch waits.
            for (unsigned variant = 0; variant < variants; ++variant) {
                Kernel1D kernel = [=, &fluence_calls](BufferWrite<float3> out) {
                    using namespace sowilo::gpu;
                    const auto id = dispatch_id().x;
                    Var<std::uint32_t> invalid = 0u;
                    Var<runes::float3> beta = float3{1, 1, 1};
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
                              make_float3(sample.collision.distance.load(), extract<0>(beta.load()),
                                          cast<float>(invalid.load())));
                };
                const auto pipeline = compile_with_progress(
                    device, kernel,
                    "functional_parameters estimator=" + std::string{transmittance_name(method)} +
                        " guide=" + std::string{functional_guide_name(guide)} + " variant=" + std::to_string(variant));
                CommandEncoder commands;
                require(commands.dispatch(pipeline(output), count));
                require(require(device.submit(std::move(commands))).wait());
            }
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
void homogeneous_estimator_extension_test(Device &device, unsigned selected_configuration = ~0u) {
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
    const std::array configurations{test_upload_volumes(device, media, regions),
                                    test_upload_volumes(device, inert_media, inert_regions),
                                    test_upload_volumes(device, source_media, inert_regions)};
    constexpr unsigned count = 16;
    auto output = device.create_buffer<float3>(count * 3);
    auto errors = device.create_buffer<std::uint32_t>(count);
    auto samples = device.create_buffer<float3>(count), means = device.create_buffer<float3>(count);
    auto needed = device.create_buffer<std::uint32_t>(count);
    unsigned extension_configuration_index = 0;
    for (unsigned configuration = 0; configuration < configurations.size(); ++configuration)
        for (auto estimator : {TransmittanceKind::Ratio, TransmittanceKind::UnbiasedRayMarching})
            for (auto guide : {FunctionalGuideKind::Estimator, FunctionalGuideKind::Rrt}) {
                const auto selected_index = extension_configuration_index++;
                if (selected_configuration != ~0u && selected_configuration != selected_index) continue;
                const auto volumes = configurations[configuration];
                // Record one call at a time, retaining its actual beta/error/scratch state.
                // The empty second call must not clear the first call's required flag.
                for (unsigned piece = 0; piece < 2u; ++piece) {
                    const auto stage =
                        std::string{"homogeneous extension configuration="} + std::to_string(configuration) +
                        " estimator=" + std::string{transmittance_name(estimator)} +
                        " guide=" + std::string{functional_guide_name(guide)} + " piece=" + std::to_string(piece);
                    std::cout << stage << " recording" << std::endl;
                    Kernel1D kernel = [=](BufferReadWrite<float3> out, BufferReadWrite<std::uint32_t> status,
                                          BufferReadWrite<float3> tuples, BufferReadWrite<float3> symmetric,
                                          BufferReadWrite<std::uint32_t> required) {
                        using namespace sowilo::gpu;
                        const auto id = dispatch_id().x;
                        Var<std::uint32_t> invalid = 0u;
                        if (piece != 0u) invalid.store(status.read(id));
                        if (piece == 0u) required.write(id, 0u);
                        volume::UrmWorkspace workspace{tuples, symmetric, required, id, UInt{1u}};
                        const auto method = estimator == TransmittanceKind::UnbiasedRayMarching
                                                ? volume::TransmittanceMethod{workspace}
                                                : volume::TransmittanceMethod{estimator};
                        Var<runes::float3> beta = float3{-1, 2, -3};
                        if (piece != 0u) beta.store(out.read(id * 3u));
                        if (piece == 0u) {
                            const auto result = volume::sample_functional(
                                volumes, Float3{float3{0, 0, 0}}, Float3{float3{1, 0, 0}}, Float{1e10f}, beta,
                                sampling::pcg_hash(id + 71u), invalid, UInt{0u}, method, Bool{true},
                                volume::UnitFluence{}, Float3{float3{1, 1, 1}},
                                FunctionalSamplingSettings{1, 1, guide});
                            out.write(id * 3u, beta.load());
                            out.write(id * 3u + 1u, result.emission.load());
                            if_(!result.collision.scattered.load(), [&] { invalid.store(1u); });
                        } else {
                            volume::sample_functional(volumes, Float3{float3{0, 0, 0}}, Float3{float3{1, 0, 0}},
                                                      Float{0.f}, beta, sampling::pcg_hash(id + 71u), invalid, UInt{0u},
                                                      method, Bool{true}, volume::UnitFluence{},
                                                      Float3{float3{1, 1, 1}}, FunctionalSamplingSettings{1, 1, guide});
                            out.write(id * 3u + 2u, beta.load());
                        }
                        status.write(id, invalid.load());
                    };
                    const auto pipeline = compile_with_progress(device, kernel, stage);
                    CommandEncoder commands;
                    require(commands.dispatch(pipeline(output, errors, samples, means, needed), count));
                    require(require(device.submit(std::move(commands))).wait());
                }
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
        const auto volumes = test_upload_volumes(device, media, regions, nullptr, {kind, 4});
        auto output = device.create_buffer<float3>(count);
        auto errors = device.create_buffer<std::uint32_t>(count);
        Kernel1D kernel = [=](BufferWrite<float3> out, BufferWrite<std::uint32_t> status) {
            using namespace sowilo::gpu;
            const auto id = dispatch_id().x;
            Var<std::uint32_t> invalid = 0u;
            Var<runes::float3> beta = float3{1, 1, 1};
            const auto result = volume::sample_functional(volumes, Float3{float3{0, .5f, .5f}}, Float3{float3{1, 0, 0}},
                                                          Float{distance}, beta, sampling::pcg_hash(id + 421u), invalid,
                                                          UInt{0u}, TransmittanceKind::ResidualRatio, Bool{false});
            out.write(id, result.emission.load());
            status.write(id, invalid.load());
        };
        const auto pipeline =
            compile_with_progress(device, kernel, "long_homogeneous_source control=" + std::to_string(unsigned(kind)));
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
        const std::string_view selection = argc > 2 ? argv[2] : "all";
        unsigned guiding_configuration = ~0u;
        unsigned parameter_configuration = ~0u;
        unsigned homogeneous_extension_configuration = ~0u;
        if (argc > 3) {
            if (argc > 4)
                throw std::invalid_argument(
                    "configuration index requires one exact estimator_guided_sampling, functional_parameters or homogeneous_estimator_extension selector");
            const std::string_view configuration{argv[3]};
            if (selection == "estimator_guided_sampling") {
                if (configuration.size() != 1 || configuration[0] < '0' || configuration[0] > '5')
                    throw std::invalid_argument("estimator_guided_sampling configuration index must be 0..5");
                guiding_configuration = unsigned(configuration[0] - '0');
            } else if (selection == "functional_parameters") {
                if (configuration.size() != 1 || configuration[0] < '0' || configuration[0] > '3')
                    throw std::invalid_argument("functional_parameters configuration index must be 0..3");
                parameter_configuration = unsigned(configuration[0] - '0');
            } else if (selection == "homogeneous_estimator_extension") {
                const auto parsed = std::from_chars(configuration.data(), configuration.data() + configuration.size(),
                                                    homogeneous_extension_configuration);
                if (parsed.ec != std::errc{} || parsed.ptr != configuration.data() + configuration.size() ||
                    homogeneous_extension_configuration >= 12u)
                    throw std::invalid_argument("homogeneous_estimator_extension configuration index must be 0..11");
            } else {
                throw std::invalid_argument(
                    "configuration index requires the exact estimator_guided_sampling, functional_parameters or homogeneous_estimator_extension selector");
            }
        }
        bool matched = false;
        auto run = [&](const char *group, const char *name, auto test) {
            if (selection != "all" && selection != group && selection != name) return;
            matched = true;
            std::cout << name << " started" << std::endl;
            test();
            std::cout << name << " passed" << std::endl;
        };
        run("sampling", "tiny_proposal", [&] { tiny_proposal_test(device); });
        run("sampling", "sampling_homogeneous", [&] { sampling_test(device, count, false, false); });
        run("sampling", "sampling_grid", [&] { sampling_test(device, count, true, false); });
        run("sampling", "sampling_source", [&] { sampling_test(device, count, true, true); });
        run("sampling", "sampling_without_emission", [&] { sampling_test(device, count, true, false, false); });
        run("controls", "sampling_settings", [&] { sampling_test(device, count, true, false, true, {4, 3}); });
        run("controls", "sampling_continuous", [&] {
            sampling_test(device, count, true, false, true, {2, 1}, {VolumeControlKind::TrilinearContinuous, 4});
        });
        run("controls", "sampling_discontinuous", [&] {
            sampling_test(device, count, true, false, true, {2, 1}, {VolumeControlKind::TrilinearDiscontinuous, 4});
        });
        run("phase-source", "phase_position_homogeneous", [&] { phase_position_test(device, count, false); });
        run("phase-source", "phase_position_grid", [&] { phase_position_test(device, count, true); });
        run("controls", "trilinear_integral", [&] { trilinear_integral_test(device); });
        run("controls", "trilinear_integral_tiny", [&] { trilinear_integral_test(device, true); });
        run("phase-source", "homogeneous_source", [&] { homogeneous_source_test(device, count); });
        run("guiding", "estimator_guided_sampling", [&] {
            estimator_guided_sampling_test(device, backend == "interpreter" ? 512 : 4096, guiding_configuration);
        });
        run("guiding", "functional_parameters", [&] { functional_parameters_test(device, parameter_configuration); });
        run("homogeneous-extension", "homogeneous_estimator_extension",
            [&] { homogeneous_estimator_extension_test(device, homogeneous_extension_configuration); });
        run("phase-source", "long_homogeneous_source", [&] { long_homogeneous_source_test(device); });
        if (!matched) throw std::invalid_argument("unknown volume function contract");
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
