#include "reference/gpu_volumes.hpp"
#include "volume/direct_sampling.hpp"
#include "volume/functional_sampling.hpp"
#include "volume/emission_tracking.hpp"
#include "volume/density_grid.hpp"
#include "test_device.hpp"
#include "volume_test_upload.hpp"
#include "volume/runtime_volumes.hpp"
#include <nanovdb/tools/CreateNanoGrid.h>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <iostream>
#include <limits>

using namespace sowilo;
using namespace runes;
using sowilo::test::require;
namespace {
void check(bool condition, const std::string &message) {
    if (!condition) throw std::runtime_error(message);
}
void near(double value, double expected, double tolerance, const std::string &message) {
    check(std::isfinite(value) && std::abs(value - expected) <= tolerance,
          message + ": " + std::to_string(value) + " expected " + std::to_string(expected));
}
using ProgressClock = std::chrono::steady_clock;
ProgressClock::time_point progress_begin(const std::string &label, const char *phase) {
    std::cout << "extinction " << label << ' ' << phase << " start" << std::endl;
    return ProgressClock::now();
}
void progress_end(const std::string &label, const char *phase, ProgressClock::time_point begin) {
    const auto elapsed = std::chrono::duration<double, std::milli>(ProgressClock::now() - begin).count();
    std::cout << "extinction " << label << ' ' << phase << " end host_" << phase << "_ms=" << elapsed << std::endl;
}
template <typename Kernel> auto compile_with_progress(Device &device, const Kernel &kernel, const std::string &label) {
    std::cout << "extinction " << label << " compile start IR_nodes=" << kernel.ir_function().nodes.size()
              << " captures=" << kernel.captures().size() << std::endl;
    const auto begin = ProgressClock::now();
    // Preserve the original default options and threadgroup selection.
    auto pipeline = require(device.compile(kernel));
    const auto elapsed = std::chrono::duration<double, std::milli>(ProgressClock::now() - begin).count();
    std::cout << "extinction " << label << " compile end hostcompile_ms=" << elapsed << std::endl;
    return pipeline;
}
struct Moments {
    double sum{}, square{};
    void add(double value) {
        sum += value;
        square += value * value;
    }
    void expect(double expected, unsigned count, const std::string &label) const {
        const double mean = sum / count, variance = std::max(0., square / count - mean * mean);
        near(mean, expected, 7 * std::sqrt(variance / count) + 4e-5, label);
    }
};
struct Fixture {
    std::shared_ptr<const FieldAsset> attribute;
    std::shared_ptr<const DensityGrid> density;
    VolumeFieldRef signal, extinction;
    std::shared_ptr<MediumMaterial> material;
    Medium medium;
    Volume region{.medium_index = 0, .bounds = {{0, 0, 0}, {8, 8, 8}}};
    Fixture() {
        // A signed, nonzero background proves that extinction fields retain
        // general attribute semantics instead of density support semantics.
        nanovdb::tools::build::FloatGrid source(-.25f);
        nanovdb::tools::build::FloatGrid rho(0.f);
        auto a = source.getAccessor(), d = rho.getAccessor();
        for (int x = 0; x <= 8; ++x)
            for (int y = 0; y <= 8; ++y)
                for (int z = 0; z <= 8; ++z) {
                    a.setValue({x, y, z}, x / 8.f);
                    d.setValue({x, y, z}, 2.f);
                }
        const auto asset = nanovdb::tools::createNanoGrid(source, nanovdb::tools::StatsMode::Disable);
        const auto grid = nanovdb::tools::createNanoGrid(rho, nanovdb::tools::StatsMode::Disable);
        attribute = std::make_shared<FieldAsset>(prepare_field_asset(asset, {}));
        density = std::make_shared<DensityGrid>(prepare_density_grid(grid, {}));
        signal = field_grid({attribute, {}});
        extinction = field_color_ramp(signal, {{0, {.05f, .1f, 0}}, {1, {.2f, .3f, 0}}});
        material = std::make_shared<MediumMaterial>();
        material->extinction_field = extinction;
        material->albedo = field_constant(Vec3{.35f, .65f, 1});
        // The compatibility constant is deliberately zero: every physical
        // evaluation and support decision must use the field when present.
        material->extinction = {};
        medium.kind = MediumKind::Homogeneous;
        medium.material = material;
        medium.emission = {.01f, .02f, .03f};
    }
    GpuVolumes upload(Device &device, bool modulated = false,
                      VolumeControlKind control = VolumeControlKind::Constant) const {
        auto m = medium;
        if (modulated) {
            m.kind = MediumKind::Grid;
            m.grid = density;
        }
        return test_upload_volumes(device, std::array{m}, std::array{region}, nullptr,
                                   {.kind = control, .resolution = 1});
    }
    // Descriptor checks retain the compatibility API; physical Walker queries
    // and all trackers use upload() and the selected implementation above.
    LegacyGpuVolumes upload_legacy(Device &device, bool modulated = false,
                                   VolumeControlKind control = VolumeControlKind::Constant) const {
        auto m = medium;
        if (modulated) {
            m.kind = MediumKind::Grid;
            m.grid = density;
        }
        return upload_volumes(device, std::array{m}, std::array{region}, nullptr, {.kind = control, .resolution = 1});
    }
};
std::array<double, 3> tau(unsigned modulation) {
    return {(double(.05f) + .2f) * 4 * modulation, (double(.1f) + .3f) * 4 * modulation, 0.};
}
double source_reference(unsigned channel, unsigned modulation) {
    constexpr unsigned count = 32768;
    constexpr std::array<float, 3> start{.05f, .1f, 0}, end{.2f, .3f, 0}, emission{.01f, .02f, .03f};
    double sum = 0;
    for (unsigned i = 0; i < count; ++i) {
        const double x = (i + .5) * (8. / count);
        const double depth = modulation * (start[channel] * x + (end[channel] - start[channel]) * x * x / 16.);
        sum += std::exp(-depth) * emission[channel] * modulation;
    }
    return sum * (8. / count);
}
void bounds_contract(Device &device) {
    Fixture fixture;
    const auto no_density = fixture.upload(device);
    const auto descriptor = fixture.upload_legacy(device);
    check(test_volume_region_count(no_density) == 1 && !descriptor.regions[0].grid && no_density.scattering,
          "independent coefficients require no density grid or extra scattering region");
    check(!volume_extinction_constant(descriptor.regions[0]) && !volume_scattering_constant(descriptor.regions[0]),
          "independent extinction was misclassified as a homogeneous coefficient");
    if (no_density.runtime) {
        const auto metadata = require(no_density.runtime->tables.meta.download());
        check(metadata.size() >= volume_table::header_rows && metadata[0][0] < metadata.size(),
              "compact independent extinction has invalid runtime region metadata");
        const auto &region = metadata[metadata[0][0]];
        check((region[0] & volume_table::Grid) == 0 && (region[0] & volume_table::ExtinctionVarying) != 0 &&
                  region[3] == volume_table::invalid,
              "compact independent extinction acquired density support or a homogeneous fast path");
    }
    auto scaled_region = fixture.region;
    scaled_region.object_to_world(0, 0) = 3.f;
    scaled_region.object_to_world(0, 1) = .25f;
    scaled_region.object_to_world(1, 1) = 2.f;
    scaled_region.object_to_world(2, 2) = .5f;
    const auto scaled = upload_volumes(device, std::array{fixture.medium}, std::array{scaled_region});
    for (const auto channel : {0u, 1u}) {
        const auto a = descriptor.regions[0].extinction_control;
        const auto b = scaled.regions[0].extinction_control;
        const auto before = channel == 0 ? a.x : a.y;
        const auto after = channel == 0 ? b.x : b.y;
        check(after < before, "independent extinction control ignores world scale and shear");
    }
    check(scaled.regions[0].extinction_control.z == 0.f && scaled.regions[0].sigma_t == descriptor.regions[0].sigma_t,
          "world placement changes physical coefficients or the zero channel");
    const auto grid = fixture.upload(device, true, VolumeControlKind::TrilinearContinuous);
    const auto discontinuous = fixture.upload(device, true, VolumeControlKind::TrilinearDiscontinuous);
    const auto grid_descriptor = fixture.upload_legacy(device, true, VolumeControlKind::TrilinearContinuous);
    check(!grid_descriptor.regions[0].composed_extinction_bounds.empty() &&
              !grid_descriptor.regions[0].composed_residual_bounds.empty(),
          "field composition did not prepare extinction and signed residual bounds");
    auto displaced_material = std::make_shared<MediumMaterial>(*fixture.material);
    Mat4 placement;
    placement(0, 3) = 100.f;
    displaced_material->extinction_field =
        field_color_ramp(field_grid({fixture.attribute, placement}), {{0, {.05f, .1f, 0}}, {1, {.2f, .3f, 0}}});
    auto displaced_medium = fixture.medium;
    displaced_medium.material = displaced_material;
    const auto displaced = test_upload_volumes(device, std::array{displaced_medium}, std::array{fixture.region},
                                               nullptr, {.kind = VolumeControlKind::TrilinearContinuous});
    const auto overlap =
        test_upload_volumes(device, std::array{fixture.medium}, std::array{fixture.region, fixture.region}, nullptr,
                            {.kind = VolumeControlKind::TrilinearContinuous});
    const auto field_bytes = [](const GpuVolumes &v) { return v.runtime->asset_bytes; };
    check(field_bytes(no_density) > 0 && field_bytes(overlap) == field_bytes(no_density),
          "repeated extinction instances upload the same field twice");
    constexpr unsigned samples = 129, stride = 5, cases = 5;
    auto output = device.create_buffer<float3>(samples * stride * cases);
    Kernel1D kernel = [=](BufferWrite<float3> out) {
        using namespace sowilo::gpu;
        const auto id = dispatch_id().x;
        const auto t = (cast<float>(id) + .25f) * (8.f / samples);
        const Float3 origin = float3{0, 3, 3}, direction = float3{1, 0, 0};
        unsigned case_index = 0;
        for (const auto *volumes : {&no_density, &grid, &discontinuous, &displaced, &overlap}) {
            volume::Walker walker(*volumes, origin, direction, Float{8.f});
            const auto interval = walker.interval(t, Float{8.f});
            const auto value = walker.heterogeneous_extinction(t);
            const auto control = volume::control_polynomial(interval, volume::ResidualControl::Paper);
            const auto residual = value - control.at(t);
            const auto at = id * (stride * cases) + case_index++ * stride;
            out.write(at, value);
            out.write(at + 1u, interval.heterogeneous_extinction_minimum.load());
            out.write(at + 2u, interval.heterogeneous_extinction_bound.load());
            out.write(at + 3u, residual - interval.residual_minimum.load());
            out.write(at + 4u, interval.residual_maximum.load() - residual);
        }
    };
    const auto pipeline = compile_with_progress(device, kernel, "bounds");
    const auto execute_begin = progress_begin("bounds", "execute");
    CommandEncoder commands;
    require(commands.dispatch(pipeline(output), samples));
    require(require(device.submit(std::move(commands))).wait());
    progress_end("bounds", "execute", execute_begin);
    const auto values = require(output.download());
    for (unsigned i = 0; i < samples; ++i)
        for (unsigned k = 0; k < cases; ++k) {
            const auto index = i * stride * cases + k * stride;
            const double x = (i + .25) * 8. / samples, rho = k == 1 || k == 2 || k == 4 ? 2. : 1.;
            const std::array expected{k == 3 ? double(.05f) : double(.05f) + (.2f - double(.05f)) * x / 8.,
                                      k == 3 ? double(.1f) : double(.1f) + (.3f - double(.1f)) * x / 8., 0.};
            for (unsigned c = 0; c < 3; ++c) {
                near(values[index][c], expected[c] * rho, 2e-6, "placed/background extinction field");
                check(values[index][c] >= values[index + 1][c] && values[index][c] <= values[index + 2][c],
                      "composed extinction exceeded its conservative range");
                // The constant-control case does not publish polynomial
                // residual bounds; the trilinear cases must bound every query.
                if (k != 0)
                    check(values[index + 3][c] >= -1e-7 && values[index + 4][c] >= -1e-7,
                          "independent field escaped the signed polynomial residual bound");
            }
        }
    for (const auto bad : {field_constant(-1.f), field_constant(Vec3{-.1f, 0, 0})}) {
        auto material = std::make_shared<MediumMaterial>(*fixture.material);
        material->extinction_field = bad;
        auto medium = fixture.medium;
        medium.material = material;
        bool rejected = false;
        try {
            (void)test_upload_volumes(device, std::array{medium}, std::array{fixture.region});
        } catch (const std::invalid_argument &) {
            rejected = true;
        }
        check(rejected, "invalid extinction field accepted");
    }
    auto medium = fixture.medium;
    medium.kind = MediumKind::Grid;
    medium.grid = fixture.density;
    medium.density_scale = std::numeric_limits<float>::max();
    bool rejected = false;
    try {
        (void)test_upload_volumes(device, std::array{medium}, std::array{fixture.region});
    } catch (const std::invalid_argument &) {
        rejected = true;
    }
    check(rejected, "overflowing scaled density intermediate accepted");
    std::cout << "extinction placement/background/composed residual and invalid-range contracts passed" << std::endl;
}
void shadows_contract(Device &device, unsigned count, unsigned selected_method = 12u) {
    Fixture fixture;
    constexpr unsigned capacity = 64;
    const std::array methods{TransmittanceKind::Delta,
                             TransmittanceKind::Ratio,
                             TransmittanceKind::ResidualDelta,
                             TransmittanceKind::ResidualRatio,
                             TransmittanceKind::PowerSeriesSingle,
                             TransmittanceKind::PowerSeriesTruncated,
                             TransmittanceKind::PowerSeriesRecursive,
                             TransmittanceKind::PowerSeriesCmf,
                             TransmittanceKind::PowerSeriesCmfMajorant,
                             TransmittanceKind::UnbiasedRayMarching};
    auto output = device.create_buffer<float3>(count * 2);
    auto status = device.create_buffer<std::uint32_t>(count);
    auto tuples = device.create_buffer<float3>(count * capacity),
         means = device.create_buffer<float3>(count * capacity);
    auto required = device.create_buffer<std::uint32_t>(count);
    for (unsigned index = 0; index < methods.size() + 2; ++index) {
        // Filter the original index; its control and grid parity remain unchanged.
        if (selected_method < 12u && index != selected_method) continue;
        const auto label = "shadows method=" + std::to_string(index);
        const auto method_begin = progress_begin(label, "method");
        const auto method = index < methods.size() ? methods[index] : TransmittanceKind::ResidualRatio;
        const auto control = index == methods.size()       ? gpu::volume::ResidualControl::Minimum
                             : index == methods.size() + 1 ? gpu::volume::ResidualControl::Average
                                                           : gpu::volume::ResidualControl::Paper;
        const auto homogeneous = fixture.upload(device, false);
        const auto grid = fixture.upload(device, true,
                                         index % 2 ? VolumeControlKind::TrilinearContinuous
                                                   : VolumeControlKind::TrilinearDiscontinuous);
        Kernel1D kernel = [=](BufferWrite<float3> out, BufferWrite<std::uint32_t> error,
                              BufferReadWrite<float3> samples, BufferReadWrite<float3> symmetric,
                              BufferReadWrite<std::uint32_t> needed) {
            using namespace sowilo::gpu;
            const auto id = dispatch_id().x;
            Var<std::uint32_t> invalid = 0u;
            needed.write(id, 0u);
            volume::UrmWorkspace workspace{samples, symmetric, needed, id, UInt{capacity}};
            const auto selected = method == TransmittanceKind::UnbiasedRayMarching
                                      ? volume::TransmittanceMethod{workspace}
                                      : volume::TransmittanceMethod{method};
            unsigned k = 0;
            for (const auto *volumes : {&homogeneous, &grid})
                out.write(id * 2u + k++,
                          volume::transmittance(*volumes, Float3{float3{0, 3, 3}}, Float3{float3{1, 0, 0}}, Float{8.f},
                                                sampling::pcg_hash(id + 16381u), invalid, UInt{0u}, selected,
                                                {.control = control, .roulette = false}));
            error.write(id, invalid.load());
        };
        const auto pipeline = compile_with_progress(device, kernel, label);
        const auto execute_begin = progress_begin(label, "execute");
        CommandEncoder commands;
        require(commands.dispatch(pipeline(output, status, tuples, means, required), count));
        require(require(device.submit(std::move(commands))).wait());
        progress_end(label, "execute", execute_begin);
        const auto values = require(output.download());
        for (const auto value : require(status.download())) check(value == 0, "extinction tracker numerical failure");
        for (const auto value : require(required.download()))
            check(value == 0, "extinction URM scratch capacity insufficient");
        for (unsigned k = 0; k < 2; ++k) {
            std::array<Moments, 3> moments;
            for (unsigned i = 0; i < count; ++i)
                for (unsigned c = 0; c < 3; ++c) moments[c].add(values[i * 2 + k][c]);
            for (unsigned c = 0; c < 3; ++c)
                moments[c].expect(std::exp(-tau(k + 1)[c]), count,
                                  "FP64 independent extinction shadow mode=" + std::to_string(index));
        }
        progress_end(label, "method", method_begin);
    }
    std::cout << "independent RGB extinction agrees with FP64 optical depth across unbiased estimators/controls"
              << std::endl;
}
void continuation_contract(Device &device, unsigned count) {
    Fixture fixture;
    constexpr unsigned stride = 4;
    const auto volumes = fixture.upload(device);
    auto output = device.create_buffer<float3>(count * stride * 4);
    auto status = device.create_buffer<std::uint32_t>(count);
    Kernel1D kernel = [=](BufferWrite<float3> out, BufferWrite<std::uint32_t> error) {
        using namespace sowilo::gpu;
        const auto id = dispatch_id().x, seed = sampling::pcg_hash(id + 49157u);
        Var<std::uint32_t> invalid = 0u;
        const Float3 origin = float3{0, 3, 3}, direction = float3{1, 0, 0}, beta = float3{1, 1, 1};
        for (unsigned mode = 0; mode < 4; ++mode) {
            const auto sample = [&] {
                if (mode == 0)
                    return volume::sample_collision_segment(volumes, origin, direction, Float{8.f}, beta, seed, invalid,
                                                            UInt{0u});
                else if (mode == 1)
                    return volume::sample_direct_segment(volumes, origin, direction, Float{8.f}, beta, seed, invalid,
                                                         UInt{0u}, Float3{float3{4, 5, 3}}, Bool{true}, Bool{true});
                else {
                    FunctionalSamplingSettings settings;
                    if (mode == 3) settings.guide = FunctionalGuideKind::Estimator;
                    return volume::sample_functional_segment(volumes, origin, direction, Float{8.f}, beta, seed,
                                                             invalid, UInt{0u}, TransmittanceKind::ResidualRatio,
                                                             Bool{true}, volume::UnitFluence{}, beta, settings, {})
                        .segment;
                }
            }();
            Var<runes::float3> escaped = float3{}, scattered = float3{}, direct = float3{};
            if_else(
                sample.continuation.collision.scattered.load(),
                [&] { scattered.store(sample.continuation.throughput.load()); },
                [&] { escaped.store(sample.continuation.throughput.load()); });
            if_(sample.direct_sample.valid.load(),
                [&] { direct.store(sample.direct_sample.scattering_weight.load()); });
            const auto index = id * (stride * 4) + mode * stride;
            out.write(index, escaped.load());
            out.write(index + 1u, scattered.load());
            out.write(index + 2u, sample.source_radiance.load());
            out.write(index + 3u, direct.load());
        }
        error.write(id, invalid.load());
    };
    const auto pipeline = compile_with_progress(device, kernel, "continuation");
    const auto execute_begin = progress_begin("continuation", "execute");
    CommandEncoder commands;
    require(commands.dispatch(pipeline(output, status), count));
    require(require(device.submit(std::move(commands))).wait());
    progress_end("continuation", "execute", execute_begin);
    const auto values = require(output.download());
    for (const auto value : require(status.download()))
        check(value == 0, "independent extinction continuation failure");
    constexpr std::array<double, 3> albedo{.35f, .65f, 1};
    for (unsigned mode = 0; mode < 4; ++mode) {
        std::array<std::array<Moments, 3>, stride> moments;
        for (unsigned i = 0; i < count; ++i)
            for (unsigned field = 0; field < stride; ++field)
                for (unsigned c = 0; c < 3; ++c)
                    moments[field][c].add(values[i * stride * 4 + mode * stride + field][c]);
        for (unsigned c = 0; c < 3; ++c) {
            const double escaped = std::exp(-tau(1)[c]), scattered = albedo[c] * (1 - escaped);
            moments[0][c].expect(escaped, count, "independent extinction escaped continuation");
            moments[1][c].expect(scattered, count, "independent extinction scattered continuation");
            moments[2][c].expect(source_reference(c, 1), count, "FP64 independent extinction source integral");
            if (mode == 1) moments[3][c].expect(scattered, count, "independent extinction direct MIS support");
        }
    }
    std::cout << "independent extinction collision/functional/direct MIS/source contracts passed" << std::endl;
}
void underflow_source_support(Device &device, unsigned count) {
    // All inputs and the emitted result are normal FP32 values. Extinction
    // alone underflows, so source sampling cannot infer support from its rate.
    nanovdb::tools::build::FloatGrid source(0.f);
    auto access = source.getAccessor();
    for (int x = 0; x <= 2; ++x)
        for (int y = 0; y <= 2; ++y)
            for (int z = 0; z <= 2; ++z) access.setValue({x, y, z}, 1e-30f);
    const auto handle = nanovdb::tools::createNanoGrid(source);
    Medium medium;
    medium.kind = MediumKind::Grid;
    medium.grid = std::make_shared<DensityGrid>(prepare_density_grid(handle, {}));
    medium.sigma_a = {1e-30f, 1e-30f, 1e-30f};
    medium.emission = {1e30f, 1e30f, 1e30f};
    const auto volumes = test_upload_volumes(device, std::array{medium}, std::array{Volume{}});
    auto output = device.create_buffer<float4>(count * 3);
    auto status = device.create_buffer<std::uint32_t>(count);
    Kernel1D kernel = [=](BufferWrite<float4> out, BufferWrite<std::uint32_t> error) {
        using namespace sowilo::gpu;
        const auto id = dispatch_id().x;
        const Float3 origin = float3{.5f, 1, 1}, direction = float3{1, 0, 0};
        Var<std::uint32_t> invalid = 0u;
        volume::Walker source_walker(volumes, origin, direction, Float{1.f}, UInt{0u}, true);
        volume::Walker shadow_walker(volumes, origin, direction, Float{1.f});
        const auto source_interval = source_walker.interval(Float{0.f}, Float{1.f});
        const auto shadow_interval = shadow_walker.interval(Float{0.f}, Float{1.f});
        out.write(id * 3u, make_float4(source_interval.extinction_majorant.load(),
                                       source_interval.candidate_rate.load(), shadow_interval.candidate_rate.load(),
                                       extract<0>(source_walker.coefficients(Float{.5f}).emission.load())));
        Var<runes::float3> beta = float3{1, 1, 1};
        const auto seed = sampling::pcg_hash(id + 73547u);
        out.write(
            id * 3u + 1u,
            pack(volume::emission_integral(volumes, origin, direction, Float{1.f}, beta, seed, invalid), Float{0.f}));
        const auto sample = volume::sample_collision_segment(volumes, origin, direction, Float{1.f},
                                                             Float3{float3{1, 1, 1}}, seed, invalid, UInt{0u});
        out.write(id * 3u + 2u, pack(sample.source_radiance.load(), Float{0.f}));
        error.write(id, invalid.load());
    };
    const auto pipeline = compile_with_progress(device, kernel, "underflow-source");
    const auto execute_begin = progress_begin("underflow-source", "execute");
    CommandEncoder commands;
    require(commands.dispatch(pipeline(output, status), count));
    require(require(device.submit(std::move(commands))).wait());
    progress_end("underflow-source", "execute", execute_begin);
    for (const auto value : require(status.download()))
        check(value == 0, "underflowed extinction source numerical failure");
    const auto values = require(output.download());
    std::array<Moments, 2> moments;
    const double expected = double(1e30f) * 1e-30f;
    for (unsigned i = 0; i < count; ++i) {
        const auto metadata = values[i * 3];
        check(metadata[0] == 0.f && metadata[1] > 0.f && metadata[2] == 0.f,
              "source fallback failed or inflated the shadow tracking rate");
        near(metadata[3], expected, 2e-6, "normal source with underflowed extinction");
        for (unsigned k = 0; k < 2; ++k) moments[k].add(values[i * 3 + k + 1][0]);
    }
    for (unsigned k = 0; k < 2; ++k)
        moments[k].expect(expected, count, "underflowed extinction preserves the source integral");
    std::cout << "underflowed extinction retains normal source support without shadow proposals" << std::endl;
}
void replay_contract(Device &device, unsigned count) {
    Fixture fixture;
    const auto volumes = fixture.upload(device);
    auto output = device.create_buffer<float3>(count * 2);
    auto required = device.create_buffer<std::uint32_t>(count), status = device.create_buffer<std::uint32_t>(count);
    auto capacity = device.create_uniform(std::uint32_t{1});
    Kernel1D kernel = [=](BufferWrite<float3> out, BufferReadWrite<std::uint32_t> need, BufferReadWrite<float3> samples,
                          BufferReadWrite<float3> means, BufferWrite<std::uint32_t> error, Uniform<std::uint32_t> cap) {
        using namespace sowilo::gpu;
        const auto id = dispatch_id().x;
        Var<std::uint32_t> invalid = 0u;
        need.write(id, 0u);
        volume::UrmWorkspace workspace{samples, means, need, id, cap.value()};
        volume::TrackingStatistics statistics;
        for (unsigned tracked = 0; tracked < 2; ++tracked) {
            volume::TransmittanceOptions options;
            if (tracked) options.statistics = &statistics;
            out.write(id * 2u + tracked,
                      volume::transmittance(volumes, Float3{float3{0, 3, 3}}, Float3{float3{1, 0, 0}}, Float{8.f},
                                            sampling::pcg_hash(id + 65497u), invalid, UInt{0u},
                                            volume::TransmittanceMethod{workspace}, options));
        }
        error.write(id, invalid.load());
    };
    const auto pipeline = compile_with_progress(device, kernel, "replay");
    auto evaluate = [&](unsigned size) {
        const auto label = "replay capacity=" + std::to_string(size);
        const auto execute_begin = progress_begin(label, "execute");
        auto samples = device.create_buffer<float3>(std::size_t(count) * size);
        auto means = device.create_buffer<float3>(std::size_t(count) * size);
        CommandEncoder commands;
        require(commands.update(capacity, size));
        require(commands.dispatch(pipeline(output, required, samples, means, status, capacity), count));
        require(require(device.submit(std::move(commands))).wait());
        for (const auto error : require(status.download()))
            check(error == 0, "independent extinction replay numerical status");
        unsigned needed = 0;
        for (const auto value : require(required.download())) needed = std::max(needed, value);
        auto result = std::pair{require(output.download()), needed};
        progress_end(label, "execute", execute_begin);
        std::cout << "extinction " << label << " required=" << needed << std::endl;
        return result;
    };
    const auto [discarded, needed] = evaluate(1);
    check(needed >= 3, "independent extinction URM did not exercise scratch growth");
    const auto [replayed, replay_needed] = evaluate(needed);
    const auto [ample, ample_needed] = evaluate(needed + 8);
    check(replay_needed == 0 && ample_needed == 0,
          "independent extinction URM replay did not resolve scratch requests");
    check(std::memcmp(replayed.data(), ample.data(), replayed.size() * sizeof(float3)) == 0,
          "independent extinction URM replay differs from ample capacity");
    for (unsigned i = 0; i < count; ++i)
        check(std::memcmp(replayed.data() + i * 2, replayed.data() + i * 2 + 1, sizeof(float3)) == 0,
              "statistics toggle changes independent extinction URM samples");
    std::cout << "independent extinction URM scratch replay and statistics invariance passed" << std::endl;
}
} // namespace
int main(int argc, char **argv) {
    try {
        const std::string backend = argc > 1 ? argv[1] : "interpreter";
        const std::string selection = argc > 2 ? argv[2] : "all";
        check(selection == "all" || selection == "bounds" || selection == "shadows" || selection == "continuation" ||
                  selection == "underflow-source" || selection == "replay",
              "unknown extinction contract: " + selection);
        check(
            argc <= 4,
            "extinction usage: backend [all|bounds|shadows|continuation|underflow-source|replay] [shadow-method 0..11]");
        unsigned selected_method = 12u;
        if (argc > 3) {
            check(selection == "shadows", "a method index is only valid for the shadows contract");
            std::size_t consumed = 0;
            const auto parsed = std::stoul(argv[3], &consumed);
            check(consumed == std::strlen(argv[3]) && parsed < 12u, "shadow method index must be in 0..11");
            selected_method = static_cast<unsigned>(parsed);
        }
        std::cout << "extinction backend=" << backend << " contract=" << selection
                  << " shadow-method=" << (selected_method < 12u ? std::to_string(selected_method) : "all") << " start"
                  << std::endl;
        auto device = sowilo::test::device(backend);
        const unsigned count = backend == "interpreter" ? 2048u : 16384u;
        const auto run = [&](const char *name, auto &&function) {
            if (selection != "all" && selection != name) return;
            const auto begin = progress_begin(name, "contract");
            function();
            progress_end(name, "contract", begin);
        };
        // Keep the original default order, every case, and every sample count.
        run("bounds", [&] { bounds_contract(device); });
        run("shadows", [&] { shadows_contract(device, count, selected_method); });
        run("continuation", [&] { continuation_contract(device, count); });
        run("underflow-source", [&] { underflow_source_support(device, count); });
        run("replay", [&] { replay_contract(device, std::min(count, 4096u)); });
        std::cout << "extinction backend=" << backend << " contract=" << selection << " end" << std::endl;
        return 0;
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
