#include "reference/volumes.hpp"
#include "reference/density_sampling.hpp"
#include "field/field.hpp"
#include "medium/density_grid.hpp"
#include "transport/segment_result.hpp"
#include "transport/transmittance.hpp"
#include "transport/phase_mixture.hpp"
#include "medium/blackbody.hpp"
#include "reference/emitter_distribution.hpp"
#include "test_device.hpp"
#include "volume_test_upload.hpp"
#include <nanovdb/tools/CreateNanoGrid.h>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <iostream>
#include <limits>
#include <numbers>
#include <string_view>

using namespace sowilo;
using namespace runes;
using sowilo::test::require;
namespace {
constexpr unsigned workgroup_size = 64u;

void check(bool ok, const std::string &why) {
    if (!ok) throw std::runtime_error(why);
}
void near(double actual, double expected, double tolerance, const std::string &why) {
    check(std::isfinite(actual) && std::abs(actual - expected) <= tolerance,
          why + ": " + std::to_string(actual) + " expected " + std::to_string(expected));
}
float component(Vec3 value, unsigned index) { return std::array{value[0], value[1], value[2]}[index]; }
struct Moments {
    double sum{}, square{};
    void add(double value) {
        sum += value;
        square += value * value;
    }
    void expect(double expected, unsigned count, const std::string &why) const {
        const auto mean = sum / count;
        const auto variance = std::max(0., square / count - mean * mean);
        near(mean, expected, 7 * std::sqrt(variance / count) + 3e-5 * std::max(1., std::abs(expected)), why);
    }
};
// No renderer/control implementation is used by the FP64 single-scattering reference.
template <class Function> double integral(Function function) {
    constexpr unsigned n = 16384;
    double sum = 0;
    for (unsigned i = 0; i < n; ++i) sum += function((i + .5) * (8. / n));
    return sum * (8. / n);
}
auto nano_fixture(bool ramp) {
    nanovdb::tools::build::FloatGrid source(0.f);
    auto access = source.getAccessor();
    for (int x = 0; x <= 8; ++x)
        for (int y = 0; y <= 8; ++y)
            for (int z = 0; z <= 8; ++z) access.setValue({x, y, z}, ramp ? x / 8.f : 1.f);
    return nanovdb::tools::createNanoGrid(source, nanovdb::tools::StatsMode::Disable);
}
struct Fixture {
    std::shared_ptr<const FieldAsset> asset;
    VolumeFieldRef signal, albedo, anisotropy;
    std::shared_ptr<const MediumMaterial> material;
    Medium medium;
    Volume region{.medium_index = 0, .bounds = {{0, 0, 0}, {8, 8, 8}}};
    Fixture() {
        const auto handle = nano_fixture(true);
        asset = std::make_shared<FieldAsset>(prepare_field_asset(handle, runes::identity_matrix<4>()));
        signal = field_grid({asset, runes::identity_matrix<4>()});
        albedo = field_color_ramp(signal, {{0, {0, .2f, 1}}, {1, {1, .6f, .2f}}});
        anisotropy = field_remap(signal, 1.2f, -.6f);
        material = std::make_shared<MediumMaterial>(MediumMaterial{
            .name = "varying", .extinction = {.125f, .1875f, 0}, .albedo = albedo, .anisotropy = anisotropy});
        medium.name = "slab";
        medium.kind = MediumKind::Homogeneous;
        medium.material = material;
        medium.emission = {.03f, .04f, .05f};
        const auto temperature = nano_fixture(false);
        medium.temperature_grid = std::make_shared<DensityGrid>(prepare_density_grid(temperature, runes::identity_matrix<4>()));
        medium.temperature_scale = 3000;
        medium.emission_scale = 1e-5f;
    }
    VolumeResources upload(Device &device) const {
        const std::array media{medium};
        const std::array regions{region};
        return test_upload_volumes(device, media, regions);
    }
    ReferenceVolumes upload_legacy(Device &device) const {
        return upload_volumes(device, std::array{medium}, std::array{region});
    }
};
void sampling_contract(Device &device, unsigned count) {
    Fixture fixture;
    const auto volumes = fixture.upload(device);
    check(volumes.scattering() && volumes.emissive(), "spatial material support must be conservative");
    const auto legacy = fixture.upload_legacy(device);
    check(volumes.region_count() == 1, "attributes must not create scattering regions");
    check(volumes.runtime->asset_bytes ==
              (fixture.asset->nano.words.size() + fixture.medium.temperature_grid->nano.words.size()) *
                  sizeof(std::uint32_t),
          "runtime material albedo/phase references must share their asset upload");
    check(legacy.field_bytes == fixture.asset->nano.words.size() * sizeof(std::uint32_t),
          "albedo and phase sharing one asset must upload it once");
    const auto blackbody = blackbody_rgb(3000);
    const std::array<double, 3> extinction{.125, .1875, 0}, start{0, .2, 1}, slope{.125, .05, -.1};
    std::array<std::array<double, 3>, 3> expected{};
    for (unsigned c = 0; c < 3; ++c) {
        expected[0][c] = std::exp(-extinction[c] * 8);
        expected[1][c] = integral(
            [&](double x) { return std::exp(-extinction[c] * x) * extinction[c] * (start[c] + slope[c] * x); });
        expected[2][c] = integral([&](double x) {
            return std::exp(-extinction[c] * x) * (component(fixture.medium.emission, c) +
                                                   extinction[c] * (1 - start[c] - slope[c] * x) *
                                                       component(blackbody, c) * fixture.medium.emission_scale);
        });
    }
    constexpr unsigned fields = 4;
    auto output = device.create_buffer<float3>(count * fields);
    auto errors = device.create_buffer<std::uint32_t>(count);
    auto batch_offset = device.create_uniform(0u);
    for (unsigned mode = 0; mode < 1; ++mode) {
        const auto start_time = std::chrono::steady_clock::now();
        Kernel1D kernel = [=](BufferWrite<float3> out, BufferWrite<std::uint32_t> status,
                              Uniform<std::uint32_t> offset) {
            using namespace sowilo::dsl;
            const auto id = dispatch_id().x + offset.value();
            const Float3 origin = float3{0, 3, 3}, direction = float3{1, 0, 0};
            Var<std::uint32_t> invalid = 0u;
            const auto seed = sampling::pcg_hash(id + 9173u);
            const auto sample = volume::sample_collision_segment(volumes, origin, direction, Float{8.f},
                                                                 Float3{float3{1, 1, 1}}, seed, invalid, UInt{0u});
            Var<runes::float3> escaped = float3{}, scattered = float3{};
            if_else(
                sample.continuation.collision.scattered.load(),
                [&] { scattered.store(sample.continuation.throughput.load()); },
                [&] { escaped.store(sample.continuation.throughput.load()); });
            out.write(id * fields, escaped.load());
            out.write(id * fields + 1u, scattered.load());
            out.write(id * fields + 2u, sample.source_radiance.load());
            // Extinction-only queries remain analytic and invariant to albedo/g.
            out.write(id * fields + 3u, volume::transmittance(volumes, origin, direction, Float{8.f}, seed, invalid));
            status.write(id, invalid.load());
        };
        const auto pipeline = require(device.compile(kernel, {.initial_threadgroup = {workgroup_size, 1, 1}}));
        const auto compile_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start_time).count();
        CommandEncoder commands;
        require(commands.update(batch_offset, 0u));
        require(commands.dispatch(pipeline(output, errors, batch_offset), count, workgroup_size));
        require(require(device.submit(std::move(commands))).wait());
        const auto values = require(output.download());
        const auto flags = require(errors.download());
        std::array<std::array<Moments, 3>, 3> moments{};
        for (unsigned i = 0; i < count; ++i) {
            check(flags[i] == 0, "spatial material numerical status mode=" + std::to_string(mode));
            for (unsigned c = 0; c < 3; ++c) {
                for (unsigned f = 0; f < 3; ++f) moments[f][c].add(values[i * fields + f][c]);
                near(values[i * fields + 3][c], expected[0][c], 2e-6, "albedo-independent analytic shadow");
            }
        }
        for (unsigned f = 0; f < 3; ++f)
            for (unsigned c = 0; c < 3; ++c)
                moments[f][c].expect(expected[f][c], count,
                                     "FP64 slab mode=" + std::to_string(mode) + " field=" + std::to_string(f));
        if (mode == 0) {
            CommandEncoder split;
            require(split.update(batch_offset, 0u));
            require(split.dispatch(pipeline(output, errors, batch_offset), count / 2, workgroup_size));
            require(split.update(batch_offset, count / 2));
            require(split.dispatch(pipeline(output, errors, batch_offset), count - count / 2, workgroup_size));
            require(require(device.submit(std::move(split))).wait());
            const auto replay = require(output.download());
            check(std::memcmp(values.data(), replay.data(), values.size() * sizeof(float3)) == 0,
                  "whole/split spatial-material replay must be byte exact");
        }
        std::cout << "material slab mode=" << mode << " samples=" << count << " compile_ms=" << compile_ms
                  << " field_program_bytes=" << volumes.runtime->field_bytes << " passed\n";
    }
}
double hg(double cosine, double g) {
    const auto denominator = 1 + g * g - 2 * g * cosine;
    return (1 - g * g) / (4 * std::numbers::pi * denominator * std::sqrt(denominator));
}
void phase_contract(Device &device, unsigned count) {
    Fixture fixture;
    fixture.medium.temperature_grid.reset();
    fixture.medium.emission = {};
    auto other_material = std::make_shared<MediumMaterial>(MediumMaterial{.name = "other",
                                                                          .extinction = {.08f, .04f, .02f},
                                                                          .albedo = field_constant(Vec3{.5f, 1, .3f}),
                                                                          .anisotropy = field_constant(.4f)});
    Medium other{.name = "overlap", .kind = MediumKind::Homogeneous};
    other.material = other_material;
    const std::array media{fixture.medium, other};
    auto other_region = fixture.region;
    other_region.medium_index = 1;
    const std::array regions{fixture.region, other_region};
    const auto volumes = test_upload_volumes(device, media, regions);
    auto thin_region = fixture.region;
    thin_region.object_to_world(0, 0) = .0001f;
    thin_region.object_to_world(0, 3) = 1000000.f;
    const std::array thin_regions{thin_region};
    const std::array thin_media{fixture.medium};
    const auto thin = test_upload_volumes(device, thin_media, thin_regions);
    auto output = device.create_buffer<float3>(count * 5);
    Kernel1D kernel = [=](BufferWrite<float3> out) {
        using namespace sowilo::dsl;
        const auto id = dispatch_id().x;
        Var<std::uint32_t> state = sampling::pcg_hash(id + 7719u);
        const Float3 w = float3{1, 0, 0}, origin = float3{0, 3, 3};
        volume::PhaseMixture mixture(volumes, volume::RayPoint{origin, w, Float{2.f}, Float{8.f}});
        const auto direction = mixture.sample(w, random(state), random(state), random(state));
        const auto sampled = mixture.evaluate(w, direction);
        out.write(id * 5u, make_float3(dot3(w, direction), sampled.pdf.value, extract<0>(sampled.value)));
        const auto uniform = volume::sample_phase(w, Float{0.f}, random(state), random(state));
        const auto evaluated = mixture.evaluate(w, uniform);
        out.write(id * 5u + 1u, scale(evaluated.value, 4.f * pi));
        out.write(id * 5u + 2u, make_float3(evaluated.pdf.value * (4.f * pi), dot3(w, uniform), 0.f));
        out.write(id * 5u + 3u, mixture.scattering_coefficient());
        volume::PhaseMixture local(thin,
                                   volume::RayPoint{Float3{float3{1000000.f, 3, 3}}, w, Float{.0002f}, Float{.0008f}});
        out.write(id * 5u + 4u, local.evaluate(w, w).value);
    };
    const auto pipeline = require(device.compile(kernel, {.initial_threadgroup = {workgroup_size, 1, 1}}));
    CommandEncoder commands;
    require(commands.dispatch(pipeline(output), count, workgroup_size));
    require(require(device.submit(std::move(commands))).wait());
    const auto values = require(output.download());
    // At x=2: a=(.25,.3,.8), g=-.3; proposal weights are max RGB scattering.
    const std::array<double, 3> first{.03125, .05625, 0}, second{.04, .04, .006};
    constexpr double p = .05625 / (.05625 + .04);
    Moments cosine, density;
    std::array<Moments, 3> normalization;
    for (unsigned i = 0; i < count; ++i) {
        const auto sample = values[i * 5];
        cosine.add(sample[0]);
        near(sample[1], p * hg(sample[0], -.3) + (1 - p) * hg(sample[0], .4), 3e-6,
             "sampled direction must evaluate full scalar mixture PDF");
        near(sample[2], (first[0] * hg(sample[0], -.3) + second[0] * hg(sample[0], .4)) / (first[0] + second[0]), 3e-6,
             "full RGB mixture phase");
        density.add(values[i * 5 + 2][0]);
        for (unsigned c = 0; c < 3; ++c) {
            normalization[c].add(values[i * 5 + 1][c]);
            near(values[i * 5 + 3][c], first[c] + second[c], 1e-6, "event-local scattering weights");
            near(values[i * 5 + 4][c], c == 2 ? 0 : hg(1, -.3), 3e-6,
                 "RayPoint phase survives thin support at a large world position");
        }
    }
    cosine.expect(p * -.3 + (1 - p) * .4, count, "spatial mixture mean cosine");
    density.expect(1, count, "mixture PDF normalization");
    for (const auto &m : normalization) m.expect(1, count, "RGB phase normalization");
    std::cout << "material phase overlap/thin coordinates passed\n";
}
void source_and_fast_paths(Device &device) {
    Fixture fixture;
    auto white_material = std::make_shared<MediumMaterial>(*fixture.material);
    white_material->albedo = field_constant(Vec3{1, 1, 1});
    white_material->anisotropy = field_constant(0.f);
    fixture.medium.material = white_material;
    const auto white = fixture.upload_legacy(device);
    auto black_material = std::make_shared<MediumMaterial>(*white_material);
    black_material->albedo = field_constant(Vec3{});
    fixture.medium.material = black_material;
    const auto black = fixture.upload_legacy(device);
    auto almost_white_material = std::make_shared<MediumMaterial>(*black_material);
    const float almost_white = std::nextafter(1.f, 0.f);
    almost_white_material->extinction = {1.5f, 1.5f, 1.5f};
    almost_white_material->albedo = field_constant(Vec3{almost_white, almost_white, almost_white});
    fixture.medium.material = almost_white_material;
    fixture.medium.emission = {};
    fixture.medium.emission_scale = 1e5f;
    const auto almost = fixture.upload_legacy(device);
    check(!black.scattering, "constant pure absorption has no scattering proposal");
    check(white.field_bytes == 0 && black.field_bytes == 0, "constant materials must allocate no attribute buffer");
    auto output = device.create_buffer<float3>(5);
    Kernel1D kernel = [=](BufferWrite<float3> out) {
        using namespace sowilo::dsl;
        const Float3 p = float3{4, 3, 3};
        out.write(0u, volume::emission_at(white.regions[0], p, Float{1.f}));
        out.write(1u, volume::emission_at(black.regions[0], p, Float{1.f}));
        out.write(2u, volume::scattering_at(white.regions[0], p, Float{1.f}));
        const auto coefficients = volume::coefficients_at(almost.regions[0], p, Float{1.f}, true);
        out.write(3u, coefficients.absorption.load());
        out.write(4u, coefficients.emission.load());
    };
    const auto pipeline = require(device.compile(kernel, {.initial_threadgroup = {workgroup_size, 1, 1}}));
    CommandEncoder commands;
    require(commands.dispatch(pipeline(output), 1, workgroup_size));
    require(require(device.submit(std::move(commands))).wait());
    const auto values = require(output.download());
    const auto bb = blackbody_rgb(3000);
    for (unsigned c = 0; c < 3; ++c) {
        near(values[0][c], component(white.regions[0].emission, c), 1e-7,
             "white albedo removes thermal but keeps independent emission");
        near(values[1][c],
             component(black.regions[0].emission, c) +
                 component(fixture.material->extinction, c) * component(bb, c) * 1e-5f,
             3e-5 * std::max(1., double(values[1][c])), "thermal emission uses local absorption");
        near(values[2][c], component(fixture.material->extinction, c), 1e-7,
             "conservative scattering includes zero channels");
        const double absorption = 1.5 * (1. - almost_white);
        near(values[3][c], absorption, 2e-14, "near-white material absorption avoids subtractive cancellation");
        near(values[4][c], absorption * component(bb, c) * 1e5, 3e-5 * std::max(1., double(values[4][c])),
             "near-white thermal source uses accurate local absorption");
    }
    std::cout << "material constant fast paths/thermal source passed\n";
}

// Positive factors can produce a per-unit coefficient below FP32 range, while
// scaling extinction by density first gives a representable physical value.
void scaled_material_support(Device &device) {
    nanovdb::tools::build::FloatGrid dense_source(0.f);
    auto access = dense_source.getAccessor();
    for (int x = 0; x <= 8; ++x)
        for (int y = 0; y <= 8; ++y)
            for (int z = 0; z <= 8; ++z) access.setValue({x, y, z}, 1e30f);
    const auto dense_handle = nanovdb::tools::createNanoGrid(dense_source, nanovdb::tools::StatsMode::Disable);
    const auto density = std::make_shared<DensityGrid>(prepare_density_grid(dense_handle, runes::identity_matrix<4>()));
    Medium medium;
    medium.kind = MediumKind::Grid;
    medium.grid = density;
    auto material = std::make_shared<MediumMaterial>();
    material->extinction = {1e-30f, 0, 0};
    material->albedo = field_constant(Vec3{1e-20f, 0, 0});
    medium.material = material;
    const std::array regions{Volume{.medium_index = 0}};
    const auto scattering_legacy = upload_volumes(device, std::array{medium}, regions);
    const auto scattering = test_upload_volumes(device, std::array{medium}, regions);
    check(material->extinction[0] * material->albedo->upper[0] == 0.f,
          "scattering support fixture does not underflow before density scaling");
    check(scattering.scattering() && volume_has_scattering(scattering_legacy.regions[0]),
          "positive material scattering factors lost their support during upload");

    auto thermal_material = std::make_shared<MediumMaterial>();
    thermal_material->extinction = {std::numeric_limits<float>::min(), 0, 0};
    thermal_material->albedo = field_constant(Vec3{std::nextafter(1.f, 0.f), 1, 1});
    medium.material = thermal_material;
    const auto temperature_handle = nano_fixture(false);
    medium.temperature_grid = std::make_shared<DensityGrid>(prepare_density_grid(temperature_handle, runes::identity_matrix<4>()));
    medium.temperature_scale = 3000;
    const auto thermal = upload_volumes(device, std::array{medium}, regions);
    check(thermal_material->extinction[0] * (1.f - thermal_material->albedo->lower[0]) == 0.f,
          "absorption support fixture does not underflow before density scaling");
    check(thermal.emissive && thermal.regions[0].thermal && volume_has_absorption(thermal.regions[0]),
          "positive absorption factors lost their thermal support during upload");
    const auto proposal = make_volume_emission_proposal(thermal.regions[0], medium);
    check(!proposal.mass.empty() && proposal.mass[0] > 0. && !thermal.emitters.empty(),
          "thermal proposal rounds per-unit absorption to zero before density scaling");

    const auto output = device.create_buffer<float3>(6);
    Kernel1D kernel = [=](BufferWrite<float3> out) {
        using namespace sowilo::dsl;
        const Float3 origin = float3{0, 3, 3}, direction = float3{1, 0, 0}, point = float3{4, 3, 3};
        const volume::MediumRayQuery query(scattering, origin, direction, Float{8.f});
        volume::TrackingCursor cursor(query);
        const auto interval = cursor.interval(Float{4.f}, Float{8.f});
        const auto support = query.scattering_support();
        volume::PhaseMixture phase(scattering, volume::RayPoint{origin, direction, Float{4.f}, Float{8.f}});
        const auto evaluated = phase.evaluate(direction, direction);
        out.write(0u, cursor.coefficients(Float{4.f}).scattering.load());
        out.write(1u, phase.scattering_coefficient());
        out.write(2u, make_float3(extract<0>(interval.scattering_average.load()), cast<float>(support.valid.load()),
                                  cast<float>(interval.scattering_varying.load())));
        out.write(3u, make_float3(extract<0>(evaluated.value), evaluated.pdf.value, 0.f));
        const auto &v = thermal.regions[0];
        const auto coefficient = volume::coefficients_at(v, point, volume::density_at(v, point), true);
        out.write(4u, coefficient.absorption.load());
        out.write(5u, coefficient.emission.load());
    };
    const auto pipeline = require(device.compile(kernel, {.initial_threadgroup = {workgroup_size, 1, 1}}));
    CommandEncoder commands;
    require(commands.dispatch(pipeline(output), 1, workgroup_size));
    require(require(device.submit(std::move(commands))).wait());
    const auto values = require(output.download());
    const double expected_scattering = double(material->extinction[0]) * density->range_max * material->albedo->upper[0];
    near(values[0][0], expected_scattering, expected_scattering * 3e-6,
         "density-scaled material scattering coefficient");
    near(values[1][0], expected_scattering, expected_scattering * 3e-6,
         "phase mixture preserves underflowed per-unit scattering component");
    check(values[2][0] >= values[0][0] && values[2][1] == 1.f && values[2][2] == 1.f,
          "distance proposal drops representable scaled scattering support");
    near(values[3][0], 1. / (4 * std::numbers::pi), 2e-6, "scaled scattering phase value");
    near(values[3][1], 1. / (4 * std::numbers::pi), 2e-6, "scaled scattering phase PDF");
    const double expected_absorption =
        double(thermal_material->extinction[0]) * density->range_max * (1. - double(thermal_material->albedo->lower[0]));
    near(values[4][0], expected_absorption, expected_absorption * 3e-6,
         "density-scaled material absorption coefficient");
    const double expected_emission = expected_absorption * blackbody_rgb(3000)[0];
    near(values[5][0], expected_emission, expected_emission * 3e-5,
         "scaled tiny absorption remains a physical thermal source");
    std::cout << "material support preserves products after density scaling\n";
}
} // namespace
int main(int argc, char **argv) {
    try {
        const std::string backend = argc > 1 ? argv[1] : "interpreter";
        const std::string_view selection = argc > 2 ? argv[2] : "all";
        check(argc <= 3 && (selection == "all" || selection == "contracts"),
              "volume material selection must be all or contracts");
        auto device = sowilo::test::device(backend);
        const auto count = backend == "interpreter" ? 4096u : 32768u;
        if (selection == "all") {
            sampling_contract(device, count);
            phase_contract(device, count);
        }
        source_and_fast_paths(device);
        scaled_material_support(device);
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
