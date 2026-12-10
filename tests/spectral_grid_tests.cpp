#include "core/spectral_sampling.hpp"
#include "medium/density_grid.hpp"
#include "scene/volume_resources.hpp"
#include "reference/spectral_planck.hpp"
#include "test_device.hpp"
#include "transport/emission_tracking.hpp"
#include "transport/phase_mixture.hpp"
#include "transport/segment_result.hpp"
#include "transport/transmittance.hpp"
#include <nanovdb/math/SampleFromVoxels.h>
#include <nanovdb/tools/CreateNanoGrid.h>
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <iostream>
#include <limits>
#include <numbers>
#include <stdexcept>
#include <string>

namespace {
using namespace sowilo;
using namespace runes;
using sowilo::test::require;

void check(bool condition, const char *message) {
    if (!condition) throw std::runtime_error(message);
}

void near(double actual, double expected, double tolerance, const char *message) {
    if (!std::isfinite(actual) || std::abs(actual - expected) > tolerance)
        throw std::runtime_error(std::string(message) + " actual=" + std::to_string(actual) +
                                 " expected=" + std::to_string(expected) + " tolerance=" + std::to_string(tolerance));
}

template <class Kernel>
std::vector<float4> run(const Device &device, const Kernel &kernel, unsigned lanes, unsigned rows = 1) {
    const auto output = device.create_buffer<float4>(std::size_t(lanes) * rows);
    const auto pipeline = require(device.compile(kernel, {.fast_math = false}));
    CommandEncoder commands;
    require(commands.dispatch(pipeline(output), lanes));
    require(require(device.submit(std::move(commands))).wait());
    return require(output.download());
}

template <class Value> auto grid_values(int x_size, int y_size, int z_size, Value value) {
    nanovdb::tools::build::FloatGrid grid(0.f);
    auto accessor = grid.getAccessor();
    for (int z = 0; z < z_size; ++z)
        for (int y = 0; y < y_size; ++y)
            for (int x = 0; x < x_size; ++x) accessor.setValue({x, y, z}, value(x, y, z));
    return nanovdb::tools::createNanoGrid(grid, nanovdb::tools::StatsMode::Disable);
}

// Two independent affine transforms compose to world z = 4 - index z.
// The y scale and x shear also exercise the transformed support bounds.
const auto density_frame = matrix_from_rows<4>({1, .5f, 0, 2, 0, 1, 0, -1, 0, 0, -2, 10, 0, 0, 0, 1});
const auto region_frame = matrix_from_rows<4>({1, 0, 0, 4, 0, 2, 0, 3, 0, 0, .5f, -1, 0, 0, 0, 1});
constexpr float ray_length = 11.f;
constexpr unsigned wavelength_count = 4;
constexpr std::array wavelengths{450.f, 500.f, 650.f, 750.f};
constexpr std::array coefficients{.125, .25, .5, 0.};
constexpr unsigned density_cases = 2 * wavelength_count;

struct GridRamp {
    nanovdb::GridHandle<nanovdb::HostBuffer> source =
        grid_values(4, 4, 8, [](int, int, int z) { return .25f + .125f * z; });
    std::shared_ptr<const DensityGrid> grid =
        std::make_shared<DensityGrid>(prepare_density_grid(source, density_frame));
    std::array<Medium, 2> media{Medium{.kind = MediumKind::Grid,
                                       .density_scale = .5f,
                                       .grid = grid,
                                       .sigma_a_spectrum = SpectralCurve{{{450, .125f}, {550, .375f}, {650, .5f}}}},
                                Medium{.kind = MediumKind::Homogeneous, .sigma_a = {.125f, .125f, .125f}}};
    std::array<Volume, 2> regions{Volume{.object_to_world = region_frame},
                                  Volume{.medium_index = 1, .bounds = {{7, 2, -1}, {8, 4, 2}}}};

    VolumeResources upload(const Device &device) const {
        return upload_compact_volumes(device, media, regions, nullptr, ColorMode::Spectral);
    }
};

struct GridRay {
    Float3 origin, direction;
};

Float grid_wavelength(UInt group) {
    return dispatch(
        group % wavelength_count, [] { return Float{wavelengths[0]}; },
        dispatch_case(1u, [] { return Float{wavelengths[1]}; }),
        dispatch_case(2u, [] { return Float{wavelengths[2]}; }),
        dispatch_case(3u, [] { return Float{wavelengths[3]}; }));
}

GridRay grid_ray(UInt group) {
    Var<float> z = 6.f, sign = -1.f;
    if_(group >= wavelength_count, [&] {
        z.store(-5.f);
        sign.store(1.f);
    });
    return {make_float3(Float{7.5f}, Float{3.f}, z.load()), make_float3(Float{0.f}, Float{0.f}, sign.load())};
}

// Integrate a piecewise-linear function squared with two-point Gauss quadrature.
// Integer ray distances are all the grid's voxel-plane crossings in this fixture.
template <class Value> double integral_square(double begin, double end, Value value) {
    double sum = 0.;
    while (begin < end) {
        const double split = std::min(end, std::floor(begin) + 1.);
        const double half = .5 * (split - begin), middle = begin + half;
        for (double t : {middle - half / std::sqrt(3.), middle + half / std::sqrt(3.)}) {
            const double v = value(t);
            sum += half * v * v;
        }
        begin = split;
    }
    return sum;
}

double density_at(double t, bool reverse) {
    const double z = reverse ? 9. - t : t - 2.;
    auto sample = [](int z_index) { return z_index >= 0 && z_index < 8 ? .25 + .125 * z_index : 0.; };
    const int a = int(std::floor(z));
    return std::lerp(sample(a), sample(a + 1), z - a);
}

constexpr unsigned interval_capacity = 16, interval_stride = 3,
                   certificate_rows = 1 + interval_capacity * interval_stride;
struct ExpectedTracking {
    double tr, dt_variance, rt_variance, rrt_variance;
};

std::array<ExpectedTracking, density_cases> grid_interval_certificates(const Device &device,
                                                                       const SpectralResources &spectra,
                                                                       const GridRamp &fixture,
                                                                       const VolumeResources &volumes) {
    Kernel1D kernel = [&](BufferWrite<float4> out) {
        using namespace sowilo::dsl;
        const auto lane = dispatch_id().x;
        const auto ray = grid_ray(lane);
        const SpectralContext spectral{spectra, {grid_wavelength(lane)}};
        const Float limit = ray_length;
        volume::Walker walker(volumes, ray.origin, ray.direction, limit, UInt{0u}, false, nullptr,
                              volume::QueryRole::Extinction, &spectral);
        Var<unsigned> count = 0u, invalid = 0u;
        Var<float> begin = 0.f;
        while_([&] { return (begin.load() < limit) & (count.load() < interval_capacity) & (invalid.load() == 0u); },
               [&] {
                   const auto interval = walker.interval(begin.load(), limit);
                   const auto end = interval.end.load();
                   volume::check_interval(begin.load(), end, invalid);
                   const auto tracking = volume::tracking_segment(interval, TransmittanceKind::ResidualRatio,
                                                                  volume::ResidualControl::Paper, invalid, 1.f, true);
                   const auto lower = extract<0>(interval.heterogeneous_extinction_minimum.load());
                   const auto upper = extract<0>(interval.heterogeneous_extinction_bound.load());
                   const auto middle = begin.load() + .5f * (end - begin.load());
                   const auto last = maximum(begin.load(), next_float_down(end));
                   const auto index = lane * certificate_rows + 1u + count.load() * interval_stride;
                   out.write(index, make_float4(begin.load(), end, lower, upper));
                   out.write(index + 1u,
                             make_float4(extract<0>(interval.homogeneous_extinction.load()),
                                         extract<0>(tracking.control.load()), tracking.candidate_rate.load(),
                                         interval.extinction_majorant.load()));
                   const auto a = extract<0>(walker.heterogeneous_extinction(begin.load()));
                   const auto b = extract<0>(walker.heterogeneous_extinction(middle));
                   const auto c = extract<0>(walker.heterogeneous_extinction(last));
                   out.write(index + 2u, make_float4(a, b, c, middle));
                   begin.store(end);
                   count.store(count.load() + 1u);
               });
        out.write(lane * certificate_rows,
                  make_float4(cast<float>(count.load()), begin.load(), cast<float>(invalid.load()),
                              cast<float>(walker.geometry_failed())));
    };
    const auto values = run(device, kernel, density_cases, certificate_rows);
    const auto native = fixture.source.grid<float>()->getAccessor();
    const nanovdb::math::SampleFromVoxels<decltype(native), 1, false> sample(native);
    std::array<ExpectedTracking, density_cases> expected{};
    for (unsigned lane = 0; lane < density_cases; ++lane) {
        const bool reverse = lane >= wavelength_count;
        const double cross_section = .5 * coefficients[lane % wavelength_count];
        const auto *rows = values.data() + lane * certificate_rows;
        check(rows[0][0] > 0.f && rows[0][0] < interval_capacity && rows[0][1] == ray_length && rows[0][2] == 0.f &&
                  rows[0][3] == 0.f,
              "spectral interval walk failed to cover the complete ray");
        const unsigned count = unsigned(rows[0][0]);
        double previous = 0., rt_variance_exponent = 0., rrt_variance_exponent = 0., homogeneous_depth = 0.;
        bool positive_residual = false, negative_residual = false;
        const auto k = [&](double t) { return cross_section * density_at(t, reverse); };
        for (unsigned i = 0; i < count; ++i) {
            const auto *interval = rows + 1u + i * interval_stride;
            const auto &[begin, end, lower, upper] = interval[0].data;
            const auto &[homogeneous, control, rate, majorant] = interval[1].data;
            const auto &[left, middle, right, midpoint] = interval[2].data;
            check(begin == previous && end > begin && std::isfinite(majorant) && majorant >= homogeneous + upper,
                  "invalid scalar interval coverage or total collision majorant");
            previous = end;
            check(lower >= 0.f && lower <= control && control <= upper &&
                      rate >= std::max(control - lower, upper - control),
                  "RRT control or rate escaped its scalar enclosure");
            const float last = std::max(begin, std::nextafter(end, begin));
            const std::array positions{begin, midpoint, last};
            const std::array extinction{left, middle, right};
            for (unsigned j = 0; j < positions.size(); ++j) {
                const auto t = positions[j];
                const auto z = reverse ? 9.f - t : t - 2.f;
                const auto n = sample(nanovdb::Vec3f(1.f, 1.f, z));
                near(extinction[j], cross_section * n, 2e-6, "transport extinction disagrees with native NanoVDB");
                check(lower <= extinction[j] && extinction[j] <= upper, "recorded extinction exceeded scalar bounds");
                positive_residual |= extinction[j] > control;
                negative_residual |= extinction[j] < control;
            }
            // The endpoints and every voxel knot enclose the whole affine ramp segment.
            auto certify = [&](double t) {
                check(k(t) + 2e-6 >= lower && k(t) <= upper + 2e-6, "FP64 ramp exceeded the full interval certificate");
            };
            certify(begin);
            certify(end);
            for (int knot = int(std::ceil(begin)); knot < end; ++knot) certify(knot);
            homogeneous_depth += double(homogeneous) * (end - begin);
            if (upper > 0.f) rt_variance_exponent += integral_square(begin, end, k) / upper;
            if (rate > 0.f)
                rrt_variance_exponent += integral_square(begin, end, [&](double t) { return k(t) - control; }) / rate;
            if (cross_section == 0.)
                check(lower == 0.f && upper == 0.f && rate == 0.f, "off-band grid drew candidates");
        }
        if (cross_section > 0.)
            check(positive_residual && negative_residual, "grid test did not exercise both RRT residual signs");
        near(homogeneous_depth, .375, 1e-6, "homogeneous overlap optical depth");
        const double grid_depth = 5.5 * cross_section;
        const double p = std::exp(-grid_depth), tr = std::exp(-.375) * p;
        expected[lane] = {tr, std::exp(-.75) * p * (1. - p), tr * tr * std::expm1(rt_variance_exponent),
                          tr * tr * std::expm1(rrt_variance_exponent)};
    }
    return expected;
}

void grid_transmittance(const Device &device, const SpectralResources &spectra, const VolumeResources &volumes,
                        const std::array<ExpectedTracking, density_cases> &expected, unsigned samples,
                        TransmittanceKind method, unsigned wavelength = wavelength_count) {
    const auto groups = wavelength == wavelength_count ? density_cases : 2u;
    Kernel1D kernel =
        [&](BufferWrite<float4> out) {
            using namespace sowilo::dsl;
            const auto lane = dispatch_id().x;
            const auto group =
                wavelength == wavelength_count ? lane / samples : wavelength + (lane / samples) * wavelength_count;
            // Preserve each original ray's seed when selecting one wavelength.
            const auto original_lane = group * samples + lane % samples;
            const auto ray = grid_ray(group);
            const SpectralContext spectral{spectra, {grid_wavelength(group)}};
            Var<unsigned> invalid = 0u;
            volume::QueryStatistics queries;
            const auto value = volume::transmittance(volumes, ray.origin, ray.direction, Float{ray_length},
                                                     sampling::pcg_hash(original_lane + 239u), invalid, UInt{0u},
                                                     method, {.roulette = false, .statistics = &queries}, &spectral);
            out.write(lane, make_float4(extract<0>(value), extract<2>(value), cast<float>(invalid.load()),
                                        cast<float>(queries.extinction_queries.load())));
        };
    const auto values = run(device, kernel, groups * samples);
    for (unsigned local_group = 0; local_group < groups; ++local_group) {
        const auto group = wavelength == wavelength_count ? local_group : wavelength + local_group * wavelength_count;
        const auto ref = expected[group];
        const double variance = method == TransmittanceKind::Delta   ? ref.dt_variance
                                : method == TransmittanceKind::Ratio ? ref.rt_variance
                                                                     : ref.rrt_variance;
        double sum = 0., square = 0., candidates = 0.;
        for (unsigned i = 0; i < samples; ++i) {
            const auto row = values[local_group * samples + i];
            const double value = row[0];
            check(std::isfinite(value) && value >= 0. && row[0] == row[1] && row[2] == 0.f,
                  "spectral estimator failed or did not use one wavelength");
            if (method == TransmittanceKind::Delta && value > 0.)
                near(value, std::exp(-.375), 1e-6, "DT must be binary after analytic overlap attenuation");
            sum += value;
            square += value * value;
            candidates += row[3];
        }
        const double mean = sum / samples;
        const double measured_variance = (square - sum * mean) / (samples - 1);
        near(mean, ref.tr, 6. * std::sqrt(variance / samples) + 3e-5,
             "DT/RT/RRT mean disagrees with FP64 optical depth");
        near(measured_variance, variance, .5 * variance + 3e-6, "DT/RT/RRT variance disagrees with Poisson moments");
        check((candidates > 0.) == (variance > 0.), "analytic-only wavelengths changed the candidate query count");
    }
}

void certified_cell_exit(const Device &device) {
    const float big = 1e6f, infinity = std::numeric_limits<float>::infinity();
    // The quotients round to t values at which strict FP32 o+d*t is still on the face.
    const std::array cases{float4{big, .25f, std::nextafter(big, infinity), 2.f},
                           float4{-big, -.25f, std::nextafter(-big, -infinity), 2.f},
                           float4{0.f, 1.f, std::nextafter(1.f, infinity), 2.f},
                           float4{big, 0x1p-24f, std::nextafter(big, infinity), 2.f}};
    const auto input = require(device.create_immutable_buffer<float4>(cases));
    Kernel1D kernel = [=](BufferWrite<float4> out) {
        using namespace sowilo::dsl;
        const auto lane = dispatch_id().x;
        const auto parameters = input->read(lane);
        Var<unsigned> fallbacks = 0u;
        const auto end =
            volume::certified_spectral_cell_exit(extract<0>(parameters), extract<1>(parameters), extract<2>(parameters),
                                                 Float{0.f}, extract<3>(parameters), &fallbacks);
        out.write(lane, make_float4(end, cast<float>(fallbacks.load()), Float{0.f}, Float{0.f}));
    };
    const auto values = run(device, kernel, unsigned(cases.size()));
    for (unsigned i = 0; i < cases.size(); ++i) {
        const auto &[origin, direction, face, limit] = cases[i].data;
        const auto crosses = [&](float t) {
            const volatile float step = direction * t;
            const float position = origin + step;
            return direction > 0.f ? position > face : position < face;
        };
        float expected = limit;
        if (crosses(limit)) {
            std::uint32_t lo = 0u, hi = std::bit_cast<std::uint32_t>(limit);
            while (hi - lo > 1u) {
                const auto middle = lo + (hi - lo) / 2u;
                (crosses(std::bit_cast<float>(middle)) ? hi : lo) = middle;
            }
            expected = std::bit_cast<float>(hi);
        }
        near(values[i][0], expected, 0.,
             "cell face exit must be the first represented distance beyond the certificate");
        check(values[i][1] == (crosses(limit) ? 1.f : 0.f), "rounded face fixture must use the bounded fallback");
    }
}

void boundary_grid_overflow(const Device &device, const SpectralResources &spectra, const GridRamp &fixture) {
    std::vector<Volume> regions(64, fixture.regions[0]);
    regions.push_back(fixture.regions[0]);
    regions.back().boundary_medium = true;
    const auto volumes = upload_compact_volumes(device, fixture.media, regions, nullptr, ColorMode::Spectral);
    Kernel1D kernel = [&](BufferWrite<float4> out) {
        using namespace sowilo::dsl;
        const auto active_medium = dispatch_id().x;
        const SpectralContext spectral{spectra, {Float{500.f}}};
        const auto ray = grid_ray(UInt{0u});
        const Float limit = ray_length, distance = 4.f;
        volume::Walker walker(volumes, ray.origin, ray.direction, limit, active_medium, false, nullptr,
                              volume::QueryRole::Extinction, &spectral);
        const auto interval = walker.interval(distance, limit);
        const auto extinction = walker.heterogeneous_extinction(distance);
        out.write(active_medium,
                  make_float4(extract<0>(extinction), extract<0>(interval.heterogeneous_extinction_minimum.load()),
                              extract<0>(interval.heterogeneous_extinction_bound.load()),
                              cast<float>(walker.cache_overflow())));
    };
    const auto values = run(device, kernel, 2);
    for (unsigned i = 0; i < values.size(); ++i) {
        const auto &[extinction, lower, upper, overflow] = values[i].data;
        near(extinction, (64 + i) * .0625, 1e-6, "boundary grid activation or 64+ streaming lost density");
        check(lower <= extinction && extinction <= upper && overflow == float(i),
              "boundary grid streaming and cached intervals do not enclose the active set");
    }
}

struct Moments {
    double sum{}, square{};
    void add(double value) {
        check(std::isfinite(value) && value >= 0., "invalid spectral transport weight");
        sum += value;
        square += value * value;
    }
    void expect(unsigned samples, double expected, const char *message) const {
        const double mean = sum / samples;
        const double error = std::sqrt(std::max(0., square / samples - mean * mean) / (samples - 1));
        near(mean, expected, 6. * error + 3e-5, message);
    }
};

void grid_collision_and_source(const Device &device, const SpectralResources &spectra, const GridRamp &fixture,
                               unsigned samples) {
    auto medium = fixture.media[0];
    medium.sigma_s = {.125f, .125f, .125f};
    medium.emission = {.6f, .6f, .6f};
    const auto volumes = upload_compact_volumes(device, std::array{medium}, std::span{fixture.regions}.first(1),
                                                nullptr, ColorMode::Spectral);
    Kernel1D kernel = [&](BufferWrite<float4> out) {
        using namespace sowilo::dsl;
        const auto lane = dispatch_id().x;
        const auto ray = grid_ray(UInt{0u});
        const SpectralContext spectral{spectra, {Float{550.f}}};
        Var<unsigned> invalid = 0u;
        const Float3 incident = float3{1, 1, 1};
        const auto segment = volume::sample_collision_segment(volumes, ray.origin, ray.direction, Float{ray_length},
                                                              incident, sampling::pcg_hash(lane + 547u), invalid,
                                                              UInt{0u}, nullptr, nullptr, false, &spectral);
        out.write(lane, make_float4(extract<0>(segment.continuation.throughput.load()),
                                    cast<float>(segment.continuation.collision.scattered.load()),
                                    extract<0>(segment.source_radiance.load()), cast<float>(invalid.load())));
    };
    std::array<Moments, 3> moments;
    for (const auto row : run(device, kernel, samples)) {
        check(row[3] == 0.f, "grid weighted collision or source raised a numerical failure");
        moments[0].add(row[1] > 0.f ? row[0] : 0.f);
        moments[1].add(row[1] == 0.f ? row[0] : 0.f);
        moments[2].add(row[2]);
    }
    const auto observer = require(spectra.observer.download());
    const double source = .6 * observer[(550 - 360) / 5][3];
    // All coefficients scale by the same density, including the ordinary source.
    const double tr = std::exp(-.5 * .5 * 5.5);
    moments[0].expect(samples, .25 * (1. - tr), "grid weighted scattering probability");
    moments[1].expect(samples, tr, "grid weighted escape probability");
    moments[2].expect(samples, source * (1. - tr) / .5, "ordinary grid source before the first collision");
}

void tiny_grid_enclosure(const Device &device, const SpectralResources &spectra, const GridRamp &fixture) {
    auto medium = fixture.media[0];
    medium.sigma_a_spectrum.reset();
    medium.sigma_a = {.125f, .125f, .125f};
    medium.density_scale = std::numeric_limits<float>::min();
    const auto volumes = upload_compact_volumes(device, std::array{medium}, std::span{fixture.regions}.first(1),
                                                nullptr, ColorMode::Spectral);
    check(volumes.region_count() == 1, "tiny positive spectral grid lost its host support");
    const auto &tables = volumes.runtime->tables;
    const auto regions = require(tables.regions.download());
    const auto cells = require(tables.programs.cells.download());
    check(cells[regions[0].medium.cells].extinction_upper[0] >= std::numeric_limits<float>::min(),
          "tiny positive grid root envelope must survive backend flush-to-zero");
    Kernel1D kernel = [&](BufferWrite<float4> out) {
        using namespace sowilo::dsl;
        const SpectralContext spectral{spectra, {Float{550.f}}};
        const auto ray = grid_ray(UInt{0u});
        const Float limit = ray_length, t = 8.f;
        volume::Walker walker(volumes, ray.origin, ray.direction, limit, UInt{0u}, false, nullptr,
                              volume::QueryRole::Extinction, &spectral);
        const auto interval = walker.interval(t, limit);
        const auto sampled = walker.heterogeneous_extinction(t);
        out.write(0u, make_float4(extract<0>(sampled), extract<0>(interval.heterogeneous_extinction_minimum.load()),
                                  extract<0>(interval.heterogeneous_extinction_bound.load()),
                                  interval.candidate_rate.load()));
    };
    const auto row = run(device, kernel, 1).front();
    const auto &[sampled, lower, upper, candidate_rate] = row.data;
    check(0.f <= lower && lower <= sampled && sampled <= upper, "tiny spectral extinction escaped its enclosure");
    check(std::isfinite(candidate_rate) && (candidate_rate == 0.f || std::isnormal(candidate_rate)),
          "tiny spectral extinction produced a subnormal candidate rate");
}

void density(const Device &device, const SpectralResources &spectra, unsigned samples) {
    const GridRamp fixture;
    const auto volumes = fixture.upload(device);
    certified_cell_exit(device);
    const auto expected = grid_interval_certificates(device, spectra, fixture, volumes);
    for (const auto method : {TransmittanceKind::Delta, TransmittanceKind::Ratio, TransmittanceKind::ResidualRatio})
        grid_transmittance(device, spectra, volumes, expected, samples, method);
    boundary_grid_overflow(device, spectra, fixture);
    grid_collision_and_source(device, spectra, fixture, samples);
    tiny_grid_enclosure(device, spectra, fixture);
}

void density_contracts(const Device &device, const SpectralResources &spectra, unsigned samples) {
    const GridRamp fixture;
    const auto volumes = fixture.upload(device);
    certified_cell_exit(device);
    grid_interval_certificates(device, spectra, fixture, volumes);
    boundary_grid_overflow(device, spectra, fixture);
    grid_collision_and_source(device, spectra, fixture, samples);
    tiny_grid_enclosure(device, spectra, fixture);
}

void density_tracking(const Device &device, const SpectralResources &spectra, unsigned samples,
                      TransmittanceKind method, unsigned wavelength) {
    const GridRamp fixture;
    const auto volumes = fixture.upload(device);
    const auto expected = grid_interval_certificates(device, spectra, fixture, volumes);
    grid_transmittance(device, spectra, volumes, expected, samples, method, wavelength);
}

double hg(double g, double cosine) {
    const double d = 1. + g * g - 2. * g * cosine;
    return (1. - g * g) / (4. * std::numbers::pi * d * std::sqrt(d));
}

void spectral_bound_diagnostics(const Device &device, const SpectralResources &spectra) {
    const GridRamp fixture;
    const auto volumes = fixture.upload(device);
    Kernel1D kernel = [&](BufferWrite<float4> out) {
        using namespace sowilo::dsl;
        const auto lane = dispatch_id().x;
        const SpectralContext spectral{spectra, {Float{500.f}}};
        const auto ray = grid_ray(UInt{0u});
        const Float limit = ray_length, t = 4.f;
        volume::Walker walker(volumes, ray.origin, ray.direction, limit, UInt{0u}, false, nullptr,
                              volume::QueryRole::Transport, &spectral);
        auto interval = walker.interval(t, limit);
        if_(lane == 1u, [&] {
            interval.heterogeneous_extinction_minimum.store(runes::float3{});
            interval.heterogeneous_extinction_bound.store(splat(Float{.03125f}));
        });
        if_(lane == 2u, [&] {
            interval.heterogeneous_extinction_minimum.store(splat(Float{.125f}));
            interval.heterogeneous_extinction_bound.store(splat(Float{.25f}));
        });
        if_(lane >= 3u, [&] {
            Var<float> constant = 0.f;
            if_(lane == 4u, [&] { constant.store(.0625f); });
            interval.heterogeneous_extinction_minimum.store(splat(constant.load()));
            interval.heterogeneous_extinction_bound.store(splat(constant.load()));
        });
        Var<unsigned> setup_error = 0u, shadow_error = 0u, transport_error = 0u;
        const auto tracking = volume::tracking_segment(interval, TransmittanceKind::ResidualRatio,
                                                       volume::ResidualControl::Paper, setup_error, 1.f, true);
        // Probe the real grid point directly, including the deliberately
        // invalid zero-rate interval, so diagnosis does not depend on RNG.
        (void)volume::checked_residual(walker, interval, tracking.control.load(), t, shadow_error);
        (void)volume::checked_spatial_event(walker, interval, t, transport_error);
        out.write(lane, make_float4(tracking.candidate_rate.load(), cast<float>(setup_error.load()),
                                    cast<float>(shadow_error.load()), cast<float>(transport_error.load())));
    };
    const auto values = run(device, kernel, 5);
    for (unsigned i = 0; i < values.size(); ++i) {
        const auto row = values[i];
        const auto error = numerical_checks && i >= 1 && i <= 3
                               ? volume_failure_flag | failure_bit(NumericalFailure::VolumeExtinctionBounds)
                               : 0u;
        check((row[0] == 0.f) == (i >= 3) && row[1] == 0.f && row[2] == float(error) && row[3] == float(error),
              "spectral lower, upper or zero-rate bound diagnostic lost its classification");
    }
}

void spatial_fields(const Device &device, const SpectralResources &spectra, unsigned samples) {
    GridRamp fixture;
    auto attribute_grid = grid_values(4, 4, 8, [](int, int, int z) { return .125f * z; });
    auto stretch = identity_matrix<4>();
    stretch(2, 2) = 2.f;
    const auto asset = std::make_shared<FieldAsset>(prepare_field_asset(attribute_grid, density_frame * stretch));
    const auto signal = field_grid({asset});
    auto material = std::make_shared<MediumMaterial>();
    material->extinction_field =
        field_rgb(field_remap(signal, .5f, .125f), field_remap(signal, 1.f, .25f), field_remap(signal, 2.f, .125f));
    material->albedo = field_color_ramp(signal, {{0.f, {0.f, 1.f, 0.f}}, {1.f, {1.f, 0.f, 0.f}}});
    auto phase = std::make_shared<MediumPhase>();
    phase->kind = PhaseKind::DualHg;
    phase->g1 = field_remap(signal, .5f, .25f);
    phase->g2 = field_remap(signal, -.5f, -.25f);
    phase->weight = field_scalar_ramp(signal, {{0.f, .25f}, {1.f, .75f}});
    material->phase = phase;
    fixture.media[0].sigma_a_spectrum.reset();
    fixture.media[0].material = material;
    const auto volumes = upload_compact_volumes(device, std::span{fixture.media}.first(1),
                                                std::span{fixture.regions}.first(1), nullptr, ColorMode::Spectral);
    Kernel1D queries = [&](BufferWrite<float4> out) {
        using namespace sowilo::dsl;
        const auto lane = dispatch_id().x;
        const auto ray = grid_ray(UInt{0u});
        const Float limit = ray_length, t = 3.f + 2.f * cast<float>(lane % 3u);
        const SpectralContext spectral{spectra, {550.f + 50.f * cast<float>(lane / 3u)}};
        volume::Walker walker(volumes, ray.origin, ray.direction, limit, UInt{0u}, false, nullptr,
                              volume::QueryRole::Transport, &spectral);
        const auto interval = walker.interval(t, limit);
        const auto coefficients = walker.coefficients(t);
        volume::PhaseMixture mixture(volumes, volume::RayPoint{ray.origin, ray.direction, t, limit}, UInt{0u}, true,
                                     &spectral);
        const Float3 incoming = float3{0, 0, 1}, outgoing = float3{.8f, 0, .6f};
        const auto evaluated = mixture.evaluate(incoming, outgoing);
        const auto moment = mixture.proposal_first_moment(incoming);
        out.write(2u * lane,
                  make_float4(extract<0>(coefficients.extinction.load()), extract<0>(coefficients.scattering.load()),
                              extract<0>(coefficients.absorption.load()), evaluated.pdf.value));
        out.write(2u * lane + 1u,
                  make_float4(extract<0>(interval.heterogeneous_extinction_minimum.load()),
                              extract<0>(interval.heterogeneous_extinction_bound.load()), extract<2>(moment.direction),
                              extract<0>(mixture.scattering_coefficient())));
    };
    const auto values = run(device, queries, 9, 2);
    for (unsigned lane = 0; lane < 9; ++lane) {
        const double z = 1. + 2. * (lane % 3u), s = z / 16., wavelength = .5 * (lane / 3u);
        const double extinction = .5 * (.25 + .125 * z) * std::lerp(.25 + s, .125 + .5 * s, wavelength);
        const double albedo = std::lerp(1. - s, s, wavelength);
        const double g = .25 + .5 * s, weight = .25 + .5 * s;
        const auto p = values[2u * lane], b = values[2u * lane + 1u];
        near(p[0], extinction, 2e-6, "independent affine extinction field times spectral grid density");
        near(p[1], extinction * albedo, 2e-6, "independently lifted spatial albedo");
        near(p[2], extinction * (1. - albedo), 2e-6, "spatial absorption");
        near(p[3], weight * hg(g, .6) + (1. - weight) * hg(-g, .6), 3e-6, "spatial dual HG mixture");
        near(b[2], g * (2. * weight - 1.), 3e-6, "spatial phase first moment");
        near(b[3], p[1], 1e-7, "phase and transport disagree on the scattering coefficient");
        check(b[0] <= p[0] && p[0] <= b[1], "spatial field escaped its density-cell spectral enclosure");
    }

    Kernel1D collision = [&](BufferWrite<float4> out) {
        using namespace sowilo::dsl;
        const auto lane = dispatch_id().x;
        const SpectralContext spectral{spectra, {Float{600.f}}};
        const Float3 origin = float3{7.5f, 3, 3}, direction = float3{0, 0, -1}, incident = float3{1, 1, 1};
        Var<unsigned> invalid = 0u;
        const auto segment = volume::sample_collision_segment(volumes, origin, direction, Float{4.f}, incident,
                                                              sampling::pcg_hash(lane + 131u), invalid, UInt{0u},
                                                              nullptr, nullptr, false, &spectral);
        const auto scattered = segment.continuation.collision.scattered.load();
        out.write(lane, make_float4(extract<0>(segment.continuation.throughput.load()), cast<float>(scattered),
                                    cast<float>(invalid.load()), Float{0.f}));
    };
    std::array<Moments, 2> moments;
    for (const auto row : run(device, collision, samples)) {
        check(row[2] == 0.f, "spatial weighted collision raised a numerical failure");
        moments[0].add(row[1] > 0.f ? row[0] : 0.f);
        moments[1].add(row[1] == 0.f ? row[0] : 0.f);
    }
    // At 600 nm albedo is .5. The independently lifted extinction is
    // .1875 + .75 * z/16, and the scaled density is .125 + .0625*z.
    const auto optical_depth = [](double z) {
        return .125 * .1875 * z + (.125 * .75 / 16. + .0625 * .1875) * z * z / 2. + .0625 * .75 / 16. * z * z * z / 3.;
    };
    const double tr = std::exp(optical_depth(1.) - optical_depth(5.));
    moments[0].expect(samples, .5 * (1. - tr), "spatial field weighted scatter");
    moments[1].expect(samples, tr, "spatial field weighted escape");
}

void albedo_only_shadow(const Device &device, const SpectralResources &spectra) {
    const auto source = grid_values(2, 2, 5, [](int, int, int z) { return .125f * z; });
    const auto asset = std::make_shared<FieldAsset>(prepare_field_asset(source, identity_matrix<4>()));
    auto material = std::make_shared<MediumMaterial>();
    material->extinction_spectrum = SpectralCurve{{{360, .25f}, {830, .25f}}};
    material->albedo = field_color_ramp(field_grid({asset}), {{0.f, {}}, {1.f, {1.f, 1.f, 1.f}}});
    const std::array media{Medium{.kind = MediumKind::Homogeneous, .material = material}};
    const std::array regions{Volume{.bounds = {{-1, -1, 0}, {2, 2, 5}}}};
    const auto volumes = upload_compact_volumes(device, media, regions, nullptr, ColorMode::Spectral);
    Kernel1D kernel = [&](BufferWrite<float4> out) {
        using namespace sowilo::dsl;
        const auto lane = dispatch_id().x;
        const SpectralContext spectral{spectra, {450.f + 100.f * cast<float>(lane)}};
        const Float3 origin = float3{0, 0, 1}, direction = float3{0, 0, 1};
        Var<unsigned> invalid = 0u;
        volume::QueryStatistics stats;
        stats.candidate_events.emplace(0u);
        const auto tr = volume::transmittance(volumes, origin, direction, Float{3.f}, UInt{131u}, invalid, UInt{0u}, {},
                                              {.statistics = &stats}, &spectral);
        out.write(lane, make_float4(extract<0>(tr), cast<float>(stats.extinction_queries.load()),
                                    cast<float>(stats.candidate_events->load()), cast<float>(invalid.load())));
    };
    for (const auto row : run(device, kernel, 3)) {
        near(row[0], std::exp(-.75), 1e-6, "spatial albedo must not make constant extinction stochastic");
        check(row[1] == 0.f && row[2] == 0.f && row[3] == 0.f,
              "albedo-only variation inflated extinction queries or candidate rate");
    }
}

void independent_source_grid(const Device &device, const SpectralResources &spectra, unsigned samples) {
    GridRamp fixture;
    auto source = grid_values(1, 1, 1, [](int, int, int) { return 1.f; });
    const auto source_frame = matrix_from_rows<4>({1, 0, 0, 20, 0, 1, 0, 0, 0, 0, -2, 3, 0, 0, 0, 1});
    auto medium = fixture.media[0];
    medium.sigma_a_spectrum = SpectralCurve{{{435, .25f}, {475, .25f}}};
    medium.emission_spectrum = SpectralCurve{{{435, 0}, {455, 2}, {475, 0}}};
    medium.emission_grid = std::make_shared<DensityGrid>(prepare_density_grid(source, source_frame));
    const auto regions = std::array{fixture.regions[0]};
    const auto volumes = upload_compact_volumes(device, std::array{medium}, regions, nullptr, ColorMode::Spectral);
    check(volumes.region_count() == 2 && volumes.emitter_count() == 1,
          "independent emitter split lost or duplicated support");
    medium.density_scale = 0.f;
    const auto source_only = upload_compact_volumes(device, std::array{medium}, regions, nullptr, ColorMode::Spectral);
    check(source_only.region_count() == 1 && source_only.emitter_count() == 1,
          "zero density_scale removed the independently placed native source");

    Kernel1D check_split = [&](BufferWrite<float4> out) {
        using namespace sowilo::dsl;
        const auto lane = dispatch_id().x;
        const SpectralContext spectral{spectra, {Float{455.f}}};
        const auto source = lane == 0u;
        Var<runes::float3> origin = float3{7.5f, 3, 6};
        Var<float> point = 4.f;
        if_(source, [&] {
            origin.store(float3{24, 3, 2.5f});
            point.store(2.f);
        });
        const Float3 direction = float3{0, 0, -1};
        const Float limit = 11.f;
        volume::Walker walker(volumes, origin.load(), direction, limit, UInt{0u}, true, nullptr,
                              volume::QueryRole::Transport, &spectral);
        const auto interval = walker.interval(point.load(), limit);
        const auto values = walker.coefficients(point.load());
        out.write(lane, make_float4(extract<0>(values.extinction.load()), extract<0>(values.emission.load()),
                                    interval.extinction_majorant.load(), interval.candidate_rate.load()));
    };
    const auto split = run(device, check_split, 2);
    near(split[0][0], 0., 0., "native absorption leaked into the source-only record");
    near(split[0][1], 2., 0., "independent source must ignore density_scale and use its own transform");
    check(split[0][2] == 0.f && split[0][3] > 0.f,
          "source proposal must supply candidates without inventing extinction");
    near(split[1][0], .0625, 1e-7, "density record lost its native absorption");
    near(split[1][1], 0., 0., "native source leaked into the transport-only record");

    Kernel1D integral = [&](BufferWrite<float4> out) {
        using namespace sowilo::dsl;
        const auto lane = dispatch_id().x;
        Var<float> nm = 455.f;
        if_(lane >= samples, [&] { nm.store(550.f); });
        const SpectralContext spectral{spectra, {nm.load()}};
        const Float3 origin = float3{24, 3, 2.5f}, direction = float3{0, 0, -1};
        const Float limit = 4.f;
        Var<unsigned> invalid = 0u;
        Var<runes::float3> beta = float3{1, 1, 1};
        const auto seed = sampling::pcg_hash(lane + 167u);
        const auto j = volume::emission_integral(source_only, origin, direction, limit, beta, seed, invalid, UInt{0u},
                                                 nullptr, &spectral);
        volume::QueryStatistics queries;
        queries.candidate_events.emplace(0u);
        const auto tr = volume::transmittance(source_only, origin, direction, limit, seed, invalid, UInt{0u}, {},
                                              {.statistics = &queries}, &spectral);
        out.write(lane, make_float4(extract<0>(j), extract<0>(beta.load()), extract<0>(tr),
                                    cast<float>(invalid.load() | queries.candidate_events->load())));
    };
    const auto values = run(device, integral, 2 * samples);
    Moments estimate;
    for (unsigned i = 0; i < values.size(); ++i) {
        const auto row = values[i];
        check(row[1] == 1.f && row[2] == 1.f && row[3] == 0.f, "source-only region changed shadow transmittance");
        if (i < samples)
            estimate.add(row[0]);
        else
            check(row[0] == 0.f, "independent emission invented off-band radiance");
    }
    // The centre ray crosses the two linear halves of a one-voxel tent.
    estimate.expect(samples, 2., "independent source integral over the full interpolation halo");
}

using sowilo::test::peak_planck;

double observer_y_integral() {
    double y = 0.;
    for (unsigned i = 1; i < cie.size(); ++i) y += 2.5 * (cie[i - 1][1] + cie[i][1]);
    return y;
}

void thermal_points(const Device &device, const SpectralResources &spectra) {
    constexpr std::array temperatures{100.f, 170.f, 1500.f, 3000.f, 6500.f, 5268.676f, 50000.f};
    constexpr std::array nm{360.f, 450.f, 550.f, 650.f, 830.f};
    constexpr auto count = unsigned(temperatures.size());
    const auto source = grid_values(2, 2, int(count), [&](int, int, int z) { return 1.f + temperatures[z] / 100.f; });
    const auto frame = matrix_from_rows<4>({1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 2, 1, 0, 0, 0, 1});
    Medium medium{.kind = MediumKind::Homogeneous,
                  .sigma_s = {.125f, .125f, .125f},
                  .temperature_grid = std::make_shared<DensityGrid>(prepare_density_grid(source, frame)),
                  .temperature_scale = 100.f,
                  .temperature_offset = 1.f,
                  .emission_scale = .25f,
                  .sigma_a_spectrum = SpectralCurve{{{360, .25f}, {830, .25f}}}};
    const std::array regions{Volume{.bounds = {{-1, -1, 0}, {2, 2, 16}}}};
    const auto volumes = upload_compact_volumes(device, std::array{medium}, regions, nullptr, ColorMode::Spectral);
    check(volumes.emissive() && volumes.emitter_count() == 1,
          "native absorption failed to retain finite thermal source support");
    const auto points = require(device.create_immutable_buffer<float>(nm));
    Kernel1D kernel = [&](BufferWrite<float4> out) {
        using namespace sowilo::dsl;
        const auto lane = dispatch_id().x;
        const SpectralContext spectral{spectra, {points->read(lane / count)}};
        const Float3 origin = float3{0, 0, 0}, direction = float3{0, 0, 1};
        const Float t = 1.f + 2.f * cast<float>(lane % count);
        volume::Walker walker(volumes, origin, direction, Float{15.f}, UInt{0u}, true, nullptr,
                              volume::QueryRole::Transport, &spectral);
        const auto coefficients = walker.coefficients(t);
        out.write(lane,
                  make_float4(extract<0>(coefficients.emission.load()), extract<0>(coefficients.absorption.load()),
                              extract<0>(coefficients.extinction.load()), cast<float>(walker.geometry_failed())));
    };
    const auto values = run(device, kernel, unsigned(nm.size()) * count);
    for (unsigned lane = 0; lane < values.size(); ++lane) {
        const double wavelength = nm[lane / count], kelvin = temperatures[lane % count];
        const double expected = .0625 * observer_y_integral() * peak_planck(wavelength, kelvin);
        near(values[lane][0], expected, expected * 7e-5 + 1e-39, "temperature grid source versus FP64 Planck");
        near(values[lane][1], .25, 0., "thermal emission used scattering in place of absorption");
        near(values[lane][2], .375, 0., "temperature grid changed optical extinction");
        check(values[lane][3] == 0.f, "thermal point query failed");
        if (kelvin == 100.) check(values[lane][0] == 0.f, "100 K cutoff is not exact");
        if (kelvin == 170. && wavelength == 830.) check(values[lane][0] > 0.f, "representable Wien tail underflowed");
    }
}

void thermal_integrals(const Device &device, const SpectralResources &spectra, unsigned samples) {
    GridRamp fixture;
    auto stretch = identity_matrix<4>();
    stretch(2, 2) = 2.f;
    for (bool varying : {false, true}) {
        const auto source = grid_values(4, 4, 8, [&](int, int, int z) { return varying ? 3.f + .5f * z : 4.f; });
        auto medium = fixture.media[0];
        medium.temperature_grid = std::make_shared<DensityGrid>(prepare_density_grid(source, density_frame * stretch));
        medium.temperature_offset = 1.f;
        medium.temperature_scale = 1000.f;
        medium.emission_scale = .25f;
        const auto volumes = upload_compact_volumes(device, std::array{medium}, std::span{fixture.regions}.first(1),
                                                    nullptr, ColorMode::Spectral);
        Kernel1D kernel = [&](BufferWrite<float4> out) {
            using namespace sowilo::dsl;
            const auto lane = dispatch_id().x;
            const SpectralContext spectral{spectra, {Float{550.f}}};
            const Float3 origin = float3{7.5f, 3, 3}, direction = float3{0, 0, -1};
            Var<runes::float3> beta = float3{1, 1, 1};
            Var<unsigned> invalid = 0u;
            const auto j =
                volume::emission_integral(volumes, origin, direction, Float{4.f}, beta, sampling::pcg_hash(lane + 771u),
                                          invalid, UInt{0u}, nullptr, &spectral);
            out.write(lane,
                      make_float4(extract<0>(j), extract<0>(beta.load()), cast<float>(invalid.load()), Float{0.f}));
        };
        std::array<Moments, 2> moments;
        for (const auto row : run(device, kernel, samples)) {
            check(row[2] == 0.f, "temperature source integral raised a numerical failure");
            moments[0].add(row[0]);
            moments[1].add(row[1]);
        }
        // Ray runs from local z=1 to z=5. Density and temperature are linear
        // in two independent grid frames. Thermal self-absorption is exact.
        const auto tau = [](double z) { return .375 * (.125 * (z - 1.) + .03125 * (z * z - 1.)); };
        const double tr = std::exp(-tau(5.));
        double source_integral = .25 * observer_y_integral() * peak_planck(550., 3000.) * (1. - tr);
        if (varying) {
            constexpr unsigned bins = 1024;
            constexpr double width = 4. / bins;
            source_integral = 0.;
            for (unsigned i = 0; i < bins; ++i) {
                const double z = 1. + (i + .5) * width, temperature = 2000. + 250. * z;
                const double absorption = .375 * (.125 + .0625 * z);
                source_integral += std::exp(-tau(z)) * absorption * peak_planck(550., temperature) * width;
            }
            source_integral *= .25 * observer_y_integral();
        }
        moments[0].expect(samples, source_integral, "thermal source integral versus independent FP64 reference");
        moments[1].expect(samples, tr, "thermal attenuation versus analytic linear density integral");
    }
}

void thermal_albedo(const Device &device, const SpectralResources &spectra) {
    const auto raw = grid_values(1, 1, 1, [](int, int, int) { return 3000.f; });
    const auto grid = std::make_shared<DensityGrid>(prepare_density_grid(raw, identity_matrix<4>()));
    auto material = std::make_shared<MediumMaterial>();
    material->extinction_spectrum = SpectralCurve{{{360, .5f}, {830, .5f}}};
    material->albedo_spectrum = SpectralCurve{{{500, 1}, {600, 1}}};
    Medium medium{.kind = MediumKind::Homogeneous,
                  .temperature_grid = grid,
                  .material = material,
                  .emission_spectrum = SpectralCurve{{{360, .125f}, {830, .125f}}}};
    const std::array regions{Volume{.bounds = {{-1, -1, -1}, {1, 1, 1}}}};
    const auto volumes = upload_compact_volumes(device, std::array{medium}, regions, nullptr, ColorMode::Spectral);
    Kernel1D kernel = [&](BufferWrite<float4> out) {
        using namespace sowilo::dsl;
        const auto lane = dispatch_id().x;
        const SpectralContext spectral{spectra, {450.f + 100.f * cast<float>(lane)}};
        const Float3 origin = float3{}, direction = float3{0, 0, 1};
        volume::Walker walker(volumes, origin, direction, Float{1.f}, UInt{0u}, true, nullptr,
                              volume::QueryRole::Transport, &spectral);
        const auto c = walker.coefficients(Float{0.f});
        out.write(lane, make_float4(extract<0>(c.absorption.load()), extract<0>(c.emission.load()),
                                    extract<0>(c.scattering.load()), Float{0.f}));
    };
    const auto values = run(device, kernel, 3);
    for (unsigned i = 0; i < values.size(); ++i) {
        const double absorption = i == 1 ? 0. : .5;
        near(values[i][0], absorption, 0., "native albedo outside authored wavelengths");
        near(values[i][2], .5 - absorption, 0., "native albedo scattering complementary to absorption");
        near(values[i][1], .125 + absorption * observer_y_integral() * peak_planck(450. + 100. * i, 3000.), 2e-4,
             "white albedo suppressed thermal but preserved ordinary emission");
    }
}
} // namespace

int main(int argc, char **argv) {
    try {
        const std::string_view backend = argc > 1 ? argv[1] : "interpreter";
        const auto device = sowilo::test::device(backend);
        const auto spectra = prepare_spectral_resources(device);
        const auto samples = backend == "interpreter" ? 1024u : 4096u;
        const std::string_view test = argc > 2 ? argv[2] : "density";
        if (test == "density")
            density(device, spectra, samples);
        else if (test == "density_contracts")
            density_contracts(device, spectra, samples);
        else if (test == "density_dt" || test == "density_rt" || test == "density_rrt") {
            if (argc != 4) throw std::invalid_argument("density tracking requires a wavelength index in [0, 3]");
            std::size_t parsed = 0;
            const auto wavelength = std::stoul(argv[3], &parsed);
            if (parsed != std::string_view{argv[3]}.size() || wavelength >= wavelength_count)
                throw std::invalid_argument("density wavelength index must be in [0, 3]");
            const auto method = test == "density_dt"   ? TransmittanceKind::Delta
                                : test == "density_rt" ? TransmittanceKind::Ratio
                                                       : TransmittanceKind::ResidualRatio;
            density_tracking(device, spectra, samples, method, unsigned(wavelength));
        } else if (test == "fields") {
            spectral_bound_diagnostics(device, spectra);
            spatial_fields(device, spectra, samples);
            albedo_only_shadow(device, spectra);
            independent_source_grid(device, spectra, samples);
        } else if (test == "thermal") {
            thermal_points(device, spectra);
            thermal_integrals(device, spectra, samples);
            thermal_albedo(device, spectra);
        } else
            throw std::invalid_argument("unknown spectral grid test");
        std::cout << "spectral grid " << test << " checks passed\n";
        return 0;
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
