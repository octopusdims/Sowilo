#include "core/spectral_sampling.hpp"
#include "medium/density_grid.hpp"
#include "scene/volume_resources.hpp"
#include "test_device.hpp"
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
                        const std::array<ExpectedTracking, density_cases> &expected, unsigned samples) {
    for (const auto method : {TransmittanceKind::Delta, TransmittanceKind::Ratio, TransmittanceKind::ResidualRatio}) {
        Kernel1D kernel = [&](BufferWrite<float4> out) {
            using namespace sowilo::dsl;
            const auto lane = dispatch_id().x, group = lane / samples;
            const auto ray = grid_ray(group);
            const SpectralContext spectral{spectra, {grid_wavelength(group)}};
            Var<unsigned> invalid = 0u;
            volume::QueryStatistics queries;
            const auto value = volume::transmittance(volumes, ray.origin, ray.direction, Float{ray_length},
                                                     sampling::pcg_hash(lane + 239u), invalid, UInt{0u}, method,
                                                     {.roulette = false, .statistics = &queries}, &spectral);
            out.write(lane, make_float4(extract<0>(value), extract<2>(value), cast<float>(invalid.load()),
                                        cast<float>(queries.extinction_queries.load())));
        };
        const auto values = run(device, kernel, density_cases * samples);
        for (unsigned group = 0; group < density_cases; ++group) {
            const auto ref = expected[group];
            const double variance = method == TransmittanceKind::Delta   ? ref.dt_variance
                                    : method == TransmittanceKind::Ratio ? ref.rt_variance
                                                                         : ref.rrt_variance;
            double sum = 0., square = 0., candidates = 0.;
            for (unsigned i = 0; i < samples; ++i) {
                const auto row = values[group * samples + i];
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
            near(measured_variance, variance, .5 * variance + 3e-6,
                 "DT/RT/RRT variance disagrees with Poisson moments");
            check((candidates > 0.) == (variance > 0.), "analytic-only wavelengths changed the candidate query count");
        }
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

void density(const Device &device, const SpectralResources &spectra, unsigned samples) {
    const GridRamp fixture;
    const auto volumes = fixture.upload(device);
    certified_cell_exit(device);
    const auto expected = grid_interval_certificates(device, spectra, fixture, volumes);
    grid_transmittance(device, spectra, volumes, expected, samples);
    boundary_grid_overflow(device, spectra, fixture);
    grid_collision_and_source(device, spectra, fixture, samples);
}

} // namespace

int main(int argc, char **argv) {
    try {
        const std::string_view backend = argc > 1 ? argv[1] : "interpreter";
        const auto device = sowilo::test::device(backend);
        const auto spectra = prepare_spectral_resources(device);
        const auto samples = backend == "interpreter" ? 1024u : 4096u;
        if (argc > 2 && std::string_view(argv[2]) != "density")
            throw std::invalid_argument("unknown spectral grid test");
        density(device, spectra, samples);
        std::cout << "spectral grid density checks passed\n";
        return 0;
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
