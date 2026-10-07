#include "reference/gpu_volumes.hpp"
#include "volume/direct_sampling.hpp"
#include "test_device.hpp"
#include "reference/volume_query.hpp"
#include <array>
#include <cmath>
#include <iostream>
#include <limits>
#include <string>

using namespace sowilo;
using namespace runes;
using sowilo::test::require;
namespace {
void check(bool condition, const std::string &message) {
    if (!condition) throw std::runtime_error(message);
}
void near(double value, double expected, double tolerance, const std::string &message) {
    check(std::isfinite(value) && std::abs(value - expected) <= tolerance,
          message + ": " + std::to_string(value) + " != " + std::to_string(expected));
}
struct ProposalCase {
    float begin, end, projection, height, origin = 0, transform_scale = 1;
    bool valid = true, nearly_uniform = false;
};
LegacyGpuVolumes region(const ProposalCase &c) {
    GpuVolume v;
    v.bounds = {{c.begin * c.transform_scale, -2, -2}, {c.end * c.transform_scale, 2, 2}};
    v.world_to_local(0, 0) = c.transform_scale;
    v.world_to_local(0, 3) = -c.origin * c.transform_scale;
    v.sigma_s = {1, 1, 1};
    LegacyGpuVolumes result;
    result.regions.push_back(v);
    result.scattering = true;
    return result;
}
void proposal_test(Device &device) {
    const std::array cases{ProposalCase{0, 1, 1e8f, 1, 0, 1, true, true},
                           ProposalCase{0, 1, -1e8f, 1, 0, 1, true, true},
                           ProposalCase{.25f, .250001f, 1e4f, 1, 0, 1, true, true},
                           ProposalCase{1e6f, 1e6f + 1, 1e6f + 1e4f, 1, 0, 1, true, true},
                           ProposalCase{0, 1, 16, 1, 1e8f, 2},
                           ProposalCase{0, 1, .5f, 1},
                           ProposalCase{0, 1e20f, -1, 1},
                           ProposalCase{0, 1, .5f, 0, 0, 1, false},
                           ProposalCase{0, 1, std::numeric_limits<float>::infinity(), 1, 0, 1, false}};
    constexpr unsigned count = 64, fields = 2;
    auto output = device.create_buffer<float3>(count * cases.size() * fields);
    Kernel1D kernel = [=](BufferWrite<float3> out) {
        using namespace sowilo::gpu;
        const auto id = dispatch_id().x;
        const auto u = (cast<float>(id) + .5f) / float(count);
        for (unsigned i = 0; i < cases.size(); ++i) {
            const auto &c = cases[i];
            const auto volumes = region(c);
            const volume::reference::MediumRayQuery query(volumes, Float3{float3{c.origin, 0, 0}},
                                                          Float3{float3{1, 0, 0}}, Float{c.end});
            const volume::EquiangularProposal proposal(query, Float3{float3{c.origin + c.projection, c.height, 0}});
            const auto t = proposal.sample(u);
            const auto q = proposal.density(t);
            const auto index = id * unsigned(cases.size() * fields) + i * fields;
            out.write(index, make_float3(t, q.log_value.load(), q.value.load()));
            out.write(index + 1u, make_float3(cast<float>(proposal.valid.load()), cast<float>(q.supported.load()),
                                              proposal.end.load() - proposal.begin.load()));
        }
    };
    const auto pipeline = require(device.compile(kernel));
    CommandEncoder commands;
    require(commands.dispatch(pipeline(output), count));
    require(require(device.submit(std::move(commands))).wait());
    const auto result = require(output.download());
    for (unsigned i = 0; i < cases.size(); ++i) {
        const auto &c = cases[i];
        const double begin = c.begin, end = c.end, height = c.height;
        // Reproduce only the stored coordinate difference, then evaluate the
        // physical CDF/PDF in FP64 independently of the inverse implementation.
        const double projection = float(float(c.origin + c.projection) - c.origin);
        const double z0 = begin - projection, z1 = end - projection;
        const double extent = c.valid ? std::atan2(height * (end - begin), height * height + z0 * z1) : 0;
        const double ulp = std::nextafter(c.end, std::numeric_limits<float>::infinity()) - c.end;
        double previous = -std::numeric_limits<double>::infinity(), integral = 0;
        for (unsigned j = 0; j < count; ++j) {
            const auto base = (j * cases.size() + i) * fields;
            const auto value = result[base], flags = result[base + 1];
            near(flags[0], c.valid ? 1 : 0, 0, "equiangular proposal validity case " + std::to_string(i));
            if (!c.valid) {
                near(flags[1], 0, 0, "degenerate proposal has no density support");
                continue;
            }
            check(value[0] >= begin && value[0] < end && value[0] >= previous,
                  "equiangular quantiles must be monotone and stay inside physical support");
            near(flags[1], 1, 0, "sampled point retains proposal support");
            near(flags[2], end - begin, 0, "transformed bounds retain world-distance parameterization");
            const double t = value[0], z = t - projection;
            const double pdf = height / (extent * (height * height + z * z));
            const double cdf = std::atan2(height * (t - begin), height * height + z0 * z) / extent;
            const double u = (j + .5) / count;
            near(cdf, u, std::max(3e-5, 1.2 * ulp * pdf), "physical CDF of sampled quantile case " + std::to_string(i));
            near(value[1], std::log(pdf), 3e-5, "finite logarithmic equiangular density");
            near(value[2] / pdf, 1, 4e-5, "finite equiangular density");
            if (c.nearly_uniform)
                near(t, begin + u * (end - begin), std::max(2e-5 * (end - begin), ulp),
                     "far-anchor/thin-interval quantile must not collapse to an endpoint");
            integral += ((t - begin) / (end - begin)) / (pdf * (end - begin));
            previous = t;
        }
        // For the almost uniform proposals, stratified E-only quadrature of
        // normalized f(t)=t must integrate to 1/2. The old absolute-angle
        // inverse instead placed every far-anchor sample at end and gave 1.
        if (c.nearly_uniform || i == 4 || i == 5)
            near(integral / count, .5, std::max(2e-4, ulp / (end - begin)), "E-only linear integral");
    }
    std::cout << "far-anchor, thin, transformed and finite equiangular proposals passed\n";
}

void carrier_test(Device &device) {
    const auto empty = upload_compact_volumes(device, {}, {});
    constexpr unsigned count = 10;
    auto output = device.create_buffer<float3>(count);
    Kernel1D kernel = [=](BufferWrite<float3> out) {
        using namespace sowilo::gpu;
        volume::ScaledRgbCarrier signed_carrier(Float3{float3{-2, 3, -4}});
        out.write(0u, signed_carrier.weighted(Float3{float3{.5f, -2, 0}}, volume::natural_log(Float{2.f})));
        volume::ScaledRgbCarrier wide(Float3{float3{-1, 1e30f, 0}});
        out.write(1u, wide.weighted(Float3{float3{1e-20f, 0, 0}}, volume::natural_log(Float{1e20f})));
        wide.multiply(Float3{float3{1e-20f, 0, 0}});
        out.write(2u, wide.weighted(Float3{float3{1, 1, 1}}, volume::natural_log(Float{1e20f})));
        volume::ScaledRgbCarrier attenuation(Float3{float3{-2, 3, 0}});
        attenuation.attenuate(Float3{float3{.3f, .7f, 1}}, Float{2.f});
        out.write(3u, attenuation.weighted(Float3{float3{1, 1, 1}}, Float{0.f}));
        signed_carrier.attenuate(Float3{float3{1e20f, 1e20f, 1e20f}}, Float{1e20f});
        out.write(4u, signed_carrier.weighted(Float3{float3{1, 1, 1}}, Float{0.f}));
        out.write(5u, make_float3(cast<float>(signed_carrier.nonzero.load()),
                                  cast<float>(finite3(signed_carrier.direction.load())),
                                  volume::absolute_max_component(signed_carrier.direction.load())));
        volume::NullPathLikelihood likelihood;
        likelihood.null_event(Float{.25f});
        likelihood.null_event(Float{0.f});
        volume::DistanceDensity q;
        q.value.store(1.f);
        q.log_value.store(0.f);
        q.supported.store(true);
        volume::DiscreteProbability alpha;
        alpha.value.store(.5f);
        out.write(6u, make_float3(volume::distance_mis_weight(likelihood, Float{1.f}, Float{1.f}, q, alpha),
                                  volume::distance_mis_weight(likelihood, Float{1.f}, Float{1.f}, q, alpha, false),
                                  cast<float>(likelihood.supported.load())));
        wide.multiply(Float3{float3{0, 0, 0}});
        out.write(7u, wide.weighted(Float3{float3{1, 1, 1}}, Float{0.f}));

        Var<std::uint32_t> nonunit = 0u, nonfinite_origin = 0u, nonfinite_incident = 0u;
        const Float3 zero = float3{}, one = float3{1, 1, 1};
        volume::sample_direct_segment(empty, zero, Float3{float3{2, 0, 0}}, Float{1.f}, one, UInt{1u}, nonunit,
                                      UInt{0u}, zero, Bool{false}, Bool{false});
        volume::sample_direct_segment(empty, Float3{float3{std::numeric_limits<float>::infinity(), 0, 0}},
                                      Float3{float3{1, 0, 0}}, Float{1.f}, one, UInt{1u}, nonfinite_origin, UInt{0u},
                                      zero, Bool{false}, Bool{false});
        volume::sample_direct_segment(empty, zero, Float3{float3{1, 0, 0}}, Float{1.f},
                                      Float3{float3{std::numeric_limits<float>::quiet_NaN(), 1, 1}}, UInt{1u},
                                      nonfinite_incident, UInt{0u}, zero, Bool{false}, Bool{false});
        out.write(8u, make_float3(cast<float>(nonunit.load()), cast<float>(nonfinite_origin.load()),
                                  cast<float>(nonfinite_incident.load())));
        out.write(9u, make_float3(cast<float>(wide.nonzero.load()), likelihood.log_null.load(), Float{0.f}));
    };
    const auto pipeline = require(device.compile(kernel));
    CommandEncoder commands;
    require(commands.dispatch(pipeline(output), 1));
    require(require(device.submit(std::move(commands))).wait());
    const auto result = require(output.download());
    const std::array expected{
        float3{-2, -12, 0}, float3{-1, 0, 0}, float3{-1, 0, 0}, float3{-2 * std::exp(-.6f), 3 * std::exp(-1.4f), 0},
        float3{},           float3{0, 1, 0},  float3{0, 1, 0},  float3{}};
    for (unsigned i = 0; i < expected.size(); ++i)
        for (unsigned c = 0; c < 3; ++c)
            near(result[i][c], expected[i][c], 5e-5, "scaled signed carrier/zero null probability");
    for (unsigned c = 0; c < 3; ++c)
        check((result[8][c] > 0) == numerical_checks, "ray/incident diagnostics must follow the compile option");
    near(result[9][0], 0, 0, "zero multiplier clears carrier support");
    near(result[9][1], std::log(.25), 1e-6, "zero pn invalidates support without logging zero");
    std::cout << "scaled signed carrier, zero null probability and finite-input validation passed\n";
}

void dilute_tracking_test(Device &device) {
    const std::array media{Medium{
        .kind = MediumKind::Homogeneous, .sigma_s = {1e-20f, 1e-20f, 1e-20f}, .emission = {1e-20f, 1e-20f, 1e-20f}}};
    const std::array regions{Volume{.medium_index = 0, .bounds = {{0, -2, -2}, {1e20f, 2, 2}}}};
    const auto volumes = upload_compact_volumes(device, media, regions);
    constexpr unsigned count = 256, fields = 4;
    auto output = device.create_buffer<float3>(count * fields);
    Kernel1D kernel = [=](BufferWrite<float3> out) {
        using namespace sowilo::gpu;
        const auto id = dispatch_id().x;
        Var<std::uint32_t> invalid = 0u;
        const auto segment = volume::sample_direct_segment(
            volumes, Float3{float3{}}, Float3{float3{1, 0, 0}}, Float{1e20f}, Float3{float3{-1e-20f, 1e-20f, 0}},
            sampling::pcg_hash(id + 917u), invalid, UInt{0u}, Float3{float3{}}, Bool{true}, Bool{true}, nullptr,
            volume::DirectDistanceTechnique::Distance);
        out.write(id * fields, scale(segment.continuation.throughput.load(), 1e20f));
        out.write(id * fields + 1u, scale(segment.source_radiance.load(), 1e20f));
        out.write(id * fields + 2u, scale(segment.direct_sample.scattering_weight.load(), 1e20f));
        out.write(id * fields + 3u,
                  make_float3(cast<float>(invalid.load()), cast<float>(segment.continuation.collision.scattered.load()),
                              cast<float>(segment.direct_sample.valid.load())));
    };
    const auto pipeline = require(device.compile(kernel));
    CommandEncoder commands;
    require(commands.dispatch(pipeline(output), count));
    require(require(device.submit(std::move(commands))).wait());
    const auto result = require(output.download());
    unsigned scattered = 0;
    for (unsigned i = 0; i < count; ++i) {
        const auto status = result[i * fields + 3];
        near(status[0], 0, 0, "dilute tracking reports no numerical failure");
        for (unsigned c = 0; c < 3; ++c)
            near(result[i * fields][c], std::array{-1.f, 1.f, 0.f}[c], 2e-6,
                 "pure scattering must preserve tiny signed continuation throughput");
        near(status[1], status[2], 0, "Distance-only direct sample reuses the real event");
        if (status[1] > 0) {
            ++scattered;
            for (unsigned c = 0; c < 3; ++c)
                near(result[i * fields + 2][c], std::array{-1.f, 1.f, 0.f}[c], 2e-6,
                     "divide coefficients before multiplying tiny D contribution");
            check(result[i * fields + 1][0] < -.99f && result[i * fields + 1][1] > .99f,
                  "candidate emission must survive multiplication by tiny incident throughput");
        }
        for (unsigned c = 0; c < 3; ++c)
            check(std::isfinite(result[i * fields + 1][c]), "dilute source estimate must remain finite");
    }
    check(scattered > count / 4 && scattered < 3 * count / 4, "dilute fixture must exercise scatter and escape");
    std::cout << "dilute signed continuation/source/direct weights retain normal-range output passed\n";
}
} // namespace
int main(int argc, char **argv) {
    try {
        auto device = sowilo::test::device(argc > 1 ? argv[1] : "interpreter");
        proposal_test(device);
        carrier_test(device);
        dilute_tracking_test(device);
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
