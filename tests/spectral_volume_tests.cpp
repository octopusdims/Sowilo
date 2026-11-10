#include "core/spectral_sampling.hpp"
#include "light/emitter_sampling.hpp"
#include "scene/volume_resources.hpp"
#include "test_device.hpp"
#include "transport/emission_tracking.hpp"
#include "transport/phase_mixture.hpp"
#include "transport/segment_result.hpp"
#include "transport/transmittance.hpp"

#include <array>
#include <cmath>
#include <iostream>
#include <numbers>
#include <string>
#include <vector>

namespace {
using namespace sowilo;
using namespace runes;
using sowilo::test::require;

void check(bool value, const char *message) {
    if (!value) throw std::runtime_error(message);
}

void near(double actual, double expected, const char *message, double tolerance = 3e-5) {
    if (!std::isfinite(actual) || std::abs(actual - expected) > tolerance)
        throw std::runtime_error(std::string(message) + " actual=" + std::to_string(actual) +
                                 " expected=" + std::to_string(expected));
}

template <class Kernel>
std::vector<float4> run(const Device &device, const Kernel &kernel, unsigned lanes, unsigned rows = 1) {
    auto output = device.create_buffer<float4>(std::size_t(lanes) * rows);
    const auto pipeline = require(device.compile(kernel, {.fast_math = false}));
    CommandEncoder commands;
    require(commands.dispatch(pipeline(output), lanes));
    require(require(device.submit(std::move(commands))).wait());
    return require(output.download());
}

double source_integral(double extinction, double length) {
    return extinction == 0. ? length : -std::expm1(-extinction * length) / extinction;
}

void overlapping_intervals(const Device &device, const SpectralResources &spectra) {
    std::array<Medium, 3> media;
    for (auto &medium : media) medium.kind = MediumKind::Homogeneous;
    media[0].sigma_a_spectrum = SpectralCurve{{{450.f, .2f}, {650.f, .8f}}};
    media[0].emission_spectrum = SpectralCurve{{{450.f, 1.f}, {650.f, 3.f}}};
    media[1].sigma_a = {.75f, .5f, .25f};
    media[1].emission_spectrum = SpectralCurve{{{360.f, .5f}, {830.f, .5f}}};
    media[2].sigma_a = {.125f, .125f, .125f};
    const auto transform = runes::matrix_from_rows<4>({1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 2, 1, 0, 0, 0, 1});
    const std::array regions{
        Volume{.bounds = {{-1, -1, 0}, {1, 1, 2}}},
        Volume{.medium_index = 1, .bounds = {{-1, -1, 0}, {1, 1, 1}}, .object_to_world = transform},
        Volume{.medium_index = 2, .boundary_medium = true}};
    const auto volumes = upload_compact_volumes(device, media, regions, nullptr, ColorMode::Spectral);
    constexpr unsigned rows = 3;
    Kernel1D kernel = [&](BufferWrite<float4> out) {
        using namespace sowilo::dsl;
        const auto lane = dispatch_id().x;
        const SpectralContext spectral{spectra, {450.f + 100.f * cast<float>(lane % 4u)}};
        Var<unsigned> identity = 0u, invalid = 0u;
        if_(lane >= 4u, [&] { identity.store(3u); });
        const Float3 origin = float3{0, 0, -1}, direction = float3{0, 0, 1};
        const Float limit = 5.f;
        auto tr = [&](TransmittanceKind kind) {
            return volume::transmittance(volumes, origin, direction, limit, UInt{93u}, invalid, identity.load(),
                                         volume::TransmittanceMethod{kind}, {}, &spectral);
        };
        const auto dt = tr(TransmittanceKind::Delta), rt = tr(TransmittanceKind::Ratio),
                   rrt = tr(TransmittanceKind::ResidualRatio);
        const Float3 incident = float3{.75f, .75f, .75f};
        Var<float3> beta = incident;
        const auto source = volume::emission_integral(volumes, origin, direction, limit, beta, UInt{31u}, invalid,
                                                      identity.load(), nullptr, &spectral);
        const auto segment =
            volume::sample_collision_segment(volumes, origin, direction, limit, incident, UInt{31u}, invalid,
                                             identity.load(), nullptr, nullptr, false, &spectral);
        out.write(lane * rows,
                  make_float4(extract<0>(dt), extract<0>(rt), extract<0>(rrt), cast<float>(invalid.load())));
        out.write(lane * rows + 1u, pack(source, extract<0>(beta.load())));
        out.write(lane * rows + 2u, make_float4(extract<0>(segment.continuation.throughput.load()),
                                                extract<0>(segment.source_radiance.load()),
                                                cast<float>(segment.continuation.event.load()), extract<2>(rrt)));
    };
    const auto values = run(device, kernel, 8, rows);
    for (unsigned lane = 0; lane < 8; ++lane) {
        const double nm = 450. + 100. * (lane % 4);
        const double a = nm <= 650. ? .2 + .6 * (nm - 450.) / 200. : 0.;
        const double b = std::min(.75, .25 + .25 * (nm - 450.) / 100.);
        const double c = lane >= 4 ? .125 : 0.;
        const double j = nm <= 650. ? 1. + 2. * (nm - 450.) / 200. : 0.;
        const std::array extinction{c, a + c, a + b + c, b + c, c};
        const std::array emission{0., j, j + .5, .5, 0.};
        double beta = .75, source = 0.;
        for (unsigned interval = 0; interval < extinction.size(); ++interval) {
            source += beta * emission[interval] * source_integral(extinction[interval], 1.);
            beta *= std::exp(-extinction[interval]);
        }
        const auto *value = values.data() + lane * rows;
        for (unsigned method = 0; method < 3; ++method)
            near(value[0][method], beta / .75, "homogeneous DT/RT/RRT are exact at fixed wavelength");
        check(value[0][3] == 0.f, "overlapping spectral regions reported a numerical failure");
        for (unsigned channel = 0; channel < 3; ++channel)
            near(value[1][channel], source, "source integral across transformed and boundary regions");
        near(value[1][3], beta, "source integral updates continuation transmittance");
        near(value[2][0], beta, "pure absorption collision segment uses the exact escape weight");
        near(value[2][1], source, "pure absorption collision segment integrates the same source");
        check(value[2][2] == float(sowilo::dsl::volume::MediumEvent::Escape), "pure absorption has no collision event");
        near(value[2][3], value[0][2], "spectral transmittance transport lanes disagree", 0.);
    }
}

struct Moments {
    double sum{}, squares{};
    void add(double value) {
        check(std::isfinite(value) && value >= 0., "nonfinite or negative monochromatic estimator");
        sum += value;
        squares += value * value;
    }
    void expect(unsigned count, double expected, const char *message) const {
        const auto mean = sum / count;
        const auto error = std::sqrt(std::max(0., squares / count - mean * mean) / (count - 1.));
        near(mean, expected, message, 6. * error + 2e-4);
    }
};

void collision_estimates(const Device &device, const SpectralResources &spectra) {
    Medium medium{.kind = MediumKind::Homogeneous, .sigma_a = {.3f, .3f, .3f}};
    medium.sigma_s_spectrum = SpectralCurve{{{450.f, .9f}, {550.f, .9f}}};
    medium.emission = {.4f, .4f, .4f};
    const std::array regions{Volume{.bounds = {{-1, -1, 0}, {1, 1, 2}}}};
    const auto volumes = upload_compact_volumes(device, std::array{medium}, regions, nullptr, ColorMode::Spectral);
    constexpr unsigned samples = 2048;
    Kernel1D kernel = [&](BufferWrite<float4> out) {
        using namespace sowilo::dsl;
        const auto i = dispatch_id().x;
        Var<float> nm = 500.f;
        if_(i >= samples, [&] { nm.store(750.f); });
        const SpectralContext spectral{spectra, {nm.load()}};
        const Float3 origin = float3{0, 0, -1}, direction = float3{0, 0, 1}, incident = float3{1, 1, 1};
        Var<unsigned> invalid = 0u;
        const auto segment = volume::sample_collision_segment(volumes, origin, direction, Float{4.f}, incident,
                                                              sampling::pcg_hash(i + 917u), invalid, UInt{0u}, nullptr,
                                                              nullptr, false, &spectral);
        const auto beta = extract<0>(segment.continuation.throughput.load());
        Var<float> scattered = 0.f, escaped = 0.f;
        if_else(
            segment.continuation.collision.scattered.load(), [&] { scattered.store(beta); },
            [&] { escaped.store(beta); });
        out.write(i, make_float4(scattered.load(), escaped.load(), extract<0>(segment.source_radiance.load()),
                                 cast<float>(invalid.load())));
    };
    const auto values = run(device, kernel, 2 * samples);
    const auto observer = require(spectra.observer.download());
    for (unsigned group = 0; group < 2; ++group) {
        std::array<Moments, 3> moments;
        for (unsigned i = 0; i < samples; ++i) {
            const auto &value = values[group * samples + i];
            check(value[3] == 0.f, "weighted spectral collision reported numerical failure");
            for (unsigned c = 0; c < 3; ++c) moments[c].add(value[c]);
        }
        const double sigma_s = group == 0 ? .9 : 0., sigma_t = .3 + sigma_s;
        moments[0].expect(samples, sigma_s * source_integral(sigma_t, 2.), "spectral weighted scattering probability");
        moments[1].expect(samples, std::exp(-2. * sigma_t), "spectral weighted escape probability");
        const auto nm = group == 0 ? 500 : 750;
        const double source = .4 * observer[(nm - 360) / 5][3]; // A neutral RGB illuminant is scaled D65.
        moments[2].expect(samples, source * source_integral(sigma_t, 2.), "spectral source before first collision");
    }
}

double hg(double cosine, double g) {
    const double d = 1. + g * g - 2. * g * cosine;
    return (1. - g * g) / (4. * std::numbers::pi * d * std::sqrt(d));
}

void cross_anchor_scattering(const Device &device, const SpectralResources &spectra) {
    auto material = std::make_shared<MediumMaterial>();
    material->name = "cross-anchor scattering";
    material->extinction = {1.f, 0.f, 0.f};
    material->albedo = field_constant(Vec3{0.f, 1.f, 0.f});
    const std::array media{Medium{.kind = MediumKind::Homogeneous, .material = material}};
    const std::array regions{Volume{.bounds = {{-1, -1, -1}, {1, 1, 1}}}};
    const auto volumes = upload_compact_volumes(device, media, regions, nullptr, ColorMode::Spectral);
    check(volumes.scattering(), "disjoint RGB anchors can scatter between those wavelengths");
    Kernel1D kernel = [&](BufferWrite<float4> out) {
        using namespace sowilo::dsl;
        const auto lane = dispatch_id().x;
        const SpectralContext spectral{spectra, {550.f + 50.f * cast<float>(lane)}};
        const Float3 origin = float3{}, direction = float3{0, 0, 1};
        Var<unsigned> invalid = 0u;
        volume::PhaseMixture phase(volumes, origin, UInt{0u}, false, &spectral);
        const auto tr = volume::transmittance(volumes, origin, direction, Float{1.f}, UInt{97u}, invalid, UInt{0u}, {},
                                              {}, &spectral);
        out.write(lane, make_float4(extract<0>(phase.scattering_coefficient()), extract<0>(tr),
                                    cast<float>(phase.cached_regions()), cast<float>(invalid.load())));
    };
    const auto values = run(device, kernel, 3);
    for (unsigned lane = 0; lane < 3; ++lane) {
        const double t = .5 * lane;
        near(values[lane][0], t * (1. - t), "spectral scattering is the product of independently lifted coefficients");
        near(values[lane][1], std::exp(-t), "cross-anchor scattering leaves extinction unchanged");
        check(values[lane][2] == (lane == 1 ? 1.f : 0.f) && values[lane][3] == 0.f,
              "cross-anchor phase support is wavelength-conditioned");
    }
}

void phase_overflow(const Device &device, const SpectralResources &spectra) {
    std::array<Medium, 4> media;
    for (auto &medium : media) medium.kind = MediumKind::Homogeneous;
    media[0].sigma_s = {1.f, .2f, 0.f};
    media[0].g = .5f;
    media[1].sigma_s_spectrum = SpectralCurve{{{360.f, .4f}, {830.f, .4f}}};
    media[1].g = -.3f;
    auto dual = std::make_shared<MediumPhase>();
    dual->kind = PhaseKind::DualHg;
    dual->g1 = field_constant(.6f);
    dual->g2 = field_constant(-.4f);
    dual->weight = field_constant(.25f);
    auto dual_material = std::make_shared<MediumMaterial>();
    dual_material->extinction = {1.4f, .6f, .2f};
    dual_material->albedo = field_constant(Vec3{.3f, .9f, .1f});
    dual_material->phase = dual;
    media[2].material = dual_material;
    auto rayleigh = std::make_shared<MediumPhase>();
    rayleigh->kind = PhaseKind::Rayleigh;
    auto rayleigh_material = std::make_shared<MediumMaterial>();
    rayleigh_material->extinction_spectrum = SpectralCurve{{{450.f, 1.f}, {650.f, 2.f}}};
    rayleigh_material->albedo_spectrum = SpectralCurve{{{450.f, .4f}, {650.f, .8f}}};
    rayleigh_material->phase = rayleigh;
    media[3].material = rayleigh_material;
    std::vector<Volume> regions;
    for (unsigned i = 0; i < 68; ++i) regions.push_back({.medium_index = i % 4, .bounds = {{-1, -1, -1}, {1, 1, 1}}});
    const auto volumes = upload_compact_volumes(device, media, regions, nullptr, ColorMode::Spectral);
    check(volumes.region_count() == 68, "spectral-only material scattering was culled before upload");
    constexpr unsigned rows = 3;
    Kernel1D kernel = [&](BufferWrite<float4> out) {
        using namespace sowilo::dsl;
        const auto lane = dispatch_id().x;
        const SpectralContext spectral{spectra, {450.f + 50.f * cast<float>(lane)}};
        const Float3 point = float3{}, w = float3{0, 0, 1}, wi = float3{.8f, 0, .6f};
        volume::PhaseMixture phase(volumes, point, UInt{0u}, true, &spectral);
        const auto evaluated = phase.evaluate(w, wi);
        const auto direction = phase.sample(w, Float{.72f}, Float{.25f}, Float{.5f});
        const auto sampled = phase.evaluate(w, direction);
        const auto moment = phase.proposal_first_moment(w);
        out.write(lane * rows, pack(phase.scattering_coefficient(), evaluated.pdf.value));
        out.write(lane * rows + 1u, pack(evaluated.value, extract<2>(moment.direction)));
        out.write(lane * rows + 2u, make_float4(extract<2>(direction), sampled.pdf.value,
                                                cast<float>(phase.overflowed()), cast<float>(phase.cached_regions())));
    };
    const auto values = run(device, kernel, 5, rows);
    for (unsigned lane = 0; lane < 5; ++lane) {
        const double t = lane * .5;
        const bool low = t <= 1.;
        const double f = low ? .2 * t : std::lerp(.2, 1., t - 1.);
        const double ext = low ? std::lerp(.2, .6, t) : std::lerp(.6, 1.4, t - 1.);
        const double albedo = low ? std::lerp(.1, .9, t) : std::lerp(.9, .3, t - 1.);
        const double dual_s = ext * albedo, rayleigh_s = (1. + .5 * t) * (.4 + .2 * t);
        const double total = f + .4 + dual_s + rayleigh_s;
        auto expected = [&](double cosine) {
            const double d = .25 * hg(cosine, .6) + .75 * hg(cosine, -.4);
            const double r = 3. * (1. + cosine * cosine) / (16. * std::numbers::pi);
            return (f * hg(cosine, .5) + .4 * hg(cosine, -.3) + dual_s * d + rayleigh_s * r) / total;
        };
        const auto *value = values.data() + lane * rows;
        for (unsigned channel = 0; channel < 3; ++channel) {
            near(value[0][channel], 17. * total, "spectral scattering coefficient for all overlapping regions", 1e-4);
            near(value[1][channel], expected(.6), "spectral HG, dual HG and Rayleigh phase evaluation");
        }
        near(value[0][3], expected(.6), "spectral phase PDF follows sampled scattering coefficients");
        near(value[1][3], (.5 * f - .3 * .4 + dual_s * (.25 * .6 - .75 * .4)) / total,
             "spectral phase first moment follows full proposal mass");
        near(value[2][1], expected(value[2][0]), "spectral sampled direction uses full mixture PDF");
        check(value[2][2] == (lane == 0 ? 0.f : 1.f) && value[2][3] == (lane == 0 ? 51.f : 64.f),
              "zero-band and overflow phase paths use the wavelength-conditioned active set");
    }
}

double band_luminance(double center, double amplitude) {
    double integral = 0.;
    for (unsigned i = 0; i + 1 < cie.size(); ++i)
        for (double t : {.5 - .5 / std::sqrt(3.), .5 + .5 / std::sqrt(3.)}) {
            const double nm = 360. + 5. * (i + t);
            const double source = amplitude * std::max(0., 1. - std::abs(nm - center) / 20.);
            integral += 2.5 * source * std::lerp(cie[i][1], cie[i + 1][1], t);
        }
    return integral;
}

void overlapping_emitter_pdf(const Device &device, const SpectralResources &spectra) {
    std::array<Medium, 2> media;
    for (auto &medium : media) medium.kind = MediumKind::Homogeneous;
    media[0].emission_spectrum = SpectralCurve{{{435.f, 0.f}, {455.f, 2.f}, {475.f, 0.f}}};
    media[1].emission_spectrum = SpectralCurve{{{595.f, 0.f}, {615.f, 1.f}, {635.f, 0.f}}};
    const std::array regions{Volume{.bounds = {{-1, -1, 1}, {1, 1, 3}}},
                             Volume{.medium_index = 1, .bounds = {{-1, -1, 2}, {1, 1, 4}}}};
    const auto volumes = upload_compact_volumes(device, media, regions, nullptr, ColorMode::Spectral);
    check(volumes.emitter_count() == 2, "narrow spectral emitters lost direction-proposal support");
    Kernel1D kernel = [&](BufferWrite<float4> out) {
        using namespace sowilo::dsl;
        const auto lane = dispatch_id().x;
        const SpectralContext spectral{spectra, {455.f + 80.f * cast<float>(lane)}};
        const Float3 origin = float3{}, direction = float3{0, 0, 1};
        Var<unsigned> invalid = 0u, rng = 379u;
        const auto pdf = volume::emission_direction_pdf(volumes, origin, direction, invalid);
        const auto draw = volume::sample_emission_direction(volumes, origin, rng, invalid);
        Var<float3> beta = float3{1, 1, 1};
        const auto source = volume::emission_integral(volumes, origin, direction, Float{5.f}, beta, UInt{72u}, invalid,
                                                      UInt{0u}, nullptr, &spectral);
        out.write(lane, make_float4(pdf.value, draw.pdf.value.load(), extract<0>(source), cast<float>(invalid.load())));
    };
    const auto values = run(device, kernel, 3);
    const auto a = band_luminance(455., 2.), b = band_luminance(615., 1.);
    const double expected = (a * (27. - 1.) + b * (64. - 8.)) / (3. * 8. * (a + b));
    for (unsigned lane = 0; lane < 3; ++lane) {
        near(values[lane][0], expected, "angular PDF marginalizes both complete proposal boxes");
        check(values[lane][1] > 0.f && values[lane][1] == values[0][1],
              "volume direction sample support depends on wavelength");
        near(values[lane][2],
             lane == 0   ? 4.
             : lane == 1 ? 0.
                         : 2.,
             "angular proposal and physical narrowband source use independent support");
        check(values[lane][3] == 0.f, "overlapping spectral emitters reported numerical failure");
    }
}
} // namespace

int main(int argc, char **argv) {
    try {
        const auto device = sowilo::test::device(argc > 1 ? argv[1] : "interpreter");
        const auto spectra = prepare_spectral_resources(device);
        overlapping_intervals(device, spectra);
        collision_estimates(device, spectra);
        cross_anchor_scattering(device, spectra);
        phase_overflow(device, spectra);
        overlapping_emitter_pdf(device, spectra);
        std::cout << "spectral homogeneous intervals, source and scattering checks passed\n";
        return 0;
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
