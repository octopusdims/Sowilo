#include "core/spectral_sampling.hpp"
#include "film/response_sampling.hpp"
#include "test_device.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <limits>

namespace {
using namespace sowilo;
using test::require;

void check(bool valid, const char *message) {
    if (!valid) throw std::runtime_error(message);
}

void near(double actual, double expected, double tolerance, const char *message) {
    check(std::isfinite(actual) && std::abs(actual - expected) <= tolerance * (1. + std::abs(expected)), message);
}

void host_curves() {
    const SpectralCurve white{{{360.f, 1.f}, {830.f, 1.f}}};
    near(spectral_curve_luminance(white), 1., 1e-13, "equal-energy Y normalization");
    const SpectralCurve tent{{{550.f, 0.f}, {555.f, 2.f}, {560.f, 0.f}}};
    const double area = (5. / 3.) * (4. + .9949501 + .995);
    near(spectral_curve_luminance(tent), area / 106.85702833032501, 1e-13, "exact spectral luminance integration");
    check(spectral_curve_maximum(tent) == 2.f, "maximum misses a curve knot");
    std::vector<runes::float2> knots;
    const auto a = append_spectral_curve(knots, white), b = append_spectral_curve(knots, tent);
    check(a.offset == 0u && a.count == 2u && b.offset == 2u && b.count == 3u && knots.size() == 5u,
          "curve range does not match packed storage");
    const float nan = std::numeric_limits<float>::quiet_NaN();
    for (const auto &invalid : {SpectralCurve{}, SpectralCurve{{{450, 1}}}, SpectralCurve{{{449, 1}, {449, 2}}},
                                SpectralCurve{{{359, 1}, {450, 2}}}, SpectralCurve{{{450, 1}, {831, 2}}},
                                SpectralCurve{{{450, -1}, {460, 2}}}, SpectralCurve{{{450, 1}, {460, nan}}}}) {
        bool rejected = false;
        try {
            validate_spectral_curve(invalid);
        } catch (const std::invalid_argument &) {
            rejected = true;
        }
        check(rejected, "invalid authored spectrum accepted");
    }
}

void device_curves(runes::Device &device, const SpectralResources &resources) {
    using namespace runes;
    using namespace sowilo::dsl;
    const std::array knots{float2{360.f, 1.f}, float2{830.f, 1.f}, float2{450.f, .5f}, float2{500.f, 2.f},
                           float2{650.f, 0.f}};
    const auto curves = upload_spectral_curves(device, knots);
    const std::array wavelengths{360.f, 450.f, 475.f, 500.f, 550.f, 600.f, 650.f, 830.f};
    const auto input = require(device.create_buffer<float>(wavelengths));
    auto output = device.create_buffer<float4>(wavelengths.size());
    Kernel1D kernel = [&](BufferRead<float> in, BufferWrite<float4> out) {
        const auto i = dispatch_id().x;
        const Wavelength wavelength{in.read(i)};
        const auto sampled = sample_wavelength(cast<float>(i) / float(wavelengths.size()));
        out.write(i, make_float4(evaluate_spectral_curve(curves, UInt{2u}, UInt{3u}, wavelength),
                                 coefficient(resources, Float3{float3{3.f, 2.f, 1.f}}, wavelength), sampled.nm,
                                 evaluate_spectral_curve(curves, UInt{0u}, UInt{0u}, wavelength)));
    };
    const auto pipeline = require(device.compile(kernel, {.fast_math = false}));
    CommandEncoder commands;
    require(commands.dispatch(pipeline(input, output), static_cast<unsigned>(wavelengths.size())));
    require(require(device.submit(std::move(commands))).wait());
    const auto actual = require(output.download());
    const std::array curve{0.f, .5f, 1.25f, 2.f, 4.f / 3.f, 2.f / 3.f, 0.f, 0.f};
    const std::array optical{1.f, 1.f, 1.25f, 1.5f, 2.f, 2.5f, 3.f, 3.f};
    for (std::size_t i = 0; i < wavelengths.size(); ++i) {
        near(actual[i][0], curve[i], 1e-6, "curve interpolation or outside support");
        near(actual[i][1], optical[i], 1e-6, "optical coefficients must use the B/G/R anchors");
        check(actual[i][2] == 360.f + (470.f / wavelengths.size()) * i, "uniform wavelength sample");
        check(actual[i][3] == 0.f, "empty curve reference accessed another curve");
    }
}

void color_round_trip(runes::Device &device, const SpectralResources &resources) {
    using namespace runes;
    using namespace sowilo::dsl;
    constexpr std::array colors{float3{1, 0, 0},          float3{0, 1, 0}, float3{0, 0, 1}, float3{.4f, .6f, .2f},
                                float3{.18f, .18f, .18f}, float3{1, 1, 1}, float3{},        float3{2, 4, 1}};
    constexpr unsigned count = 512;
    const auto input = require(device.create_buffer<float3>(colors));
    auto reflectance_rgb = device.create_buffer<float3>(colors.size() * count);
    auto radiance_rgb = device.create_buffer<float3>(colors.size() * count);
    auto samples = device.create_buffer<float2>(colors.size() * count);
    Kernel1D kernel = [&](BufferRead<float3> colors, BufferWrite<float3> reflected, BufferWrite<float3> emitted,
                          BufferWrite<float2> samples) {
        const auto i = dispatch_id().x;
        const auto wavelength = sample_wavelength((cast<float>(i % count) + .5f) / float(count));
        const auto color = colors.read(i / count);
        const auto response = FilmResponse{};
        const auto albedo = reflectance(resources, color, wavelength);
        const auto radiance = reconstruct_illuminant(resources, color, wavelength);
        reflected.write(i, spectral_film_response(response, resources, wavelength,
                                                  albedo * extract<3>(spectral_observer(resources, wavelength))));
        emitted.write(i, spectral_film_response(response, resources, wavelength, radiance));
        samples.write(i, make_float2(albedo, radiance));
    };
    const auto pipeline = require(device.compile(kernel, {.fast_math = false}));
    CommandEncoder commands;
    require(commands.dispatch(pipeline(input, reflectance_rgb, radiance_rgb, samples),
                              static_cast<unsigned>(colors.size() * count)));
    require(require(device.submit(std::move(commands))).wait());
    const auto reflectance_values = require(reflectance_rgb.download());
    const auto radiance_values = require(radiance_rgb.download());
    const auto spectra = require(samples.download());
    bool signed_rgb = false;
    for (std::size_t c = 0; c < colors.size(); ++c) {
        std::array<double, 3> reflected{}, emitted{};
        for (unsigned i = 0; i < count; ++i) {
            const auto j = c * count + i;
            const auto v = spectra[j];
            check(finite(v) && v[0] >= 0.f && v[0] <= 1.f && v[1] >= 0.f, "nonphysical reconstructed spectrum");
            for (unsigned channel = 0; channel < 3; ++channel) {
                reflected[channel] += double(reflectance_values[j][channel]) / count;
                emitted[channel] += double(radiance_values[j][channel]) / count;
                signed_rgb |= radiance_values[j][channel] < 0.f;
            }
        }
        for (unsigned channel = 0; channel < 3; ++channel) {
            if (std::max({colors[c][0], colors[c][1], colors[c][2]}) <= 1.f)
                near(reflected[channel], colors[c][channel], .001, "bounded reflectance round trip in D65");
            near(emitted[channel], colors[c][channel], .001, "linear/HDR illuminant round trip");
        }
    }
    check(signed_rgb, "spectral film projection clipped negative linear RGB");
}

void dark_reflectance_tail(runes::Device &device, const SpectralResources &resources) {
    using namespace runes;
    auto output = device.create_buffer<float>(1);
    Kernel1D kernel = [&](BufferWrite<float> out) {
        const Float3 dark_blue{float3{1.0647902e-7f, 0.f, 1.6770446e-6f}};
        out.write(0u, sowilo::dsl::reflectance(resources, dark_blue, {Float{830.f}}));
    };
    const auto pipeline = require(device.compile(kernel, {.fast_math = false}));
    CommandEncoder commands;
    require(commands.dispatch(pipeline(output), 1u));
    require(require(device.submit(std::move(commands))).wait());
    // The independent fit evaluates q near -8670.789. The direct FP32 sigmoid cancels to zero.
    near(require(output.download())[0] / 3.3252383e-9, 1., 1e-3, "dark reflectance tail lost to cancellation");
}

void film_order(runes::Device &device, const SpectralResources &resources) {
    using namespace runes;
    const FilmResponse settings{2.f, 6.f, std::array{2.f, 0.f, 0.f, 0.f, 3.f, 0.f, 0.f, 0.f, 4.f}};
    auto output = device.create_buffer<float3>(1);
    Kernel1D kernel = [&](BufferWrite<float3> out) {
        out.write(0u, sowilo::dsl::spectral_film_response(settings, resources, {Float{555.f}}, Float{1.f}));
    };
    auto pipeline = require(device.compile(kernel, {.fast_math = false}));
    CommandEncoder commands;
    require(commands.dispatch(pipeline(output), 1u));
    require(require(device.submit(std::move(commands))).wait());
    const auto value = require(output.download())[0];
    // At 555 nm the raw projected Y is about 4.4. ISO raises it above the clamp.
    const std::array xyz{.5120501 * 6., 6., .005749999 * 6.};
    const std::array expected{2. * (3.2409699419 * xyz[0] - 1.53738317757 * xyz[1] - .498610760293 * xyz[2]),
                              3. * (-.969243636281 * xyz[0] + 1.87596750151 * xyz[1] + .0415550574072 * xyz[2]),
                              4. * (.055630079697 * xyz[0] - .203976958889 * xyz[1] + 1.05697151424 * xyz[2])};
    for (unsigned c = 0; c < 3; ++c)
        near(value[c], expected[c], 1e-6, "spectral Film applies ISO, XYZ clamp and adaptation in order");
}
} // namespace

int main(int argc, char **argv) {
    try {
        host_curves();
        auto device = test::device(argc > 1 ? argv[1] : "interpreter");
        const auto resources = prepare_spectral_resources(device);
        device_curves(device, resources);
        color_round_trip(device, resources);
        dark_reflectance_tail(device, resources);
        film_order(device, resources);
        std::cout << "Spectral curves, RGB2Spec, wavelength sampling and Film projection passed\n";
        return 0;
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
