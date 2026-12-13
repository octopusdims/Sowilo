#include "film/display.hpp"
#include "test_device.hpp"
#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <iostream>
#include <limits>

namespace {
using namespace sowilo;
void check(bool b, const char *m) {
    if (!b) throw std::runtime_error(m);
}
template <typename F> void rejects(F f) {
    try {
        f();
    } catch (const std::exception &) {
        return;
    }
    throw std::runtime_error("display accepted an invalid input");
}
void colors(runes::Device &device) {
    std::vector<Vec3> sums;
    // Sweep f32 exponents, including subnormals and negative/zero channels.
    for (unsigned exponent = 0; exponent < 255; ++exponent)
        for (unsigned mantissa : {0u, 1u, 0x3fffffu, 0x7fffffu}) {
            const auto value = std::bit_cast<float>((exponent << 23u) | mantissa);
            sums.push_back({value, -value, value * .5f});
        }
    for (float v : {0.f, -0.f, .0031308f, .0031308f / (1.f - .0031308f), .18f, 1.f, 100.f})
        sums.push_back({std::nextafter(v, 0.f), v, std::nextafter(v, 1.f)});
    // Dense midtone sweep also exercises every quantization boundary.
    for (unsigned i = 0; i < 2048; ++i) {
        float v = float(i) / 2048.f * 8.f;
        sums.push_back({v, v * .25f, v * 4.f});
    }
    const auto width = static_cast<unsigned>(sums.size());
    Display display{device, width, 1};
    unsigned max_error = 0;
    for (unsigned spp : {1u, 7u, 16777217u, std::numeric_limits<unsigned>::max()}) {
        const Film cpu{width, 1, sums, spp};
        const auto device_film = DeviceFilmView::upload(device, cpu);
        for (float ev : {-1074.f, -150.f, -100.f, -20.f, 0.f, .25f, 10.f, 99.f, 100.f, 100.01f, 149.f, 1023.f})
            for (auto view : {ToneMapping::Standard, ToneMapping::Reinhard}) {
                const ToneSettings settings{ev, view};
                const auto expected = display_pixels(cpu, settings);
                const auto result = sowilo::test::require(display.convert(device_film, settings).download());
                for (std::size_t i = 0; i < result.size(); ++i) {
                    check(result[i][3] == 1.f, "display alpha changed");
                    for (unsigned c = 0; c < 3; ++c) {
                        check(std::isfinite(result[i][c]), "nonfinite display value");
                        const auto actual = std::lround(result[i][c] * 255.f);
                        const auto error = static_cast<unsigned>(std::abs(actual - expected[3 * i + c]));
                        max_error = std::max(max_error, error);
                        if (error > 1)
                            throw std::runtime_error("color error at pixel " + std::to_string(i) + " view " +
                                                     std::string(tone_mapping_name(view)) + " EV " +
                                                     std::to_string(ev) + " SPP " + std::to_string(spp) + " error " +
                                                     std::to_string(error));
                    }
                }
                const auto stats = display.statistics();
                const auto transferred = ev > 100.f ? width : 0u;
                check(stats.downloaded_bytes == transferred * sizeof(runes::float3) * 2 &&
                          stats.uploaded_bytes == transferred * sizeof(runes::float4),
                      "unexpected display transfer volume");
                check(stats.cpu_ms >= 0 && (!stats.gpu_ms || *stats.gpu_ms >= 0), "invalid display timings");
            }
        rejects([&] { (void)display.convert(device_film, {1024.f}); });
        rejects([&] { (void)display.convert(device_film, {-1075.f}); });
        rejects([&] { (void)display.convert(device_film, {std::numeric_limits<float>::quiet_NaN()}); });
        rejects([&] { (void)display.convert(device_film, {0.f, static_cast<ToneMapping>(99)}); });
    }
    rejects([&] { (void)display.convert(DeviceFilmView{}); });
    const auto other = DeviceFilmView::upload(device, Film{1, 1, {{1, 2, 3}}, 1});
    rejects([&] { (void)display.convert(other); });
    std::cout << "device/CPU display maximum channel error: " << max_error << " code value(s)\n";
}
void lifetime(runes::Device &device) {
    const auto view = [&] { return DeviceFilmView::upload(device, Film{1, 1, {{2, 4, 8}}, 2}); }();
    check(view.valid() && view.download().average(0)[2] == 4.f, "owned film upload expired");
}
void dither_tile(runes::Device &device) {
    // Exercise both coordinate axes and wrapping; a 1D color sweep cannot
    // detect a transposed or differently anchored device threshold texture.
    constexpr unsigned width = 131, height = 137;
    const float encoded = 128.25f / 255.f;
    const float linear = std::pow((encoded + .055f) / 1.055f, 2.4f);
    const Film film{width, height, std::vector<Vec3>(width * height, {linear, linear, linear}), 1};
    const auto device_film = DeviceFilmView::upload(device, film);
    Display display{device, width, height};
    const auto expected = display_pixels(film);
    const auto first = sowilo::test::require(display.convert(device_film).download());
    const auto second = sowilo::test::require(display.convert(device_film).download());
    for (std::size_t i = 0; i < first.size(); ++i)
        for (unsigned c = 0; c < 3; ++c) {
            check(std::lround(first[i][c] * 255.f) == expected[i * 3 + c],
                  "preview and PNG helper use different dither coordinates or thresholds");
            check(first[i][c] == second[i][c], "dither changed between preview frames");
        }
}
void compensated_resolve(runes::Device &device) {
    const std::array<unsigned, 4> counts{1u, 16777217u, 1073741825u, 4294967295u};
    for (unsigned spp : counts) {
        std::vector<Vec3> leading, residuals;
        for (Vec3 color : {Vec3{.18f, .001f, 4.f}, Vec3{.5f, .0031308f, 1.f}, Vec3{0, -.25f, .25f}}) {
            const std::array<float, 3> channels{color[0], color[1], color[2]};
            std::array<float, 3> h{}, l{};
            for (unsigned c = 0; c < 3; ++c) {
                const double sum = static_cast<double>(channels[c]) * spp;
                h[c] = static_cast<float>(sum);
                l[c] = static_cast<float>(sum - h[c]);
            }
            leading.push_back({h[0], h[1], h[2]});
            residuals.push_back({l[0], l[1], l[2]});
        }
        const Film cpu{3, 1, std::move(leading), spp, std::move(residuals)};
        const auto device_film = DeviceFilmView::upload(device, cpu);
        const auto roundtrip = device_film.download();
        for (unsigned i = 0; i < 3; ++i) {
            const auto a = cpu.average(i), b = roundtrip.average(i);
            check(a[0] == b[0] && a[1] == b[1] && a[2] == b[2], "device film upload discarded compensation");
        }
        Display display{device, 3, 1};
        for (float ev : {-10.f, 0.f, 10.f, 101.f})
            for (auto mapping : {ToneMapping::Standard, ToneMapping::Reinhard}) {
                const ToneSettings settings{ev, mapping};
                const auto expected = display_pixels(cpu, settings);
                const auto actual = sowilo::test::require(display.convert(device_film, settings).download());
                for (unsigned i = 0; i < 3; ++i)
                    for (unsigned c = 0; c < 3; ++c)
                        check(std::abs(std::lround(actual[i][c] * 255.f) - expected[3 * i + c]) <= 1,
                              "device preview disagrees with compensated exact-count CPU resolve");
            }
    }
}
void recorded_conversion(runes::Device &device) {
    const auto device_film = DeviceFilmView::upload(device, Film{2, 1, {{1, 2, 3}, {4, 8, 16}}, 2});
    Display display{device, 2, 1};
    for (auto view : {ToneMapping::Standard, ToneMapping::Reinhard})
        for (float ev : {0.f, 101.f}) {
            const ToneSettings settings{ev, view};
            const auto expected = sowilo::test::require(display.convert(device_film, settings).download());
            runes::CommandEncoder commands;
            const auto &image = display.record(commands, device_film, settings);
            const auto readback = sowilo::test::require(commands.download(image));
            const auto submission = sowilo::test::require(device.submit(std::move(commands)));
            sowilo::test::require(submission.wait());
            const auto actual = sowilo::test::require(readback.wait());
            for (unsigned i = 0; i < 2; ++i)
                for (unsigned c = 0; c < 4; ++c)
                    check(std::bit_cast<unsigned>(actual[i][c]) == std::bit_cast<unsigned>(expected[i][c]),
                          "recorded conversion changed pixel bits");
            {
                runes::CommandEncoder discarded;
                (void)display.record(discarded, device_film, settings);
            }
        }
    const ToneSettings first{0.f, ToneMapping::Standard}, second{-1.f, ToneMapping::Reinhard};
    const auto expected_a = sowilo::test::require(display.convert(device_film, first).download());
    const auto expected_b = sowilo::test::require(display.convert(device_film, second).download());
    runes::CommandEncoder pair;
    const auto a = sowilo::test::require(pair.download(display.record(pair, device_film, first)));
    const auto b = sowilo::test::require(pair.download(display.record(pair, device_film, second)));
    auto submission = sowilo::test::require(device.submit(std::move(pair)));
    sowilo::test::require(submission.wait());
    const auto profile = sowilo::test::require(submission.profile());
    check(profile.dispatch_count == 2 && profile.dependency_count == 4,
          "display parameters introduced an extra command dependency");
    check(expected_a != expected_b && sowilo::test::require(a.wait()) == expected_a &&
              sowilo::test::require(b.wait()) == expected_b,
          "display settings changed across commands in one submission");
}
void measure(runes::Device &device, unsigned width, unsigned height) {
    const Film cpu{width, height, std::vector<Vec3>(std::size_t(width) * height, {.25f, .5f, 4.f}), 4};
    const auto device_film = DeviceFilmView::upload(device, cpu);
    Display display{device, width, height};
    (void)display.convert(device_film, {.25f});
    auto old_image = device.create_texture2d<runes::float4>(width, height);
    double total = 0, gpu_total = 0, old_total = 0;
    bool have_gpu = true;
    for (unsigned n = 0; n < 5; ++n) {
        (void)display.convert(device_film, {.25f});
        const auto s = display.statistics();
        total += s.cpu_ms;
        if (s.gpu_ms)
            gpu_total += *s.gpu_ms;
        else
            have_gpu = false;
        const auto start = std::chrono::steady_clock::now();
        const auto bytes = display_pixels(device_film.download(), {.25f});
        std::vector<runes::float4> pixels(bytes.size() / 3);
        for (std::size_t i = 0; i < pixels.size(); ++i)
            pixels[i] = {bytes[3 * i] / 255.f, bytes[3 * i + 1] / 255.f, bytes[3 * i + 2] / 255.f, 1.f};
        sowilo::test::require(old_image.upload(pixels));
        old_total += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    }
    std::cout << width << 'x' << height << " device path CPU ms=" << total / 5
              << " GPU ms=" << (have_gpu ? gpu_total / 5 : -1) << " CPU path ms=" << old_total / 5
              << " download=0 upload=" << display.statistics().uploaded_bytes
              << " old image transfer=" << std::size_t(width) * height * (sizeof(runes::float3) + sizeof(runes::float4))
              << '\n';
}
} // namespace
int main(int argc, char **argv) {
    try {
        auto device = sowilo::test::device(argc > 1 ? argv[1] : "interpreter");
        if (argc > 2 && std::string_view(argv[2]) == "--measure") {
            measure(device, 48, 32);
            measure(device, 1920, 1080);
        } else {
            colors(device);
            lifetime(device);
            dither_tile(device);
            compensated_resolve(device);
            recorded_conversion(device);
        }
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
