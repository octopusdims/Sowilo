#include "core/numerical_checks.hpp"
#include "film/film.hpp"
#include <algorithm>
#include <tinyexr.h>
#include <stb_image.h>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <array>
#include <iostream>
#include <limits>
#include <locale>
#include <stdexcept>

namespace {
void check(bool condition, const char *message) {
    if (!condition) throw std::runtime_error(message);
}
template <typename F> void rejects(F &&function) {
    bool rejected = false;
    try {
        function();
    } catch (const std::exception &) {
        rejected = true;
    }
    check(rejected, "expected failure");
}
struct TemporaryDirectory {
    std::filesystem::path path =
        std::filesystem::temp_directory_path() /
        ("sowilo-film-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    TemporaryDirectory() { std::filesystem::create_directories(path); }
    ~TemporaryDirectory() {
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
    }
};
struct GroupedNumbers : std::numpunct<char> {
    char do_thousands_sep() const override { return ','; }
    std::string do_grouping() const override { return "\3"; }
};
struct GroupedLocale {
    std::locale previous = std::locale::global(std::locale{std::locale::classic(), new GroupedNumbers});
    ~GroupedLocale() { std::locale::global(previous); }
};
void dithering() {
    using namespace sowilo;
    // A quarter-code constant must average to its target rather than round
    // every pixel down. Two periods also catch row order and tile seams.
    constexpr unsigned width = 128, height = 128;
    const float srgb = 128.25f / 255.f;
    const float linear = std::pow((srgb + .055f) / 1.055f, 2.4f);
    const Film film{width, height, std::vector<Vec3>(width * height, {linear, linear, linear}), 1};
    const auto pixels = display_pixels(film);
    check(pixels == display_pixels(film), "dither must be deterministic");
    const TemporaryDirectory temp;
    const auto png = temp.path / "dither.png";
    write_png(png, film);
    int png_width = 0, png_height = 0, channels = 0;
    auto *decoded = stbi_load(png.string().c_str(), &png_width, &png_height, &channels, 3);
    check(decoded && png_width == width && png_height == height, "dithered PNG decode failed");
    check(std::equal(pixels.begin(), pixels.end(), decoded), "PNG bytes differ from dithered display helper");
    stbi_image_free(decoded);
    double sum = 0;
    unsigned low = 0, high = 0;
    for (unsigned y = 0; y < height; ++y)
        for (unsigned x = 0; x < width; ++x) {
            const auto i = (y * width + x) * 3;
            const auto v = pixels[i];
            check(v == 128 || v == 129, "dither exceeds adjacent code values");
            check(v == pixels[i + 1] && v == pixels[i + 2], "gray dither introduced chromatic noise");
            check(v == pixels[((y % 64) * width + x % 64) * 3], "dither tile seam or row order changed");
            sum += v;
            low += v == 128;
            high += v == 129;
        }
    check(low > 0 && high > 0 && std::abs(sum / (width * height) - 128.25) < .001,
          "dither must preserve sub-code mean brightness");
    const Film endpoints{128, 128, std::vector<Vec3>(128 * 128, {-1.f, 0.f, 100.f}), 1};
    const auto bytes = display_pixels(endpoints);
    for (std::size_t i = 0; i < bytes.size(); i += 3)
        check(bytes[i] == 0 && bytes[i + 1] == 0 && bytes[i + 2] == 255, "dither changed black/white saturation");
}
} // namespace
int main(int argc, char **argv) {
    try {
        using namespace sowilo;
        dithering();
        // Optional reproducible visual fixture; uses the production exporters.
        if (argc == 2) {
            const std::filesystem::path output{argv[1]};
            std::filesystem::create_directories(output);
            constexpr unsigned width = 512, height = 768;
            std::vector<Vec3> gradient(width * height);
            for (unsigned y = 0; y < height; ++y) {
                const float encoded = .56f + .045f * std::cos(float(y) / float(height - 1) * 3.14159265f);
                const float linear = std::pow((encoded + .055f) / 1.055f, 2.4f);
                for (unsigned x = 0; x < width; ++x) gradient[y * width + x] = {linear, linear, linear};
            }
            const Film ramp{width, height, std::move(gradient), 1};
            write_png(output / "gradient-dithered.png", ramp);
            write_pfm(output / "gradient-linear.pfm", ramp);
            write_exr(output / "gradient-linear.exr", ramp);
        }
        rejects([] { Film{0, 1, {}, 1}; });
        rejects([] { Film{1, 1, {{0, 0, 0}}, 0}; });
        rejects([] { Film{2, 1, {{0, 0, 0}}, 1}; });
        if constexpr (sowilo::numerical_checks)
            rejects([] { Film{1, 1, {{std::numeric_limits<float>::quiet_NaN(), 0, 0}}, 1}; });
        if constexpr (sowilo::numerical_checks)
            rejects([] { Film{1, 1, {{0, std::numeric_limits<float>::infinity(), 0}}, 1}; });
        rejects([] { Film{1, 1, {{0, 0, 0}}, 1, {{0, 0, 0}, {0, 0, 0}}}; });
        if constexpr (sowilo::numerical_checks)
            rejects([] { Film{1, 1, {{0, 0, 0}}, 1, {{0, 0, std::numeric_limits<float>::infinity()}}}; });
        rejects([] { (void)display_rgb({1, 1, 1}, {std::numeric_limits<float>::infinity()}); });
        if constexpr (sowilo::numerical_checks)
            rejects([] { (void)display_rgb({0, 0, std::numeric_limits<float>::quiet_NaN()}); });
        rejects([] { (void)display_rgb({}, {0.f, static_cast<ToneMapping>(99)}); });
        Film film{2, 2, {{8, 0, 0}, {0, 4, 0}, {0, 0, 2}, {-2, .004f, 80000}}, 2};
        check(film.average(0)[0] == 4.f && film.sums()[0][0] == 8.f, "average must divide sums exactly once");
        const Film large_count{1, 1, {{33554432.f, 16777216.f, 1.f}}, 16777217u};
        check(large_count.average(0)[0] == static_cast<float>(33554432. / 16777217.) && large_count.average(0)[0] < 2.f &&
                  large_count.average(0)[1] < 1.f,
              "Film divides by exact integer counts above FP32 integer precision");
        const Film compensated{1, 1, {{16777216.f, -16777216.f, 1.f}}, 16777217u, {{1, -1, 0}}};
        check(compensated.average(0)[0] == 1.f && compensated.average(0)[1] == -1.f,
              "CPU resolve retains compensated bright sums and signed filter contributions");
        const Film rounding{1, 1, {{1, 1, 1}}, 1, {{0x1.000002p-24f, 0, -0x1.000002p-25f}}};
        check(rounding.average(0)[0] == std::nextafter(1.f, 2.f) && rounding.average(0)[1] == 1.f &&
                  rounding.average(0)[2] == std::nextafter(1.f, 0.f),
              "CPU resolve rounds the complete pair once");
        const ToneSettings reinhard{0.f, ToneMapping::Reinhard};
        const auto standard = display_rgb({.18f, .5f, 1.f});
        check(std::abs(standard[0] - .46135613f) < 1e-6f && std::abs(standard[1] - .73535698f) < 1e-6f &&
                  standard[2] == 1.f,
              "default Standard encodes linear RGB without a tone curve");
        check(display_rgb({4, 0, 0})[0] == 1.f, "Standard clips HDR highlights to display white");
        check(std::abs(display_rgb({1, 0, 0}, reinhard)[0] - .73535698f) < 1e-6f, "legacy Reinhard and sRGB transfer");
        check(std::abs(display_rgb({.001f, 0, 0})[0] - 12.92f * .001f) < 1e-7f, "Standard linear sRGB segment");
        check(std::abs(display_rgb({.001f, 0, 0}, reinhard)[0] - 12.92f * .001f / 1.001f) < 1e-7f,
              "Reinhard linear sRGB segment");
        for (auto view : {ToneMapping::Standard, ToneMapping::Reinhard}) {
            check(display_rgb({-1, 0, 0}, {0.f, view})[0] == 0.f, "negative display radiance is black");
            check(std::abs(display_rgb({.5f, 0, 0}, {1.f, view})[0] - display_rgb({1, 0, 0}, {0.f, view})[0]) < 1e-6f,
                  "exposure in stops");
            check(display_rgb({std::numeric_limits<float>::max(), 0, 0}, {1023.f, view})[0] == 1.f,
                  "extreme positive exposure produces finite white");
            check(display_rgb({0, 0, 0}, {1023.f, view})[0] == 0.f, "black remains black at extreme exposure");
            check(display_rgb({1, 0, 0}, {-1074.f, view})[0] == 0.f, "extreme negative exposure produces black");
            rejects([&] { (void)display_rgb({}, {1024.f, view}); });
            rejects([&] { (void)display_rgb({}, {-1075.f, view}); });
        }
        TemporaryDirectory temp;
        const auto exr = temp.path / "test.exr", png = temp.path / "test.png";
        write_exr(exr, film);
        write_png(png, film);
        float *rgba = nullptr;
        int width = 0, height = 0;
        const char *error = nullptr;
        const int loaded = LoadEXR(&rgba, &width, &height, exr.string().c_str(), &error);
        if (error) FreeEXRErrorMessage(error);
        check(loaded == TINYEXR_SUCCESS && width == 2 && height == 2, "EXR decode");
        for (std::size_t i = 0; i != film.sums().size(); ++i) {
            const auto expected = film.average(i);
            check(rgba[4 * i] == expected[0] && rgba[4 * i + 1] == expected[1] && rgba[4 * i + 2] == expected[2],
                  "EXR must preserve float32 linear averages, HDR, negatives, channels and row order");
        }
        std::free(rgba);
        int channels = 0;
        auto *rgb = stbi_load(png.string().c_str(), &width, &height, &channels, 3);
        check(rgb && width == 2 && height == 2, "PNG decode");
        const auto expected = display_pixels(film);
        for (std::size_t i = 0; i != expected.size(); ++i)
            check(rgb[i] == expected[i], "PNG matches preview pixels and row order");
        check(rgb[0] > 0 && rgb[1] == 0 && rgb[6] == 0 && rgb[8] > 0, "PNG top row red, bottom row blue");
        stbi_image_free(rgb);
        const auto ppm = temp.path / "test.ppm", pfm = temp.path / "test.pfm";
        write_ppm(ppm, film);
        write_pfm(pfm, film);
        std::ifstream ppm_file(ppm, std::ios::binary), pfm_file(pfm, std::ios::binary);
        std::string line;
        std::getline(ppm_file, line);
        check(line == "P6", "PPM magic");
        std::getline(ppm_file, line);
        check(line == "2 2", "PPM size");
        std::getline(ppm_file, line);
        check(line == "255", "PPM depth");
        std::vector<unsigned char> ppm_pixels{std::istreambuf_iterator<char>(ppm_file), {}};
        check(ppm_pixels == expected, "PPM matches PNG and preview");
        std::getline(pfm_file, line);
        check(line == "PF", "PFM magic");
        std::getline(pfm_file, line);
        check(line == "2 2", "PFM size");
        std::getline(pfm_file, line);
        for (unsigned y : {1u, 0u})
            for (unsigned x = 0; x < 2; ++x) {
                std::array<float, 3> pixel{};
                pfm_file.read(reinterpret_cast<char *>(pixel.data()), sizeof(pixel));
                const auto value = film.average(y * 2 + x);
                check(pixel[0] == value[0] && pixel[1] == value[1] && pixel[2] == value[2],
                      "PFM linear averages and row order");
            }
        ppm_file.close();
        pfm_file.close();
        {
            const GroupedLocale grouped;
            for (const bool wide : {true, false}) {
                const Film sized{wide ? 1234u : 1u, wide ? 1u : 1234u, std::vector<Vec3>(1234), 1};
                write_ppm(ppm, sized);
                write_pfm(pfm, sized);
                for (const auto &path : {ppm, pfm}) {
                    std::ifstream input(path, std::ios::binary);
                    std::getline(input, line);
                    std::getline(input, line);
                    check(line == (wide ? "1234 1" : "1 1234"), "image dimensions must not use locale digit grouping");
                }
            }
        }
        // Known middle-gray/half/white codes independently lock both file views.
        const Film patches{1, 1, {{.36f, 1.f, 2.f}}, 2};
        for (auto view : {ToneMapping::Standard, ToneMapping::Reinhard}) {
            const std::array<unsigned char, 3> codes = view == ToneMapping::Standard
                                                           ? std::array<unsigned char, 3>{118, 188, 255}
                                                           : std::array<unsigned char, 3>{109, 156, 188};
            write_png(png, patches, {0.f, view});
            write_ppm(ppm, patches, {0.f, view});
            rgb = stbi_load(png.string().c_str(), &width, &height, &channels, 3);
            check(rgb && std::abs(int(rgb[0]) - codes[0]) <= 1 && std::abs(int(rgb[1]) - codes[1]) <= 1 &&
                      std::abs(int(rgb[2]) - codes[2]) <= 1,
                  "dithered PNG view reference patches");
            stbi_image_free(rgb);
            std::ifstream patch_ppm(ppm, std::ios::binary);
            for (int i = 0; i < 3; ++i) std::getline(patch_ppm, line);
            for (auto code : codes) check(std::abs(patch_ppm.get() - code) <= 1, "dithered PPM view reference patches");
        }
        const Film diagnostic{1, 1, {{.5f, 0, 1}}, 1};
        for (auto view : {ToneMapping::Standard, ToneMapping::Reinhard}) {
            write_png(png, diagnostic, {100.f, view}, true);
            rgb = stbi_load(png.string().c_str(), &width, &height, &channels, 3);
            check(rgb && rgb[0] == 128 && rgb[1] == 0 && rgb[2] == 255,
                  "diagnostic PNG bypasses exposure and transfer");
            stbi_image_free(rgb);
            write_ppm(ppm, diagnostic, {-100.f, view}, true);
            std::ifstream raw_ppm(ppm, std::ios::binary);
            for (int i = 0; i < 3; ++i) std::getline(raw_ppm, line);
            check(raw_ppm.get() == 128 && raw_ppm.get() == 0 && raw_ppm.get() == 255, "diagnostic PPM encoding");
            raw_ppm.close();
        }
        const auto unicode = temp.path / std::filesystem::path(u8"中文输出");
        std::filesystem::create_directories(unicode);
        write_png(unicode / "test.png", film);
        write_exr(unicode / "test.exr", film);
        write_ppm(unicode / "test.ppm", film);
        write_pfm(unicode / "test.pfm", film);
        check(std::filesystem::file_size(unicode / "test.png") > 0 &&
                  std::filesystem::file_size(unicode / "test.exr") > 0,
              "native Unicode image paths");
        rejects([&] { write_png(temp.path / "missing" / "test.png", film); });
        rejects([&] { write_exr(temp.path / "missing" / "test.exr", film); });
        for (const bool png_output : {true, false}) {
            const auto failed_path =
                unicode / std::filesystem::path{u8"缺失🌟"} / (png_output ? "test.png" : "test.exr");
            std::string diagnostic;
            try {
                if (png_output)
                    write_png(failed_path, film);
                else
                    write_exr(failed_path, film);
            } catch (const std::exception &error) {
                diagnostic = error.what();
            }
            const auto bytes = failed_path.generic_u8string();
            check(diagnostic == std::string{png_output ? "failed to write PNG: " : "failed to write EXR: "} +
                                    std::string{bytes.begin(), bytes.end()},
                  "image write diagnostic must retain the UTF-8 path");
        }
        std::cout << "film tests passed\n";
        return 0;
    } catch (const std::exception &error) {
        std::cerr << "film tests failed: " << error.what() << '\n';
        return 1;
    }
}
