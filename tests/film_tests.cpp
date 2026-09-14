#include "film/film.hpp"
#include <tinyexr.h>
#include <stb_image.h>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <stdexcept>

namespace {
void check(bool condition, const char *message) { if (!condition) throw std::runtime_error(message); }
template<typename F> void rejects(F &&function) {
    bool rejected = false;
    try { function(); } catch (const std::exception &) { rejected = true; }
    check(rejected, "expected failure");
}
struct TemporaryDirectory {
    std::filesystem::path path = std::filesystem::temp_directory_path() /
        ("sowilo-film-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    TemporaryDirectory() { std::filesystem::create_directories(path); }
    ~TemporaryDirectory() { std::error_code ec; std::filesystem::remove_all(path, ec); }
};
}
int main() {
    try {
        using namespace sowilo;
        rejects([] { Film{0, 1, {}, 1}; });
        rejects([] { Film{1, 1, {{0, 0, 0}}, 0}; });
        rejects([] { Film{2, 1, {{0, 0, 0}}, 1}; });
        rejects([] { Film{1, 1, {{std::numeric_limits<float>::quiet_NaN(), 0, 0}}, 1}; });
        rejects([] { Film{1, 1, {{0, std::numeric_limits<float>::infinity(), 0}}, 1}; });
        rejects([] { (void)display_rgb({1, 1, 1}, std::numeric_limits<float>::infinity()); });
        rejects([] { (void)display_rgb({0, 0, std::numeric_limits<float>::quiet_NaN()}); });
        Film film{2, 2, {{8, 0, 0}, {0, 4, 0}, {0, 0, 2}, {-2, .004f, 80000}}, 2};
        check(film.average(0).x == 4.f && film.sums()[0].x == 8.f, "average must divide sums exactly once");
        check(std::abs(display_rgb({1, 0, 0}).x - .73535698f) < 1e-6f, "Reinhard and sRGB transfer");
        check(std::abs(display_rgb({.001f, 0, 0}).x - 12.92f * .001f / 1.001f) < 1e-7f, "linear sRGB segment");
        check(display_rgb({-1, 0, 0}).x == 0.f, "negative display radiance is black");
        check(std::abs(display_rgb({.5f, 0, 0}, 1).x - display_rgb({1, 0, 0}).x) < 1e-6f, "exposure in stops");
        TemporaryDirectory temp;
        const auto exr = temp.path / "test.exr", png = temp.path / "test.png";
        write_exr(exr, film); write_png(png, film);
        float *rgba = nullptr; int width = 0, height = 0; const char *error = nullptr;
        const int loaded = LoadEXR(&rgba, &width, &height, exr.string().c_str(), &error);
        if (error) FreeEXRErrorMessage(error);
        check(loaded == TINYEXR_SUCCESS && width == 2 && height == 2, "EXR decode");
        for (std::size_t i = 0; i != film.sums().size(); ++i) {
            const auto expected = film.average(i);
            check(rgba[4 * i] == expected.x && rgba[4 * i + 1] == expected.y && rgba[4 * i + 2] == expected.z,
                  "EXR must preserve float32 linear averages, HDR, negatives, channels and row order");
        }
        std::free(rgba);
        int channels = 0;
        auto *rgb = stbi_load(png.string().c_str(), &width, &height, &channels, 3);
        check(rgb && width == 2 && height == 2, "PNG decode");
        const auto expected = display_pixels(film);
        for (std::size_t i = 0; i != expected.size(); ++i) check(rgb[i] == expected[i], "PNG matches preview pixels and row order");
        check(rgb[0] > 0 && rgb[1] == 0 && rgb[6] == 0 && rgb[8] > 0, "PNG top row red, bottom row blue");
        stbi_image_free(rgb);
        rejects([&] { write_png(temp.path / "missing" / "test.png", film); });
        rejects([&] { write_exr(temp.path / "missing" / "test.exr", film); });
        std::cout << "film tests passed\n";
        return 0;
    } catch (const std::exception &error) {
        std::cerr << "film tests failed: " << error.what() << '\n'; return 1;
    }
}
