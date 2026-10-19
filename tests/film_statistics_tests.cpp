#include "film/statistics.hpp"
#include "test_device.hpp"
#include <cmath>
#include <iostream>
#include <limits>

int main(int argc, char **argv) {
    using namespace sowilo;
    using test::require;
    try {
        auto device = test::device(argc > 1 ? argv[1] : "interpreter");
        constexpr std::size_t count = 133;
        std::vector<Vec3> pixels(count), residuals(count);
        std::vector<std::uint32_t> status(count);
        double expected = 0;
        for (std::size_t i = 0; i < count; ++i) {
            pixels[i] = {float(i), float(i * 2), float(i * 3)};
            residuals[i] = {0.01f, -0.02f, 0.03f};
            if (i != 7 && i != 12)
                for (std::size_t c = 0; c < 3; ++c)
                    expected += (double(pixels[i][c]) + residuals[i][c]) / 7. * std::array{.2126, .7152, .0722}[c];
        }
        status[7] = 1;
        pixels[12][0] = std::numeric_limits<float>::infinity();
        auto sums = require(device.create_buffer<Vec3>(std::span{pixels}));
        auto low = require(device.create_buffer<Vec3>(std::span{residuals}));
        auto flags = require(device.create_buffer<std::uint32_t>(std::span{status}));
        GpuFilmPublication publication{sums, low, count, 1, flags};
        publication.publish_completed(7);
        auto workspace = FilmStatisticsWorkspace::create(device, count);
        FilmStatistics statistics{device, publication.view(), workspace};
        for (int repeat = 0; repeat != 2; ++repeat) {
            runes::CommandEncoder commands;
            require(statistics.encode(commands));
            auto luminance = require(commands.download(workspace.luminance_sum));
            auto invalid = require(commands.download(workspace.invalid_count));
            auto submission = require(device.submit(std::move(commands)));
            require(submission.wait());
            auto actual = require(luminance.wait())[0];
            if (std::abs(actual - expected) > 1e-6 + 1e-5 * std::abs(expected) || require(invalid.wait())[0] != 2)
                throw std::runtime_error("Film statistics mismatch against FP64 reference");
        }
        if (require(flags.download()) != status) throw std::runtime_error("statistics changed numerical status");
        publication.invalidate();
        runes::CommandEncoder stale;
        if (statistics.encode(stale)) throw std::runtime_error("statistics accepted expired Film view");
        std::cout << "Film statistics reference, async, repeat and invalidation passed\n";
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
