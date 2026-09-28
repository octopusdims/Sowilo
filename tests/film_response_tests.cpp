#include "film/response_sampling.hpp"
#include "test_device.hpp"
#include <iostream>
#include <vector>

namespace {
using namespace sowilo;
using sowilo::test::require;
void check(bool ok, const char *message) {
    if (!ok) throw std::runtime_error(message);
}
void near(float a, float b, const char *message) {
    check(std::isfinite(a) && std::abs(a - b) <= 2e-5f * (1.f + std::abs(b)), message);
}
template <class F> void rejects(F &&f) {
    try {
        f();
    } catch (const std::invalid_argument &) {
        return;
    }
    throw std::runtime_error("invalid film response accepted");
}
void response_tests(runes::Device &device) {
    using namespace runes;
    // Independently integrated 9000 K CIE daylight spectrum, normalized to Y=1.
    constexpr double x = .9524924642370551, z = 1.3871553908243228;
    const float3 source_white{float(3.2409699419 * x - 1.53738317757 - .498610760293 * z),
                              float(-.969243636281 * x + 1.87596750151 + .0415550574072 * z),
                              float(.055630079697 * x - .203976958889 + 1.05697151424 * z)};
    const std::vector<float3> values{{2, 4, 8}, {20, 0, 0}, {0, 20, 0}, {0, 0, 20}, source_white, {-1, .02f, 3}};
    const auto input = require(device.create_buffer<float3>(values));
    auto output = device.create_buffer<float3>(values.size());
    for (unsigned mode = 0; mode < 4; ++mode) {
        FilmSettings settings;
        if (mode) settings.iso = 200.f;
        if (mode >= 2) settings.max_component = 2.f;
        if (mode == 3) settings.white_balance = 9000.f;
        const auto response = prepare_film_response(settings);
        Kernel1D kernel = [&](BufferRead<float3> in, BufferWrite<float3> out) {
            const auto id = dispatch_id().x;
            out.write(id, gpu::film_response(response, in.read(id)));
        };
        const auto pipeline = require(device.compile(kernel));
        CommandEncoder commands;
        require(commands.dispatch(pipeline(input, output), static_cast<unsigned>(values.size())));
        require(require(device.submit(std::move(commands))).wait());
        const auto actual = require(output.download());
        if (mode < 2) {
            for (unsigned i = 0; i < values.size(); ++i)
                for (unsigned c = 0; c < 3; ++c) {
                    const auto expected = values[i][c] * (mode ? 2.f : 1.f);
                    check(actual[i][c] == expected, "default identity and ISO preserve exact linear channel values");
                }
        } else if (mode == 2) {
            const std::array<float, 3> peak_xyz{.4123908f, .71516868f, .95053215f};
            for (unsigned i = 0; i < 3; ++i)
                for (unsigned c = 0; c < 3; ++c)
                    near(actual[i + 1][c], i == c ? 2.f / peak_xyz[i] : 0.f,
                         "clamp uses XYZ sensor components, not RGB");
        } else {
            for (unsigned c = 0; c < 3; ++c)
                near(actual[4][c], float(2. / z), "ISO then XYZ clamp then adaptation maps daylight to neutral D65");
        }
    }
    for (float temperature : {4000.f, 6500.f, 9000.f, 25000.f}) {
        const auto response = prepare_film_response({.white_balance = temperature});
        for (float value : *response.white_balance) check(std::isfinite(value), "finite daylight adaptation");
    }
    rejects([] { (void)prepare_film_response({.iso = 0.f}); });
    rejects([] { (void)prepare_film_response({.iso = std::numeric_limits<float>::infinity()}); });
    rejects([] { (void)prepare_film_response({.white_balance = 3999.f}); });
    rejects([] { (void)prepare_film_response({.max_component = -1.f}); });
    rejects([] { (void)prepare_film_response({.resolution = std::array<std::uint32_t, 2>{65536, 65536}}); });
}
} // namespace
int main(int argc, char **argv) {
    try {
        auto device = sowilo::test::device(argc > 1 ? argv[1] : "interpreter");
        response_tests(device);
        std::cout << "film ISO, XYZ clamping, daylight adaptation and ordering passed\n";
        return 0;
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
