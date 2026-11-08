#include "phasefunction/distribution.hpp"
#include "core/runes.hpp"
#include <runes/backends/interpreter.hpp>
#include <cmath>
#include <iostream>
#include <numbers>

int main() {
    using namespace sowilo;
    using namespace runes;
    try {
        auto device = interpreter::create_device();
        constexpr unsigned count = 4096, cases = 5;
        const std::array<float, cases> weights{0.f, .25f, 1.f, 1e-20f, .5f};
        auto output = device.create_buffer<float4>(count * cases);
        Kernel1D kernel = [&](BufferWrite<float4> out) {
            using namespace sowilo::dsl;
            const auto i = dispatch_id().x;
            Var<std::uint32_t> random_state = sampling::pcg_hash(i + 193u);
            const auto component = random(random_state), u = random(random_state), v = random(random_state);
            const Float3 incoming = float3{0, 0, 1};
            for (unsigned c = 0; c < cases; ++c) {
                const volume::PhaseParameters p{UInt{unsigned(c == 4 ? PhaseKind::Rayleigh : PhaseKind::DualHg)},
                                                Float{.6f}, Float{-.5f}, Float{weights[c]}};
                const auto cosine = (cast<float>(i) + .5f) * (2.f / count) - 1.f;
                const auto direction = make_float3(sqrt(1.f - cosine * cosine), 0.f, cosine);
                const auto sample = volume::sample_phase(p, incoming, component, u, v);
                const auto moment = volume::phase_first_moment(p, incoming);
                out.write(c * count + i, make_float4(volume::evaluate_phase(p, incoming, direction),
                    volume::phase_pdf(p, incoming, direction).value, dot3(incoming, sample),
                    extract<2>(moment.direction)));
            }
        };
        const auto pipeline = check_runes(device.compile(kernel));
        CommandEncoder commands;
        check_runes(commands.dispatch(pipeline(output), count));
        check_runes(check_runes(device.submit(std::move(commands))).wait());
        const auto values = check_runes(output.download());
        auto hg = [](double cosine, double g) {
            const double d = 1 + g * g - 2 * g * cosine;
            return (1 - g * g) / (4 * std::numbers::pi * d * std::sqrt(d));
        };
        for (unsigned c = 0; c < cases; ++c) {
            double integral = 0, mean = 0;
            const double expected_mean = c == 4 ? 0. : weights[c] * .6 + (1. - weights[c]) * -.5;
            for (unsigned i = 0; i < count; ++i) {
                const auto value = values[c * count + i];
                const double cosine = (i + .5) * 2 / count - 1;
                const double expected = c == 4 ? 3 * (1 + cosine * cosine) / (16 * std::numbers::pi)
                    : weights[c] * hg(cosine, .6) + (1. - weights[c]) * hg(cosine, -.5);
                for (unsigned channel : {0u, 1u})
                    if (!std::isfinite(value[channel]) || std::abs(value[channel] - expected) > 3e-6)
                        throw std::runtime_error("local phase value/full-mixture PDF mismatch");
                if (!std::isfinite(value[2]) || std::abs(value[2]) > 1.000001f ||
                    !std::isfinite(value[3]) || std::abs(value[3] - expected_mean) > 1e-6)
                    throw std::runtime_error("local phase direction or analytic first moment mismatch");
                integral += value[1] * (4 * std::numbers::pi / count);
                mean += value[2] / count;
            }
            if (std::abs(integral - 1.) > 2e-5 || std::abs(mean - expected_mean) > .05)
                throw std::runtime_error("local phase normalization or sampled first moment mismatch");
        }
        std::cout << "Independent Dual-HG/Rayleigh values, PDFs, sampling and moments passed\n";
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
