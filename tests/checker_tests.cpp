#include "texture/checker_sampling.hpp"
#include "bsdf_test_support.hpp"

namespace {
// Integrate box coverage by summing interval/cell intersections, independently
// of the shader's square-wave antiderivative.
double odd_coverage(double center, double width) {
    if (width <= 1e-7) return std::abs(std::fmod(std::floor(center), 2.));
    const auto lo = center - .5 * width, hi = center + .5 * width;
    double odd = 0.;
    for (int cell = int(std::floor(lo)); cell < int(std::ceil(hi)); ++cell) {
        if (cell % 2 != 0) odd += std::max(0., std::min(hi, double(cell + 1)) - std::max(lo, double(cell)));
    }
    return odd / width;
}
void checker_values(Device &device) {
    std::vector<float4> inputs{{.2f, .2f, 0, 0},    {1.2f, .2f, 0, 0},      {-.2f, .2f, 0, 0}, {-1.2f, -.2f, 0, 0},
                               {1, 1, 0, 0},        {1, .5f, .5f, 0},       {.5f, 1, 0, .5f},  {1, 1, .5f, .5f},
                               {-.5f, .125f, 2, 0}, {-5.2f, 9.3f, 128, 64}, {.7f, 1.3f, 0, 0}, {1e12f, .2f, 0, 0},
                               {-1e12f, .2f, 0, 0}};
    std::mt19937 random{9541};
    for (unsigned k = 0; k < 128; ++k) {
        auto number = [&] { return sowilo::sampling::unit_float(random()); };
        inputs.push_back({number() * 20 - 10, number() * 20 - 10, number() * 8, number() * 8});
    }
    Kernel1D kernel = [](BufferRead<float4> in, BufferWrite<float4> out) {
        const auto i = dispatch_id().x;
        const auto x = in.read(i);
        const auto color = sowilo::dsl::checker(make_float2(extract<0>(x), extract<1>(x)), extract<2>(x), extract<3>(x),
                                        Float3{float3{.1f, .2f, .4f}}, Float3{float3{.9f, .6f, .3f}});
        out.write(i, sowilo::dsl::pack(color, sowilo::dsl::odd_fraction(extract<0>(x), extract<2>(x))));
    };
    const auto actual = run(device, kernel, inputs, static_cast<std::uint32_t>(inputs.size()), 1);
    for (unsigned k = 0; k < inputs.size(); ++k) {
        const auto &x = inputs[k];
        const auto a = odd_coverage(x[0], x[2]), b = odd_coverage(x[1], x[3]);
        const auto weight = a * (1. - b) + b * (1. - a);
        constexpr std::array even{.1, .2, .4}, odd{.9, .6, .3};
        for (unsigned c = 0; c != 3; ++c)
            near(actual[k][c], even[c] * (1. - weight) + odd[c] * weight, "filtered checker " + std::to_string(k));
        near(actual[k][3], a, "checker odd coverage " + std::to_string(k));
    }
    near(actual[9][0], .5, "wide footprint tends to average");
}

} // namespace

int main(int argc, char **argv) {
    try {
        auto device = sowilo::test::device(argc > 1 ? argv[1] : "interpreter");
        checker_values(device);
        std::cout << checks << " filtered checker numeric checks passed\n";
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
