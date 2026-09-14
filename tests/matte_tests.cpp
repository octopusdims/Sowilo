#include "surface/matte.hpp"
#include "bsdf_test_support.hpp"

namespace {
// Lambert's closed-form BSDF and its cosine proposal provide an independent
// throughput check: f * abs(cos(theta)) / p == color * normal_correction.
Eval evaluate_matte(const Case &c, V wi) {
    const Frame frame{c.ns, c.wo};
    const auto co = dot(c.wo, frame.n), ci = dot(wi, frame.n);
    if (co <= 0 || ci <= 0 || !reflection_hemisphere(c, wi)) return {};
    return {c.color * (correction(c, wi) / pi), ci / pi};
}
V sample_matte(const Case &c) {
    const auto wi = Frame{c.ns, c.wo}.world({std::sqrt(c.u) * std::cos(2. * pi * c.v),
        std::sqrt(c.u) * std::sin(2. * pi * c.v), std::sqrt(1. - c.u)});
    return reflection_hemisphere(c, wi) ? wi : V{};
}
void matte_values(Device &device) {
    auto inputs = cases(false);
    Case grazing;
    grazing.wi = rounded(norm({1, 0, 1e-9}));
    inputs.push_back(grazing); // Matte has no microfacet horizon cutoff.
    std::vector<float4> data;
    for (const auto &c : inputs) {
        data.insert(data.end(), {pack(c.color, 0), pack(c.ng, 0), pack(c.ns, 0),
            pack(c.wo, c.u), pack(c.wi, c.v)});
    }
    Kernel1D kernel = [](BufferRead<float4> in, BufferWrite<float4> out) {
        const auto i = dispatch_id().x;
        const auto color = in.read(i * 5u), ng = in.read(i * 5u + 1u), ns = in.read(i * 5u + 2u);
        const auto wo = in.read(i * 5u + 3u), wi = in.read(i * 5u + 4u);
        const gpu::BsdfParameters m{UInt{0u}, gpu::xyz(color), Float3{float3{}}, Float{.2f}, Float{1.5f}, Float{1.f}};
        const gpu::Surface s{Float3{float3{}}, gpu::xyz(ng), gpu::xyz(ns), gpu::xyz(wo), Float2{float2{}}, Float{0.f}, Float{0.f}};
        const auto e = gpu::evaluate_matte(m, s, gpu::xyz(wi));
        const auto importance = gpu::evaluate_matte(m, s, gpu::xyz(wi), gpu::TransportMode::Importance);
        const auto sample = gpu::sample_matte(m, s, extract<3>(wo), extract<3>(wi));
        out.write(i * 5u, gpu::pack(e.f, e.pdf.value));
        out.write(i * 5u + 1u, gpu::pack(sample.wi, sample.pdf.value));
        out.write(i * 5u + 2u, gpu::pack(sample.f, cast<float>(sample.pdf.measure)));
        out.write(i * 5u + 3u, make_float4(gpu::shading_correction(s, gpu::xyz(wi)),
            gpu::shading_correction(s, gpu::xyz(wi), gpu::TransportMode::Importance),
            cast<float>(e.pdf.measure), importance.pdf.value));
        out.write(i * 5u + 4u, gpu::pack(importance.f, Float{0.f}));
    };
    const auto values = run(device, kernel, data, static_cast<std::uint32_t>(inputs.size()), 5);
    for (unsigned k = 0; k < inputs.size(); ++k) {
        const auto &c = inputs[k];
        const auto expected = evaluate_matte(c, c.wi);
        const auto got = values[k * 5], sampled = values[k * 5 + 1], sampled_f = values[k * 5 + 2];
        const auto extras = values[k * 5 + 3], importance = values[k * 5 + 4];
        const auto label = "matte " + std::to_string(k);
        if (!reflection_hemisphere(c, c.wi))
            check(got[0] == 0.f && got[1] == 0.f && got[2] == 0.f && got[3] == 0.f &&
                  extras[2] == float(gpu::PdfMeasure::None), label + " geometric transmission must have zero f and no PDF");
        for (unsigned channel = 0; channel < 3; ++channel) {
            near(got[channel], expected.f[channel], label + " eval f");
            near(importance[channel], expected.pdf > 0 ? c.color[channel] * correction(c, c.wi, true) / pi : 0.,
                 label + " importance f");
        }
        near(got[3], expected.pdf, label + " cosine pdf", 3e-4, 1e-11);
        near(extras[3], expected.pdf, label + " mode-independent PDF", 3e-4, 1e-11);
        check(extras[2] == (expected.pdf > 0 ? float(gpu::PdfMeasure::SolidAngle) : float(gpu::PdfMeasure::None)), label + " eval measure");
        near(extras[0], correction(c, c.wi), label + " radiance correction");
        near(extras[1], correction(c, c.wi, true), label + " importance correction");
        if (extras[0] > 0) near(extras[0] * extras[1], 1., label + " reciprocal correction");
        const auto reference_direction = sample_matte(c);
        for (unsigned channel = 0; channel < 3; ++channel)
            near(sampled[channel], reference_direction[channel], label + " sampled direction", 1e-4, 2e-5);
        const auto direction = unpack(sampled);
        if (dot(reference_direction, reference_direction) == 0.)
            check(sampled[0] == 0.f && sampled[1] == 0.f && sampled[2] == 0.f && sampled[3] == 0.f &&
                  sampled_f[0] == 0.f && sampled_f[1] == 0.f && sampled_f[2] == 0.f &&
                  sampled_f[3] == float(gpu::PdfMeasure::None), label + " rejected proposal must remain a null sample");
        else check(reflection_hemisphere(c, direction), label + " accepted sample must reflect about the geometric surface");
        near(dot(direction, direction), dot(reference_direction, reference_direction) > 0 ? 1. : 0.,
             label + " unit or null sample", 1e-5);
        const auto reference_sample = evaluate_matte(c, direction);
        for (unsigned channel = 0; channel < 3; ++channel)
            near(sampled_f[channel], reference_sample.f[channel], label + " sample/evaluate f");
        near(sampled[3], reference_sample.pdf, label + " sample/evaluate pdf");
        check(sampled_f[3] == (sampled[3] > 0 ? float(gpu::PdfMeasure::SolidAngle) : float(gpu::PdfMeasure::None)), label + " sample measure");
        if (sampled[3] > 0) {
            for (unsigned channel = 0; channel < 3; ++channel)
                near(sampled_f[channel] * std::abs(dot(direction, c.ns)) / sampled[3],
                     c.color[channel] * correction(c, direction), label + " Lambert throughput");
        }
    }
}
void pdf_values(Device &device) {
    const std::vector<float4> input{{1, 2, 3, 0}, {0, 2, 3, 0}, {-1, 2, 3, 0}, {1e30f, 2e30f, 3, 0},
        {std::numeric_limits<float>::infinity(), 2, 3, 0}, {std::numeric_limits<float>::quiet_NaN(), 2, 3, 0}};
    Kernel1D kernel = [](BufferRead<float4> in, BufferWrite<float4> out) {
        const auto i = dispatch_id().x;
        const auto x = in.read(i);
        const auto a = gpu::solid_angle_pdf(extract<0>(x)), b = gpu::solid_angle_pdf(extract<1>(x));
        const auto area = gpu::area_pdf(extract<1>(x));
        const auto discrete = gpu::discrete_pdf(extract<1>(x));
        const auto converted = gpu::area_to_solid_angle(area, Float{4.f}, Float{.5f});
        const auto invalid = gpu::area_to_solid_angle(a, Float{4.f}, Float{.5f});
        const auto grazing = gpu::area_to_solid_angle(area, Float{4.f}, Float{0.f});
        out.write(i * 2u, make_float4(gpu::power_heuristic(a, b), gpu::power_heuristic(a, area),
            gpu::power_heuristic(a, discrete), cast<float>(a.measure)));
        out.write(i * 2u + 1u, make_float4(converted.value, cast<float>(converted.measure), invalid.value, grazing.value));
    };
    const auto actual = run(device, kernel, input, static_cast<std::uint32_t>(input.size()), 2);
    for (unsigned k = 0; k < input.size(); ++k) {
        const auto valid = std::isfinite(input[k][0]) && input[k][0] > 0;
        near(actual[k * 2][0], valid ? .2 : 0., "compatible PDF MIS");
        near(actual[k * 2][1], valid ? 1. : 0., "area PDF must not compete with directional PDF");
        near(actual[k * 2][2], valid ? 1. : 0., "discrete PDF must not compete with directional PDF");
        near(actual[k * 2][3], valid ? double(gpu::PdfMeasure::SolidAngle) : double(gpu::PdfMeasure::None), "PDF invalid density measure");
        near(actual[k * 2 + 1][0], double(input[k][1]) * 8., "area to solid-angle Jacobian");
        near(actual[k * 2 + 1][1], double(gpu::PdfMeasure::SolidAngle), "converted PDF measure");
        check(actual[k * 2 + 1][2] == 0 && actual[k * 2 + 1][3] == 0, "invalid PDF conversion accepted");
    }
}
} // namespace

int main(int argc, char **argv) {
    try {
        auto device = sowilo::test::device(argc > 1 ? argv[1] : "interpreter");
        pdf_values(device);
        matte_values(device);
        std::cout << checks << " matte and typed PDF numeric checks passed\n";
        return 0;
    } catch (const std::exception &e) { std::cerr << e.what() << '\n'; return 1; }
}
