#include "surface/bsdf.hpp"
#include "bsdf_test_support.hpp"

namespace {
void contracts(Device &device) {
    auto inputs = cases(false);
    std::vector<float4> data;
    for (const auto &c : inputs) {
        data.push_back(pack(c.color, 0));
        data.push_back(pack(c.ng, 0));
        data.push_back(pack(c.ns, 0));
        data.push_back(pack(c.wo, 0));
        data.push_back(pack(c.wi, 0));
        data.push_back({float(c.component), float(c.u), float(c.v), 0});
    }
    Kernel1D kernel = [](BufferRead<float4> in, BufferWrite<float4> out) {
        const auto i = dispatch_id().x;
        gpu::BsdfParameters m{UInt{5u},  gpu::xyz(in.read(i * 6u)), Float3{float3{}}, Float{0.f}, Float{1.f},
                              Float{0.f}};
        m.transmittance.store(float3{.8f, .4f, .1f});
        const gpu::Surface surface{Float3{float3{}},
                                   gpu::xyz(in.read(i * 6u + 1u)),
                                   gpu::xyz(in.read(i * 6u + 2u)),
                                   gpu::xyz(in.read(i * 6u + 3u)),
                                   Float2{float2{}},
                                   Float{0.f},
                                   Float{0.f}};
        const auto wi = gpu::xyz(in.read(i * 6u + 4u));
        const auto p = in.read(i * 6u + 5u);
        const auto e = gpu::evaluate_bsdf(~0u, m, surface, wi);
        const auto adjoint = gpu::evaluate_bsdf(~0u, m, surface, wi, gpu::TransportMode::Importance);
        const auto s = gpu::sample_bsdf(~0u, m, surface, extract<0>(p), extract<1>(p), extract<2>(p));
        const auto se = gpu::evaluate_bsdf(~0u, m, surface, s.wi.load());
        out.write(i * 6u, gpu::pack(e.f.load(), e.pdf.value.load()));
        out.write(i * 6u + 1u, gpu::pack(adjoint.f.load(), adjoint.pdf.value.load()));
        out.write(i * 6u + 2u, gpu::pack(s.wi.load(), s.pdf.value.load()));
        out.write(i * 6u + 3u, gpu::pack(s.weight.load(), s.eta.load()));
        out.write(i * 6u + 4u, gpu::pack(se.f.load(), se.pdf.value.load()));
        out.write(i * 6u + 5u, make_float4(cast<float>(s.flags.load()), cast<float>(s.pdf.measure.load()), 0.f, 0.f));
    };
    const auto output = run(device, kernel, data, unsigned(inputs.size()), 6);
    for (unsigned i = 0; i < inputs.size(); ++i) {
        const auto &c = inputs[i];
        const V t{float(.8), float(.4), float(.1)};
        const auto pr =
            std::max({c.color.x, c.color.y, c.color.z}) / (std::max({c.color.x, c.color.y, c.color.z}) + .8f);
        const auto cosine = dot(c.ns, c.wi), outgoing = dot(c.ns, c.wo);
        const bool reflection = outgoing * cosine > 0, geometric = reflection_hemisphere(c, c.wi);
        const bool valid =
            outgoing != 0 && cosine != 0 && reflection == geometric && dot(c.ng, c.wo) * dot(c.ng, c.wi) != 0;
        const auto rho = reflection ? c.color : t;
        for (unsigned axis = 0; axis < 3; ++axis) {
            near(output[i * 6][axis], valid ? rho[axis] / pi * correction(c, c.wi) : 0,
                 "Lambertian reflection/transmission evaluation");
            near(output[i * 6 + 1][axis], valid ? rho[axis] / pi * correction(c, c.wi, true) : 0,
                 "adjoint shading correction");
        }
        near(output[i * 6][3], valid ? std::abs(cosine) / pi * (reflection ? pr : 1 - pr) : 0,
             "PDF includes hemisphere selection");
        const auto direction = output[i * 6 + 2];
        near(direction[3], output[i * 6 + 4][3], "sample and evaluation marginal PDFs agree");
        near(output[i * 6 + 3][3], 1, "diffuse transmission leaves path IOR unchanged");
        if (direction[3] > 0) {
            const auto wi = unpack(direction);
            check(reflection_hemisphere(c, wi) == (c.component < pr),
                  "sample retains geometric hemisphere classification");
            near(output[i * 6 + 5][0], c.component < pr ? 1 : 2, "reflection/transmission event flags");
            near(output[i * 6 + 5][1], double(gpu::PdfMeasure::SolidAngle), "diffuse event is continuous");
            for (unsigned axis = 0; axis < 3; ++axis)
                near(output[i * 6 + 3][axis], output[i * 6 + 4][axis] * std::abs(dot(c.ns, wi)) / direction[3],
                     "complete throughput multiplier");
        }
    }
}

void furnace(Device &device) {
    constexpr unsigned count = 4096;
    Kernel1D kernel = [=](BufferRead<float4> in, BufferWrite<float4> out) {
        const auto i = dispatch_id().x, variant = i / count;
        const auto parameters = in.read(variant);
        gpu::BsdfParameters m{UInt{5u},  gpu::splat(extract<0>(parameters)), Float3{float3{}}, Float{0.f}, Float{1.f},
                              Float{0.f}};
        m.transmittance.store(gpu::splat(extract<1>(parameters)));
        const gpu::Surface surface{Float3{float3{}},
                                   Float3{float3{0, 0, 1}},
                                   Float3{float3{0, 0, 1}},
                                   Float3{float3{0, 0, 1}},
                                   Float2{float2{}},
                                   Float{0.f},
                                   Float{0.f}};
        const auto component = (cast<float>(i % count) + .5f) / float(count);
        const auto s = gpu::sample_bsdf(~0u, m, surface, component, Float{.37f}, Float{.29f});
        out.write(i, gpu::pack(s.weight.load(), s.pdf.value.load()));
    };
    const std::vector<float4> cases{{.2f, .6f, 0, 0}, {0, .8f, 0, 0}, {.7f, 0, 0, 0}, {0, 0, 0, 0}, {1, 1, 0, 0}};
    const auto output = run(device, kernel, cases, count * unsigned(cases.size()), 1);
    for (unsigned variant = 0; variant < cases.size(); ++variant) {
        double energy = 0;
        for (unsigned i = 0; i < count; ++i) {
            const auto &s = output[variant * count + i];
            check(std::isfinite(s[0]) && s[0] >= 0, "black and one-lobe limits stay finite");
            energy += s[0];
            if (variant == 3) near(s[3], 0, "black material has no proposal mass");
        }
        near(energy / count, cases[variant][0] + cases[variant][1],
             "furnace preserves independently bounded reflection and transmission");
    }
}
} // namespace
int main(int argc, char **argv) {
    try {
        auto device = sowilo::test::device(argc > 1 ? argv[1] : "interpreter");
        contracts(device);
        furnace(device);
        std::cout << checks << " diffuse transmission checks passed\n";
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
