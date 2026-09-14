#include "surface/bsdf.hpp"
#include "bsdf_test_support.hpp"

namespace {
// Independent FP64 reference for dielectric Fresnel, GGX VNDF and coated diffuse scattering.
double fresnel(double c, double eta) {
    c = std::clamp(c, 0., 1.);
    const auto sine_t = std::sqrt(std::max(0., 1. - c * c)) / eta;
    if (sine_t >= 1.) return 1.;
    const auto ct = std::sqrt(std::max(0., 1. - sine_t * sine_t));
    const auto rs = (eta * c - ct) / (eta * c + ct);
    const auto rp = (c - eta * ct) / (c + eta * ct);
    return .5 * (rs * rs + rp * rp);
}
double fresnel_integral(double eta) {
    const auto inv = 1. / eta;
    const auto fit = eta >= 1. ? -1.4399 * inv * inv + .7099 * inv + .6681 + .0636 * eta
                              : -.4399 + .7099 * inv - .3319 * inv * inv + .0636 * inv * inv * inv;
    return std::clamp(fit, 0., .999);
}
double lambda(V w, double alpha) {
    if (std::abs(w.z) <= 1e-8) return std::numeric_limits<double>::infinity();
    return .5 * (std::sqrt(1. + alpha * alpha * (w.x * w.x + w.y * w.y) / (w.z * w.z)) - 1.);
}
double distribution(V wm, double alpha) {
    if (wm.z <= 0.) return 0.;
    const auto d = (wm.x * wm.x + wm.y * wm.y) / (alpha * alpha) + wm.z * wm.z;
    return 1. / (pi * alpha * alpha * d * d);
}
double substrate_probability(const Case &c, double co) {
    const auto f = fresnel(co, c.eta);
    const auto average_transmittance = std::exp(-2. * (c.absorption.x + c.absorption.y + c.absorption.z) / 3. * c.thickness);
    const auto diffuse = std::max(0., (c.color.x + c.color.y + c.color.z) / 3. * average_transmittance * (1. - f));
    return diffuse + f > 0 ? diffuse / (diffuse + f) : 0.;
}
Eval evaluate(const Case &c, V wi) {
    if (c.kind > 1 || !reflection_hemisphere(c, wi)) return {};
    const Frame frame{c.ns, c.wo};
    const auto o = frame.local(c.wo), i = frame.local(wi);
    if (o.z <= 1e-8 || i.z <= 1e-8) return {};
    if (c.kind == 0) return {c.color * (correction(c, wi) / pi), i.z / pi};
    const auto wm = norm(o + i);
    const auto d = distribution(wm, c.alpha), go = 1. / (1. + lambda(o, c.alpha));
    const auto g = 1. / (1. + lambda(o, c.alpha) + lambda(i, c.alpha));
    const auto coat = fresnel(std::abs(dot(o, wm)), c.eta) * d * g / (4. * o.z * i.z);
    const auto fi = fresnel(i.z, c.eta), fo = fresnel(o.z, c.eta), fdr = fresnel_integral(c.eta);
    const auto path = c.thickness * (1. / std::max(o.z, 1e-6) + 1. / std::max(i.z, 1e-6));
    auto channel = [&](unsigned k) {
        const auto substrate = c.color[k] / std::max(1e-4, 1. - c.color[k] * fdr) *
            std::exp(-c.absorption[k] * path) * (1. - fi) * (1. - fo) / (c.eta * c.eta * pi);
        return (coat + substrate) * correction(c, wi);
    };
    const auto p = substrate_probability(c, o.z);
    return {{channel(0), channel(1), channel(2)}, (1. - p) * d * go / (4. * o.z) + p * i.z / pi};
}
V visible_normal(V wo, double alpha, double u, double v) {
    const auto h = norm({alpha * wo.x, alpha * wo.y, wo.z});
    const auto t1 = h.z < .99999 ? norm(cross({0, 0, 1}, h)) : V{1, 0, 0};
    const auto t2 = cross(h, t1);
    const auto x = std::sqrt(u) * std::cos(2. * pi * v);
    const auto blend = .5 * (1. + h.z);
    const auto y = (1. - blend) * std::sqrt(std::max(0., 1. - x * x)) + blend * std::sqrt(u) * std::sin(2. * pi * v);
    const auto n = t1 * x + t2 * y + h * std::sqrt(std::max(0., 1. - x * x - y * y));
    return norm({alpha * n.x, alpha * n.y, std::max(1e-6, n.z)});
}
V sample(const Case &c) {
    if (c.kind > 1) return {};
    const Frame frame{c.ns, c.wo};
    const auto o = frame.local(c.wo);
    if (o.z <= 1e-8) return {};
    V wi{std::sqrt(c.u) * std::cos(2. * pi * c.v), std::sqrt(c.u) * std::sin(2. * pi * c.v), std::sqrt(1. - c.u)};
    if (c.kind == 1 && c.component >= substrate_probability(c, o.z)) {
        const auto wm = visible_normal(o, c.alpha, c.u, c.v);
        wi = norm(wm * (2. * dot(o, wm)) - o);
        if (wi.z <= 0.) return {};
    }
    const auto world = frame.world(wi);
    return reflection_hemisphere(c, world) ? world : V{};
}

void bsdf_values(Device &device) {
    auto inputs = cases(true);
    inputs.push_back(cases(false).front()); // Runtime dispatcher also selects matte.
    Case unsupported;
    unsupported.kind = 2;
    inputs.push_back(unsupported); // Unrecognized material tags produce no event.
    Case tiny;
    tiny.kind = 1; tiny.eta = 1.; tiny.color = rounded({1e-30, 1e-30, 1e-30});
    inputs.push_back(tiny); // A tiny nonzero substrate still has probability one.
    Case horizon;
    horizon.kind = 1; horizon.wo = {1, 0, 0};
    inputs.push_back(horizon); // Exact tangent incidence is a null plastic event.
    std::vector<float4> data;
    for (const auto &c : inputs) {
        data.insert(data.end(), {pack(c.color, c.kind), pack(c.absorption, c.alpha), pack(c.ng, c.eta),
            pack(c.ns, c.thickness), pack(c.wo, c.component), pack(c.wi, c.u), float4{float(c.v), 0, 0, 0}});
    }
    Kernel1D kernel = [](BufferRead<float4> in, BufferWrite<float4> out) {
        const auto i = dispatch_id().x;
        const auto c = in.read(i * 7u), a = in.read(i * 7u + 1u), ng = in.read(i * 7u + 2u);
        const auto ns = in.read(i * 7u + 3u), wo = in.read(i * 7u + 4u), wi = in.read(i * 7u + 5u);
        const auto v = in.read(i * 7u + 6u);
        const gpu::BsdfParameters m{cast<std::uint32_t>(extract<3>(c)), gpu::xyz(c), gpu::xyz(a),
            extract<3>(a), extract<3>(ng), extract<3>(ns)};
        const gpu::Surface s{Float3{float3{}}, gpu::xyz(ng), gpu::xyz(ns), gpu::xyz(wo), Float2{float2{}}, Float{0.f}, Float{0.f}};
        const auto e = gpu::evaluate(m, s, gpu::xyz(wi));
        const auto importance = gpu::evaluate(m, s, gpu::xyz(wi), gpu::TransportMode::Importance);
        const auto sample = gpu::sample(m, s, extract<3>(wo), extract<3>(wi), extract<0>(v));
        out.write(i * 5u, gpu::pack(e.f, e.pdf.value));
        out.write(i * 5u + 1u, gpu::pack(sample.wi, sample.pdf.value));
        out.write(i * 5u + 2u, gpu::pack(sample.f, cast<float>(sample.pdf.measure)));
        out.write(i * 5u + 3u, make_float4(gpu::shading_correction(s, gpu::xyz(wi)),
            gpu::shading_correction(s, gpu::xyz(wi), gpu::TransportMode::Importance),
            cast<float>(e.pdf.measure), gpu::diffuse_fresnel(m.eta)));
        const auto co = gpu::absolute(gpu::dot3(s.wo, s.ns));
        out.write(i * 5u + 4u, make_float4(gpu::dielectric_fresnel(co, m.eta),
            gpu::substrate_probability(m, co), importance.pdf.value, extract<0>(importance.f)));
    };
    const auto values = run(device, kernel, data, static_cast<std::uint32_t>(inputs.size()), 5);
    unsigned rejected = 0, diffuse = 0, glossy = 0;
    for (unsigned k = 0; k < inputs.size(); ++k) {
        const auto &c = inputs[k];
        const auto expected = evaluate(c, c.wi);
        const auto got = values[k * 5], sampled = values[k * 5 + 1], sampled_f = values[k * 5 + 2];
        const auto extras = values[k * 5 + 3], helper = values[k * 5 + 4];
        const auto label = "plastic/dispatch " + std::to_string(k);
        if (!reflection_hemisphere(c, c.wi))
            check(got[0] == 0.f && got[1] == 0.f && got[2] == 0.f && got[3] == 0.f &&
                  extras[2] == float(gpu::PdfMeasure::None), label + " geometric transmission must have zero f and no PDF");
        for (unsigned channel = 0; channel < 3; ++channel) near(got[channel], expected.f[channel], label + " eval f");
        near(got[3], expected.pdf, label + " mixture pdf");
        check(extras[2] == (expected.pdf > 0 ? float(gpu::PdfMeasure::SolidAngle) : float(gpu::PdfMeasure::None)), label + " eval measure");
        near(extras[0], correction(c, c.wi), label + " radiance correction");
        near(extras[1], correction(c, c.wi, true), label + " importance correction");
        if (extras[0] > 0) near(extras[0] * extras[1], 1., label + " reciprocal correction");
        near(extras[3], fresnel_integral(c.eta), label + " diffuse Fresnel", 3e-4, 4e-7);
        near(helper[0], fresnel(std::abs(dot(c.wo, c.ns)), c.eta), label + " dielectric Fresnel");
        near(helper[1], substrate_probability(c, std::abs(dot(c.wo, c.ns))), label + " mixture probability");
        near(helper[2], expected.pdf, label + " mode-independent PDF");
        const auto radiance_correction = correction(c, c.wi);
        near(helper[3], radiance_correction > 0 ? expected.f.x * correction(c, c.wi, true) / radiance_correction : 0.,
             label + " importance evaluation");
        const auto reference_direction = sample(c);
        for (unsigned channel = 0; channel < 3; ++channel)
            near(sampled[channel], reference_direction[channel], label + " sampled direction", 1e-4, 2e-5);
        const auto direction = unpack(sampled);
        if (dot(reference_direction, reference_direction) == 0.)
            check(sampled[0] == 0.f && sampled[1] == 0.f && sampled[2] == 0.f && sampled[3] == 0.f &&
                  sampled_f[0] == 0.f && sampled_f[1] == 0.f && sampled_f[2] == 0.f &&
                  sampled_f[3] == float(gpu::PdfMeasure::None), label + " rejected proposal must remain a null sample");
        else check(reflection_hemisphere(c, direction), label + " accepted sample must reflect about the geometric surface");
        near(dot(direction, direction), dot(reference_direction, reference_direction) > 0 ? 1. : 0., label + " unit or null sample", 1e-5);
        // Evaluate the uploaded material at the *actual* GPU direction; narrow
        // alpha=.001 lobes amplify tiny CPU/GPU trigonometric differences.
        const auto reference_sample = evaluate(c, direction);
        for (unsigned channel = 0; channel < 3; ++channel)
            near(sampled_f[channel], reference_sample.f[channel], label + " sample/evaluate f", 2e-3);
        near(sampled[3], reference_sample.pdf, label + " sample/evaluate pdf", 2e-3);
        check(sampled_f[3] == (sampled[3] > 0 ? float(gpu::PdfMeasure::SolidAngle) : float(gpu::PdfMeasure::None)), label + " sample measure");
        if (sampled[3] == 0) ++rejected;
        else if (c.kind == 1 && c.component >= substrate_probability(c, std::abs(dot(c.wo, c.ns)))) ++glossy;
        else ++diffuse;
    }
    check(diffuse > 0, "no diffuse sampling cases exercised");
    check(glossy > 0, "no coat sampling cases exercised");
    check(rejected > 0, "no below-surface VNDF samples exercised");
}

void microfacet_boundaries(Device &device) {
    const std::vector<float4> input{{.001f, 1.5f, 0, 0}, {.3f, .7f, 0, 0}};
    Kernel1D kernel = [](BufferRead<float4> in, BufferWrite<float4> out) {
        const auto i = dispatch_id().x;
        const auto x = in.read(i);
        const auto alpha = extract<0>(x), eta = extract<1>(x);
        out.write(i, make_float4(gpu::ggx_D(Float3{float3{0, 0, 1}}, alpha),
            1.f / (1.f + gpu::ggx_lambda(Float3{float3{1, 0, 0}}, alpha)),
            gpu::dielectric_fresnel(Float{1.f}, eta), gpu::ggx_D(Float3{float3{0, 0, -1}}, alpha)));
    };
    const auto actual = run(device, kernel, input, 2, 1);
    for (unsigned k = 0; k < input.size(); ++k) {
        near(actual[k][0], 1. / (pi * double(input[k][0]) * input[k][0]), "GGX normal distribution peak");
        check(actual[k][1] == 0.f, "GGX tangent-incidence masking must be exactly zero");
        near(actual[k][2], std::pow((double(input[k][1]) - 1.) / (double(input[k][1]) + 1.), 2), "normal-incidence Fresnel");
        check(actual[k][3] == 0.f, "GGX below-surface half-vector density must be zero");
    }
}

void energy_conservation(Device &device) {
    constexpr unsigned samples = 8192;
    std::vector<Case> materials;
    for (float cosine : {1.f, .1f}) for (float alpha : {.001f, .1f, .6f}) {
        Case c;
        c.kind = 1; c.color = {1, 1, 1}; c.alpha = alpha;
        c.wo = rounded({std::sqrt(1. - double(cosine) * cosine), 0., cosine});
        materials.push_back(c);
    }
    std::mt19937 random{0x49ea71u};
    std::vector<float4> input;
    for (const auto &c : materials) for (unsigned i = 0; i < samples; ++i) {
        auto uniform = [&] { return float(random() >> 8) / 16777216.f; };
        const auto component = uniform();
        const auto u = uniform();
        const auto v = uniform();
        input.emplace_back(component, u, v, float(c.alpha));
        input.push_back(pack(c.wo, c.eta));
    }
    Kernel1D kernel = [](BufferRead<float4> in, BufferWrite<float4> out) {
        const auto i = dispatch_id().x;
        const auto draws = in.read(i * 2u), outgoing = in.read(i * 2u + 1u);
        const gpu::BsdfParameters m{UInt{1u}, Float3{float3{1, 1, 1}}, Float3{float3{}},
            extract<3>(draws), extract<3>(outgoing), Float{1.f}};
        const gpu::Surface s{Float3{float3{}}, Float3{float3{0, 0, 1}}, Float3{float3{0, 0, 1}},
            gpu::xyz(outgoing), Float2{float2{}}, Float{0.f}, Float{0.f}};
        const auto scattering = gpu::sample_plastic(m, s, extract<0>(draws), extract<1>(draws), extract<2>(draws));
        Float3 weight = float3{};
        Float event = 0.f;
        if_(gpu::has_measure(scattering.pdf, gpu::PdfMeasure::SolidAngle), [&] {
            weight = gpu::scale(scattering.f, gpu::absolute(extract<2>(scattering.wi)) / scattering.pdf.value);
            event = 1.f;
        });
        out.write(i, gpu::pack(weight, event));
    };
    const auto output = run(device, kernel, input, static_cast<std::uint32_t>(materials.size() * samples), 1);
    for (unsigned material = 0; material < materials.size(); ++material) {
        double mean = 0., m2 = 0., reference_sum = 0.;
        unsigned nulls = 0;
        for (unsigned sample_index = 0; sample_index < samples; ++sample_index) {
            const auto index = material * samples + sample_index;
            const auto actual = output[index];
            for (unsigned channel = 0; channel < 3; ++channel)
                check(std::isfinite(actual[channel]) && actual[channel] >= 0.f, "plastic energy estimator must be finite and nonnegative");
            near(actual[1], actual[0], "white-plastic RGB symmetry", 1e-6);
            near(actual[2], actual[0], "white-plastic RGB symmetry", 1e-6);
            check(actual[3] == 0.f || actual[3] == 1.f, "plastic energy event marker");
            if (actual[3] == 0.f) ++nulls;
            // Null VNDF samples contribute zero and remain in the denominator.
            const auto delta = double(actual[0]) - mean;
            mean += delta / (sample_index + 1);
            m2 += delta * (double(actual[0]) - mean);
            auto c = materials[material];
            const auto draws = input[index * 2];
            c.component = draws[0]; c.u = draws[1]; c.v = draws[2];
            const auto wi = sample(c);
            const auto evaluated = evaluate(c, wi);
            if (evaluated.pdf > 0) reference_sum += evaluated.f.x * std::abs(wi.z) / evaluated.pdf;
        }
        const auto standard_error = std::sqrt(m2 / (samples - 1) / samples);
        const auto upper = 1. + 5. * standard_error;
        const auto reference = reference_sum / samples;
        std::cout << "plastic energy alpha=" << materials[material].alpha << " cos_o=" << materials[material].wo.z
                  << " samples=" << samples << " mean=" << mean << " standard_error=" << standard_error
                  << " upper=" << upper << " CPU=" << reference << " nulls=" << nulls << '\n';
        near(mean, reference, "plastic GPU/CPU integrated reflectance", 8e-4, 2e-5);
        check(mean > 0. && mean <= upper, "plastic hemispherical reflectance exceeds 1 plus five estimated standard errors");
    }
}

} // namespace

int main(int argc, char **argv) {
    try {
        auto device = sowilo::test::device(argc > 1 ? argv[1] : "interpreter");
        bsdf_values(device);
        microfacet_boundaries(device);
        energy_conservation(device);
        std::cout << checks << " plastic BSDF numeric checks passed\n";
        return 0;
    } catch (const std::exception &e) { std::cerr << e.what() << '\n'; return 1; }
}
