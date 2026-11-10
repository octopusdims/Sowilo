#include "surface/dielectric.hpp"
#include "bsdf_test_support.hpp"

namespace {

// FP64 reference in terms of Snell's law and the solid-angle Jacobian.
// It does not use the DSL normal sampler to integrate the proposal density.
Eval reference(const Case &c, V wi, bool importance = false) {
    if (c.alpha <= 0 || c.eta == 1) return {};
    const Frame frame{c.ns, c.wo};
    const auto wo = frame.local(c.wo), incoming = frame.local(wi);
    if (wo.z <= 1e-8 || std::abs(incoming.z) <= 1e-8) return {};
    const bool reflection = incoming.z > 0;
    if (dot(c.ng, c.wo) * dot(c.ng, wi) * (reflection ? 1 : -1) <= 0) return {};
    const double eta = dot(c.ng, c.wo) < 0 ? 1. / c.eta : c.eta;
    auto h = wo + incoming * (reflection ? 1 : eta);
    if (dot(h, h) < 1e-20) return {};
    auto wm = norm(h);
    if (wm.z < 0) wm = wm * -1;
    const auto om = dot(wo, wm), im = dot(incoming, wm);
    if (om <= 0 || im * incoming.z <= 0) return {};
    const auto a2 = c.alpha * c.alpha;
    const auto d0 = (wm.x * wm.x + wm.y * wm.y) / a2 + wm.z * wm.z;
    const auto d = 1. / (pi * a2 * d0 * d0);
    auto lambda = [&](V w) { return .5 * (std::sqrt(1. + a2 * (w.x * w.x + w.y * w.y) / (w.z * w.z)) - 1.); };
    const auto g = 1. / (1. + lambda(wo) + lambda(incoming));
    double r = 1.;
    const auto sin2 = std::max(0., 1. - om * om) / (eta * eta);
    if (sin2 < 1) {
        const auto ct = std::sqrt(1 - sin2);
        const auto rs = (om - eta * ct) / (om + eta * ct);
        const auto rp = (eta * om - ct) / (eta * om + ct);
        r = (rs * rs + rp * rp) / 2.;
    }
    double f, pdf;
    const auto normal_pdf = d * om / ((1. + lambda(wo)) * wo.z);
    if (reflection) {
        f = r * d * g / (4 * wo.z * incoming.z);
        pdf = normal_pdf * r / (4 * om);
    } else {
        const auto sum = eta * im + om;
        if (std::abs(sum) < 1e-10) return {};
        const auto jacobian = eta * eta * std::abs(im) / (sum * sum);
        f = (1 - r) * d * g * jacobian * om / std::abs(wo.z * incoming.z);
        if (!importance) f /= eta * eta;
        pdf = normal_pdf * (1 - r) * jacobian;
    }
    f *= correction(c, wi, importance);
    return {{f, f, f}, pdf};
}

std::vector<float4> evaluate_cases(Device &device, const std::vector<Case> &inputs) {
    std::vector<float4> data;
    for (const auto &c : inputs)
        data.insert(
            data.end(),
            {pack(c.wo, c.alpha), pack(c.ns, c.eta), pack(c.ng, c.component), pack(c.wi, c.u), {float(c.v), 0, 0, 0}});
    Kernel1D kernel = [](BufferRead<float4> in, BufferWrite<float4> out) {
        const auto i = dispatch_id().x;
        const auto wo = in.read(i * 5u), ns = in.read(i * 5u + 1u), ng = in.read(i * 5u + 2u);
        const auto wi = in.read(i * 5u + 3u), draws = in.read(i * 5u + 4u);
        const sowilo::dsl::BsdfParameters m{UInt{3u},       Float3{float3{}}, Float3{float3{}},
                                            extract<3>(wo), extract<3>(ns),   Float{0.f}};
        const sowilo::dsl::Surface s{Float3{float3{}},
                                     sowilo::dsl::xyz(ng),
                                     sowilo::dsl::xyz(ns),
                                     sowilo::dsl::xyz(wo),
                                     Float2{float2{}},
                                     Float{0.f},
                                     Float{0.f}};
        const auto e = sowilo::dsl::evaluate_dielectric(m, s, sowilo::dsl::xyz(wi));
        const auto ei =
            sowilo::dsl::evaluate_dielectric(m, s, sowilo::dsl::xyz(wi), sowilo::dsl::TransportMode::Importance);
        const auto sample = sowilo::dsl::sample_dielectric(m, s, extract<3>(ng), extract<3>(wi), extract<0>(draws));
        const auto importance = sowilo::dsl::sample_dielectric(m, s, extract<3>(ng), extract<3>(wi), extract<0>(draws),
                                                               sowilo::dsl::TransportMode::Importance);
        out.write(i * 5u, sowilo::dsl::pack(e.f, e.pdf.value));
        out.write(i * 5u + 1u, sowilo::dsl::pack(ei.f, ei.pdf.value));
        out.write(i * 5u + 2u, sowilo::dsl::pack(sample.wi, sample.pdf.value));
        out.write(i * 5u + 3u, sowilo::dsl::pack(sample.weight, sample.eta));
        out.write(i * 5u + 4u, make_float4(extract<0>(importance.weight), cast<float>(sample.flags),
                                           cast<float>(sample.pdf.measure), importance.eta));
    };
    return run(device, kernel, data, static_cast<unsigned>(inputs.size()), 5);
}

void numerical_values(Device &device) {
    std::vector<Case> inputs;
    auto append = [&](Case c) {
        c.wo = rounded(c.wo);
        c.wi = rounded(c.wi);
        c.ns = rounded(c.ns);
        c.alpha = float(c.alpha);
        c.eta = float(c.eta);
        inputs.push_back(c);
    };
    Case c;
    append(c);
    c.wi.z = -1;
    append(c);
    c.alpha = .001;
    append(c);
    c = {};
    c.wo = {1, 0, 0};
    append(c);
    c = {};
    c.wi = {1, 0, 0};
    append(c);
    c = {};
    c.component = 0;
    c.alpha = 1;
    c.u = .99;
    append(c); // Null reflection proposal.
    std::mt19937 rng{531841};
    auto unit = [&] { return (double(rng() >> 8) + .5) / 16777216.; };
    for (unsigned n = 0; n < 256; ++n) {
        c = {};
        c.alpha = .03 + .9 * unit();
        c.eta = 1.05 + 1.45 * unit();
        c.ns = norm({.5 * (unit() - .5), .5 * (unit() - .5), 1});
        c.wo = norm({2 * unit() - 1, 2 * unit() - 1, .02 + unit()});
        c.wi = norm({2 * unit() - 1, 2 * unit() - 1, .02 + unit()});
        if (n & 1) c.wo = c.wo * -1;
        if (n & 2) c.wi = c.wi * -1;
        c.component = n % 3 ? .999999 : 0.;
        c.u = unit();
        c.v = unit();
        append(c);
    }
    const auto values = evaluate_cases(device, inputs);
    unsigned reflected = 0, transmitted = 0, rejected = 0;
    for (unsigned i = 0; i < inputs.size(); ++i) {
        const auto &input = inputs[i];
        const auto e = reference(input, input.wi), ei = reference(input, input.wi, true);
        const auto sample = values[5 * i + 2], weight = values[5 * i + 3], meta = values[5 * i + 4];
        const auto label = "dielectric " + std::to_string(i);
        // Refraction near a critical angle amplifies FP32 half-vector error.
        near(values[5 * i][0], e.f.x, label + " BSDF value", .001);
        near(values[5 * i][3], e.pdf, label + " density", .001);
        near(values[5 * i + 1][0], ei.f.x, label + " importance value", .001);
        near(values[5 * i + 1][3], e.pdf, label + " mode independent density", .001);
        if (sample[3] == 0) {
            ++rejected;
            check(weight[0] == 0 && meta[1] == 0 && meta[2] == float(sowilo::dsl::PdfMeasure::None),
                  label + " null event");
            near(weight[3], 1., label + " null eta");
            continue;
        }
        const auto direction = unpack(sample);
        near(dot(direction, direction), 1., label + " unit sample");
        const auto ref = reference(input, direction), ref_i = reference(input, direction, true);
        near(sample[3], ref.pdf, label + " sampled density", .004);
        near(weight[0], ref.f.x * std::abs(dot(input.ns, direction)) / ref.pdf, label + " sampled throughput", .004);
        near(meta[0], ref_i.f.x * std::abs(dot(input.ns, direction)) / ref.pdf, label + " importance throughput", .004);
        check(meta[2] == float(sowilo::dsl::PdfMeasure::SolidAngle), label + " continuous event");
        const bool transmission = !reflection_hemisphere(input, direction);
        check(meta[1] ==
                  float(transmission ? sowilo::dsl::ScatterFlags::Transmission : sowilo::dsl::ScatterFlags::Reflection),
              label + " geometric event type");
        const auto eta = transmission ? (dot(input.ng, input.wo) < 0 ? 1. / input.eta : input.eta) : 1.;
        near(weight[3], eta, label + " relative IOR");
        near(meta[3], eta, label + " importance IOR");
        transmission ? ++transmitted : ++reflected;
    }
    check(reflected && transmitted && rejected, "exercise reflection, transmission and null proposals");
}

void integrated_energy_and_density(Device &device) {
    constexpr unsigned resolution = 64, count = resolution * resolution;
    std::vector<Case> materials, inputs;
    std::mt19937 random{39115};
    for (double side : {1., -1.})
        for (double cosine : {1., .3}) {
            Case c;
            c.alpha = .6;
            c.wo = rounded({std::sqrt(1 - cosine * cosine), 0, side * cosine});
            materials.push_back(c);
            for (unsigned y = 0; y < resolution; ++y)
                for (unsigned x = 0; x < resolution; ++x) {
                    c.u = (x + .5) / resolution;
                    c.v = (y + .5) / resolution;
                    c.component = (double(random() >> 8) + .5) / 16777216.;
                    inputs.push_back(c);
                }
        }
    const auto result = evaluate_cases(device, inputs);
    for (unsigned k = 0; k < materials.size(); ++k) {
        const auto &c = materials[k];
        double energy = 0, accepted = 0;
        for (unsigned i = 0; i < count; ++i) {
            const auto weight = result[5 * (k * count + i) + 4][0]; // Importance mode has no radiance eta scaling.
            check(std::isfinite(weight) && weight >= 0 && weight <= 1.0001, "rough glass masks, never creates energy");
            energy += weight / count;
            accepted += result[5 * (k * count + i) + 2][3] > 0 ? 1. / count : 0;
        }
        constexpr unsigned nz = 512, nphi = 512;
        double integral = 0, mass = 0;
        for (unsigned z = 0; z < nz; ++z)
            for (unsigned p = 0; p < nphi; ++p) {
                const auto cosine = 2 * (z + .5) / nz - 1, phi = 2 * pi * (p + .5) / nphi;
                const auto sine = std::sqrt(1 - cosine * cosine);
                const V wi{sine * std::cos(phi), sine * std::sin(phi), cosine};
                const auto e = reference(c, wi, true);
                integral += e.f.x * std::abs(cosine) * 4 * pi / (nz * nphi);
                mass += e.pdf * 4 * pi / (nz * nphi);
            }
        near(energy, integral, "sample mean matches solid-angle BTDF integration", 0., .018);
        near(accepted, mass, "density includes rejected microfacet probability", 0., .018);
    }
}

void refraction_limits(Device &device) {
    std::vector<Case> inputs;
    for (const auto &draw :
         {std::array{.88557899f, .9952292442f, .8205417991f}, std::array{.6820765734f, .9718705416f, .6877717972f}}) {
        const auto [cosine, u, v] = draw;
        Case c;
        c.wo = rounded({std::sqrt(1. - double(cosine) * cosine), 0., cosine});
        c.alpha = .25;
        c.eta = std::nextafter(1.f, 2.f);
        c.component = .99999;
        c.u = u;
        c.v = v;
        inputs.push_back(c);
    }
    const auto matched_count = inputs.size();
    inputs.push_back(Case{.wi = {0, 0, -1}, .alpha = .25, .eta = 1e-20f});
    const auto output = evaluate_cases(device, inputs);
    for (unsigned i = 0; i < matched_count; ++i) {
        const auto sample = output[i * 5 + 2], weight = output[i * 5 + 3], metadata = output[i * 5 + 4];
        check(sample[3] > 0.f && std::isfinite(sample[3]), "near-matched refraction has a finite sample density");
        check(metadata[1] == float(sowilo::dsl::ScatterFlags::Transmission),
              "near-matched sample crosses the boundary");
        near(dot(inputs[i].wo, unpack(sample)), -1., "near-matched direction tends to straight-through");
        const auto &c = inputs[i];
        const auto tangent2 = (1. - c.wo.z * c.wo.z) / (c.wo.z * c.wo.z);
        const auto lambda = .5 * (std::sqrt(1. + c.alpha * c.alpha * tangent2) - 1.);
        const auto masking = (1. + lambda) / (1. + 2. * lambda);
        near(metadata[0], masking, "near-matched importance throughput tends to Smith masking");
        near(weight[0], masking / (c.eta * c.eta), "near-matched radiance throughput includes IOR scaling");
    }
    const auto tiny_eta = output[matched_count * 5];
    check(tiny_eta[0] == 0.f && tiny_eta[3] == 0.f, "zero transmission remains finite at a tiny IOR");
}
} // namespace

int main(int argc, char **argv) {
    try {
        auto device = sowilo::test::device(argc > 1 ? argv[1] : "interpreter");
        numerical_values(device);
        refraction_limits(device);
        integrated_energy_and_density(device);
        std::cout << checks << " rough dielectric numeric checks passed\n";
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
