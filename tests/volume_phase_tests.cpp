#include "reference/gpu_volumes.hpp"
#include "transport/phase_mixture.hpp"
#include "reference/volume_phase.hpp"
#include "medium/density_grid.hpp"
#include "test_device.hpp"
#include <nanovdb/tools/CreateNanoGrid.h>
#include <array>
#include <cmath>
#include <iostream>
#include <limits>
#include <numbers>
#include <string_view>

using namespace runes;
using namespace sowilo;
using sowilo::test::require;
namespace {
void check(bool condition, const char *message) {
    if (!condition) throw std::runtime_error(message);
}
void near(double actual, double expected, double tolerance, const char *message) {
    if (!std::isfinite(actual) || std::abs(actual - expected) > tolerance)
        throw std::runtime_error(std::string(message) + ": " + std::to_string(actual) + " expected " +
                                 std::to_string(expected));
}
template <class F> void rejects(F &&call, const char *message) {
    bool rejected = false;
    try {
        call();
    } catch (const std::exception &) {
        rejected = true;
    }
    check(rejected, message);
}
double hg(double cosine, double g) {
    const double d = 1. + g * g - 2. * g * cosine;
    return (1. - g * g) / (4. * std::numbers::pi * d * std::sqrt(d));
}
struct Moments {
    double sum{}, square{};
    void add(double v) {
        sum += v;
        square += v * v;
    }
    void expect(double target, unsigned count, const char *message) const {
        const double mean = sum / count, variance = std::max(0., square / count - mean * mean);
        near(mean, target, 7. * std::sqrt(variance / count) + 2e-5, message);
    }
};
void descriptor_contract() {
    MediumPhase phase;
    phase.kind = PhaseKind::DualHg;
    phase.g1 = field_constant(.6f);
    phase.g2 = field_constant(-.5f);
    phase.weight = field_constant(.25f);
    validate_phase_descriptor(phase);
    phase.g2 = field_constant(-1.f);
    rejects([&] { validate_phase_descriptor(phase); }, "dual HG admits singular g2=-1");
    phase.g2 = field_constant(-.5f);
    phase.weight = field_constant(1.01f);
    rejects([&] { validate_phase_descriptor(phase); }, "dual HG admits weight outside [0,1]");
    phase.weight = field_constant(Vec3{.2f, .2f, .2f});
    rejects([&] { validate_phase_descriptor(phase); }, "dual HG admits RGB weight field");
}
void overlap_contract(Device &device, unsigned count) {
    auto dual = std::make_shared<MediumPhase>();
    dual->kind = PhaseKind::DualHg;
    dual->g1 = field_constant(.6f);
    dual->g2 = field_constant(-.5f);
    dual->weight = field_constant(.25f);
    auto first = std::make_shared<MediumMaterial>();
    first->extinction = {.2f, .6f, .3f};
    first->phase = dual;
    auto second = std::make_shared<MediumMaterial>();
    second->extinction = {.4f, .1f, .2f};
    second->anisotropy = field_constant(-.2f);
    std::array media{Medium{}, Medium{}};
    media[0].kind = media[1].kind = MediumKind::Homogeneous;
    media[0].material = first;
    media[1].material = second;
    const std::array regions{Volume{.medium_index = 0, .bounds = {{-1, -1, -1}, {1, 1, 1}}},
                             Volume{.medium_index = 1, .bounds = {{-1, -1, -1}, {1, 1, 1}}}};
    const auto volumes = upload_volumes(device, media, regions);
    check(volumes.field_bytes == 0 && volumes.regions.size() == 2, "constant phase creates extra assets or regions");
    const auto output = device.create_buffer<float4>(count * 3);
    Kernel1D kernel = [=](BufferWrite<float4> out) {
        using namespace sowilo::dsl;
        const auto id = dispatch_id().x;
        const Float3 w = float3{0, 0, 1};
        const volume::reference::PhaseMixture phase(volumes, Float3{float3{0, 0, 0}});
        Var<std::uint32_t> state = sampling::pcg_hash(id + 18397u);
        const auto component = random(state), u = random(state), v = random(state);
        const auto wi = phase.sample(w, component, u, v);
        const auto evaluated = phase.evaluate(w, wi);
        out.write(id * 3u, make_float4(dot3(w, wi), evaluated.pdf.value, extract<0>(evaluated.value.load()),
                                       extract<1>(evaluated.value.load())));
        const auto cosine = 2.f * random(state) - 1.f;
        const auto uniform = make_float3(sqrt(maximum(1.f - cosine * cosine, 0.f)), 0.f, cosine);
        const auto integral = phase.evaluate(w, uniform);
        out.write(id * 3u + 1u, pack(scale(integral.value.load(), 4.f * pi), integral.pdf.value * (4.f * pi)));
        out.write(id * 3u + 2u, pack(phase.scattering_coefficient(), Float{0.f}));
    };
    const auto pipeline = require(device.compile(kernel));
    CommandEncoder commands;
    require(commands.dispatch(pipeline(output), count));
    require(require(device.submit(std::move(commands))).wait());
    const auto values = require(output.download());
    Moments cosine, pdf;
    std::array<Moments, 3> integral;
    const std::array<double, 3> a{.2, .6, .3}, b{.4, .1, .2};
    for (unsigned i = 0; i < count; ++i) {
        const auto sample = values[i * 3];
        const double p1 = hg(sample[0], .6), p2 = hg(sample[0], -.5), p3 = hg(sample[0], -.2);
        near(sample[1], .15 * p1 + .45 * p2 + .4 * p3, 3e-6, "dual+overlap PDF does not include all lobes");
        near(sample[2], (a[0] * (.25 * p1 + .75 * p2) + b[0] * p3) / (a[0] + b[0]), 3e-6,
             "dual+overlap red phase does not include all lobes");
        near(sample[3], (a[1] * (.25 * p1 + .75 * p2) + b[1] * p3) / (a[1] + b[1]), 3e-6,
             "dual+overlap green phase does not include all lobes");
        cosine.add(sample[0]);
        pdf.add(values[i * 3 + 1][3]);
        for (unsigned c = 0; c < 3; ++c) {
            integral[c].add(values[i * 3 + 1][c]);
            near(values[i * 3 + 2][c], a[c] + b[c], 1e-6, "dual HG changes physical scattering coefficient");
        }
    }
    cosine.expect(.15 * .6 + .45 * -.5 + .4 * -.2, count, "dual+overlap mean cosine");
    pdf.expect(1., count, "dual+overlap proposal PDF normalization");
    for (const auto &value : integral) value.expect(1., count, "dual+overlap RGB normalization");
    std::cout << "dual HG RGB overlap/selection/PDF/normalization passed\n";
}
void spatial_phase_contract(Device &device) {
    nanovdb::tools::build::FloatGrid source(0.f);
    auto access = source.getAccessor();
    for (int x = 0; x <= 8; ++x)
        for (int y = 0; y <= 8; ++y)
            for (int z = 0; z <= 8; ++z) access.setValue({x, y, z}, x / 8.f);
    const auto handle = nanovdb::tools::createNanoGrid(source, nanovdb::tools::StatsMode::Disable);
    const auto asset = std::make_shared<FieldAsset>(prepare_field_asset(handle, runes::identity_matrix<4>()));
    const auto signal = field_grid({asset, runes::identity_matrix<4>()});
    auto descriptor = std::make_shared<MediumPhase>();
    descriptor->kind = PhaseKind::DualHg;
    descriptor->g1 = field_remap(signal, .8f, .1f);
    descriptor->g2 = field_remap(signal, .4f, -.8f);
    descriptor->weight = signal;
    auto material = std::make_shared<MediumMaterial>();
    material->extinction = {.3f, .2f, .1f};
    material->phase = descriptor;
    Medium medium;
    medium.kind = MediumKind::Homogeneous;
    medium.material = material;
    const auto volumes = upload_volumes(device, std::array{medium},
                                        std::array{Volume{.medium_index = 0, .bounds = {{0, 0, 0}, {9, 9, 9}}}});
    check(volumes.field_bytes == asset->nano.words.size() * 4, "dual phase does not share its field asset");
    const auto output = device.create_buffer<float4>(3);
    Kernel1D kernel = [=](BufferWrite<float4> out) {
        using namespace sowilo::dsl;
        const Float3 w = float3{0, 0, 1};
        for (unsigned i = 0; i < 3; ++i) {
            const float position = i == 0 ? 0.f : i == 1 ? 2.f : 8.f;
            const volume::reference::PhaseMixture phase(
                volumes,
                volume::RayPoint{Float3{float3{0, 3, 3}}, Float3{float3{1, 0, 0}}, Float{position}, Float{9.f}});
            const auto evaluated = phase.evaluate(w, w);
            const auto direction = phase.sample(w, Float{.123f}, Float{.37f}, Float{.41f});
            if (i != 1) {
                const auto expected = volume::sample_phase(w, Float{i == 0 ? -.8f : .9f}, Float{.37f}, Float{.41f});
                out.write(i, pack(direction - expected, evaluated.pdf.value));
            } else
                out.write(i, pack(evaluated.value.load(), evaluated.pdf.value));
        }
    };
    const auto pipeline = require(device.compile(kernel));
    CommandEncoder commands;
    require(commands.dispatch(pipeline(output), 1));
    require(require(device.submit(std::move(commands))).wait());
    const auto values = require(output.download());
    for (unsigned endpoint : {0u, 2u}) {
        for (unsigned c = 0; c < 3; ++c)
            near(values[endpoint][c], 0., 2e-6, "zero/one dual weight does not sample its surviving HG lobe");
        near(values[endpoint][3], hg(1., endpoint == 0 ? -.8 : .9), 3e-5 * hg(1., endpoint == 0 ? -.8 : .9),
             "zero/one dual weight PDF differs from surviving HG");
    }
    const double expected = .25 * hg(1., .3) + .75 * hg(1., -.7);
    for (unsigned c = 0; c < 4; ++c) near(values[1][c], expected, 3e-6, "spatial dual HG phase/PDF mismatch");
    std::cout << "spatial dual HG parameter/endpoint/asset sharing passed\n";
}
void dilute_phase_contract(Device &device) {
    // Both the physical coefficients and the lobe weight are normal FP32
    // values, so this regression also applies to backends that flush
    // subnormals. Multiplying them before normalization would erase g1.
    const float weight = 1e-20f, g = std::nextafter(1.f, 0.f);
    auto descriptor = std::make_shared<MediumPhase>();
    descriptor->kind = PhaseKind::DualHg;
    descriptor->g1 = field_constant(g);
    descriptor->g2 = field_constant(-g);
    descriptor->weight = field_constant(weight);
    std::array<LegacyGpuVolumes, 2> uploaded;
    constexpr std::array<float, 2> coefficients{1e-30f, 1e30f};
    for (unsigned i = 0; i < uploaded.size(); ++i) {
        auto material = std::make_shared<MediumMaterial>();
        material->extinction = {coefficients[i], 0.f, coefficients[i]};
        material->phase = descriptor;
        Medium medium;
        medium.kind = MediumKind::Homogeneous;
        medium.material = material;
        uploaded[i] = upload_volumes(device, std::array{medium},
                                     std::array{Volume{.medium_index = 0, .bounds = {{-1, -1, -1}, {1, 1, 1}}}});
    }
    constexpr unsigned stride = 5;
    const auto output = device.create_buffer<float4>(uploaded.size() * stride);
    Kernel1D kernel = [=](BufferWrite<float4> out) {
        using namespace sowilo::dsl;
        const Float3 w = float3{0, 0, 1};
        for (unsigned i = 0; i < uploaded.size(); ++i) {
            const volume::reference::PhaseMixture mixture(uploaded[i], Float3{float3{0, 0, 0}});
            const auto forward = mixture.evaluate(w, w), backward = mixture.evaluate(w, -w);
            out.write(i * stride, pack(forward.value.load(), forward.pdf.value));
            out.write(i * stride + 1u, pack(backward.value.load(), backward.pdf.value));
            out.write(i * stride + 2u, pack(mixture.scattering_coefficient(), Float{0.f}));
            // Retain the component inverse CDF's zero endpoint and ordinary
            // second-lobe choice without drawing any additional random value.
            const auto first = mixture.sample(w, Float{0.f}, Float{.37f}, Float{.41f});
            const auto second = mixture.sample(w, Float{.5f}, Float{.37f}, Float{.41f});
            out.write(i * stride + 3u,
                      pack(first - volume::sample_phase(w, Float{g}, Float{.37f}, Float{.41f}), Float{0.f}));
            out.write(i * stride + 4u,
                      pack(second - volume::sample_phase(w, Float{-g}, Float{.37f}, Float{.41f}), Float{0.f}));
        }
    };
    const auto pipeline = require(device.compile(kernel));
    CommandEncoder commands;
    require(commands.dispatch(pipeline(output), 1));
    require(require(device.submit(std::move(commands))).wait());
    const auto values = require(output.download());
    const std::array expected{double(weight) * hg(1., double(g)) + (1. - double(weight)) * hg(1., -double(g)),
                              double(weight) * hg(-1., double(g)) + (1. - double(weight)) * hg(-1., -double(g))};
    for (unsigned i = 0; i < uploaded.size(); ++i) {
        for (unsigned direction = 0; direction < expected.size(); ++direction) {
            const auto value = values[i * stride + direction];
            for (unsigned c : {0u, 2u, 3u})
                near(value[c], expected[direction], expected[direction] * 3e-6,
                     "dual HG normalization erases a dilute lobe or overflows a finite angular mixture");
            near(value[1], 0., 0., "dual HG creates scattering in a zero channel");
        }
        const auto coefficient = values[i * stride + 2u];
        for (unsigned c : {0u, 2u})
            near(coefficient[c], coefficients[i], coefficients[i] * 2e-6,
                 "phase proposal normalization changes physical scattering coefficients");
        near(coefficient[1], 0., 0., "phase proposal normalization changes the physical zero channel");
        for (unsigned choice : {3u, 4u})
            for (unsigned c = 0; c < 3; ++c)
                near(values[i * stride + choice][c], 0., 2e-6,
                     "dual HG normalized masses change the component selection contract");
    }
    std::cout << "dual HG dilute/HDR normalization, finite peaks and zero channels passed\n";
}
void zero_support_validation(Device &device) {
    auto material = std::make_shared<MediumMaterial>();
    auto descriptor = std::make_shared<MediumPhase>();
    descriptor->g1 = field_constant(1.f);
    material->phase = descriptor;
    Medium medium;
    medium.kind = MediumKind::Homogeneous;
    medium.material = material;
    bool rejected = false;
    try {
        (void)upload_volumes(device, std::array{medium}, std::array{Volume{}});
    } catch (const std::invalid_argument &) {
        rejected = true;
    }
    check(rejected, "zero extinction silently skips invalid phase validation");
}
void rayleigh_contract(Device &device, unsigned regions_count, unsigned count) {
    const bool mixed = regions_count != 1;
    std::vector<Medium> media;
    std::vector<Volume> regions;
    for (unsigned i = 0; i < regions_count; ++i) {
        auto descriptor = std::make_shared<MediumPhase>();
        auto material = std::make_shared<MediumMaterial>();
        material->albedo = field_constant(Vec3{1, 1, 1});
        descriptor->kind = PhaseKind::Rayleigh;
        material->extinction = {1, 1, 1};
        if (mixed) {
            if (i % 3 == 0) {
                descriptor->kind = PhaseKind::Hg;
                descriptor->g1 = field_constant(.5f);
                material->extinction = {1, 0, 0};
            } else if (i % 3 == 1) {
                descriptor->kind = PhaseKind::DualHg;
                descriptor->g1 = field_constant(.6f);
                descriptor->g2 = field_constant(-.3f);
                descriptor->weight = field_constant(.4f);
                material->extinction = {0, 2, 0};
            } else
                material->extinction = {0, 0, 3};
        }
        material->phase = descriptor;
        Medium medium;
        medium.kind = MediumKind::Homogeneous;
        medium.material = material;
        media.push_back(medium);
        regions.push_back(Volume{.medium_index = i, .bounds = {{-1, -1, -1}, {1, 1, 1}}});
    }
    const auto volumes = upload_compact_volumes(device, media, regions);
    const auto output = device.create_buffer<float4>(count * 3u);
    Kernel1D kernel = [=](BufferWrite<float4> out) {
        using namespace sowilo::dsl;
        const auto id = dispatch_id().x;
        const Float3 w = float3{0, 0, 1};
        volume::PhaseMixture event(volumes, Float3{float3{}}, UInt{0u}, true);
        Var<std::uint32_t> state = sampling::pcg_hash(id + 74093u);
        const auto choice = random(state), u = random(state), v = random(state);
        const auto direction = event.sample(w, choice, u, v);
        const auto evaluated = event.evaluate(w, direction);
        const auto moment = event.proposal_first_moment(w);
        out.write(id * 3u, make_float4(dot3(w, direction), evaluated.pdf.value, extract<2>(moment.direction),
                                       cast<float>(event.overflowed())));
        out.write(id * 3u + 1u, pack(evaluated.value, dot3(direction, direction)));
        const auto c = 2.f * ((cast<float>(id) + .5f) / float(count)) - 1.f;
        const auto uniform = make_float3(sqrt(maximum(1.f - c * c, 0.f)), 0.f, c);
        const auto integral = event.evaluate(w, uniform);
        out.write(id * 3u + 2u, pack(scale(integral.value, 4.f * pi), integral.pdf.value * (4.f * pi)));
    };
    const auto pipeline = require(device.compile(kernel));
    CommandEncoder commands;
    require(commands.dispatch(pipeline(output), count));
    require(require(device.submit(std::move(commands))).wait());
    const auto values = require(output.download());
    Moments first, second;
    std::array<double, 4> integral{};
    const double expected_mean = mixed ? (.5 + 2 * (.4 * .6 + .6 * -.3)) / 6 : 0.;
    const double expected_second =
        mixed ? ((1 + 2 * .5 * .5) / 3 + 2 * (.4 * (1 + 2 * .6 * .6) / 3 + .6 * (1 + 2 * .3 * .3) / 3) + 3 * .4) / 6
              : .4;
    for (unsigned i = 0; i < count; ++i) {
        const auto &sample = values[3 * i], &physical = values[3 * i + 1];
        const double c = sample[0], rayleigh = 3 * (1 + c * c) / (16 * std::numbers::pi);
        const double red = mixed ? hg(c, .5) : rayleigh;
        const double green = mixed ? .4 * hg(c, .6) + .6 * hg(c, -.3) : rayleigh;
        const double pdf = mixed ? (red + 2 * green + 3 * rayleigh) / 6 : rayleigh;
        near(sample[1], pdf, 8e-6, "typed phase sample/PDF mismatch");
        near(sample[2], expected_mean, 2e-6, "typed phase first moment mismatch");
        near(sample[3], regions_count > 64 ? 1. : 0., 0., "typed phase overflow contract");
        near(physical[0], red, 8e-6, "typed red physical mixture mismatch");
        near(physical[1], green, 8e-6, "typed green physical mixture mismatch");
        near(physical[2], rayleigh, 8e-6, "typed blue physical mixture mismatch");
        near(physical[3], 1., 3e-6, "phase sample direction is not unit length");
        first.add(c);
        second.add(c * c);
        for (unsigned channel = 0; channel < 4; ++channel) integral[channel] += values[3 * i + 2][channel];
    }
    first.expect(expected_mean, count, "Rayleigh mixture mean cosine");
    second.expect(expected_second, count, "Rayleigh mixture second moment");
    for (double sum : integral) near(sum / count, 1., 2e-5, "Rayleigh mixture normalization");
    std::cout << "Rayleigh typed closure and complete mixture passed regions=" << regions_count << '\n';
}
} // namespace
int main(int argc, char **argv) {
    try {
        const std::string backend = argc > 1 ? argv[1] : "interpreter";
        const std::string_view selection = argc > 2 ? argv[2] : "all";
        check(argc <= 3 && (selection == "all" || selection == "contracts"),
              "volume phase selection must be all or contracts");
        descriptor_contract();
        auto device = sowilo::test::device(backend);
        zero_support_validation(device);
        if (selection == "all") overlap_contract(device, backend == "interpreter" ? 4096u : 32768u);
        spatial_phase_contract(device);
        dilute_phase_contract(device);
        if (selection == "all") {
            const unsigned rayleigh_count = backend == "interpreter" ? 2048u : 32768u;
            rayleigh_contract(device, 1, rayleigh_count);
            rayleigh_contract(device, 3, rayleigh_count);
            rayleigh_contract(device, 69, rayleigh_count);
        }
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
