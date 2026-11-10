#pragma once

#include "surface/scattering.hpp"
#include "test_device.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <limits>
#include <numbers>
#include <random>
#include <string>
#include <vector>

using namespace runes;
using sowilo::test::require;

namespace {
std::size_t checks = 0;
void check(bool value, const std::string &message) {
    ++checks;
    if (!value) throw std::runtime_error(message);
}
void near(double actual, double expected, const std::string &message, double relative = 3e-4, double absolute = 2e-6) {
    ++checks;
    if (!std::isfinite(actual) || !std::isfinite(expected) ||
        std::abs(actual - expected) > absolute + relative * std::abs(expected)) {
        throw std::runtime_error(message + ": actual=" + std::to_string(actual) +
                                 ", expected=" + std::to_string(expected));
    }
}

struct SampleMoments {
    double sum{}, squares{};
    std::size_t count{};
    void add(double value) {
        sum += value;
        squares += value * value;
        ++count;
    }
    double mean() const { return sum / count; }
    double error() const { return std::sqrt(std::max(0., squares / count - mean() * mean()) / count); }
};

// Independent double-precision reference utilities. No CPU reference calls
// the DSL helpers or the Runes runtime.
constexpr double pi = std::numbers::pi;
struct V {
    double x = 0, y = 0, z = 0;
    double operator[](unsigned c) const { return c == 0 ? x : c == 1 ? y : z; }
};
V operator+(V a, V b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
V operator-(V a, V b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
V operator*(V a, double b) { return {a.x * b, a.y * b, a.z * b}; }
double dot(V a, V b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
V cross(V a, V b) { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
V norm(V a) { return a * (1. / std::sqrt(dot(a, a))); }
V rounded(V a) { return {float(a.x), float(a.y), float(a.z)}; }
V unpack(float4 a) { return {a[0], a[1], a[2]}; }
float4 pack(V a, double w) { return {float(a.x), float(a.y), float(a.z), float(w)}; }
struct Frame {
    V t, b, n;
    Frame(V ns, V wo) : n(dot(ns, wo) < 0 ? ns * -1 : ns) {
        t = norm(cross(std::abs(n.z) < .9999 ? V{0, 0, 1} : V{0, 1, 0}, n));
        b = cross(n, t);
    }
    V local(V w) const { return {dot(w, t), dot(w, b), dot(w, n)}; }
    V world(V w) const { return norm(t * w.x + b * w.y + n * w.z); }
};
struct Case {
    unsigned kind = 0;
    V color{.6, .3, .1}, absorption{}, ng{0, 0, 1}, ns{0, 0, 1}, wo{0, 0, 1}, wi{0, 0, 1};
    double alpha = .2, eta = 1.5, thickness = 1, component = .5, u = .3, v = .2;
};
struct Eval {
    V f;
    double pdf = 0;
};
bool reflection_hemisphere(const Case &c, V wi) { return dot(c.ng, c.wo) * dot(c.ng, wi) > 0.; }
double correction(const Case &c, V wi, bool importance = false) {
    const auto a = std::abs(dot(wi, c.ns)), b = std::abs(dot(wi, c.ng));
    const auto d = std::abs(dot(c.wo, c.ns)), e = std::abs(dot(c.wo, c.ng));
    if (a <= 0 || b <= 0 || d <= 0 || e <= 0) return 0.;
    const auto ratio = (a * e) / (b * d);
    return importance ? ratio : 1. / ratio;
}
template <typename Definition>
std::vector<float4> run(Device &device, const Kernel1D<Definition> &kernel, const std::vector<float4> &data,
                        std::uint32_t count, unsigned stride) {
    auto input = require(device.create_buffer<float4>(std::span{data}));
    auto output = device.create_buffer<float4>(std::size_t(count) * stride);
    auto pipeline = require(device.compile(kernel));
    CommandEncoder commands;
    require(commands.dispatch(pipeline(input, output), count, 1u));
    require(require(device.submit(std::move(commands))).wait());
    return require(output.download());
}

std::vector<Case> cases(bool plastic) {
    std::vector<Case> result;
    auto append = [&](Case c) {
        c.kind = plastic ? 1u : 0u;
        // Compare against exactly the uploaded FP32 inputs, using FP64 math.
        c.color = rounded(c.color);
        c.absorption = rounded(c.absorption);
        c.ng = rounded(c.ng);
        c.ns = rounded(c.ns);
        c.wo = rounded(c.wo);
        c.wi = rounded(c.wi);
        c.alpha = float(c.alpha);
        c.eta = float(c.eta);
        c.thickness = float(c.thickness);
        c.component = float(c.component);
        c.u = float(c.u);
        c.v = float(c.v);
        result.push_back(c);
    };
    append({});
    Case c;
    c.wo = {0, 0, -1};
    c.wi = norm({.2, -.1, -1});
    append(c); // two-sided frame
    c = {};
    c.wi = {0, 0, -1};
    append(c); // rejected hemisphere
    c = {};
    c.wi = {1, 0, 0};
    append(c); // exact horizon
    c = {};
    c.ns = norm({.35, -.1, 1});
    c.wo = norm({.2, .3, 1});
    c.wi = norm({-.3, .4, 1});
    append(c);
    for (unsigned orientation = 0; orientation != 3; ++orientation) {
        c = {};
        c.ns = {.8, 0, .6};
        c.wi = {.8, 0, -.6};
        if (orientation != 0) {
            c.wo = c.wo * -1.;
            c.wi = c.wi * -1.;
        }
        if (orientation == 2) {
            c.ng = c.ng * -1.;
            c.ns = c.ns * -1.;
        }
        // Same shading hemisphere, opposite geometric hemispheres. Exercise
        // the front, the back with source normals retained, and a fully
        // reversed scene. These cosine draws also cross the actual triangle.
        c.component = 0.;
        c.u = .9;
        c.v = Frame{c.ns, c.wo}.n.z > 0. ? .75 : .25;
        check(dot(c.ns, c.wo) * dot(c.ns, c.wi) > 0. && !reflection_hemisphere(c, c.wi),
              "tilted-normal fixture must cross only the geometric hemisphere");
        append(c);
        if (plastic) {
            c.component = 1.;
            c.u = 0.;
            c.v = 0.;
            append(c); // The coating proposal can cross the geometric surface too.
        }
        c.wi = c.wo;
        c.component = 0.;
        c.u = 0.;
        append(c); // Legitimate reflection on each orientation remains nonzero.
    }
    c = {};
    c.color = {};
    c.eta = 1.;
    append(c); // zero-total proposal
    c = {};
    c.alpha = .001;
    c.u = .01;
    c.component = .999;
    append(c); // fixture's narrow coat
    c = {};
    c.alpha = .001;
    c.wo = norm({.8, .1, .2});
    c.wi = norm({-.8, -.1, .2});
    c.component = .999;
    append(c);
    c = {};
    c.alpha = .001;
    c.absorption = {0., .2, 2.};
    c.thickness = 3.;
    c.component = 0.;
    append(c);
    c = {};
    c.color = {1, 1, 1};
    c.eta = 20.;
    append(c); // Fresnel fit upper clamp
    c = {};
    c.eta = .6;
    c.wo = norm({.2, 0., 1});
    c.wi = norm({.1, .2, 1});
    append(c);
    c = {};
    c.eta = .6;
    c.wo = norm({1, 0., .1});
    c.wi = norm({1, 0., .1});
    append(c); // TIR
    std::mt19937 random{78123};
    auto unit = [&] { return (double(random() >> 8) + .5) / 16777216.; };
    for (unsigned k = 0; k < 128; ++k) {
        c = {};
        c.color = {unit(), unit(), unit()};
        c.absorption = {.2 * unit(), unit(), 2. * unit()};
        c.alpha = .03 + .95 * unit();
        c.eta = 1.05 + 1.5 * unit();
        c.thickness = 2. * unit();
        c.ns = norm({.3 * (unit() - .5), .3 * (unit() - .5), 1});
        c.wo = norm({2. * unit() - 1., 2. * unit() - 1., .15 + unit()});
        c.wi = norm({2. * unit() - 1., 2. * unit() - 1., .15 + unit()});
        c.component = k % 2 ? .999999 : 0.;
        c.u = unit();
        c.v = unit();
        append(c);
    }
    return result;
}

} // namespace
