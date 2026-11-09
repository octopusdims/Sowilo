#pragma once
#include <array>
#include <algorithm>
#include <cmath>
#include <numbers>
#include <random>
#include <vector>

// Independent FP64 plane tracer. No Runes, Sowilo transport helper, graph
// interpreter or production RNG is used by this reference.
namespace layered_reference {
struct Direction {
    double x{}, y{}, z{};
};
struct Interface {
    double eta{1.};
    double diffuse{-1.};
};
struct Medium {
    double thickness{}, albedo{};
};
struct Sample {
    Direction direction;
    double weight{};
};
inline double fresnel(double c, double eta) {
    const auto st2 = (1 - c * c) / (eta * eta);
    if (st2 >= 1) return 1;
    const auto ct = std::sqrt(std::max(0., 1 - st2));
    const auto a = (c - eta * ct) / (c + eta * ct), b = (eta * c - ct) / (eta * c + ct);
    return .5 * (a * a + b * b);
}
inline Sample trace(const std::vector<Interface> &interfaces, const std::vector<Medium> &media, bool back,
                    std::mt19937_64 &rng) {
    auto unit = [&] { return (double(rng() >> 11) + .5) / 9007199254740992.; };
    Direction w{0, 0, back ? 1. : -1.};
    int boundary = back ? int(interfaces.size()) - 1 : 0;
    double beta = 1., eta_scale = 1.;
    unsigned events = 0;
    while (true) {
        const auto &surface = interfaces[boundary];
        if (surface.diffuse >= 0) {
            const auto r = std::sqrt(unit()), phi = 2 * std::numbers::pi * unit();
            w = {r * std::cos(phi), r * std::sin(phi), (w.z < 0 ? 1. : -1.) * std::sqrt(1 - r * r)};
            beta *= surface.diffuse;
        } else {
            const auto eta = w.z < 0 ? surface.eta : 1 / surface.eta;
            const auto c = std::abs(w.z);
            if (unit() < fresnel(c, eta))
                w.z = -w.z;
            else {
                w = {w.x / eta, w.y / eta,
                     (w.z < 0 ? -1. : 1.) * std::sqrt(std::max(0., 1 - (1 - c * c) / (eta * eta)))};
                beta /= eta * eta;
                eta_scale *= eta * eta;
            }
        }
        ++events;
        if (beta == 0) return {w, 0};
        if (events >= 4) {
            const auto survival = std::clamp(beta * eta_scale, .1, .98);
            if (unit() > survival) return {w, 0};
            beta /= survival;
        }
        if ((boundary == 0 && w.z > 0) || (boundary + 1 == int(interfaces.size()) && w.z < 0)) return {w, beta};
        const int slab = w.z > 0 ? boundary - 1 : boundary;
        const auto &m = media[slab];
        double position = w.z > 0 ? m.thickness : 0.;
        while (true) {
            const auto distance = w.z > 0 ? position / w.z : (m.thickness - position) / (-w.z);
            if (m.albedo == 0) {
                beta *= std::exp(-distance);
                break;
            }
            const auto flight = -std::log(unit());
            if (flight >= distance) break;
            position -= flight * w.z;
            beta *= m.albedo;
            const auto z = 2 * unit() - 1, phi = 2 * std::numbers::pi * unit(), r = std::sqrt(1 - z * z);
            w = {r * std::cos(phi), r * std::sin(phi), z};
            ++events;
            if (events >= 4) {
                const auto survival = std::clamp(beta * eta_scale, .1, .98);
                if (unit() > survival) return {w, 0};
                beta /= survival;
            }
        }
        boundary = w.z > 0 ? slab : slab + 1;
    }
}
} // namespace layered_reference
