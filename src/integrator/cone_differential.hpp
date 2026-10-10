#pragma once

#include "integrator/ray_cone.hpp"

namespace sowilo::gpu {

// {outgoing width, outgoing spread, d(width), d(spread)}. Eta and the
// discrete event are fixed during one manifold solve. Branch derivatives
// are taken within the same clamp/max piece as ordinary scatter_ray_cone.
inline Float4 scatter_cone_differential(const Surface &surface, V3 d_ns, V3 d_wo, V3 wi, V3 d_wi, F eta, Bool delta,
                                        Bool transmission, F broadening, F d_broadening, F width, F spread, F d_width,
                                        F d_spread) {
    Var<float> w = width, s = spread, dw = d_width, ds = d_spread;
    advance_ray_cone(w, s, surface, wi, eta, delta, transmission, broadening);
    if_else(
        delta,
        [&] {
            if_(transmission & (eta != 1.f), [&] {
                auto cosine = [&](V3 direction, V3 derivative) {
                    const auto raw = dot3(surface.ns.load(), direction);
                    const auto value = maximum(absolute(raw), 1e-6f);
                    Var<float> d = dot3(d_ns, direction) + dot3(surface.ns.load(), derivative);
                    if_(raw < 0.f, [&] { d.store(-d.load()); });
                    if_(absolute(raw) <= 1e-6f, [&] { d.store(0.f); });
                    return make_float2(value, d.load());
                };
                const auto ci = cosine(surface.wo.load(), d_wo), ct = cosine(wi, d_wi);
                const auto a = extract<0>(ci), b = extract<0>(ct), da = extract<1>(ci), db = extract<1>(ct);
                const auto fw = maximum(Float{1.f}, b / a), fs = maximum(1.f / eta, a / (eta * b));
                Var<float> dfw = 0.f, dfs = 0.f;
                if_(b / a > 1.f, [&] { dfw.store((db * a - b * da) / (a * a)); });
                if_(a / (eta * b) > 1.f / eta, [&] { dfs.store((da * b - a * db) / (eta * b * b)); });
                dw.store(d_width * fw + width * dfw.load());
                ds.store(d_spread * fs + spread * dfs.load());
            });
        },
        [&] {
            ds.store(0.f);
            if_(spread + broadening < 2.f, [&] { ds.store(d_spread + d_broadening); });
        });
    return make_float4(w.load(), s.load(), dw.load(), ds.load());
}

} // namespace sowilo::gpu
