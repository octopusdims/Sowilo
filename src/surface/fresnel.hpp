#pragma once
#include "core/shader.hpp"

#include "surface/scattering.hpp"

namespace sowilo::dsl {

inline Float dielectric_fresnel(Float cosine, Float eta) {
    auto c = clamp(cosine, 0.f, 1.f);
    auto sin2_t = max(1.f - c * c, 0.f) / (eta * eta);
    Var result = 1.f;
    // Matched indices have no Fresnel reflection, even if sin² rounds to one.
    $if (eta == 1.f) {
        result = 0.f;
    } $elif (sin2_t < 1.f) {
        auto ct = sqrt(max(1.f - sin2_t, 0.f));
        auto parallel = (eta * c - ct) / max(eta * c + ct, 1e-20f);
        auto perpendicular = (c - eta * ct) / max(c + eta * ct, 1e-20f);
        result = (parallel * parallel + perpendicular * perpendicular) * .5f;
    };
    return result;
}

// Diffuse Fresnel approximation for a dielectric coating. The branch for
// eta<1 remains meaningful for explicitly authored coating indices below 1.
inline Float diffuse_fresnel(Float eta) {
    Var result = 0.f;
    $if (eta < 1.f) {
        result = -.4399f + .7099f / eta - .3319f / (eta * eta) + .0636f / (eta * eta * eta);
    } $else {
        result = -1.4399f / (eta * eta) + .7099f / eta + .6681f + .0636f * eta;
    };
    return clamp(result, 0.f, .999f);
}

inline Float3 conductor_fresnel(Float cosine, Float3 eta, Float3 k) {
    auto c = clamp(cosine, 0.f, 1.f);
    auto c2 = c * c;
    auto s2 = max(1.f - c2, 0.f);
    auto eta2 = eta * eta;
    auto k2 = k * k;
    auto t0 = eta2 - k2 - s2;
    auto a2b2 = sqrt(max(t0 * t0 + 4.f * eta2 * k2, 0.f));
    auto a = sqrt(max(.5f * (a2b2 + t0), 0.f));
    auto t1 = a2b2 + c2;
    auto t2 = 2.f * c * a;
    auto rs = (t1 - t2) / max(t1 + t2, 1e-20f);
    auto t3 = c2 * a2b2 + s2 * s2;
    auto t4 = t2 * s2;
    auto rp = rs * (t3 - t4) / max(t3 + t4, 1e-20f);
    return clamp(.5f * (rs + rp), 0.f, 1.f);
}

// Coherent Airy reflection for ambient / dielectric film / absorbing substrate.
// q = n cos(theta) is the normal wavevector in units of the vacuum wavenumber.
// Use n + i k and exp(+i phase) throughout. Average *intensities* over s,p.
inline Float3 film_fresnel(Float cosine, Float3 eta, Float3 k, Float3 film) {
    const auto c = clamp(cosine, 0.f, 1.f);
    const auto s2 = max(1.f - c * c, 0.f);
    const auto n2 = film.x * film.x;
    const auto q = sqrt(max(n2 - s2, 0.f));
    const auto er = eta * eta - k * k, ei = 2.f * eta * k;
    const auto x = er - s2, magnitude = sqrt(x * x + ei * ei);
    const auto qr = sqrt(max(.5f * (magnitude + x), 0.f));
    const auto qi = sqrt(max(.5f * (magnitude - x), 0.f));
    Var wavelength = runes::float3{610.f, 550.f, 460.f};
    $if(film.z > 0.f) { wavelength = Float3{film.z}; };
    const auto phase = (12.56637061435917f * film.y * q) / wavelength;
    const auto cp = cos(phase), sp = sin(phase);
    auto airy = [&](Float r01, Float3 ar, Float3 ai, Float3 br, Float3 bi) {
        // r12 = (a-b)/(a+b). Keep the common denominator through the
        // interference step so the two polarization calculations stay finite.
        const auto dr = ar + br, di = ai + bi;
        const auto rr = (ar - br) * cp - (ai - bi) * sp;
        const auto ri = (ar - br) * sp + (ai - bi) * cp;
        const auto nr = r01 * dr + rr, ni = r01 * di + ri;
        const auto ur = dr + r01 * rr, ui = di + r01 * ri;
        return (nr * nr + ni * ni) / max(ur * ur + ui * ui, 1e-30f);
    };
    const auto rs = airy((c - q) / max(c + q, 1e-20f), Float3{q}, Float3{0.f}, qr, qi);
    const auto rp = airy((n2 * c - q) / max(n2 * c + q, 1e-20f), q * er, q * ei, n2 * qr, n2 * qi);
    return clamp(.5f * (rs + rp), 0.f, 1.f);
}

inline Float3 conductor_reflection(Float cosine, const BsdfParameters &m) {
    Var result = runes::float3{};
    $if(all(m.film.y > 0.f, m.film.x > 1.f)) { result = film_fresnel(cosine, m.color, m.absorption, m.film); }
    $else { result = conductor_fresnel(cosine, m.color, m.absorption); };
    return result;
}

} // namespace sowilo::dsl
