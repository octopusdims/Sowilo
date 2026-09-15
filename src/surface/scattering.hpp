#pragma once

#include "core/dsl_math.hpp"
#include "sampling/pdf.hpp"

namespace sowilo::gpu {

struct Surface {
    Float3 position;
    // Unit world-space normals and outgoing direction. These retain source
    // orientation; shading_frame performs the two-sided reflection orientation.
    Float3 ng;
    Float3 ns;
    Float3 wo;
    Float2 uv;
    Float footprint_u;
    Float footprint_v;
    Float3 position_error = runes::float3{};
    Float3 traversal_error = runes::float3{};
    Float3 raw_ns = runes::float3{};
};

struct BsdfParameters {
    UInt kind; // 0 = matte; 1 = plastic.
    Float3 color;
    Float3 absorption;
    // Already mapped on the host: r=max(roughness,.001), alpha=remap?r*r:r.
    // In particular shaderball's remap=false roughness=.001 stays alpha=.001.
    Float alpha;
    Float eta;
    Float thickness;
};

struct Evaluation {
    Float3 f; // Raw BSDF; cosine is applied by the integrator.
    Pdf pdf; // Solid-angle density of the full proposal mixture.
};
struct Scatter {
    Float3 wi;
    Float3 f;
    Pdf pdf;
};

enum class TransportMode { Radiance, Importance };

// Reflection must remain on the same side of the actual triangle. A tilted
// shading normal can otherwise turn a reflection into geometric transmission.
inline Bool reflection_hemisphere(const Surface &surface, V3 wi) {
    const auto outgoing = dot3(surface.ng, surface.wo);
    const auto incoming = dot3(surface.ng, wi);
    return ((outgoing > 0.f) & (incoming > 0.f)) | ((outgoing < 0.f) & (incoming < 0.f));
}

// Matte and plastic are isotropic and two-sided. The geometric and shading
// normals remain unmodified for the transport correction below.
inline Frame shading_frame(const Surface &surface) {
    Float3 normal = surface.ns;
    if_(dot3(normal, surface.wo) < 0.f, [&] { normal = -normal; });
    return Frame{normal};
}

inline Float shading_correction(const Surface &surface, V3 wi, TransportMode mode = TransportMode::Radiance) {
    auto wo_ng = absolute(dot3(surface.wo, surface.ng));
    auto wi_ng = absolute(dot3(wi, surface.ng));
    auto wo_ns = absolute(dot3(surface.wo, surface.ns));
    auto wi_ns = absolute(dot3(wi, surface.ns));
    Float result = 0.f;
    if_((wo_ng > 0.f) & (wi_ng > 0.f) & (wo_ns > 0.f) & (wi_ns > 0.f), [&] {
        if (mode == TransportMode::Importance) {
            result = (wi_ns * wo_ng) / (wi_ng * wo_ns);
        } else {
            result = (wo_ns * wi_ng) / (wi_ns * wo_ng);
        }
    });
    return result;
}

} // namespace sowilo::gpu
