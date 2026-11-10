#pragma once
#include "integrator/medium_boundary.hpp"

namespace sowilo::dsl {
// Receiver support, diagnostics, phase/BSDF evaluation and arithmetic order are
// caller-owned. Only the shared visibility/transmittance connection lives here.
template <class Add>
void connect_direct_radiance(const GeometryResources &scene, const MaterialResources &materials,
                             const VolumeResources &volumes, const Ray &shadow, F cone_width, F cone_spread,
                             UInt cutout_seed, UInt volume_seed, UInt medium, Var<std::uint32_t> &invalid,
                             volume::TransmittanceMethod method, const volume::TransmittanceOptions &options,
                             const runes::Float *shutter, const SpectralContext *spectral, Add &&add) {
    const auto tr = connection_transmittance(scene, materials, volumes, shadow, cone_width, cone_spread,
                                             cutout_seed, volume_seed, medium, invalid, method, options, shutter,
                                             spectral);
    if_(volume::absolute_max_component(tr) > 0.f, [&] { add(tr); });
}
} // namespace sowilo::dsl
