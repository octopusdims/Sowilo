#pragma once

#include "core/preparation.hpp"
#include "core/spectral_resources.hpp"
#include "camera/camera.hpp"
#include "scene/render_settings.hpp"
#include "film/response.hpp"
#include "sampler/filter/sampling.hpp"
#include "light/light_set.hpp"
#include "sampler/light/sampler.hpp"
#include "sampler/sequence/sampler.hpp"
#include "scene/resources.hpp"

namespace sowilo {

// Prepared once by the renderer. Integrators only consume these resources;
// neither light identities nor sampler tables belong to a transport algorithm.
struct PathResources : SceneResources {
    runes::ImmutableBuffer<runes::float4> camera;
    bool thin_lens{};
    FilmResponse film;
    PreparedLightSampler light_sampler;
    PreparedSampler sampler;
    std::uint32_t camera_medium{};
    FilterDistribution filter;
    Camera camera_settings;
    SpectralResources spectral;
};

} // namespace sowilo
