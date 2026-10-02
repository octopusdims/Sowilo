#pragma once
#include "volume/fluence.hpp"

#include "core/preparation.hpp"
#include "core/render_settings.hpp"
#include "film/response.hpp"
#include "film/filter_sampling.hpp"
#include "integrator/manifold_seeds.hpp"
#include "light/light_set.hpp"
#include "light/light_sampler.hpp"
#include "sampler/sampler.hpp"
#include "surface/gpu_materials.hpp"
#include "volume/gpu_volumes.hpp"
#include "volume/direction_guide.hpp"

namespace sowilo {

// Prepared once by the renderer. Integrators only consume these resources;
// neither light identities nor sampler tables belong to a transport algorithm.
struct RenderResources {
    runes::Buffer<runes::float4> camera;
    bool thin_lens{};
    FilmResponse film;
    GpuMaterials materials;
    GpuLightSet lights;
    GpuLightSampler light_sampler;
    PreparedSampler sampler;
    runes::Buffer<std::uint32_t> boundaries;
    GpuVolumes volumes;
    VolumeFluence volume_fluence;
    std::uint32_t camera_medium{};
    GpuFilter filter;
    Camera camera_settings;
    ManifoldSeeds manifold_seeds;
    GpuDirectionGuide volume_direction_guide;
    VolumeDirectSamplingKind volume_direct_sampling{VolumeDirectSamplingKind::Collision};
    std::string_view volume_direct_sampling_reason{"explicit"};
    double volume_optical_depth_bound{};
};

[[nodiscard]] RenderResources prepare_render_resources(const runes::Device &, const HostScene &, const RenderSettings &,
                                                       const PreparationObserver & = {}, StartupMetrics * = nullptr);

} // namespace sowilo
