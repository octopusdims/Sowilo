#pragma once

#include "integrator/path_resources.hpp"
#include "geometry/resources.hpp"
#include "geometry/ray_state.hpp"
#include "film/accumulation_sampling.hpp"
#include <runes/compute.hpp>

namespace sowilo::sppm {
// Reconstruct the shading frame from the hit once per gather pass. Storing
// the full shading record would make the persistent pixel state much larger.
struct Visible {
    runes::uint4 indices; // instance, primitive, material, preceding bounces + 1 (0 = absent)
    runes::float4 hit;    // barycentrics, t, ray cone width
    runes::float3 origin, direction, beta;
};
struct Photon {
    runes::float3 position, ng, wi, flux;
};
struct Grid {
    runes::float3 center;
    float inverse_radius;
    std::uint32_t block_size, bucket_mask;
};
} // namespace sowilo::sppm

RUNES_STRUCT(sowilo::sppm::Visible, indices, hit, origin, direction, beta);
RUNES_STRUCT(sowilo::sppm::Photon, position, ng, wi, flux);
RUNES_STRUCT(sowilo::sppm::Grid, center, inverse_radius, block_size, bucket_mask);

namespace sowilo::sppm {
// Scene helpers are used only during synchronous kernel recording.
struct Transport {
    const GeometryResources &scene;
    const PathResources &resources;
    const PreparedSampler &photon_sampler;
    const PreparedLightSampler &emission_sampler;
};
struct CameraArgs {
    runes::WriteBuffer<Visible> visible;
    runes::WriteBuffer<std::uint32_t> matches;
    runes::WriteBuffer<runes::float3> phi;
    runes::WriteBuffer<runes::float2> state;
    runes::Buffer<runes::float3> direct, compensation;
    float initial_radius2;
    std::uint32_t iteration, depth;
    runes::Buffer<std::uint32_t> invalid;
};
struct ClearArgs {
    runes::WriteBuffer<std::uint32_t> counts, allocated;
    runes::WriteBuffer<runes::uint2> ranks;
};
struct PhotonArgs {
    runes::Buffer<std::uint32_t> counts;
    runes::WriteBuffer<Photon> photons;
    runes::WriteBuffer<runes::uint2> ranks;
    Grid grid;
    std::uint32_t iteration, first, depth;
    runes::Buffer<std::uint32_t> invalid;
};
struct AllocateArgs {
    runes::ReadBuffer<std::uint32_t> counts;
    runes::Buffer<std::uint32_t> allocated;
    runes::WriteBuffer<std::uint32_t> base;
};
struct ScatterArgs {
    runes::ReadBuffer<runes::uint2> ranks;
    runes::ReadBuffer<std::uint32_t> base;
    runes::WriteBuffer<std::uint32_t> indices;
};
struct GatherArgs {
    runes::ReadBuffer<Visible> visible;
    runes::ReadBuffer<runes::float2> state;
    runes::ReadBuffer<std::uint32_t> counts, base, indices;
    runes::ReadBuffer<Photon> photons;
    runes::Buffer<std::uint32_t> matches;
    runes::Buffer<runes::float3> phi;
    Grid grid;
    std::uint32_t depth;
    runes::Buffer<std::uint32_t> invalid;
};
struct UpdateArgs {
    runes::ReadBuffer<Visible> visible;
    runes::ReadBuffer<std::uint32_t> matches;
    runes::ReadBuffer<runes::float3> phi, direct, compensation;
    runes::Buffer<runes::float2> state;
    runes::Buffer<runes::float3> tau;
    runes::Buffer<runes::uint2> hits;
    runes::WriteBuffer<runes::float3> sums, residuals;
    float alpha;
    std::uint32_t photons_per_iteration;
    runes::Buffer<std::uint32_t> invalid;
};
} // namespace sowilo::sppm

// Omit the diagnostic binding entirely in builds without numerical checks.
#if SOWILO_ENABLE_NUMERICAL_CHECKS
#define SOWILO_SPPM_CHECKED_GROUP(T, ...) RUNES_BINDING_GROUP(T, __VA_ARGS__, invalid)
#else
#define SOWILO_SPPM_CHECKED_GROUP(T, ...) RUNES_BINDING_GROUP(T, __VA_ARGS__)
#endif
SOWILO_SPPM_CHECKED_GROUP(sowilo::sppm::CameraArgs, visible, matches, phi, state, direct, compensation, initial_radius2,
                          iteration, depth);
RUNES_BINDING_GROUP(sowilo::sppm::ClearArgs, counts, allocated, ranks);
SOWILO_SPPM_CHECKED_GROUP(sowilo::sppm::PhotonArgs, counts, photons, ranks, grid, iteration, first, depth);
RUNES_BINDING_GROUP(sowilo::sppm::AllocateArgs, counts, allocated, base);
RUNES_BINDING_GROUP(sowilo::sppm::ScatterArgs, ranks, base, indices);
SOWILO_SPPM_CHECKED_GROUP(sowilo::sppm::GatherArgs, visible, state, counts, base, indices, photons, matches, phi, grid,
                          depth);
SOWILO_SPPM_CHECKED_GROUP(sowilo::sppm::UpdateArgs, visible, matches, phi, direct, compensation, state, tau, hits, sums,
                          residuals, alpha, photons_per_iteration);
#undef SOWILO_SPPM_CHECKED_GROUP

namespace sowilo::sppm {
using namespace sowilo::dsl;
void trace_camera(const Transport &, const BindingGroup<CameraArgs> &, UInt pixel);
void trace_photon(const Transport &, const BindingGroup<PhotonArgs> &, UInt local_index);
void save_visible(const BindingGroup<CameraArgs> &, UInt pixel, const Hit &, Float3 origin, Float3 direction,
                  Float cone_width, UInt material_index, Float3 beta, UInt bounce);
void save_direct(const BindingGroup<CameraArgs> &, UInt pixel, Float3 value, UInt invalid);
void save_photon(const BindingGroup<PhotonArgs> &, UInt local_index, UInt bounce, Float3 position, Float3 ng, Float3 wi,
                 Float3 beta);
void camera_pass(const Transport &, const BindingGroup<CameraArgs> &, UInt pixel);
void clear_grid(const BindingGroup<ClearArgs> &, UInt id);
void allocate_buckets(const BindingGroup<AllocateArgs> &, UInt group);
void scatter(const BindingGroup<ScatterArgs> &, UInt slot);
void gather(const Transport &, const BindingGroup<GatherArgs> &, UInt pixel);
void update(const FilmResponse &, const BindingGroup<UpdateArgs> &, UInt pixel);
inline constexpr unsigned buckets_per_group = 32u;
} // namespace sowilo::sppm
