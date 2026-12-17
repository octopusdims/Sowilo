#pragma once

#include "core/dsl_math.hpp"
#include "geometry/ray_state.hpp"
#include "geometry/resources.hpp"
#include <runes/compute.hpp>

namespace sowilo::path_tracing {
struct PathEnvironment;
struct SampleContext;
namespace manifold {
using namespace sowilo::dsl;

inline constexpr unsigned max_chain = 32; // One bit per interaction in the event mask.
inline constexpr unsigned capacity = 65536;
enum Counter : unsigned {
    Candidates,
    Converged,
    Missed,
    Singular,
    Stalled,
    Blocked,
    InverseTrials,
    LongChains,
    Resumes,
    Deposits,
    Owned,
    Count
};

struct Workspace {
    runes::Buffer<runes::uint2> casters;
    runes::Buffer<unsigned> counters, queue, size, trials;
    runes::Buffer<runes::uint4> checkpoint;
    runes::Buffer<runes::float3> prefix;
    bool replay() const { return !queue.empty(); }
};

// All state below is optional in the ordinary PT recording.
struct History {
    Var<runes::float3> position = runes::float3{}, normal = runes::float3{}, error = runes::float3{};
    Var<runes::float3> direction = runes::float3{};
    Var<unsigned> first = ~0u, count = 0u, reflections = 0u, topology = 0u;
    Var<bool> active = false;
    Var<float> width = 0.f, spread = 0.f;
    void begin(Float3 p, Float3 n, Float3 e, Float3 d, Float cone_width, Float cone_spread);
    void scatter(const GeometryResources &, UInt instance, Bool reflect);
};

struct Progress {
    Var<unsigned> key = 0u, resume = 0u, low = 0u, high = 0u;
    Var<runes::float3> prefix = runes::float3{};
    Var<bool> pending = false, worker = false;
    Var<unsigned> stride = 0u, slot = 0u;
    void advance(UInt n) {
        const UInt before = low;
        low += n;
        $if(low < before) { high += 1u; };
    }
};

struct Receiver {
    Float3 position, normal, error;
    UInt medium;
    const Hit *hit;
    Float width, spread;
};
struct Estimate {
    Var<runes::float3> direction = runes::float3{}, radiance = runes::float3{};
};

Estimate connect(const PathEnvironment &, SampleContext &, const Receiver &, UInt bounce, Var<unsigned> &invalid);
Bool owns(const PathEnvironment &, SampleContext &, const History &, const Hit &, Float3 endpoint, UInt bounce);
} // namespace manifold
} // namespace sowilo::path_tracing
