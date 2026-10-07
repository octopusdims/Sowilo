#pragma once
#include "core/dsl_math.hpp"
#include <runes/raytracing/hit.hpp>
#include <runes/raytracing/ray.hpp>

namespace sowilo::gpu {
// Ray queries return immutable snapshots. Traversal/retry owners explicitly
// store the chosen hit or updated ray, rather than rebinding a value handle.
struct HitState {
    Var<bool> hit{false};
    Var<float> t{0.f};
    Var<std::uint32_t> instance_index{0u}, primitive_index{0u};
    Var<runes::float2> barycentrics{runes::float2{}};
    HitState() = default;
    HitState(const Hit &v)
        : hit(v.hit), t(v.t), instance_index(v.instance_index), primitive_index(v.primitive_index),
          barycentrics(v.barycentrics) {}
    HitState(Bool h, F distance, U instance, U primitive, V2 bary)
        : hit(h), t(distance), instance_index(instance), primitive_index(primitive), barycentrics(bary) {}
    Hit load() const {
        return {hit.load(), t.load(), instance_index.load(), primitive_index.load(), barycentrics.load()};
    }
    void store(const Hit &v) {
        hit.store(v.hit);
        t.store(v.t);
        instance_index.store(v.instance_index);
        primitive_index.store(v.primitive_index);
        barycentrics.store(v.barycentrics);
    }
    void store(const HitState &v) { store(v.load()); }
};
struct RayState {
    Var<runes::float3> origin, direction;
    Var<float> t_min, t_max;
    RayState(const Ray &v) : origin(v.origin), direction(v.direction), t_min(v.t_min), t_max(v.t_max) {}
    RayState(V3 o, V3 d, F lo, F hi) : origin(o), direction(d), t_min(lo), t_max(hi) {}
    Ray load() const { return {origin.load(), direction.load(), t_min.load(), t_max.load()}; }
    void store(const Ray &v) {
        origin.store(v.origin);
        direction.store(v.direction);
        t_min.store(v.t_min);
        t_max.store(v.t_max);
    }
    void store(const RayState &v) { store(v.load()); }
};
} // namespace sowilo::gpu
