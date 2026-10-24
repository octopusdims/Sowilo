#pragma once
#include <runes/dsl/var.hpp>
#include <runes/raytracing/hit.hpp>
#include <runes/raytracing/ray.hpp>

namespace sowilo::dsl {
// Mutable query state; immutable Ray/Hit values retain snapshot semantics.
using HitState = runes::Var<runes::raytracing::HitData>;
using RayState = runes::Var<runes::raytracing::RayData>;
} // namespace sowilo::dsl
