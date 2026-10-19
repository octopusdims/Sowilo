#pragma once
#include "assets/field_asset.hpp"
#include <array>
#include <memory>
#include <vector>

namespace sowilo {
enum class VolumeFieldType { Scalar, Color };
enum class VolumeFieldOp { Constant, Grid, Remap, ScalarRamp, ColorRamp, Rgb };
struct FieldBinding {
    std::shared_ptr<const FieldAsset> asset;
    Mat4 field_to_material = runes::identity_matrix<4>();
};
struct ScalarRampPoint {
    float position{}, value{};
};
struct ColorRampPoint {
    float position{};
    Vec3 value{};
};
struct VolumeField;
using VolumeFieldRef = std::shared_ptr<const VolumeField>;

// Refs are immutable and factories validate a bounded, typed acyclic graph.
// Scalar results and bounds are replicated across RGB components.
struct VolumeField {
    VolumeFieldType type = VolumeFieldType::Scalar;
    VolumeFieldOp op = VolumeFieldOp::Constant;
    Vec3 lower{}, upper{}, value{};
    FieldBinding binding;
    std::array<VolumeFieldRef, 3> inputs;
    float scale = 1.f, offset{};
    std::vector<ScalarRampPoint> scalar_points;
    std::vector<ColorRampPoint> color_points;
    bool constant() const { return lower == upper; }
    Vec3 constant_value() const { return lower; }
};
inline constexpr unsigned volume_field_node_limit = 64;

VolumeFieldRef field_constant(float);
VolumeFieldRef field_constant(Vec3);
VolumeFieldRef field_grid(FieldBinding);
VolumeFieldRef field_remap(VolumeFieldRef, float scale, float offset);
VolumeFieldRef field_scalar_ramp(VolumeFieldRef, std::vector<ScalarRampPoint>);
VolumeFieldRef field_color_ramp(VolumeFieldRef, std::vector<ColorRampPoint>);
VolumeFieldRef field_rgb(VolumeFieldRef r, VolumeFieldRef g, VolumeFieldRef b);
// Also validates hand-built nodes before upload; returns unique reachable count.
unsigned validate_volume_field(const VolumeFieldRef &);

} // namespace sowilo
