#pragma once
#include "field/field.hpp"
#include "assets/vdb/nano_reader.hpp"
#include "core/runes.hpp"
#include <map>
#include <limits>
#include <type_traits>
#include <vector>

namespace sowilo {
struct PreparedVolumeField {
    struct Node {
        VolumeFieldRef source;
        std::array<unsigned, 3> inputs{};
        Mat4 material_to_index = runes::identity_matrix<4>();
        runes::Buffer<std::uint32_t> data;
        std::uint32_t root_byte{};
    };
    std::vector<Node> nodes; // Topological order; shared inputs are evaluated once.
    Mat4 query_to_material = runes::identity_matrix<4>();
};
struct ReferenceField {
    VolumeFieldType type = VolumeFieldType::Scalar;
    Vec3 lower{}, upper{};
    bool constant = true;
    Vec3 constant_value{};
    std::shared_ptr<const PreparedVolumeField> expression;
};
class FieldUploadCache {
    const runes::Device &device;
    std::map<const FieldAsset *, runes::Buffer<std::uint32_t>> assets;
    std::map<const VolumeField *, std::shared_ptr<const PreparedVolumeField>> fields;
    friend ReferenceField upload_field(const VolumeFieldRef &, FieldUploadCache &);

  public:
    std::uint64_t bytes{};
    explicit FieldUploadCache(const runes::Device &device) : device(device) {}
    runes::Buffer<std::uint32_t> asset_buffer(const FieldAsset &);
    void register_asset(const FieldAsset &, runes::Buffer<std::uint32_t>);
};
ReferenceField upload_field(const VolumeFieldRef &, FieldUploadCache &);
// Select an absolute query -> material frame. Compose all original transforms
// in FP64 before storing a device matrix, retaining subvoxel placement offsets
// near large translations. This shares every immutable device buffer.
ReferenceField bind_field(const ReferenceField &, const Mat4 &query_to_material);
} // namespace sowilo

namespace sowilo::dsl::volume {
inline Float3 field_transformed(const Mat4 &m, V3 p) {
    auto row = [&](unsigned r) {
        return extract<0>(p) * m(r, 0) + extract<1>(p) * m(r, 1) + extract<2>(p) * m(r, 2) + m(r, 3);
    };
    return make_float3(row(0), row(1), row(2));
}
inline Float3 field_clamp(V3 value, Vec3 lower, Vec3 upper) {
    return make_float3(clamp(extract<0>(value), lower[0], upper[0]), clamp(extract<1>(value), lower[1], upper[1]),
                       clamp(extract<2>(value), lower[2], upper[2]));
}
template <class Point> inline Float3 field_ramp(F input, const std::vector<Point> &points) {
    auto value = [](const Point &point) {
        if constexpr (std::is_same_v<Point, ScalarRampPoint>)
            return Vec3{point.value, point.value, point.value};
        else
            return point.value;
    };
    Var<runes::float3> result{(value(points.front()))};
    for (std::size_t i = 1; i < points.size(); ++i) {
        const auto &a = points[i - 1], &b = points[i];
        if_((input > a.position) & (input < b.position), [&] {
            // Halving avoids overflow for spans crossing almost all FP32 values.
            const double width = double(b.position) - a.position;
            Var<float> t = 0.f;
            if (width <= std::numeric_limits<float>::max())
                t.store((input - a.position) / float(width));
            else
                t.store((input * .5f - a.position * .5f) / float(width * .5));
            t.store(clamp(t.load(), 0.f, 1.f));
            result.store(scale(Float3{(value(a))}, 1.f - t.load()) +
                         scale(Float3{(value(b))}, t.load()));
        });
        if_(input >= b.position, [&] { result.store((value(b))); });
    }
    return result.load();
}

// Material-local coordinates by default, or the query frame selected by
// bind_field(). Region/field/grid transforms are kept
// explicit, and attribute backgrounds remain valid outside their active voxels.
inline Float3 field_value(const ReferenceField &field, V3 material_point) {
    if (field.constant) return Float3{(field.constant_value)};
    if (!field.expression || field.expression->nodes.empty())
        throw std::invalid_argument("reference volume field has no prepared expression");
    std::vector<Float3> values;
    values.reserve(field.expression->nodes.size());
    for (const auto &node : field.expression->nodes) {
        const auto &source = *node.source;
        Var<runes::float3> value{(source.lower)};
        if (!source.constant()) {
            switch (source.op) {
            case VolumeFieldOp::Constant:
                value.store((source.value));
                break;
            case VolumeFieldOp::Grid: {
                NanoAccessor reader(node.data, node.root_byte);
                const auto index = field_transformed(node.material_to_index, material_point);
                value.store((Vec3{source.binding.asset->background, source.binding.asset->background,
                                          source.binding.asset->background}));
                // Attributes have global background, while NanoVDB coordinates
                // are signed 32-bit. Never cast an out-of-domain/overflowed point.
                const auto safe = finite3(index) & (extract<0>(index) >= -2147483648.f) &
                                  (extract<1>(index) >= -2147483648.f) & (extract<2>(index) >= -2147483648.f) &
                                  (extract<0>(index) < 2147483648.f) & (extract<1>(index) < 2147483648.f) &
                                  (extract<2>(index) < 2147483648.f);
                if_(safe, [&] { value.store(splat(reader.trilinear(index))); });
                break;
            }
            case VolumeFieldOp::Remap:
                value.store(splat(extract<0>(values[node.inputs[0]]) * source.scale + source.offset));
                break;
            case VolumeFieldOp::ScalarRamp:
                value.store(field_ramp(extract<0>(values[node.inputs[0]]), source.scalar_points));
                break;
            case VolumeFieldOp::ColorRamp:
                value.store(field_ramp(extract<0>(values[node.inputs[0]]), source.color_points));
                break;
            case VolumeFieldOp::Rgb:
                value.store(make_float3(extract<0>(values[node.inputs[0]]), extract<0>(values[node.inputs[1]]),
                                        extract<0>(values[node.inputs[2]])));
                break;
            }
        }
        values.emplace_back(field_clamp(value.load(), source.lower, source.upper));
    }
    return values.back();
}
inline Float field_scalar(const ReferenceField &field, V3 material_point) {
    if (field.type != VolumeFieldType::Scalar) throw std::invalid_argument("reference volume field is not scalar");
    return Float{extract<0>(field_value(field, material_point))};
}
} // namespace sowilo::dsl::volume
