#include "field/field.hpp"
#include <cmath>
#include <map>
#include <stdexcept>
#include <type_traits>

namespace sowilo {
namespace {
Vec3 replicate(float v) { return {v, v, v}; }
void scalar(const VolumeFieldRef &f) {
    if (!f || f->type != VolumeFieldType::Scalar) throw std::invalid_argument("volume field input must be scalar");
}
void finite_value(float value) {
    if (!std::isfinite(value)) throw std::invalid_argument("volume field values must be finite");
}
VolumeFieldRef finish(VolumeField value) {
    auto result = std::make_shared<const VolumeField>(std::move(value));
    validate_volume_field(result);
    return result;
}
template <class Point> void validate_points(const std::vector<Point> &points) {
    if (points.size() < 2 || points.size() > volume_field_node_limit)
        throw std::invalid_argument("volume field ramp needs 2..64 points");
    for (std::size_t i = 0; i < points.size(); ++i) {
        finite_value(points[i].position);
        if (i && !(points[i].position > points[i - 1].position))
            throw std::invalid_argument("volume field ramp positions must increase strictly");
        if constexpr (std::is_same_v<Point, ScalarRampPoint>)
            finite_value(points[i].value);
        else if (!finite(points[i].value))
            throw std::invalid_argument("volume field color ramp must be finite");
    }
}
template <class Point> Vec3 ramp_value(const std::vector<Point> &points, float x) {
    auto value = [](const Point &point) {
        if constexpr (std::is_same_v<Point, ScalarRampPoint>)
            return replicate(point.value);
        else
            return point.value;
    };
    if (x <= points.front().position) return value(points.front());
    if (x >= points.back().position) return value(points.back());
    for (std::size_t i = 1; i < points.size(); ++i)
        if (x <= points[i].position) {
            const auto &a = points[i - 1], &b = points[i];
            const double t = (double(x) - a.position) / (double(b.position) - a.position);
            const Vec3 av = value(a), bv = value(b);
            return {float((1. - t) * av[0] + t * bv[0]), float((1. - t) * av[1] + t * bv[1]),
                    float((1. - t) * av[2] + t * bv[2])};
        }
    return value(points.back());
}
struct FieldRange {
    Vec3 lower{}, upper{};
};
template <class Point> FieldRange ramp_bounds(const VolumeField &input, const std::vector<Point> &points) {
    const float low = input.lower[0], high = input.upper[0];
    const Vec3 first = ramp_value(points, low), last = ramp_value(points, high);
    FieldRange result{min(first, last), max(first, last)};
    for (const auto &point : points)
        if (point.position >= low && point.position <= high) {
            const Vec3 v = ramp_value(points, point.position);
            result.lower = min(result.lower, v);
            result.upper = max(result.upper, v);
        }
    return result;
}
FieldRange remap_bounds(const VolumeField &input, float scale, float offset) {
    // The device may use separate multiply/add instructions. Require finite
    // intermediate products instead of assuming fused contraction saves them.
    const float product_a = float(double(input.lower[0]) * scale);
    const float product_b = float(double(input.upper[0]) * scale);
    finite_value(product_a);
    finite_value(product_b);
    const float a = product_a + offset, b = product_b + offset;
    finite_value(a);
    finite_value(b);
    return {replicate(std::min(a, b)), replicate(std::max(a, b))};
}
enum class FieldVisit : unsigned { Entered, Finished };
} // namespace

unsigned validate_volume_field(const VolumeFieldRef &field) {
    if (!field) throw std::invalid_argument("volume field is null");
    std::map<const VolumeField *, FieldVisit> visits;
    auto visit = [&](auto &self, const VolumeFieldRef &node) -> void {
        if (!node) throw std::invalid_argument("volume field has a null input");
        const auto [it, inserted] = visits.emplace(node.get(), FieldVisit::Entered);
        if (!inserted) {
            if (it->second == FieldVisit::Entered) throw std::invalid_argument("volume field graph contains a cycle");
            return;
        }
        if (visits.size() > volume_field_node_limit) throw std::invalid_argument("volume field graph exceeds 64 nodes");
        if (node->type != VolumeFieldType::Scalar && node->type != VolumeFieldType::Color)
            throw std::invalid_argument("unknown volume field value type");
        if (!finite(node->lower) || !finite(node->upper) || node->lower[0] > node->upper[0] ||
            node->lower[1] > node->upper[1] || node->lower[2] > node->upper[2])
            throw std::invalid_argument("volume field range must be finite and ordered");
        if (node->type == VolumeFieldType::Scalar &&
            (node->lower[0] != node->lower[1] || node->lower[0] != node->lower[2] || node->upper[0] != node->upper[1] ||
             node->upper[0] != node->upper[2]))
            throw std::invalid_argument("scalar volume field range must be scalar");
        FieldRange expected;
        unsigned input_count = 0;
        switch (node->op) {
        case VolumeFieldOp::Constant:
            if (!finite(node->value)) throw std::invalid_argument("constant volume field must be finite");
            if (node->type == VolumeFieldType::Scalar &&
                (node->value[0] != node->value[1] || node->value[0] != node->value[2]))
                throw std::invalid_argument("constant scalar volume field must have a scalar value");
            expected.lower = expected.upper = node->value;
            break;
        case VolumeFieldOp::Grid:
            if (!node->binding.asset || node->type != VolumeFieldType::Scalar)
                throw std::invalid_argument("grid volume field requires a scalar asset");
            (void)inverse_affine(node->binding.field_to_material);
            if (!std::isfinite(node->binding.asset->background) ||
                node->binding.asset->background < node->binding.asset->range_min ||
                node->binding.asset->background > node->binding.asset->range_max)
                throw std::invalid_argument("volume field asset background lies outside its range");
            expected.lower = replicate(node->binding.asset->range_min);
            expected.upper = replicate(node->binding.asset->range_max);
            break;
        case VolumeFieldOp::Remap:
            scalar(node->inputs[0]);
            finite_value(node->scale);
            finite_value(node->offset);
            if (node->type != VolumeFieldType::Scalar) throw std::invalid_argument("remap result must be scalar");
            self(self, node->inputs[0]);
            expected = remap_bounds(*node->inputs[0], node->scale, node->offset);
            input_count = 1;
            break;
        case VolumeFieldOp::ScalarRamp:
            scalar(node->inputs[0]);
            validate_points(node->scalar_points);
            if (node->type != VolumeFieldType::Scalar) throw std::invalid_argument("scalar ramp result must be scalar");
            self(self, node->inputs[0]);
            expected = ramp_bounds(*node->inputs[0], node->scalar_points);
            input_count = 1;
            break;
        case VolumeFieldOp::ColorRamp:
            scalar(node->inputs[0]);
            validate_points(node->color_points);
            if (node->type != VolumeFieldType::Color) throw std::invalid_argument("color ramp result must be RGB");
            self(self, node->inputs[0]);
            expected = ramp_bounds(*node->inputs[0], node->color_points);
            input_count = 1;
            break;
        case VolumeFieldOp::Rgb:
            if (node->type != VolumeFieldType::Color) throw std::invalid_argument("RGB compose result must be RGB");
            for (const auto &input : node->inputs) {
                scalar(input);
                self(self, input);
            }
            expected.lower = {node->inputs[0]->lower[0], node->inputs[1]->lower[0], node->inputs[2]->lower[0]};
            expected.upper = {node->inputs[0]->upper[0], node->inputs[1]->upper[0], node->inputs[2]->upper[0]};
            input_count = 3;
            break;
        default:
            throw std::invalid_argument("unknown volume field operation");
        }
        for (unsigned i = input_count; i < node->inputs.size(); ++i)
            if (node->inputs[i]) throw std::invalid_argument("volume field operation has extra inputs");
        if ((!node->scalar_points.empty() && node->op != VolumeFieldOp::ScalarRamp) ||
            (!node->color_points.empty() && node->op != VolumeFieldOp::ColorRamp))
            throw std::invalid_argument("volume field operation has unrelated ramp points");
        if (node->lower != expected.lower || node->upper != expected.upper)
            throw std::invalid_argument("volume field range metadata disagrees with its operation");
        it->second = FieldVisit::Finished;
    };
    visit(visit, field);
    return unsigned(visits.size());
}
VolumeFieldRef field_constant(float v) {
    finite_value(v);
    VolumeField result;
    result.value = result.lower = result.upper = replicate(v);
    return finish(std::move(result));
}
VolumeFieldRef field_constant(Vec3 v) {
    if (!finite(v)) throw std::invalid_argument("constant RGB volume field must be finite");
    VolumeField result;
    result.type = VolumeFieldType::Color;
    result.value = result.lower = result.upper = v;
    return finish(std::move(result));
}
VolumeFieldRef field_grid(FieldBinding binding) {
    if (!binding.asset) throw std::invalid_argument("volume field grid asset is null");
    (void)inverse_affine(binding.field_to_material);
    VolumeField result;
    result.op = VolumeFieldOp::Grid;
    result.lower = replicate(binding.asset->range_min);
    result.upper = replicate(binding.asset->range_max);
    result.binding = std::move(binding);
    return finish(std::move(result));
}
VolumeFieldRef field_remap(VolumeFieldRef input, float scale, float offset) {
    scalar(input);
    finite_value(scale);
    finite_value(offset);
    VolumeField result;
    result.op = VolumeFieldOp::Remap;
    result.inputs[0] = std::move(input);
    result.scale = scale;
    result.offset = offset;
    const auto bounds = remap_bounds(*result.inputs[0], scale, offset);
    result.lower = bounds.lower;
    result.upper = bounds.upper;
    return finish(std::move(result));
}
VolumeFieldRef field_scalar_ramp(VolumeFieldRef input, std::vector<ScalarRampPoint> points) {
    scalar(input);
    validate_points(points);
    VolumeField result;
    result.op = VolumeFieldOp::ScalarRamp;
    result.inputs[0] = std::move(input);
    const auto bounds = ramp_bounds(*result.inputs[0], points);
    result.lower = bounds.lower;
    result.upper = bounds.upper;
    result.scalar_points = std::move(points);
    return finish(std::move(result));
}
VolumeFieldRef field_color_ramp(VolumeFieldRef input, std::vector<ColorRampPoint> points) {
    scalar(input);
    validate_points(points);
    VolumeField result;
    result.op = VolumeFieldOp::ColorRamp;
    result.type = VolumeFieldType::Color;
    result.inputs[0] = std::move(input);
    const auto bounds = ramp_bounds(*result.inputs[0], points);
    result.lower = bounds.lower;
    result.upper = bounds.upper;
    result.color_points = std::move(points);
    return finish(std::move(result));
}
VolumeFieldRef field_rgb(VolumeFieldRef r, VolumeFieldRef g, VolumeFieldRef b) {
    scalar(r);
    scalar(g);
    scalar(b);
    VolumeField result;
    result.op = VolumeFieldOp::Rgb;
    result.type = VolumeFieldType::Color;
    result.lower = {r->lower[0], g->lower[0], b->lower[0]};
    result.upper = {r->upper[0], g->upper[0], b->upper[0]};
    result.inputs = {std::move(r), std::move(g), std::move(b)};
    return finish(std::move(result));
}
} // namespace sowilo
