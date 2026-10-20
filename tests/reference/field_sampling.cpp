#include "reference/field_sampling.hpp"

namespace sowilo {
namespace {
using DoubleMatrix = std::array<double, 16>;
DoubleMatrix double_matrix(const Mat4 &matrix) {
    DoubleMatrix result;
    for (unsigned i = 0; i < result.size(); ++i) result[i] = matrix(i/4,i%4);
    return result;
}
DoubleMatrix inverse_double(const Mat4 &matrix) {
    // Validate the affine input with the public convention, then retain the
    // inverse in double instead of rounding away its translation prematurely.
    (void)inverse_affine(matrix);
    const double a = matrix(0, 0), b = matrix(0, 1), c = matrix(0, 2);
    const double d = matrix(1, 0), e = matrix(1, 1), f = matrix(1, 2);
    const double g = matrix(2, 0), h = matrix(2, 1), i = matrix(2, 2);
    const double determinant = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g);
    DoubleMatrix result{(e * i - f * h) / determinant,
                        (c * h - b * i) / determinant,
                        (b * f - c * e) / determinant,
                        0,
                        (f * g - d * i) / determinant,
                        (a * i - c * g) / determinant,
                        (c * d - a * f) / determinant,
                        0,
                        (d * h - e * g) / determinant,
                        (b * g - a * h) / determinant,
                        (a * e - b * d) / determinant,
                        0,
                        0,
                        0,
                        0,
                        1};
    for (unsigned row = 0; row < 3; ++row)
        for (unsigned column = 0; column < 3; ++column)
            result[row * 4 + 3] -= result[row * 4 + column] * matrix(column, 3);
    return result;
}
DoubleMatrix multiply_double(const DoubleMatrix &a, const DoubleMatrix &b) {
    DoubleMatrix result{};
    for (unsigned row = 0; row < 4; ++row)
        for (unsigned column = 0; column < 4; ++column)
            for (unsigned inner = 0; inner < 4; ++inner)
                result[row * 4 + column] += a[row * 4 + inner] * b[inner * 4 + column];
    return result;
}
Mat4 field_transform(const FieldBinding &binding, const Mat4 &query_to_material) {
    // Do not reuse a device-ready inverse*placement: that intermediate FP32
    // translation can lose tiny field offsets before the query frame cancels it.
    const auto matrix = multiply_double(
        multiply_double(inverse_double(binding.asset->index_to_object), inverse_double(binding.field_to_material)),
        double_matrix(query_to_material));
    Mat4 result = runes::identity_matrix<4>();
    for (unsigned i = 0; i < matrix.size(); ++i) result(i/4,i%4) = float(matrix[i]);
    (void)inverse_affine(result);
    return result;
}
} // namespace
runes::Buffer<std::uint32_t> FieldUploadCache::asset_buffer(const FieldAsset &asset) {
    if (const auto it = assets.find(&asset); it != assets.end()) return it->second;
    if (asset.nano.words.empty()) throw std::invalid_argument("volume field asset has no serialized grid");
    auto buffer = check_runes(device.create_buffer<std::uint32_t>(asset.nano.words));
    assets.emplace(&asset, buffer);
    bytes += asset.nano.words.size() * sizeof(std::uint32_t);
    return buffer;
}
void FieldUploadCache::register_asset(const FieldAsset &asset, runes::Buffer<std::uint32_t> buffer) {
    if (buffer.empty()) throw std::invalid_argument("cannot register an empty volume field buffer");
    const auto [it, inserted] = assets.try_emplace(&asset, std::move(buffer));
    if (inserted) bytes += asset.nano.words.size() * sizeof(std::uint32_t);
}
ReferenceField upload_field(const VolumeFieldRef &field, FieldUploadCache &cache) {
    validate_volume_field(field);
    ReferenceField result;
    result.type = field->type;
    result.lower = field->lower;
    result.upper = field->upper;
    result.constant = field->constant();
    result.constant_value = field->constant_value();
    if (result.constant) return result;
    if (const auto it = cache.fields.find(field.get()); it != cache.fields.end()) {
        result.expression = it->second;
        return result;
    }
    {
        auto prepared = std::make_shared<PreparedVolumeField>();
        std::map<const VolumeField *, unsigned> indices;
        auto add = [&](auto &self, const VolumeFieldRef &source) -> unsigned {
            if (const auto found = indices.find(source.get()); found != indices.end()) return found->second;
            PreparedVolumeField::Node node;
            node.source = source;
            if (!source->constant()) {
                for (unsigned i = 0; i < source->inputs.size(); ++i)
                    if (source->inputs[i]) node.inputs[i] = self(self, source->inputs[i]);
                if (source->op == VolumeFieldOp::Grid) {
                    const auto &asset = *source->binding.asset;
                    node.material_to_index = field_transform(source->binding, runes::identity_matrix<4>());
                    node.data = cache.asset_buffer(asset);
                    node.root_byte = asset.nano.root_byte;
                }
            }
            const auto index = unsigned(prepared->nodes.size());
            prepared->nodes.push_back(std::move(node));
            indices.emplace(source.get(), index);
            return index;
        };
        add(add, field);
        result.expression = std::move(prepared);
        cache.fields.emplace(field.get(), result.expression);
    }
    return result;
}
ReferenceField bind_field(const ReferenceField &field, const Mat4 &query_to_material) {
    (void)inverse_affine(query_to_material);
    if (field.constant) return field;
    if (!field.expression) throw std::invalid_argument("reference volume field has no prepared expression");
    if (query_to_material.columns == field.expression->query_to_material.columns) return field;
    ReferenceField result = field;
    auto rebound = std::make_shared<PreparedVolumeField>(*field.expression);
    for (auto &node : rebound->nodes)
        if (node.source->op == VolumeFieldOp::Grid && !node.source->constant()) {
            node.material_to_index = field_transform(node.source->binding, query_to_material);
        }
    rebound->query_to_material = query_to_material;
    result.expression = std::move(rebound);
    return result;
}
} // namespace sowilo
