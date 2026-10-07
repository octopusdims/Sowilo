#include "volume/volume_arena.hpp"
#include "volume/density_grid.hpp"
#include "volume/region.hpp"
#include "volume/blackbody.hpp"
#include "volume/residual_control.hpp"
#include "volume/emitter_distribution.hpp"
#include "volume/region_plan.hpp"
#include <bit>
#include <limits>
#include <map>
#include <tuple>

namespace sowilo {
namespace {
using namespace volume_table;
using DMatrix = std::array<double, 16>;
using FieldKey = std::pair<const VolumeField *, std::array<float, 16>>;
using MaterialKey = std::pair<const MediumMaterial *, std::array<float, 16>>;
using CellKey = std::tuple<const DensityGrid *, const MediumMaterial *, std::array<float, 4>, double>;
std::uint32_t index(std::size_t size) {
    if (size >= invalid) throw std::invalid_argument("volume table exceeds 32-bit index capacity");
    return std::uint32_t(size);
}
runes::float4 row(Vec3 v, float w = 0.f) { return {v.x, v.y, v.z, w}; }
Vec3 midpoint(Vec3 a, Vec3 b) {
    return {float((double(a.x) + b.x) * .5), float((double(a.y) + b.y) * .5), float((double(a.z) + b.z) * .5)};
}
bool nonnegative(Vec3 v) { return finite(v) && v.x >= 0.f && v.y >= 0.f && v.z >= 0.f; }
bool positive(Vec3 v) { return std::max({v.x, v.y, v.z}) > 0.f; }
DMatrix double_matrix(const Mat4 &m) {
    DMatrix result;
    for (unsigned i = 0; i < 16; ++i) result[i] = m.values[i];
    return result;
}
DMatrix inverse_double(const Mat4 &m) {
    (void)inverse_affine(m);
    const double a = m(0, 0), b = m(0, 1), c = m(0, 2), d = m(1, 0), e = m(1, 1), f = m(1, 2), g = m(2, 0), h = m(2, 1),
                 i = m(2, 2);
    const double determinant = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g);
    DMatrix result{(e * i - f * h) / determinant,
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
    for (unsigned r = 0; r < 3; ++r)
        for (unsigned c0 = 0; c0 < 3; ++c0) result[r * 4 + 3] -= result[r * 4 + c0] * m(c0, 3);
    return result;
}
DMatrix multiply(const DMatrix &a, const DMatrix &b) {
    DMatrix result{};
    for (unsigned r = 0; r < 4; ++r)
        for (unsigned c = 0; c < 4; ++c)
            for (unsigned k = 0; k < 4; ++k) result[r * 4 + c] += a[r * 4 + k] * b[k * 4 + c];
    return result;
}
Mat4 rounded(const DMatrix &m) {
    Mat4 result;
    for (unsigned i = 0; i < 16; ++i) result.values[i] = float(m[i]);
    (void)inverse_affine(result);
    return result;
}
Mat4 field_matrix(const FieldBinding &b, const Mat4 &query) {
    return rounded(multiply(multiply(inverse_double(b.asset->index_to_object), inverse_double(b.field_to_material)),
                            double_matrix(query)));
}
float upper(double x) {
    if (x == 0.) return 0.f;
    const auto v = std::nextafter(float(x * (1. + 32. * std::numeric_limits<float>::epsilon())), INFINITY);
    if (!std::isfinite(v) || x < 0.) throw std::invalid_argument("volume table extinction bound exceeds FP32 headroom");
    return std::max(v, std::numeric_limits<float>::min());
}
float lower(double x) {
    return x <= 0. ? 0.f
                   : std::max(0.f, std::nextafter(float(x * (1. - 32. * std::numeric_limits<float>::epsilon())), 0.f));
}
VolumeBounds world_bounds(const DMatrix &local_to_world, VolumeBounds local) {
    std::array<double, 3> lo{INFINITY, INFINITY, INFINITY}, hi{-INFINITY, -INFINITY, -INFINITY};
    std::array<double, 3> magnitude{};
    for (unsigned c = 0; c < 8; ++c) {
        const auto p = volume_corner(local, c);
        for (unsigned r = 0; r < 3; ++r) {
            const double v = local_to_world[r * 4] * p.x + local_to_world[r * 4 + 1] * p.y +
                             local_to_world[r * 4 + 2] * p.z + local_to_world[r * 4 + 3];
            const double terms = std::abs(local_to_world[r * 4] * p.x) + std::abs(local_to_world[r * 4 + 1] * p.y) +
                                 std::abs(local_to_world[r * 4 + 2] * p.z) + std::abs(local_to_world[r * 4 + 3]);
            magnitude[r] = std::max(magnitude[r], terms);
            lo[r] = std::min(lo[r], v);
            hi[r] = std::max(hi[r], v);
        }
    }
    VolumeBounds result;
    float *l[]{&result.min.x, &result.min.y, &result.min.z}, *h[]{&result.max.x, &result.max.y, &result.max.z};
    for (unsigned r = 0; r < 3; ++r) {
        // Local dot/cancellation is performed in FP32. A world corner rounded
        // by one ULP alone is insufficient around translated thin instances.
        // Include an affine-operation envelope before endpoint rounding. Using
        // absolute terms also covers cancellation in rotated/sheared corners.
        const auto margin = 8. * std::numeric_limits<float>::epsilon() * magnitude[r];
        const double largest = std::numeric_limits<float>::max();
        if (!std::isfinite(lo[r]) || !std::isfinite(hi[r]) || lo[r] < -largest || hi[r] > largest)
            throw std::invalid_argument("volume world bounds exceed FP32");
        const auto a = std::nextafter(float(std::clamp(lo[r] - margin, -largest, largest)), -INFINITY);
        const auto b = std::nextafter(float(std::clamp(hi[r] + margin, -largest, largest)), INFINITY);
        *l[r] = std::isfinite(a) ? a : -std::numeric_limits<float>::max();
        *h[r] = std::isfinite(b) ? b : std::numeric_limits<float>::max();
    }
    if (!finite(result.min) || !finite(result.max)) throw std::invalid_argument("volume world bounds exceed FP32");
    return result;
}
std::pair<float, float> ray_error(const Mat4 &world_to_local) {
    const auto local_to_world = inverse_double(world_to_local);
    double inverse_norm = 0., linear_norm = 0., translation_norm = 0.;
    for (unsigned r = 0; r < 3; ++r) {
        double inverse_row = 0., linear_row = 0.;
        for (unsigned c = 0; c < 3; ++c) {
            inverse_row += std::abs(local_to_world[r * 4 + c]);
            linear_row += std::abs(double(world_to_local(r, c)));
        }
        inverse_norm = std::max(inverse_norm, inverse_row);
        linear_norm = std::max(linear_norm, linear_row);
        translation_norm = std::max(translation_norm, std::abs(double(world_to_local(r, 3))));
    }
    // The error of the two affine/vector dot products and local origin+d*t
    // is bounded before applying |A^-1|. Include absolute FP32 flush error,
    // then round both coefficients upwards for native buffer evaluation.
    const double gamma = 32. * std::numeric_limits<float>::epsilon();
    const double k = gamma * inverse_norm * linear_norm;
    const double bias =
        gamma * inverse_norm * translation_norm + 32. * std::numeric_limits<float>::min() * inverse_norm;
    auto ceiling = [](double x) {
        return std::max(std::numeric_limits<float>::min(), std::nextafter(float(x), INFINITY));
    };
    const auto a = ceiling(k), b = ceiling(bias);
    if (!std::isfinite(a) || !std::isfinite(b))
        return {0.f, std::numeric_limits<float>::max()}; // Uncullable numerical enclosure.
    return {a, b};
}
double diameter(const Mat4 &local_to_world, VolumeBounds bounds) {
    const double extent[]{double(bounds.max.x) - bounds.min.x, double(bounds.max.y) - bounds.min.y,
                          double(bounds.max.z) - bounds.min.z};
    double result = 0.;
    for (unsigned c = 0; c < 8; ++c) {
        double length2 = 0.;
        for (unsigned r = 0; r < 3; ++r) {
            double v = 0.;
            for (unsigned a = 0; a < 3; ++a) v += local_to_world(r, a) * extent[a] * ((c & (1u << a)) ? 1. : -1.);
            length2 += v * v;
        }
        result = std::max(result, std::sqrt(length2));
    }
    return result;
}
double source_proposal_extent(const Mat4 &local_to_world, VolumeBounds bounds) {
    // Keep the legacy source proposal independent of the control diameter.
    // Sum transformed axis lengths, evaluating in FP64 to avoid FP32 overflow.
    const double extent[]{double(bounds.max.x) - bounds.min.x, double(bounds.max.y) - bounds.min.y,
                          double(bounds.max.z) - bounds.min.z};
    double result = 0.;
    for (unsigned axis = 0; axis < 3; ++axis)
        result +=
            std::hypot(double(local_to_world(0, axis)) * extent[axis], double(local_to_world(1, axis)) * extent[axis],
                       double(local_to_world(2, axis)) * extent[axis]);
    return result;
}
void validate_medium(const Medium &m) {
    if (!nonnegative(m.sigma_a) || !nonnegative(m.sigma_s) || !nonnegative(m.emission) || !finite_extinction(m) ||
        !valid_phase_asymmetry(m.g) || !std::isfinite(m.density_scale) || m.density_scale < 0.f ||
        !std::isfinite(m.temperature_scale) || m.temperature_scale < 0.f || !std::isfinite(m.temperature_offset) ||
        !std::isfinite(m.emission_scale) || m.emission_scale < 0.f)
        throw std::invalid_argument("volume arena medium has invalid coefficients or scales");
    if (m.kind == MediumKind::Grid && !m.grid)
        throw std::invalid_argument("volume arena grid medium has no density asset");
    if (m.grid && double(m.grid->maximum()) * m.density_scale >
                      double(std::numeric_limits<float>::max()) / (1. + 32. * std::numeric_limits<float>::epsilon()))
        throw std::invalid_argument("scaled volume density exceeds FP32 headroom");
    if (m.temperature_grid)
        validate_temperature_range(m.temperature_grid->maximum(), m.temperature_offset, m.temperature_scale);
    if (!m.material) return;
    const auto &v = *m.material;
    validate_volume_field(v.albedo);
    validate_volume_field(v.anisotropy);
    if (v.extinction_field) validate_volume_field(v.extinction_field);
    if (!nonnegative(material_extinction_lower(v)) || !nonnegative(material_extinction_upper(v)) ||
        (v.extinction_field && v.extinction_field->type != VolumeFieldType::Color) ||
        v.albedo->type != VolumeFieldType::Color || !nonnegative(v.albedo->lower) || v.albedo->upper.x > 1.f ||
        v.albedo->upper.y > 1.f || v.albedo->upper.z > 1.f || v.anisotropy->type != VolumeFieldType::Scalar ||
        !valid_phase_asymmetry(v.anisotropy->lower.x) || !valid_phase_asymmetry(v.anisotropy->upper.x))
        throw std::invalid_argument("volume arena material has invalid parameter ranges");
    if (v.phase) validate_phase_descriptor(*v.phase);
}

class Packer {
    HostVolumeTables out;
    VolumeControlSettings settings;
    std::vector<runes::uint4> region_rows, material_rows, asset_rows, field_rows, emitter_rows;
    std::map<const FieldAsset *, std::uint32_t> assets;
    std::map<FieldKey, std::uint32_t> fields;
    std::map<std::array<std::uint32_t, 4>, std::uint32_t> constants;
    std::map<MaterialKey, std::uint32_t> materials;
    std::map<const DensityGrid *, DensityHierarchy> hierarchies;
    std::map<CellKey, std::pair<std::uint32_t, std::uint32_t>> cells;
    std::vector<std::pair<std::uint32_t, VolumeEmissionProposal>> proposals;
    double total_bound{};
    bool blackbody{};
    unsigned add_matrix(const Mat4 &m) {
        const auto base = index(out.values.size());
        for (unsigned r = 0; r < 3; ++r) out.values.push_back({m(r, 0), m(r, 1), m(r, 2), m(r, 3)});
        return base;
    }
    std::uint32_t add_asset(const FieldAsset &asset, const DensityGrid *density = nullptr) {
        if (const auto found = assets.find(&asset); found != assets.end()) {
            if (density) {
                const auto values = asset_rows[found->second][3];
                out.values[values + 1] = row(density->bounds().min);
                out.values[values + 2] = row(density->bounds().max);
            }
            return found->second;
        }
        if (asset.nano.words.empty() || asset.nano.root_byte % 4 ||
            asset.nano.root_byte >= asset.nano.words.size() * 4ull)
            throw std::invalid_argument("volume arena asset has invalid NanoVDB storage");
        if (!std::isfinite(asset.background) || !std::isfinite(asset.range_min) || !std::isfinite(asset.range_max) ||
            asset.range_min > asset.range_max || asset.background < asset.range_min ||
            asset.background > asset.range_max)
            throw std::invalid_argument("volume arena asset has invalid verified range");
        while (out.words.size() % 8) out.words.push_back(0);
        const std::uint64_t base = out.words.size() * 4ull;
        if (base + asset.nano.words.size() * 4ull >= std::uint64_t(invalid))
            throw std::invalid_argument("volume NanoVDB arena exceeds portable 32-bit byte addressing");
        const auto id = index(asset_rows.size()), value = index(out.values.size());
        out.words.insert(out.words.end(), asset.nano.words.begin(), asset.nano.words.end());
        asset_rows.push_back({std::uint32_t(base), asset.nano.root_byte, index(asset.nano.words.size()), value});
        out.values.push_back({asset.background, asset.range_min, asset.range_max, 0});
        out.values.push_back(row(density ? density->bounds().min : Vec3{}));
        out.values.push_back(row(density ? density->bounds().max : Vec3{}));
        assets.emplace(&asset, id);
        out.asset_bytes += asset.nano.words.size() * 4ull;
        return id;
    }
    std::uint32_t add_field(const VolumeFieldRef &field, const Mat4 &frame) {
        validate_volume_field(field);
        const FieldKey key{field.get(), frame.values};
        if (field->constant()) {
            const auto v = field->constant_value();
            const std::array bits{unsigned(field->type), std::bit_cast<unsigned>(v.x), std::bit_cast<unsigned>(v.y),
                                  std::bit_cast<unsigned>(v.z)};
            if (const auto found = constants.find(bits); found != constants.end()) return found->second;
            const auto id = index(field_rows.size()), value = index(out.values.size());
            out.values.push_back(row(v));
            out.values.push_back(row(v));
            field_rows.push_back({0, 0, value, (field->type == VolumeFieldType::Scalar ? Scalar : 0u) | Constant});
            constants.emplace(bits, id);
            out.field_bytes += sizeof(runes::uint4) + 2 * sizeof(runes::float4);
            return id;
        }
        if (const auto found = fields.find(key); found != fields.end()) return found->second;
        std::vector<VolumeFieldRef> ordered;
        std::map<const VolumeField *, unsigned> nodes;
        auto order = [&](auto &self, const VolumeFieldRef &f) -> unsigned {
            if (const auto found = nodes.find(f.get()); found != nodes.end()) return found->second;
            if (!f->constant())
                for (const auto &input : f->inputs)
                    if (input) self(self, input);
            const auto id = index(ordered.size());
            ordered.push_back(f);
            nodes.emplace(f.get(), id);
            return id;
        };
        order(order, field);
        const auto begin = index(out.meta.size());
        out.meta.resize(out.meta.size() + ordered.size() * field_node_meta_stride);
        for (unsigned i = 0; i < ordered.size(); ++i) {
            const auto &f = *ordered[i];
            const auto value = index(out.values.size());
            out.values.push_back(row(f.lower));
            out.values.push_back(row(f.upper));
            out.values.push_back(f.op == VolumeFieldOp::Remap && !f.constant() ? runes::float4{f.scale, f.offset, 0, 0}
                                                                               : row(f.constant_value()));
            const auto matrix = f.op == VolumeFieldOp::Grid && !f.constant() ? field_matrix(f.binding, frame) : Mat4{};
            add_matrix(matrix);
            std::uint32_t asset = invalid, ramp = 0, count = 0;
            if (f.op == VolumeFieldOp::Grid && !f.constant()) asset = add_asset(*f.binding.asset);
            if (!f.constant() && (f.op == VolumeFieldOp::ScalarRamp || f.op == VolumeFieldOp::ColorRamp)) {
                ramp = index(out.values.size());
                for (const auto &p : f.scalar_points) out.values.push_back({p.position, p.value, p.value, p.value});
                for (const auto &p : f.color_points)
                    out.values.push_back({p.position, p.value.x, p.value.y, p.value.z});
                count = index(out.values.size()) - ramp;
            }
            std::array<unsigned, 3> input{};
            if (!f.constant())
                for (unsigned j = 0; j < 3; ++j)
                    if (f.inputs[j]) input[j] = nodes.at(f.inputs[j].get());
            out.meta[begin + i * 2] = {unsigned(f.constant() ? VolumeFieldOp::Constant : f.op), input[0], input[1],
                                       input[2]};
            out.meta[begin + i * 2 + 1] = {value, asset, ramp, count};
        }
        const auto id = index(field_rows.size()), value = index(out.values.size());
        out.values.push_back(row(field->lower));
        out.values.push_back(row(field->upper));
        field_rows.push_back(
            {begin, index(ordered.size()), value, field->type == VolumeFieldType::Scalar ? Scalar : 0u});
        fields.emplace(key, id);
        std::uint64_t ramp_rows = 0;
        for (const auto &node : ordered)
            if (!node->constant()) ramp_rows += node->scalar_points.size() + node->color_points.size();
        out.field_bytes += sizeof(runes::uint4) + ordered.size() * 2 * sizeof(runes::uint4) +
                           (ordered.size() * field_node_value_stride + 2 + ramp_rows) * sizeof(runes::float4);
        return id;
    }
    std::uint32_t add_material(const MediumMaterial &material, const Mat4 &frame) {
        const MaterialKey key{&material, frame.values};
        if (const auto found = materials.find(key); found != materials.end()) return found->second;
        const auto extinction =
            material.extinction_field ? material.extinction_field : field_constant(material.extinction);
        const auto e = add_field(extinction, frame), a = add_field(material.albedo, frame);
        MediumPhase phase;
        if (material.phase)
            phase = *material.phase;
        else
            phase.g1 = material.anisotropy;
        validate_phase_descriptor(phase);
        const auto g1 = add_field(phase.g1, frame),
                   g2 = phase.kind == PhaseKind::DualHg ? add_field(phase.g2, frame) : invalid;
        const auto weight = add_field(phase.kind == PhaseKind::DualHg ? phase.weight : field_constant(1.f), frame);
        const auto id = index(material_rows.size() / material_meta_stride), value = index(out.values.size());
        material_rows.push_back({e, a, g1, g2});
        material_rows.push_back({weight, unsigned(phase.kind), 0, value});
        const auto lo = material_extinction_lower(material), hi = material_extinction_upper(material);
        out.values.push_back(row(lo));
        out.values.push_back(row(hi));
        out.values.push_back(row(midpoint(lo, hi)));
        materials.emplace(key, id);
        return id;
    }
    const DensityHierarchy &hierarchy(const DensityGrid &grid) {
        auto [found, inserted] = hierarchies.try_emplace(&grid);
        if (inserted)
            found->second = settings.resolution || settings.kind != VolumeControlKind::Constant ||
                                    settings.grid != VolumeControlGrid::Bounds
                                ? rebuild_density_hierarchy(grid.nano, settings)
                                : grid.hierarchy;
        return found->second;
    }
    std::pair<std::uint32_t, std::uint32_t> add_cells(const Medium &m, const VolumeRegionPlan &v, double size) {
        const auto st = volume_extinction(v);
        const CellKey key{m.grid.get(), m.material.get(), {st.x, st.y, st.z, v.density_scale}, size};
        if (const auto found = cells.find(key); found != cells.end()) return found->second;
        const auto &tree = hierarchy(*m.grid);
        const auto begin = index(out.meta.size()), count = index(tree.majorants.size());
        out.meta.resize(out.meta.size() + count);
        std::vector<bool> visited(count);
        auto visit = [&](auto &self, unsigned id, double diagonal) -> void {
            if (visited[id]) throw std::invalid_argument("volume arena density hierarchy reuses a child node");
            visited[id] = true;
            const auto &n = tree.majorants[id];
            if (!std::isfinite(n.minimum) || !std::isfinite(n.maximum) || !std::isfinite(n.average) ||
                n.minimum < 0.f || n.average < n.minimum || n.average > n.maximum ||
                (n.children && (n.children <= id || std::uint64_t(n.children) + 8 > count)))
                throw std::invalid_argument("volume arena density hierarchy is invalid");
            const auto lo = v.material ? v.extinction_lower : st, hi = st,
                       proxy = v.material ? v.extinction_average : st;
            const float l[]{lo.x, lo.y, lo.z}, h[]{hi.x, hi.y, hi.z}, p[]{proxy.x, proxy.y, proxy.z};
            std::array<runes::float4, cell_value_stride> values{};
            values[0][3] = n.maximum;
            values[1][3] = n.minimum;
            values[2][3] = n.average;
            const bool trilinear = !tree.controls.empty();
            for (unsigned c = 0; c < 3; ++c) {
                const auto low = v.extinction_varying ? lower(double(n.minimum) * v.density_scale * l[c])
                                                      : h[c] * (n.minimum * v.density_scale);
                const auto high = v.extinction_varying ? upper(double(n.maximum) * v.density_scale * h[c])
                                                       : h[c] * (n.maximum * v.density_scale);
                const auto mean = v.extinction_varying
                                      ? std::clamp(float(double(n.average) * v.density_scale * p[c]), low, high)
                                      : h[c] * (n.average * v.density_scale);
                values[0][c] = high;
                values[1][c] = low;
                values[2][c] = mean;
                const double coefficient = double(h[c]) * v.density_scale;
                values[3][c] =
                    float(v.extinction_varying ? residual_control(low, mean, high, diagonal)
                                               : residual_control(n.minimum * coefficient, n.average * coefficient,
                                                                  n.maximum * coefficient, diagonal));
                if (trilinear) {
                    const auto &control = tree.controls.at(id);
                    const auto [a, b] = std::minmax_element(control.corners.begin(), control.corners.end());
                    const double cl = double(*a) * v.density_scale * p[c], ch = double(*b) * v.density_scale * p[c];
                    const auto error = 64. * std::numeric_limits<float>::epsilon() *
                                       std::max({double(high), std::abs(cl), std::abs(ch)});
                    values[4][c] = v.extinction_varying ? std::nextafter(float(low - ch - error), -INFINITY)
                                                        : h[c] * (control.residual_minimum * v.density_scale);
                    values[5][c] = v.extinction_varying ? std::nextafter(float(high - cl + error), INFINITY)
                                                        : h[c] * (control.residual_maximum * v.density_scale);
                    for (unsigned j = 0; j < 4; ++j) {
                        values[6][j] = control.corners[j];
                        values[7][j] = control.corners[j + 4];
                    }
                } else {
                    values[4][c] = low - values[3][c];
                    values[5][c] = high - values[3][c];
                }
            }
            const auto value = index(out.values.size());
            out.values.insert(out.values.end(), values.begin(), values.end());
            out.meta[begin + id] = {n.children, value, trilinear ? 1u : 0u, 0};
            if (n.children)
                for (unsigned c = 0; c < 8; ++c) self(self, n.children + c, diagonal * .5);
        };
        if (count) visit(visit, 0, size);
        if (std::find(visited.begin(), visited.end(), false) != visited.end())
            throw std::invalid_argument("volume arena density hierarchy contains unreachable nodes");
        const std::pair packed{begin, count};
        cells.emplace(key, packed);
        out.cell_bytes += count * (sizeof(runes::uint4) + cell_value_stride * sizeof(runes::float4));
        return packed;
    }
    void add_region(const Volume &region, const Medium &m) {
        if (m.kind == MediumKind::Vacuum) return;
        validate_medium(m);
        const auto st = m.material ? material_extinction_upper(*m.material) : m.sigma_a + m.sigma_s;
        const auto al = m.material ? m.material->albedo->lower : Vec3{};
        const bool absorption =
            m.material ? ((st.x > 0.f && al.x < 1.f) || (st.y > 0.f && al.y < 1.f) || (st.z > 0.f && al.z < 1.f))
                       : positive(m.sigma_a);
        const bool thermal = m.temperature_grid && m.emission_scale > 0.f && absorption;
        const bool emissive = positive(m.emission) || thermal;
        if (!positive(st) && !emissive) return;
        if (!has_volume_density(m)) return;
        VolumeRegionPlan v;
        v.world_to_local = inverse_affine(region.object_to_world);
        v.local_to_material = Mat4{};
        v.grid = m.kind == MediumKind::Grid;
        v.material = bool(m.material);
        v.unbounded = region.boundary_medium && !v.grid;
        v.medium_id = region.boundary_medium ? region.medium_index + 1u : 0u;
        v.bounds = volume_local_bounds(region, m);
        v.sigma_a = m.sigma_a;
        v.sigma_s = m.sigma_s;
        v.sigma_t = st;
        v.g = m.g;
        v.emission = m.emission;
        v.emissive = emissive;
        v.thermal = thermal;
        v.density_scale = v.grid ? m.density_scale : 1.f;
        if (v.grid) {
            v.world_to_local =
                rounded(multiply(inverse_double(m.grid->index_to_object), inverse_double(region.object_to_world)));
            v.local_to_material = m.grid->index_to_object;
            v.control_bounds = hierarchy(*m.grid).bounds;
        }
        if (m.material) {
            v.extinction_lower = material_extinction_lower(*m.material);
            v.extinction_average = midpoint(v.extinction_lower, st);
            v.extinction_varying = material_extinction_varying(*m.material);
            v.scattering_varying = v.extinction_varying || !m.material->albedo->constant();
            v.albedo.lower = m.material->albedo->lower;
            v.albedo.upper = m.material->albedo->upper;
        }
        if (!v.unbounded && (!finite(v.bounds.min) || !finite(v.bounds.max) || v.bounds.max.x <= v.bounds.min.x ||
                             v.bounds.max.y <= v.bounds.min.y || v.bounds.max.z <= v.bounds.min.z))
            throw std::invalid_argument("volume arena region bounds require finite bounds with positive extent");
        const auto local_to_world = inverse_affine(v.world_to_local);
        const auto world = world_bounds(inverse_double(v.world_to_local), v.bounds);
        const auto [ray_k, ray_bias] = ray_error(v.world_to_local);
        const auto density = v.grid ? add_asset(*m.grid, m.grid.get()) : invalid;
        const auto material = m.material ? add_material(*m.material, v.local_to_material) : invalid;
        std::uint32_t temperature = invalid;
        if (thermal) {
            temperature = add_asset(*m.temperature_grid, m.temperature_grid.get());
            v.local_to_temperature = rounded(
                multiply(inverse_double(m.temperature_grid->index_to_object), double_matrix(v.local_to_material)));
            v.temperature_scale = m.temperature_scale;
            v.temperature_offset = m.temperature_offset;
            v.emission_scale = m.emission_scale;
            v.temperature_varying = !m.temperature_grid->empty();
            v.temperature_bounds = m.temperature_grid->bounds();
            v.emission_varying = v.temperature_varying || v.scattering_varying;
            blackbody = true;
        }
        std::pair<std::uint32_t, std::uint32_t> cell{0, 0};
        if (v.grid)
            cell = add_cells(m, v, diameter(local_to_world, v.control_bounds));
        else {
            const auto cellbase = index(out.meta.size()), cellvalue = index(out.values.size());
            const auto lo = v.material ? v.extinction_lower : st, mean = v.material ? v.extinction_average : st;
            std::array<runes::float4, cell_value_stride> values{};
            values[0] = row(st, 1.f);
            values[1] = row(lo, 1.f);
            values[2] = row(mean, 1.f);
            const float l[]{lo.x, lo.y, lo.z}, h[]{st.x, st.y, st.z}, a[]{mean.x, mean.y, mean.z};
            const double size = v.unbounded ? 1. : diameter(local_to_world, v.bounds);
            for (unsigned c = 0; c < 3; ++c) {
                const auto control = float(residual_control(l[c], a[c], h[c], size));
                values[3][c] = control;
                const auto error = 64. * std::numeric_limits<float>::epsilon() * h[c];
                values[4][c] = std::nextafter(float(double(l[c]) - control - error), -INFINITY);
                values[5][c] = std::nextafter(float(double(h[c]) - control + error), INFINITY);
            }
            out.values.insert(out.values.end(), values.begin(), values.end());
            out.meta.push_back({0, cellvalue, 0, 0});
            cell = {cellbase, 1};
            out.cell_bytes += sizeof(runes::uint4) + cell_value_stride * sizeof(runes::float4);
        }
        double bound = maximum_extinction(m) * (v.grid ? double(m.grid->maximum()) * m.density_scale : 1.);
        if (v.grid && emissive) {
            const auto d = source_proposal_extent(local_to_world, v.bounds);
            v.emission_sampling_rate = float(4. / d);
            if (!(v.emission_sampling_rate >= std::numeric_limits<float>::min()) ||
                !std::isfinite(v.emission_sampling_rate))
                throw std::invalid_argument("volume arena emission rate exceeds FP32");
            bound = std::max(bound, double(v.emission_sampling_rate));
        }
        total_bound += bound;
        if (!(total_bound < std::numeric_limits<float>::max() / 4.))
            throw std::invalid_argument("volume arena majorant sum exceeds FP32");
        const auto id = index(out.regions.size()), value = index(out.values.size());
        add_matrix(v.world_to_local);
        out.values.push_back(row(v.bounds.min, v.density_scale));
        out.values.push_back(row(v.bounds.max, v.emission_sampling_rate));
        add_matrix(local_to_world);
        out.values.push_back(row(v.control_bounds.min));
        out.values.push_back(row(v.control_bounds.max));
        out.values.push_back(row(v.sigma_a));
        out.values.push_back(row(v.sigma_s));
        out.values.push_back(row(v.emission, v.g));
        add_matrix(v.local_to_temperature);
        out.values.push_back({v.temperature_scale, v.temperature_offset, v.emission_scale, 0});
        out.values.push_back(row(world.min));
        out.values.push_back(row(world.max));
        std::uint32_t flags =
            (v.grid ? Grid : 0u) | (v.material ? Material : 0u) | (v.unbounded ? Unbounded : 0u) |
            (emissive ? Emissive : 0u) | (thermal ? Thermal : 0u) | (v.extinction_varying ? ExtinctionVarying : 0u) |
            (v.scattering_varying ? ScatteringVarying : 0u) | (v.emission_varying ? EmissionVarying : 0u) |
            (v.temperature_varying ? TemperatureVarying : 0u) |
            (v.grid && !hierarchy(*m.grid).controls.empty() ? TrilinearControl : 0u) |
            (volume_has_scattering(v) ? ScatteringSupport : 0u);
        region_rows.push_back({flags, v.medium_id, material, density});
        region_rows.push_back({cell.first, cell.second, value, temperature});
        region_rows.push_back({invalid, 0, 0, 0});
        out.regions.push_back({world, v.medium_id, v.unbounded, id, ray_k, ray_bias});
        if (emissive) proposals.emplace_back(id, make_volume_emission_proposal(v, m));
    }
    void add_emitters() {
        double total = 0.;
        for (const auto &[id, p] : proposals)
            if (!p.mass.empty()) total += p.mass[0];
        if (!std::isfinite(total)) throw std::invalid_argument("volume arena emitter mass exceeds FP64");
        if (!(total > 0.)) return;
        double cumulative = 0.;
        float previous = 0.f;
        for (const auto &[id, p] : proposals) {
            if (p.mass.empty() || !(p.mass[0] > 0.)) continue;
            const float begin = previous;
            cumulative += p.mass[0];
            const float end = std::min(float(cumulative / total), 1.f);
            previous = end;
            if (!(end > begin)) continue;
            std::vector<runes::float4> nodes(1);
            auto visit = [&](auto &self, unsigned source, unsigned output, float lo, float hi,
                             double fraction) -> void {
                nodes[output] = {lo, hi, float((double(hi) - lo) / fraction), 0};
                const auto child = p.topology[source].children;
                if (child && hi > lo) {
                    const auto first = index(nodes.size());
                    nodes.resize(nodes.size() + 8);
                    nodes[output][3] = std::bit_cast<float>(first);
                    double sum = 0.;
                    float edge = lo;
                    for (unsigned c = 0; c < 8; ++c) {
                        sum += p.mass[child + c];
                        const auto next =
                            c == 7 ? hi
                                   : std::clamp(float(double(lo) + (double(hi) - lo) * sum / p.mass[source]), edge, hi);
                        self(self, child + c, first + c, edge, next, fraction / 8.);
                        edge = next;
                    }
                }
            };
            visit(visit, 0, 0, begin, end, 1.);
            const auto nodebase = index(out.values.size());
            out.values.insert(out.values.end(), nodes.begin(), nodes.end());
            const auto value = index(out.values.size());
            add_matrix(p.unit_to_world);
            const auto world_to_unit = inverse_affine(p.unit_to_world);
            add_matrix(world_to_unit);
            // Determinant in double keeps emitter scaling independent of a
            // potentially overflowing FP32 product of transform axes.
            const auto &m = p.unit_to_world;
            const double d = double(m(0, 0)) * (double(m(1, 1)) * m(2, 2) - double(m(1, 2)) * m(2, 1)) -
                             double(m(0, 1)) * (double(m(1, 0)) * m(2, 2) - double(m(1, 2)) * m(2, 0)) +
                             double(m(0, 2)) * (double(m(1, 0)) * m(2, 1) - double(m(1, 1)) * m(2, 0));
            out.values.push_back({begin, end, float(std::cbrt(std::abs(d))), 0});
            const auto emitter = index(emitter_rows.size());
            emitter_rows.push_back({nodebase, index(nodes.size()), value, id});
            const auto [ray_k, ray_bias] = ray_error(world_to_unit);
            out.emitter_regions.push_back({world_bounds(inverse_double(world_to_unit), {{0, 0, 0}, {1, 1, 1}}), 0u,
                                           false, emitter, ray_k, ray_bias});
            region_rows[id * region_meta_stride + 2][0] = emitter;
            out.emitter_bytes += nodes.size() * sizeof(runes::float4) + emitter_value_stride * sizeof(runes::float4) +
                                 sizeof(runes::uint4);
        }
    }

  public:
    explicit Packer(VolumeControlSettings control) : settings(control) { out.meta.resize(header_rows); }
    HostVolumeTables pack(std::span<const Medium> media, std::span<const Volume> regions) {
        for (const auto &r : regions) {
            if (r.medium_index >= media.size()) throw std::invalid_argument("volume arena medium index out of range");
            const auto &m = media[r.medium_index];
            Medium transport = m;
            if (m.emission_grid) transport.emission = {};
            add_region(r, transport);
            if (m.emission_grid) {
                Medium source = m;
                source.kind = MediumKind::Grid;
                source.grid = m.emission_grid;
                source.sigma_a = {};
                source.sigma_s = {};
                source.material.reset();
                source.density_scale = 1.f;
                source.temperature_grid.reset();
                source.emission_grid.reset();
                add_region(r, source);
            }
        }
        add_emitters();
        const auto rb = index(out.meta.size());
        out.meta.insert(out.meta.end(), region_rows.begin(), region_rows.end());
        const auto mb = index(out.meta.size());
        out.meta.insert(out.meta.end(), material_rows.begin(), material_rows.end());
        const auto ab = index(out.meta.size());
        out.meta.insert(out.meta.end(), asset_rows.begin(), asset_rows.end());
        const auto fb = index(out.meta.size());
        out.meta.insert(out.meta.end(), field_rows.begin(), field_rows.end());
        const auto eb = index(out.meta.size());
        out.meta.insert(out.meta.end(), emitter_rows.begin(), emitter_rows.end());
        std::uint32_t bb = invalid;
        if (blackbody) {
            bb = index(out.values.size());
            for (unsigned i = 0; i <= 8192; ++i)
                out.values.push_back(row(blackbody_rgb(maximum_blackbody_temperature * i / 8192.)));
        }
        out.meta[0] = {rb, index(region_rows.size() / region_meta_stride), mb,
                       index(material_rows.size() / material_meta_stride)};
        out.meta[1] = {ab, index(asset_rows.size()), fb, index(field_rows.size())};
        out.meta[2] = {eb, index(emitter_rows.size()), bb, 0};
        if (out.words.empty()) out.words.push_back(0);
        if (out.values.empty()) out.values.push_back({});
        return std::move(out);
    }
};
} // namespace

HostVolumeTables pack_volume_tables(std::span<const Medium> media, std::span<const Volume> regions,
                                    VolumeControlSettings control) {
    return Packer(control).pack(media, regions);
}

void validate_volume_tables(const HostVolumeTables &t) {
    using namespace volume_table;
    if (t.meta.size() < header_rows || t.values.empty() || t.words.empty() ||
        t.words.size() * 4ull >= std::uint64_t(invalid))
        throw std::invalid_argument("volume tables have invalid header/storage");
    auto meta_span = [&](unsigned base, std::uint64_t count) {
        if (std::uint64_t(base) + count > t.meta.size()) throw std::invalid_argument("volume meta range out of bounds");
    };
    auto value_span = [&](unsigned base, std::uint64_t count) {
        if (std::uint64_t(base) + count > t.values.size())
            throw std::invalid_argument("volume value range out of bounds");
    };
    const auto &h0 = t.meta[0], &h1 = t.meta[1], &h2 = t.meta[2];
    meta_span(h0[0], std::uint64_t(h0[1]) * region_meta_stride);
    meta_span(h0[2], std::uint64_t(h0[3]) * material_meta_stride);
    meta_span(h1[0], h1[1]);
    meta_span(h1[2], h1[3]);
    meta_span(h2[0], h2[1]);
    for (const auto &v : t.values)
        for (unsigned c = 0; c < 4; ++c)
            if (!std::isfinite(v[c])) throw std::invalid_argument("volume table contains nonfinite value");
    for (unsigned i = 0; i < h1[1]; ++i) {
        const auto &a = t.meta[h1[0] + i];
        value_span(a[3], 3);
        if (a[0] % 32 || a[1] % 4 || std::uint64_t(a[0]) + std::uint64_t(a[2]) * 4 > t.words.size() * 4ull ||
            a[1] >= std::uint64_t(a[2]) * 4)
            throw std::invalid_argument("volume asset byte range invalid");
        const auto &v = t.values[a[3]];
        if (v[1] > v[2] || v[0] < v[1] || v[0] > v[2])
            throw std::invalid_argument("volume asset verified range invalid");
    }
    for (unsigned i = 0; i < h1[3]; ++i) {
        const auto &f = t.meta[h1[2] + i];
        value_span(f[2], 2);
        if ((f[3] & ~(Scalar | Constant)) || f[1] > volume_field_node_limit || (!(f[3] & Constant) && f[1] == 0) ||
            ((f[3] & Constant) && f[1] != 0))
            throw std::invalid_argument("volume field exceeds private node capacity");
        for (unsigned c = 0; c < 3; ++c)
            if (t.values[f[2]][c] > t.values[f[2] + 1][c] ||
                ((f[3] & Constant) && t.values[f[2]][c] != t.values[f[2] + 1][c]))
                throw std::invalid_argument("volume field verified range invalid");
        meta_span(f[0], std::uint64_t(f[1]) * field_node_meta_stride);
        for (unsigned j = 0; j < f[1]; ++j) {
            const auto &a = t.meta[f[0] + j * 2], &b = t.meta[f[0] + j * 2 + 1];
            value_span(b[0], field_node_value_stride);
            for (unsigned c = 0; c < 3; ++c)
                if (t.values[b[0]][c] > t.values[b[0] + 1][c])
                    throw std::invalid_argument("volume field node range invalid");
            if (a[0] > unsigned(VolumeFieldOp::Rgb)) throw std::invalid_argument("volume field has unknown opcode");
            const auto op = VolumeFieldOp(a[0]);
            if (op == VolumeFieldOp::Grid && b[1] >= h1[1])
                throw std::invalid_argument("volume field asset index invalid");
            if ((op == VolumeFieldOp::Remap || op == VolumeFieldOp::ScalarRamp || op == VolumeFieldOp::ColorRamp ||
                 op == VolumeFieldOp::Rgb) &&
                a[1] >= j)
                throw std::invalid_argument("volume field input is not topologically ordered");
            if (op == VolumeFieldOp::Rgb && (a[2] >= j || a[3] >= j))
                throw std::invalid_argument("volume RGB input index invalid");
            if (op == VolumeFieldOp::ScalarRamp || op == VolumeFieldOp::ColorRamp) {
                if (b[3] < 2 || b[3] > volume_field_node_limit)
                    throw std::invalid_argument("volume ramp count invalid");
                value_span(b[2], b[3]);
                for (unsigned k = 1; k < b[3]; ++k)
                    if (!(t.values[b[2] + k][0] > t.values[b[2] + k - 1][0]))
                        throw std::invalid_argument("volume ramp positions invalid");
            }
        }
    }
    for (unsigned i = 0; i < h0[3]; ++i) {
        const auto &a = t.meta[h0[2] + i * 2], &b = t.meta[h0[2] + i * 2 + 1];
        value_span(b[3], material_value_stride);
        if (a[0] >= h1[3] || a[1] >= h1[3] || a[2] >= h1[3] || b[0] >= h1[3] || b[1] > unsigned(PhaseKind::Rayleigh) ||
            (b[1] == unsigned(PhaseKind::DualHg) && a[3] >= h1[3]))
            throw std::invalid_argument("volume material field reference invalid");
    }
    if (t.regions.size() != h0[1]) throw std::invalid_argument("volume BVH metadata count differs from region table");
    for (unsigned i = 0; i < h0[1]; ++i) {
        const auto &a = t.meta[h0[0] + i * 3], &b = t.meta[h0[0] + i * 3 + 1], &c = t.meta[h0[0] + i * 3 + 2];
        value_span(b[2], region_value_stride);
        meta_span(b[0], b[1]);
        if (!b[1]) throw std::invalid_argument("volume region lacks a tracking control cell");
        if (((a[0] & Grid) && a[3] >= h1[1]) || ((a[0] & Material) && a[2] >= h0[3]) ||
            ((a[0] & Thermal) && b[3] >= h1[1]) || (c[0] != invalid && c[0] >= h2[1]))
            throw std::invalid_argument("volume region reference invalid");
        for (unsigned j = 0; j < b[1]; ++j) {
            const auto &cell = t.meta[b[0] + j];
            value_span(cell[1], cell_value_stride);
            if (cell[0] && (std::uint64_t(cell[0]) + 8 > b[1] || cell[0] <= j))
                throw std::invalid_argument("volume cell children invalid");
            for (unsigned channel = 0; channel < 3; ++channel) {
                const auto base = cell[1];
                const auto hi = t.values[base][channel], lo = t.values[base + 1][channel],
                           mean = t.values[base + 2][channel], control = t.values[base + 3][channel];
                if (lo < 0.f || mean < lo || mean > hi || control < lo || control > hi ||
                    t.values[base + 4][channel] > t.values[base + 5][channel])
                    throw std::invalid_argument("volume cell coefficient/control bounds invalid");
            }
        }
        if (t.regions[i].id != i || t.regions[i].medium_id != a[1] || t.regions[i].unbounded != bool(a[0] & Unbounded))
            throw std::invalid_argument("volume BVH region metadata differs from table");
    }
    for (unsigned i = 0; i < h2[1]; ++i) {
        const auto &e = t.meta[h2[0] + i];
        value_span(e[0], e[1]);
        value_span(e[2], emitter_value_stride);
        if (!e[1] || e[3] >= h0[1]) throw std::invalid_argument("volume emitter reference invalid");
        for (unsigned j = 0; j < e[1]; ++j) {
            const auto &n = t.values[e[0] + j];
            const auto child = std::bit_cast<unsigned>(n[3]);
            if (n[0] < 0.f || n[1] < n[0] || n[1] > 1.f || n[2] < 0.f ||
                (child && (std::uint64_t(child) + 8 > e[1] || child <= j)))
                throw std::invalid_argument("volume emitter node invalid");
        }
    }
    if (t.emitter_regions.size() != h2[1])
        throw std::invalid_argument("volume emitter BVH metadata count differs from table");
    for (unsigned i = 0; i < t.emitter_regions.size(); ++i)
        if (t.emitter_regions[i].id != i || t.emitter_regions[i].medium_id || t.emitter_regions[i].unbounded)
            throw std::invalid_argument("volume emitter BVH metadata is not a dense finite proposal set");
    if (h2[2] != invalid) value_span(h2[2], 8193);
}
GpuVolumeTables upload_volume_tables(const runes::Device &device, const HostVolumeTables &tables) {
    validate_volume_tables(tables);
    VolumeRecordingCapabilities recording;
    recording.region_flags = 0u;
    recording.field_opcode_mask = 0u;
    recording.nonconstant_fields = false;
    recording.nonconstant_material_fields.fill(false);
    recording.dual_hg = false;
    recording.rayleigh = false;
    recording.max_field_nodes = 0u;
    const auto &regions = tables.meta[0], &fields = tables.meta[1];
    recording.region_count = regions[1];
    recording.may_overflow_region_cache = regions[1] > 64u;
    recording.may_have_positive_heterogeneous_extinction = false;
    constexpr unsigned known_region_flags = volume_table::Grid | volume_table::Material | volume_table::Unbounded |
                                            volume_table::Emissive | volume_table::Thermal |
                                            volume_table::ExtinctionVarying | volume_table::ScatteringVarying |
                                            volume_table::EmissionVarying | volume_table::TemperatureVarying |
                                            volume_table::TrilinearControl | volume_table::ScatteringSupport;
    for (unsigned i = 0; i < regions[1]; ++i) {
        const auto region = regions[0] + i * volume_table::region_meta_stride;
        const auto flags = tables.meta[region][0];
        recording.region_flags |= flags;
        // Unknown flags cannot certify the absence of heterogeneous extinction.
        if (flags & ~known_region_flags) recording.may_have_positive_heterogeneous_extinction = true;
        if (flags & (volume_table::Grid | volume_table::ExtinctionVarying)) {
            const auto &cells = tables.meta[region + 1u];
            for (unsigned j = 0; j < cells[1]; ++j) {
                const auto &upper = tables.values[tables.meta[cells[0] + j][1]];
                // Validation established finite nonnegative upper bounds. Test
                // exact signed zero bits so even positive subnormals retain the
                // generic path, independently of host floating-point FTZ/DAZ.
                for (unsigned c = 0; c < 3; ++c)
                    if ((std::bit_cast<std::uint32_t>(upper[c]) & 0x7fffffffu) != 0u)
                        recording.may_have_positive_heterogeneous_extinction = true;
            }
        }
    }
    for (unsigned i = 0; i < fields[3]; ++i) {
        const auto &field = tables.meta[fields[2] + i];
        recording.nonconstant_fields |= (field[3] & volume_table::Constant) == 0u;
        recording.max_field_nodes = std::max(recording.max_field_nodes, field[1]);
        for (unsigned j = 0; j < field[1]; ++j)
            recording.field_opcode_mask |= 1u << tables.meta[field[0] + j * volume_table::field_node_meta_stride][0];
    }
    auto material_role = [&](volume_table::MaterialFieldRole role, unsigned field) {
        const auto &descriptor = tables.meta[fields[2] + field];
        recording.nonconstant_material_fields[static_cast<unsigned>(role)] |=
            (descriptor[3] & volume_table::Constant) == 0u;
    };
    for (unsigned i = 0; i < regions[3]; ++i) {
        const auto &a = tables.meta[regions[2] + i * volume_table::material_meta_stride];
        const auto &b = tables.meta[regions[2] + i * volume_table::material_meta_stride + 1u];
        recording.dual_hg |= b[1] == unsigned(PhaseKind::DualHg);
        recording.rayleigh |= b[1] == unsigned(PhaseKind::Rayleigh);
        material_role(volume_table::MaterialFieldRole::Extinction, a[0]);
        material_role(volume_table::MaterialFieldRole::Albedo, a[1]);
        material_role(volume_table::MaterialFieldRole::G1, a[2]);
        if (b[1] == unsigned(PhaseKind::DualHg)) material_role(volume_table::MaterialFieldRole::G2, a[3]);
        material_role(volume_table::MaterialFieldRole::Weight, b[0]);
    }
    return {check_gpu(device.create_buffer<std::uint32_t>(tables.words), "upload volume NanoVDB arena"),
            check_gpu(device.create_buffer<runes::uint4>(tables.meta), "upload volume index tables"),
            check_gpu(device.create_buffer<runes::float4>(tables.values), "upload volume value tables"), recording};
}
} // namespace sowilo
