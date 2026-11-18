#include "scene/volume_arena.hpp"
#include "medium/blackbody.hpp"
#include "medium/majorant_tree.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <map>
#include <stdexcept>
#include <utility>

namespace sowilo {
namespace {
using namespace volume_table;
bool finite_value(float x) { return std::isfinite(x); }
bool finite_value(runes::float3 x) { return finite(x); }
bool finite_value(const runes::float4x4 &m) {
    for (const auto &column : m.columns)
        for (float x : column.data)
            if (!std::isfinite(x)) return false;
    return true;
}
template <class... T> void finite_values(const T &...values) {
    if (!(finite_value(values) && ...)) throw std::invalid_argument("volume table contains nonfinite value");
}
template <class T> void span(const std::vector<T> &items, unsigned begin, std::uint64_t count) {
    if (std::uint64_t(begin) + count > items.size()) throw std::invalid_argument("volume record range out of bounds");
}
class TableValidator {
    const HostVolumeTables &tables;
    void validate_storage() const {
        if (tables.words.size() * 4ull >= std::uint64_t(invalid))
            throw std::invalid_argument("volume NanoVDB arena exceeds portable 32-bit byte addressing");
        for (auto size : {tables.assets.size(), tables.fields.size(), tables.instructions.size(), tables.ramps.size(),
                          tables.materials.size(), tables.cells.size(), tables.region_records.size(),
                          tables.emitters.size(), tables.emitter_nodes.size(), tables.blackbody.size(),
                          tables.spectral_coefficients.size(), tables.spectral_curves.size(), tables.spectral_diameters.size()})
            (void)index(size);
        for (const auto &a : tables.assets)
            finite_values(a.background, a.minimum, a.maximum, a.support_lower, a.support_upper);
        for (const auto &f : tables.fields) finite_values(f.lower, f.upper);
        for (const auto &n : tables.instructions) finite_values(n.lower, n.upper, n.parameters, n.to_index);
        for (const auto &p : tables.ramps) finite_values(p.position, p.value);
        for (const auto &m : tables.materials) finite_values(m.extinction_lower, m.extinction_upper, m.extinction_mean);
        for (const auto &c : tables.cells)
            finite_values(c.extinction_upper, c.extinction_lower, c.extinction_mean, c.residual_control,
                          c.density_upper, c.density_lower, c.density_mean);
        for (const auto &r : tables.region_records) {
            const auto &m = r.medium;
            finite_values(r.world_to_local, r.local_to_world, m.support_lower, m.support_upper, m.density_scale,
                          m.emission_sampling_rate, m.control_lower, m.control_upper, m.sigma_a, m.sigma_s, m.emission,
                          m.anisotropy, m.to_temperature, m.temperature_scale, m.temperature_offset, m.emission_scale);
        }
        for (const auto &e : tables.emitters)
            finite_values(e.unit_to_world, e.world_to_unit, e.cdf_lower, e.cdf_upper, e.volume_scale);
        for (const auto &n : tables.emitter_nodes) finite_values(n.cdf_lower, n.cdf_upper, n.unit_pdf);
        for (const auto &c : tables.blackbody) finite_values(c);
    }
    void validate_assets() const {
        for (const auto &a : tables.assets) {
            if (a.base_byte % 32 || a.root_byte % 4 ||
                std::uint64_t(a.base_byte) + std::uint64_t(a.word_count) * 4 > tables.words.size() * 4ull ||
                a.root_byte >= std::uint64_t(a.word_count) * 4)
                throw std::invalid_argument("volume asset byte range invalid");
            if (a.minimum > a.maximum || a.background < a.minimum || a.background > a.maximum)
                throw std::invalid_argument("volume asset verified range invalid");
        }
    }
    void validate_fields() const {
        for (const auto &f : tables.fields) {
            if ((f.flags & ~(Scalar | Constant)) || f.count > volume_field_node_limit ||
                (!(f.flags & Constant) && f.count == 0) || ((f.flags & Constant) && f.count != 0))
                throw std::invalid_argument("volume field exceeds private node capacity");
            for (unsigned c = 0; c < 3; ++c)
                if (f.lower[c] > f.upper[c] || ((f.flags & Constant) && f.lower[c] != f.upper[c]))
                    throw std::invalid_argument("volume field verified range invalid");
            span(tables.instructions, f.begin, f.count);
            for (unsigned j = 0; j < f.count; ++j) {
                const auto &n = tables.instructions[f.begin + j];
                for (unsigned c = 0; c < 3; ++c)
                    if (n.lower[c] > n.upper[c]) throw std::invalid_argument("volume field node range invalid");
                if (n.operation > unsigned(VolumeFieldOp::Rgb))
                    throw std::invalid_argument("volume field has unknown opcode");
                const auto op = VolumeFieldOp(n.operation);
                if (op == VolumeFieldOp::Grid && n.asset >= tables.assets.size())
                    throw std::invalid_argument("volume field asset index invalid");
                if ((op == VolumeFieldOp::Remap || op == VolumeFieldOp::ScalarRamp || op == VolumeFieldOp::ColorRamp ||
                     op == VolumeFieldOp::Rgb) &&
                    n.first >= j)
                    throw std::invalid_argument("volume field input is not topologically ordered");
                if (op == VolumeFieldOp::Rgb && (n.second >= j || n.third >= j))
                    throw std::invalid_argument("volume RGB input index invalid");
                if (op == VolumeFieldOp::ScalarRamp || op == VolumeFieldOp::ColorRamp) {
                    if (n.ramp_count < 2 || n.ramp_count > volume_field_node_limit)
                        throw std::invalid_argument("volume ramp count invalid");
                    span(tables.ramps, n.ramp_begin, n.ramp_count);
                    for (unsigned k = 1; k < n.ramp_count; ++k)
                        if (!(tables.ramps[n.ramp_begin + k].position > tables.ramps[n.ramp_begin + k - 1].position))
                            throw std::invalid_argument("volume ramp positions invalid");
                }
            }
        }
    }
    void validate_materials() const {
        for (const auto &m : tables.materials)
            if (m.extinction >= tables.fields.size() || m.albedo >= tables.fields.size() ||
                m.g1 >= tables.fields.size() || m.weight >= tables.fields.size() ||
                m.phase > unsigned(PhaseKind::Rayleigh) ||
                (m.phase == unsigned(PhaseKind::DualHg) && m.g2 >= tables.fields.size()))
                throw std::invalid_argument("volume material field reference invalid");
    }
    void validate_regions() const {
        if (tables.regions.size() != tables.region_records.size())
            throw std::invalid_argument("volume BVH metadata count differs from region table");
        for (unsigned i = 0; i < tables.region_records.size(); ++i) {
            const auto &r = tables.region_records[i];
            const auto &m = r.medium;
            span(tables.cells, m.cells, m.cell_count);
            if (!m.cell_count) throw std::invalid_argument("volume region lacks a tracking control cell");
            if (((m.flags & Grid) && m.density_asset >= tables.assets.size()) ||
                ((m.flags & Material) && m.material >= tables.materials.size()) ||
                ((m.flags & Thermal) && m.temperature_asset >= tables.assets.size()) ||
                (r.emitter != invalid && r.emitter >= tables.emitters.size()))
                throw std::invalid_argument("volume region reference invalid");
            for (unsigned j = 0; j < m.cell_count; ++j) {
                const auto &cell = tables.cells[m.cells + j];
                if (cell.density_lower < 0.f || cell.density_mean < cell.density_lower ||
                    cell.density_upper < cell.density_mean)
                    throw std::invalid_argument("volume cell density bounds invalid");
                if (cell.children &&
                    (std::uint64_t(cell.children) + octree_child_count > m.cell_count || cell.children <= j))
                    throw std::invalid_argument("volume cell children invalid");
                for (unsigned channel = 0; channel < 3; ++channel) {
                    const auto hi = cell.extinction_upper[channel], lo = cell.extinction_lower[channel],
                               mean = cell.extinction_mean[channel], control = cell.residual_control[channel];
                    if (lo < 0.f || mean < lo || mean > hi || control < lo || control > hi)
                        throw std::invalid_argument("volume cell coefficient/control bounds invalid");
                }
            }
            if (tables.regions[i].id != i || tables.regions[i].medium_id != r.medium_id ||
                tables.regions[i].unbounded != bool(m.flags & Unbounded))
                throw std::invalid_argument("volume BVH region metadata differs from table");
        }
    }
    void validate_emitters() const {
        float previous = 0.f;
        for (unsigned i = 0; i < tables.emitters.size(); ++i) {
            const auto &e = tables.emitters[i];
            span(tables.emitter_nodes, e.nodes, e.node_count);
            if (!e.node_count || e.region >= tables.region_records.size())
                throw std::invalid_argument("volume emitter reference invalid");
            const auto &root = tables.emitter_nodes[e.nodes];
            if (root.cdf_lower != previous || !(root.cdf_upper > root.cdf_lower) || e.cdf_lower != root.cdf_lower ||
                e.cdf_upper != root.cdf_upper || !(e.volume_scale > 0.f) ||
                tables.region_records[e.region].emitter != i)
                throw std::invalid_argument("volume emitter CDF or region cross-reference invalid");
            previous = root.cdf_upper;
            std::vector<unsigned char> referenced(e.node_count, 0);
            referenced[0] = 1;
            for (unsigned j = 0; j < e.node_count; ++j) {
                const auto &n = tables.emitter_nodes[e.nodes + j];
                const auto child = n.children;
                if (n.cdf_lower < 0.f || n.cdf_upper < n.cdf_lower || n.cdf_upper > 1.f || n.unit_pdf < 0.f ||
                    (child && (std::uint64_t(child) + octree_child_count > e.node_count || child <= j)))
                    throw std::invalid_argument("volume emitter node invalid");
                if (child) {
                    float edge = n.cdf_lower;
                    for (unsigned k = 0; k < octree_child_count; ++k) {
                        const auto &descendant = tables.emitter_nodes[e.nodes + child + k];
                        if (referenced[child + k] || descendant.cdf_lower != edge || descendant.cdf_upper > n.cdf_upper)
                            throw std::invalid_argument("volume emitter children do not partition parent CDF");
                        referenced[child + k] = 1;
                        edge = descendant.cdf_upper;
                    }
                    if (edge != n.cdf_upper)
                        throw std::invalid_argument("volume emitter children do not cover parent CDF");
                }
            }
            for (const auto seen : referenced)
                if (!seen) throw std::invalid_argument("volume emitter contains unreachable nodes");
        }
        if (!tables.emitters.empty() && previous != 1.f)
            throw std::invalid_argument("volume emitter CDF is not normalized");
        if (tables.emitter_regions.size() != tables.emitters.size())
            throw std::invalid_argument("volume emitter BVH metadata count differs from table");
        for (unsigned i = 0; i < tables.emitter_regions.size(); ++i)
            if (tables.emitter_regions[i].id != i || tables.emitter_regions[i].medium_id ||
                tables.emitter_regions[i].unbounded)
                throw std::invalid_argument("volume emitter BVH metadata is not a dense finite proposal set");
    }
    void validate_blackbody() const {
        if (tables.spectral_spatial) {
            if (!tables.blackbody.empty())
                throw std::invalid_argument("spectral thermal tables cannot contain an RGB blackbody LUT");
            return;
        }
        if (!tables.blackbody.empty()) {
            if (tables.blackbody.size() != blackbody_lut_resolution + 1u)
                throw std::invalid_argument("volume record range out of bounds");
        } else
            for (const auto &r : tables.region_records)
                if (r.medium.flags & Thermal)
                    throw std::invalid_argument("thermal volume region lacks a blackbody LUT");
    }
    void validate_spectra() const {
        if (tables.spectral_spatial ? tables.spectral_diameters.size() != tables.region_records.size()
                                   : !tables.spectral_diameters.empty())
            throw std::invalid_argument("spectral control diameters do not match region records");
        for (const auto diagonal : tables.spectral_diameters)
            if (!(diagonal > 0.f) || !std::isfinite(diagonal))
                throw std::invalid_argument("invalid spectral control diameter");
        if (tables.spectral_coefficients.empty() && tables.spectral_curves.empty()) return;
        if (tables.spectral_coefficients.size() != tables.region_records.size() || tables.spectral_curves.empty())
            throw std::invalid_argument("spectral volume tables do not match region records");
        std::map<std::pair<std::uint32_t, std::uint32_t>, float> curve_maxima;
        auto validate_curve = [&](runes::uint2 ref, float maximum) {
            if (ref == runes::uint2{}) return;
            const auto [curve, inserted] = curve_maxima.try_emplace({ref[0], ref[1]}, 0.f);
            if (inserted) {
                span(tables.spectral_curves, ref[0], ref[1]);
                if (ref[1] < 2u) throw std::invalid_argument("spectral volume curve requires two or more knots");
                float previous = 0.f;
                for (std::uint32_t i = 0; i < ref[1]; ++i) {
                    const auto knot = tables.spectral_curves[ref[0] + i];
                    if (!finite(knot) || knot[0] < spectral_lambda_min_nm || knot[0] > spectral_lambda_max_nm ||
                        knot[0] <= previous || knot[1] < 0.f)
                        throw std::invalid_argument("invalid spectral volume knot");
                    previous = knot[0];
                    curve->second = std::max(curve->second, knot[1]);
                }
            }
            if (curve->second > maximum) throw std::invalid_argument("invalid spectral volume knot");
        };
        for (const auto &record : tables.spectral_coefficients) {
            constexpr auto maximum = std::numeric_limits<float>::max();
            validate_curve(record.sigma_a, maximum);
            validate_curve(record.sigma_s, maximum);
            validate_curve(record.emission, maximum);
            validate_curve(record.extinction, maximum);
            validate_curve(record.albedo, 1.f);
        }
    }

  public:
    explicit TableValidator(const HostVolumeTables &source) : tables(source) {}
    void validate() const {
        validate_storage();
        validate_assets();
        validate_fields();
        validate_materials();
        validate_regions();
        validate_emitters();
        validate_blackbody();
        validate_spectra();
    }
};
} // namespace
void validate_volume_tables(const HostVolumeTables &tables) { TableValidator{tables}.validate(); }
} // namespace sowilo
