#include "scene/volume_arena.hpp"
#include "medium/blackbody.hpp"
#include "medium/majorant_tree.hpp"
#include <bit>
#include <cmath>
#include <stdexcept>

namespace sowilo {
namespace {
using namespace volume_table;

// Validation borrows the tables for this call only. Storage and descriptor
// ranges must be checked before any section follows references into them.
class TableValidator {
    const HostVolumeTables &tables;

    void meta_span(unsigned base, std::uint64_t count) const {
        if (std::uint64_t(base) + count > tables.meta.size())
            throw std::invalid_argument("volume meta range out of bounds");
    }
    void value_span(unsigned base, std::uint64_t count) const {
        if (std::uint64_t(base) + count > tables.values.size())
            throw std::invalid_argument("volume value range out of bounds");
    }
    void validate_storage() const {
        if (tables.meta.size() < header_rows || tables.values.empty() || tables.words.empty() ||
            tables.words.size() * 4ull >= std::uint64_t(invalid))
            throw std::invalid_argument("volume tables have invalid header/storage");
        const auto &region_header = tables.meta[0];
        const auto &field_header = tables.meta[1];
        const auto &emitter_header = tables.meta[2];
        meta_span(region_header[0], std::uint64_t(region_header[1]) * region_meta_stride);
        meta_span(region_header[2], std::uint64_t(region_header[3]) * material_meta_stride);
        meta_span(field_header[0], field_header[1]);
        meta_span(field_header[2], field_header[3]);
        meta_span(emitter_header[0], emitter_header[1]);
        for (const auto &v : tables.values)
            for (unsigned c = 0; c < 4; ++c)
                if (!std::isfinite(v[c])) throw std::invalid_argument("volume table contains nonfinite value");
    }

    void validate_assets() const {
        const auto &field_header = tables.meta[1];
        for (unsigned i = 0; i < field_header[1]; ++i) {
            const auto &a = tables.meta[field_header[0] + i];
            value_span(a[3], 3);
            if (a[0] % 32 || a[1] % 4 || std::uint64_t(a[0]) + std::uint64_t(a[2]) * 4 > tables.words.size() * 4ull ||
                a[1] >= std::uint64_t(a[2]) * 4)
                throw std::invalid_argument("volume asset byte range invalid");
            const auto &v = tables.values[a[3]];
            if (v[1] > v[2] || v[0] < v[1] || v[0] > v[2])
                throw std::invalid_argument("volume asset verified range invalid");
        }
    }

    void validate_fields() const {
        const auto &field_header = tables.meta[1];
        for (unsigned i = 0; i < field_header[3]; ++i) {
            const auto &f = tables.meta[field_header[2] + i];
            value_span(f[2], 2);
            if ((f[3] & ~(Scalar | Constant)) || f[1] > volume_field_node_limit || (!(f[3] & Constant) && f[1] == 0) ||
                ((f[3] & Constant) && f[1] != 0))
                throw std::invalid_argument("volume field exceeds private node capacity");
            for (unsigned c = 0; c < 3; ++c)
                if (tables.values[f[2]][c] > tables.values[f[2] + 1][c] ||
                    ((f[3] & Constant) && tables.values[f[2]][c] != tables.values[f[2] + 1][c]))
                    throw std::invalid_argument("volume field verified range invalid");
            meta_span(f[0], std::uint64_t(f[1]) * field_node_meta_stride);
            for (unsigned j = 0; j < f[1]; ++j) {
                const auto node = f[0] + j * field_node_meta_stride;
                const auto &a = tables.meta[node], &b = tables.meta[node + 1];
                value_span(b[0], field_node_value_stride);
                for (unsigned c = 0; c < 3; ++c)
                    if (tables.values[b[0]][c] > tables.values[b[0] + 1][c])
                        throw std::invalid_argument("volume field node range invalid");
                if (a[0] > unsigned(VolumeFieldOp::Rgb)) throw std::invalid_argument("volume field has unknown opcode");
                const auto op = VolumeFieldOp(a[0]);
                if (op == VolumeFieldOp::Grid && b[1] >= field_header[1])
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
                        if (!(tables.values[b[2] + k][0] > tables.values[b[2] + k - 1][0]))
                            throw std::invalid_argument("volume ramp positions invalid");
                }
            }
        }
    }

    void validate_materials() const {
        const auto &region_header = tables.meta[0];
        const auto &field_header = tables.meta[1];
        for (unsigned i = 0; i < region_header[3]; ++i) {
            const auto material = region_header[2] + i * material_meta_stride;
            const auto &a = tables.meta[material], &b = tables.meta[material + 1];
            value_span(b[3], material_value_stride);
            if (a[0] >= field_header[3] || a[1] >= field_header[3] || a[2] >= field_header[3] ||
                b[0] >= field_header[3] || b[1] > unsigned(PhaseKind::Rayleigh) ||
                (b[1] == unsigned(PhaseKind::DualHg) && a[3] >= field_header[3]))
                throw std::invalid_argument("volume material field reference invalid");
        }
    }

    void validate_regions() const {
        const auto &region_header = tables.meta[0];
        const auto &field_header = tables.meta[1];
        const auto &emitter_header = tables.meta[2];
        if (tables.regions.size() != region_header[1])
            throw std::invalid_argument("volume BVH metadata count differs from region table");
        for (unsigned i = 0; i < region_header[1]; ++i) {
            const auto region = region_header[0] + i * region_meta_stride;
            const auto &a = tables.meta[region], &b = tables.meta[region + 1], &c = tables.meta[region + 2];
            value_span(b[2], region_value_stride);
            meta_span(b[0], b[1]);
            if (!b[1]) throw std::invalid_argument("volume region lacks a tracking control cell");
            if (((a[0] & Grid) && a[3] >= field_header[1]) || ((a[0] & Material) && a[2] >= region_header[3]) ||
                ((a[0] & Thermal) && b[3] >= field_header[1]) || (c[0] != invalid && c[0] >= emitter_header[1]))
                throw std::invalid_argument("volume region reference invalid");
            for (unsigned j = 0; j < b[1]; ++j) {
                const auto &cell = tables.meta[b[0] + j];
                value_span(cell[1], cell_value_stride);
                if (cell[0] && (std::uint64_t(cell[0]) + octree_child_count > b[1] || cell[0] <= j))
                    throw std::invalid_argument("volume cell children invalid");
                for (unsigned channel = 0; channel < 3; ++channel) {
                    const auto base = cell[1];
                    const auto hi = tables.values[base + cell_extinction_upper][channel];
                    const auto lo = tables.values[base + cell_extinction_lower][channel];
                    const auto mean = tables.values[base + cell_extinction_mean][channel];
                    const auto control = tables.values[base + cell_residual_control][channel];
                    if (lo < 0.f || mean < lo || mean > hi || control < lo || control > hi)
                        throw std::invalid_argument("volume cell coefficient/control bounds invalid");
                }
            }
            if (tables.regions[i].id != i || tables.regions[i].medium_id != a[1] ||
                tables.regions[i].unbounded != bool(a[0] & Unbounded))
                throw std::invalid_argument("volume BVH region metadata differs from table");
        }
    }

    void validate_emitters() const {
        const auto &region_header = tables.meta[0];
        const auto &emitter_header = tables.meta[2];
        float previous = 0.f;
        for (unsigned i = 0; i < emitter_header[1]; ++i) {
            const auto &e = tables.meta[emitter_header[0] + i];
            value_span(e[0], e[1]);
            value_span(e[2], emitter_value_stride);
            if (!e[1] || e[3] >= region_header[1]) throw std::invalid_argument("volume emitter reference invalid");
            const auto &root = tables.values[e[0]];
            const auto &properties = tables.values[e[2] + emitter_value_stride - 1];
            if (root[0] != previous || !(root[1] > root[0]) || properties[0] != root[0] ||
                properties[1] != root[1] || !(properties[2] > 0.f) ||
                tables.meta[region_header[0] + e[3] * region_meta_stride + 2][0] != i)
                throw std::invalid_argument("volume emitter CDF or region cross-reference invalid");
            previous = root[1];
            std::vector<unsigned char> referenced(e[1], 0);
            referenced[0] = 1;
            for (unsigned j = 0; j < e[1]; ++j) {
                const auto &n = tables.values[e[0] + j];
                const auto child = std::bit_cast<unsigned>(n[3]);
                if (n[0] < 0.f || n[1] < n[0] || n[1] > 1.f || n[2] < 0.f ||
                    (child && (std::uint64_t(child) + octree_child_count > e[1] || child <= j)))
                    throw std::invalid_argument("volume emitter node invalid");
                if (child) {
                    float edge = n[0];
                    for (unsigned k = 0; k < octree_child_count; ++k) {
                        const auto &descendant = tables.values[e[0] + child + k];
                        if (referenced[child + k] || descendant[0] != edge || descendant[1] > n[1])
                            throw std::invalid_argument("volume emitter children do not partition parent CDF");
                        referenced[child + k] = 1;
                        edge = descendant[1];
                    }
                    if (edge != n[1])
                        throw std::invalid_argument("volume emitter children do not cover parent CDF");
                }
            }
            for (const auto seen : referenced)
                if (!seen) throw std::invalid_argument("volume emitter contains unreachable nodes");
        }
        if (emitter_header[1] && previous != 1.f)
            throw std::invalid_argument("volume emitter CDF is not normalized");
        if (tables.emitter_regions.size() != emitter_header[1])
            throw std::invalid_argument("volume emitter BVH metadata count differs from table");
        for (unsigned i = 0; i < tables.emitter_regions.size(); ++i)
            if (tables.emitter_regions[i].id != i || tables.emitter_regions[i].medium_id ||
                tables.emitter_regions[i].unbounded)
                throw std::invalid_argument("volume emitter BVH metadata is not a dense finite proposal set");
    }

    void validate_blackbody() const {
        const auto &emitter_header = tables.meta[2];
        if (emitter_header[2] != invalid) value_span(emitter_header[2], blackbody_lut_resolution + 1u);
        else {
            const auto &regions = tables.meta[0];
            for (unsigned i = 0; i < regions[1]; ++i)
                if (tables.meta[regions[0] + i * region_meta_stride][0] & Thermal)
                    throw std::invalid_argument("thermal volume region lacks a blackbody LUT");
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
    }
};
} // namespace

void validate_volume_tables(const HostVolumeTables &tables) { TableValidator{tables}.validate(); }
} // namespace sowilo
