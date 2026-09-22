#include "volume/density_grid.hpp"
#include "volume/nano_layout.hpp"
#include <nanovdb/GridHandle.h>
#include <algorithm>
#include <bit>
#include <cstring>
#include <limits>
#include <stdexcept>

namespace sowilo {
namespace {
using namespace nano_layout;
using Root = nanovdb::NanoRoot<float>::DataType;
using Upper = nanovdb::NanoUpper<float>::DataType;
using Lower = nanovdb::NanoLower<float>::DataType;
using Leaf = nanovdb::NanoLeaf<float>::DataType;
static_assert(std::endian::native == std::endian::little);
static_assert(sizeof(nanovdb::GridData) == grid_size && sizeof(nanovdb::TreeData) == tree_size);
static_assert(sizeof(Root) == root_size && offsetof(Root, mTableSize) == root_count);
static_assert(offsetof(Root, mBackground) == root_background && sizeof(Root::Tile) == root_tile_size);
static_assert(offsetof(Root::Tile, child) == root_child && offsetof(Root::Tile, value) == root_value);
static_assert(offsetof(Upper, mChildMask) == upper_mask && offsetof(Upper, mTable) == upper_table);
static_assert(offsetof(Lower, mChildMask) == lower_mask && offsetof(Lower, mTable) == lower_table);
static_assert(sizeof(Upper) == upper_size && sizeof(Lower) == lower_size);
static_assert(offsetof(Leaf, mValues) == leaf_values && sizeof(Leaf) == leaf_size);

[[noreturn]] void bad(const char *message) { throw std::runtime_error(std::string("NanoVDB density: ") + message); }
// Derive origins from root keys and child-table positions. NanoVDB statistics
// can replace an inactive-only node's bbox with an empty box, so its bbox-based
// iterator coordinates do not locate the nonzero inactive density stored there.
template<class Node, class Visit>
void visit_values(const Node &node, const Visit &visit, const nanovdb::Coord &origin = {}) {
    constexpr int dim = [] {
        if constexpr (Node::LEVEL == 0) return 1;
        else return int(Node::ChildNodeType::DIM);
    }();
    if constexpr (Node::LEVEL == 3) {
        for (auto it = node.cbeginValueAll(); it; ++it) visit(it.getCoord(), dim, *it);
        for (auto it = node.cbeginChild(); it; ++it) visit_values(*it, visit, it.getCoord());
    } else {
        auto coordinate = [&](unsigned position) {
            auto p = Node::OffsetToLocalCoord(position);
            for (unsigned a = 0; a < 3; ++a) p[a] = origin[a] + dim * p[a];
            return p;
        };
        if constexpr (Node::LEVEL == 0) {
            for (unsigned i = 0; i < Node::SIZE; ++i) visit(coordinate(i), dim, node.getValue(i));
        } else {
            for (auto it = node.cbeginValueAll(); it; ++it) visit(coordinate(it.pos()), dim, *it);
            for (auto it = node.cbeginChild(); it; ++it) visit_values(*it, visit, coordinate(it.pos()));
        }
    }
}

void build_majorants(DensityGrid &grid, const nanovdb::NanoGrid<float> &source, VolumeControlSettings settings={}) {
    nanovdb::CoordBBox support;
    visit_values(source.tree().root(), [&](const nanovdb::Coord &p, int dim, float v) {
        if (!std::isfinite(v) || v < 0.f) bad("densities must be finite and nonnegative");
        if (v == 0.f) return;
        for (unsigned a = 0; a < 3; ++a)
            if (p[a] <= -8388608 || p[a] >= 8388608 - dim)
                bad("index coordinates exceed FP32 interpolation capacity");
        support.expand(p - nanovdb::Coord(1));
        support.expand(p + nanovdb::Coord(dim));
    });
    if (support.empty()) { grid.majorants.push_back({}); return; }
    const auto lo = support.min(), hi = support.max();
    grid.bounds = {{float(lo[0]), float(lo[1]), float(lo[2])}, {float(hi[0]), float(hi[1]), float(hi[2])}};
    unsigned res = 1;
    const int extent = std::max({hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]});
    // About eight source voxels per cell balances tracking and traversal cost.
    while (res < 128 && res < std::max(4u, (unsigned(extent) + 7u) / 8u)) res *= 2;
    if (settings.resolution) res=settings.resolution;
    struct Statistics {
        float minimum = std::numeric_limits<float>::infinity(), maximum{};
        double sum{};
        std::uint64_t positive_count{};
    };
    std::vector<Statistics> coarse(res * res * res);
    std::array<std::vector<int>, 3> begin, end;
    for (unsigned a = 0; a < 3; ++a) {
        begin[a].resize(res); end[a].resize(res);
        // Mirror FP32 octree split positions, including outward rounding at
        // faces. The integer stencil contains every trilinear corner in a cell.
        auto split = [&](auto &self, unsigned first, unsigned size, float low, float high) -> void {
            if (size > 1) {
                const float mid = (low + high) * .5f;
                if (!(mid>low && mid<high)) bad("super-grid resolution exceeds FP32 coordinate capacity");
                self(self, first, size / 2, low, mid);
                self(self, first + size / 2, size / 2, mid, high);
            } else {
                begin[a][first] = int(std::floor(std::nextafter(low, -std::numeric_limits<float>::infinity())));
                end[a][first] = int(std::ceil(std::nextafter(high, std::numeric_limits<float>::infinity())));
            }
        };
        split(split, 0, res, float(lo[a]), float(hi[a]));
    }
    // Stream values into a bounded coarse grid instead of retaining one temporary
    // block per nonzero voxel. Constant tiles remain constant-size inputs.
    visit_values(source.tree().root(), [&](const nanovdb::Coord &p, int dim, float value) {
        if (value == 0.f) return;
        std::array<unsigned, 3> first{}, last{};
        for (unsigned a = 0; a < 3; ++a) {
            first[a] = unsigned(std::lower_bound(end[a].begin(), end[a].end(), p[a]) - end[a].begin());
            last[a] = unsigned(std::upper_bound(begin[a].begin(), begin[a].end(), p[a] + dim - 1) - begin[a].begin());
        }
        auto count = [&](unsigned a, unsigned cell) {
            return std::uint64_t(std::min(end[a][cell], p[a] + dim - 1) - std::max(begin[a][cell], p[a]) + 1);
        };
        for (unsigned x = first[0]; x < last[0]; ++x)
            for (unsigned y = first[1]; y < last[1]; ++y)
                for (unsigned z = first[2]; z < last[2]; ++z) {
                    auto &v = coarse[(x * res + y) * res + z];
                    const auto n = count(0,x) * count(1,y) * count(2,z);
                    v.minimum = std::min(v.minimum, value); v.maximum = std::max(v.maximum, value);
                    v.positive_count += n; v.sum += double(value) * double(n);
                }
    });
    for (unsigned x = 0; x < res; ++x) for (unsigned y = 0; y < res; ++y) for (unsigned z = 0; z < res; ++z) {
        auto &v = coarse[(x * res + y) * res + z];
        const auto count = std::uint64_t(end[0][x]-begin[0][x]+1) *
            std::uint64_t(end[1][y]-begin[1][y]+1) * std::uint64_t(end[2][z]-begin[2][z]+1);
        // Unstored background and inactive zero values also belong to the
        // stencil. Counting only positive coverage avoids expanding sparse tiles.
        if (v.positive_count < count) v.minimum = 0.f;
        v.sum /= double(count);
    }
    grid.majorants.push_back({});
    std::vector<bool> constant(1);
    auto build = [&](auto &self, unsigned index, unsigned x, unsigned y, unsigned z, unsigned size) -> void {
        float low = std::numeric_limits<float>::infinity(), high = 0.f;
        double average = 0.;
        bool uniform = true;
        const auto &first_cell = coarse[(x * res + y) * res + z];
        for (unsigned i = x; i < x + size; ++i) for (unsigned j = y; j < y + size; ++j)
            for (unsigned k = z; k < z + size; ++k) {
                const auto &v = coarse[(i * res + j) * res + k];
                low = std::min(low, v.minimum); high = std::max(high, v.maximum); average += v.sum;
                uniform &= v.minimum == first_cell.minimum && v.maximum == first_cell.maximum && v.sum == first_cell.sum;
            }
        const float bound = high == 0.f ? 0.f : std::nextafter(high * (1.f + 16.f * std::numeric_limits<float>::epsilon()),
                                                            std::numeric_limits<float>::infinity());
        if (!std::isfinite(bound)) bad("density leaves no finite majorant headroom");
        grid.majorants[index].maximum = bound;
        grid.majorants[index].minimum = low == 0.f ? 0.f : std::max(0.f, std::nextafter(
            low * (1.f - 16.f * std::numeric_limits<float>::epsilon()), 0.f));
        grid.majorants[index].average = float(average / (double(size) * size * size));
        constant[index]=low==high;
        // Shared corner samples remain continuous across a collapsed constant
        // cell and its finer neighbours. Equal statistics alone do not ensure it.
        if (size == 1 || (uniform && (settings.kind==VolumeControlKind::Constant || low==high))) return;
        const auto first = static_cast<unsigned>(grid.majorants.size());
        grid.majorants[index].children = first; grid.majorants.resize(first + 8); constant.resize(first+8);
        for (unsigned c = 0; c < 8; ++c)
            self(self, first + c, x + ((c >> 2) & 1) * size / 2,
                 y + ((c >> 1) & 1) * size / 2, z + (c & 1) * size / 2, size / 2);
    };
    build(build, 0, 0, 0, 0, res);
    if (settings.kind==VolumeControlKind::Constant) return;
    grid.controls.resize(grid.majorants.size());
    auto accessor=source.getAccessor();
    auto interpolate=[&](const std::array<double,3> &p) {
        nanovdb::Coord base(int(std::floor(p[0])),int(std::floor(p[1])),int(std::floor(p[2])));
        double value=0.;
        for (unsigned c=0;c<8;++c) {
            double weight=1.; auto q=base;
            for (unsigned a=0;a<3;++a) {
                const unsigned bit=(c>>(2-a))&1; const double f=p[a]-base[a];
                weight*=bit?f:1.-f; q[a]+=int(bit);
            }
            value+=weight*accessor.getValue(q);
        }
        return value;
    };
    auto control=[&](auto &self,unsigned index,std::array<float,3> low,std::array<float,3> high)->void {
        const auto &node=grid.majorants[index];
        if (node.children) {
            for (unsigned c=0;c<8;++c) {
                auto a=low,b=high;
                for (unsigned axis=0;axis<3;++axis) {
                    const float mid=(low[axis]+high[axis])*.5f;
                    if ((c>>(2-axis))&1) a[axis]=mid; else b[axis]=mid;
                }
                self(self,node.children+c,a,b);
            }
            return;
        }
        auto &out=grid.controls[index];
        for (unsigned c=0;c<8;++c) {
            std::array<double,3> p;
            for (unsigned a=0;a<3;++a) p[a]=((c>>(2-a))&1)?high[a]:low[a];
            out.corners[c]=float(interpolate(p));
        }
        if (constant[index]) {
            const float padding=128*std::numeric_limits<float>::epsilon()*node.maximum;
            out.residual_minimum=-padding; out.residual_maximum=padding; return;
        }
        if (settings.kind==VolumeControlKind::TrilinearDiscontinuous) {
            // Local L2 projection using tensor Gauss quadrature. Its corner
            // coefficients are independent between cells; nonnegative controls
            // preserve an attenuation-shaped within-piece proposal.
            constexpr double positions[]{.1127016653792583,.5,.8872983346207417};
            constexpr double weights[]{5./18,4./9,5./18};
            std::array<double,8> fit{};
            for (unsigned x=0;x<3;++x) for (unsigned y=0;y<3;++y) for (unsigned z=0;z<3;++z) {
                const unsigned at[]{x,y,z}; std::array<double,3> p;
                for (unsigned a=0;a<3;++a) p[a]=low[a]+positions[at[a]]*(double(high[a])-low[a]);
                const double value=interpolate(p)*weights[x]*weights[y]*weights[z];
                for (unsigned c=0;c<8;++c) {
                    double w=value;
                    for (unsigned a=0;a<3;++a) w*=((c>>(2-a))&1)?6*positions[at[a]]-2:4-6*positions[at[a]];
                    fit[c]+=w;
                }
            }
            for (unsigned c=0;c<8;++c) out.corners[c]=float(std::clamp(fit[c],0.,double(node.maximum)));
        }
        auto approximate=[&](int x,int y,int z) {
            const int p[]{x,y,z}; double value=0.;
            for (unsigned c=0;c<8;++c) {
                double w=out.corners[c];
                for (unsigned a=0;a<3;++a) {
                    const double u=(p[a]-double(low[a]))/(double(high[a])-low[a]);
                    w*=((c>>(2-a))&1)?u:1.-u;
                }
                value+=w;
            }
            return value;
        };
        std::array<int,3> first,last;
        for (unsigned a=0;a<3;++a) {
            first[a]=int(std::floor(std::nextafter(low[a],-INFINITY)));
            last[a]=int(std::ceil(std::nextafter(high[a],INFINITY)));
        }
        double minimum=INFINITY,maximum=-INFINITY,magnitude=node.maximum;
        // Difference of two trilinear fields is multi-affine in each source
        // voxel. Its extrema occur at stencil corners, including extrapolated
        // control values outside fractional super-cell faces.
        for (int x=first[0];x<=last[0];++x) for (int y=first[1];y<=last[1];++y) for (int z=first[2];z<=last[2];++z) {
            const double c=approximate(x,y,z),r=accessor.getValue({x,y,z})-c;
            minimum=std::min(minimum,r); maximum=std::max(maximum,r); magnitude=std::max(magnitude,std::abs(c));
        }
        // Intersect with the independent density/corner-range bound. This is
        // tighter when a fine super-cell extrapolates far to voxel corners.
        const auto [cmin,cmax]=std::minmax_element(out.corners.begin(),out.corners.end());
        minimum=std::max(minimum,double(node.minimum)-*cmax);
        maximum=std::min(maximum,double(node.maximum)-*cmin);
        const double padding=128*std::numeric_limits<float>::epsilon()*magnitude;
        out.residual_minimum=std::nextafter(float(minimum-padding),-INFINITY);
        out.residual_maximum=std::nextafter(float(maximum+padding),INFINITY);
        if (!std::isfinite(out.residual_minimum) || !std::isfinite(out.residual_maximum))
            bad("trilinear residual bounds exceed FP32 range");
    };
    control(control,0,{grid.bounds.min.x,grid.bounds.min.y,grid.bounds.min.z},
        {grid.bounds.max.x,grid.bounds.max.y,grid.bounds.max.z});
}
} // namespace

DensityGrid prepare_density_grid(const nanovdb::GridHandle<nanovdb::HostBuffer> &handle,
                                 const Mat4 &index_to_object) {
    const auto *source = handle.grid<float>();
    if (!source || handle.gridCount() != 1) bad("expected one FP32 grid");
    const auto size = handle.bufferSize();
    if (size > 0xffffffe0ull) bad("buffer exceeds 32-bit device addressing");
    if (source->tree().root().background() != 0.f) bad("background must be zero");
    DensityGrid result;
    result.root_byte = static_cast<std::uint32_t>(
        reinterpret_cast<const std::byte *>(&source->tree().root()) -
        reinterpret_cast<const std::byte *>(handle.data()));
    result.index_to_object = index_to_object;
    result.object_to_index = inverse_affine(index_to_object);
    build_majorants(result, *source);
    result.words.resize(size / 4);
    std::memcpy(result.words.data(), handle.data(), size);
    return result;
}
DensityGrid prepare_control_grid(const DensityGrid &grid,VolumeControlSettings settings) {
    if (settings.resolution && (settings.resolution>128 || !std::has_single_bit(settings.resolution)))
        throw std::invalid_argument("control resolution must be a power of two from 1 to 128");
    auto storage=nanovdb::HostBuffer::create(grid.words.size()*sizeof(std::uint32_t));
    std::memcpy(storage.data(),grid.words.data(),storage.size());
    DensityGrid result;
    build_majorants(result,*reinterpret_cast<const nanovdb::NanoGrid<float> *>(storage.data()),settings);
    return result;
}
} // namespace sowilo
