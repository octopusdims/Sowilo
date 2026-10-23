#include "medium/density_grid.hpp"
#include "assets/vdb/loaders.hpp"
#include "assets/vdb/nano_reader.hpp"
#include "test_device.hpp"
#include <nanovdb/tools/CreateNanoGrid.h>
#include <nanovdb/io/IO.h>
#include <nanovdb/math/SampleFromVoxels.h>
#include <chrono>
#include <cstring>
#include <iostream>
#include <random>
#include <span>
#if defined(_WIN32)
#include <cstdlib>
#include <crtdbg.h>
#endif
#if SOWILO_HAS_OPENVDB
#include <openvdb/io/File.h>
#endif
using namespace runes;
using sowilo::test::require;
namespace {
void check(bool value, const char *message) {
    if (!value) throw std::runtime_error(message);
}
float probe(Device &device, const sowilo::DensityGrid &grid, int3 coordinate) {
    auto data = require(device.create_buffer<std::uint32_t>(grid.nano.words));
    auto output = device.create_buffer<float>(1);
    Kernel1D kernel = [=](BufferWrite<float> out) {
        sowilo::dsl::NanoAccessor reader(data, grid.nano.root_byte);
        out.write(0u, reader.get(Int3{coordinate}));
    };
    const auto pipeline = require(device.compile(kernel));
    CommandEncoder commands;
    require(commands.dispatch(pipeline(output), 1));
    require(require(device.submit(std::move(commands))).wait());
    return require(output.download())[0];
}
void addressing_and_tiles(Device &device) {
    nanovdb::tools::build::FloatGrid source(0.f);
    source.getAccessor().setValue({-9, 2, 3}, .75f);
    auto handle = nanovdb::tools::createNanoGrid(source, nanovdb::tools::StatsMode::Disable);
    const auto data = reinterpret_cast<const std::byte *>(handle.data());
    const auto original = sowilo::prepare_density_grid(handle, runes::identity_matrix<4>());
    // Put the root after its children to exercise legal negative 64-bit offsets.
    const auto old_root = original.nano.root_byte, new_root = std::uint32_t(handle.bufferSize());
    constexpr unsigned root_bytes = sowilo::nano_layout::root_size + sowilo::nano_layout::root_tile_size;
    std::vector<std::byte> reordered(data, data + handle.bufferSize());
    reordered.resize(new_root + root_bytes);
    std::memcpy(reordered.data() + new_root, data + old_root, root_bytes);
    auto write = [&](std::size_t at, auto value) { std::memcpy(reordered.data() + at, &value, sizeof(value)); };
    std::int64_t child;
    std::memcpy(&child, data + old_root + 64 + 8, sizeof(child));
    child += std::int64_t(old_root) - new_root;
    check(child < 0, "fixture did not produce a negative child offset");
    write(new_root + 64 + 8, child);
    write(672 + 24, std::int64_t(new_root) - 672);
    write(32, std::uint64_t(reordered.size()));
    auto buffer = nanovdb::HostBuffer::create(reordered.size());
    std::memcpy(buffer.data(), reordered.data(), reordered.size());
    nanovdb::GridHandle<> relocated_handle(std::move(buffer));
    const auto relocated = sowilo::prepare_density_grid(relocated_handle, runes::identity_matrix<4>());
    check(probe(device, relocated, {-9, 2, 3}) == .75f, "negative relative child read failed");

    nanovdb::tools::build::FloatGrid tiled(0.f);
    tiled.tree().root().addTile<3>({4096, 0, 0}, .25f, true);
    auto tile = nanovdb::tools::createNanoGrid(tiled, nanovdb::tools::StatsMode::Disable);
    const auto compact = sowilo::prepare_density_grid(tile, runes::identity_matrix<4>());
    check(compact.nano.words.size() * 4 < 1024 &&
              compact.hierarchy.majorants.size() * sizeof(sowilo::MajorantNode) < 4 * 1024 * 1024,
          "constant 4096-cubed tile lost compact storage or majorants");
}
void density_contract() {
    nanovdb::tools::build::FloatGrid empty(0.f);
    const auto handle = nanovdb::tools::createNanoGrid(empty);
    const auto grid = sowilo::prepare_density_grid(handle, runes::identity_matrix<4>());
    check(grid.empty() && grid.hierarchy.majorants.size() == 1, "empty grid has nonzero support");
    for (float value : {-1.f, std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity(),
                        std::numeric_limits<float>::max()}) {
        nanovdb::tools::build::FloatGrid source(0.f);
        source.tree().root().addTile<1>({0, 0, 0}, value, false);
        const auto invalid = nanovdb::tools::createNanoGrid(source, nanovdb::tools::StatsMode::Disable);
        bool rejected = false;
        try {
            (void)sowilo::prepare_density_grid(invalid, runes::identity_matrix<4>());
        } catch (const std::runtime_error &) {
            rejected = true;
        }
        check(rejected, "inactive tile violates the density/majorant contract");
    }
}
void density_statistics() {
    nanovdb::tools::build::FloatGrid source(0.f);
    auto writer = source.getAccessor();
    for (int x = 0; x < 32; ++x)
        for (int y = 0; y < 32; ++y)
            for (int z = 0; z < 32; ++z) writer.setValue({x - 16, y - 16, z - 16}, 2.f + .01f * x);
    writer.setValue({-3, -3, -3}, 0.f); // A zero inside otherwise positive support.
    const auto handle = nanovdb::tools::createNanoGrid(source, nanovdb::tools::StatsMode::Disable);
    const auto grid = sowilo::prepare_density_grid(handle, runes::identity_matrix<4>());
    auto accessor = handle.grid<float>()->getAccessor();
    bool positive_lower = false, interior_zero = false;
    auto visit = [&](auto &self, unsigned index, sowilo::VolumeBounds bounds) -> void {
        const auto &node = grid.hierarchy.majorants[index];
        check(node.minimum >= 0.f && node.average >= node.minimum && node.average <= node.maximum,
              "invalid density statistics ordering");
        if (node.children) {
            const auto mid = (bounds.min + bounds.max) * .5f;
            for (unsigned c = 0; c < 8; ++c)
                self(
                    self, node.children + c,
                    {{c & 4 ? mid[0] : bounds.min[0], c & 2 ? mid[1] : bounds.min[1], c & 1 ? mid[2] : bounds.min[2]},
                     {c & 4 ? bounds.max[0] : mid[0], c & 2 ? bounds.max[1] : mid[1], c & 1 ? bounds.max[2] : mid[2]}});
            return;
        }
        // Every interpolated value is a convex combination of these corners.
        // Check the full stencil independently of the builder's sparse coverage.
        for (int x = int(std::floor(bounds.min[0])); x <= int(std::ceil(bounds.max[0])); ++x)
            for (int y = int(std::floor(bounds.min[1])); y <= int(std::ceil(bounds.max[1])); ++y)
                for (int z = int(std::floor(bounds.min[2])); z <= int(std::ceil(bounds.max[2])); ++z) {
                    const float value = accessor.getValue({x, y, z});
                    check(value >= node.minimum && value <= node.maximum, "local bounds miss a trilinear corner");
                }
        positive_lower |= node.minimum > 1.f;
        if (bounds.min[0] <= -3 && bounds.max[0] >= -3 && bounds.min[1] <= -3 && bounds.max[1] >= -3 &&
            bounds.min[2] <= -3 && bounds.max[2] >= -3)
            interior_zero |= node.minimum == 0.f;
    };
    visit(visit, 0, grid.hierarchy.bounds);
    check(positive_lower && interior_zero, "local lower bounds lost positive interiors or zero holes");
}

void same_density_geometry(const sowilo::DensityGrid &a, const sowilo::DensityGrid &b) {
    check(a.index_to_object.columns == b.index_to_object.columns &&
              a.object_to_index.columns == b.object_to_index.columns,
          "density affine maps differ");
    for (unsigned i = 0; i < 8; ++i) {
        const auto p = sowilo::volume_corner(a.hierarchy.bounds, i), q = sowilo::volume_corner(b.hierarchy.bounds, i);
        check(p[0] == q[0] && p[1] == q[1] && p[2] == q[2], "density interpolation bounds differ");
    }
    check(a.hierarchy.majorants.size() == b.hierarchy.majorants.size(), "density majorant topology differs");
    for (std::size_t i = 0; i < a.hierarchy.majorants.size(); ++i)
        check(a.hierarchy.majorants[i].maximum == b.hierarchy.majorants[i].maximum &&
                  a.hierarchy.majorants[i].children == b.hierarchy.majorants[i].children &&
                  a.hierarchy.majorants[i].minimum == b.hierarchy.majorants[i].minimum &&
                  a.hierarchy.majorants[i].average == b.hierarchy.majorants[i].average,
              "density statistics differ");
}
void nano_file_roundtrip(Device &device) {
    const auto path =
        std::filesystem::temp_directory_path() /
        ("sowilo-nano-volume-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) + ".nvdb");
    struct Cleanup {
        std::filesystem::path path;
        ~Cleanup() {
            std::error_code e;
            std::filesystem::remove(path, e);
        }
    } cleanup{path};
    nanovdb::tools::build::FloatGrid source(0.f, "density");
    source.getAccessor().setValue({-1, 2, 3}, .7f);
    source.tree().root().addTile<2>({256, 0, 0}, .2f, false);
    source.setTransform(.1, nanovdb::Vec3d(1e12, -2., 3.));
    auto handle = nanovdb::tools::createNanoGrid(source, nanovdb::tools::StatsMode::Disable, nanovdb::CheckMode::Full);
    sowilo::Mat4 map = runes::identity_matrix<4>();
    for (unsigned i = 0; i < 3; ++i) {
        map(i, i) = .1f;
        map(i, 3) = float(source.map().mVecD[i]);
    }
    const auto expected = sowilo::prepare_density_grid(handle, map);
    for (const auto codec : {nanovdb::io::Codec::NONE, nanovdb::io::Codec::ZIP}) {
        nanovdb::io::writeGrid(path.string(), handle, codec);
        const auto loaded = sowilo::make_density_grid(sowilo::load_nvdb_grid(path));
        check(loaded->nano.words == expected.nano.words && loaded->nano.root_byte == expected.nano.root_byte,
              "NanoVDB file roundtrip changed density serialization");
        same_density_geometry(*loaded, expected);
        check(loaded->hierarchy.bounds.max[0] > 256.f, "NanoVDB inactive nonzero tile lost");
        for (const auto c : std::array<int3, 3>{{{-1, 2, 3}, {256, 0, 0}, {1000, 1000, 1000}}})
            check(probe(device, *loaded, c) == source.tree().getValue({c[0], c[1], c[2]}),
                  "imported device value differs from NanoVDB source");
    }
    auto rejects_file = [&](const char *message, const std::string &name = "density") {
        bool rejected = false;
        try {
            (void)sowilo::make_density_grid(sowilo::load_nvdb_grid(path, name));
        } catch (const std::exception &) {
            rejected = true;
        }
        check(rejected, message);
    };
    nanovdb::tools::build::FloatGrid auxiliary(0.f, "auxiliary");
    auxiliary.getAccessor().setValue({-1, 2, 3}, .4f);
    std::vector<nanovdb::GridHandle<>> handles;
    handles.push_back(nanovdb::tools::createNanoGrid(auxiliary));
    // Default statistics give the inactive-only upper node an empty active bbox.
    // Its nonzero density still contributes at the location stored in the root tile.
    handles.push_back(nanovdb::tools::createNanoGrid(source));
    // MSVC cannot deduce NanoVDB's variadic container-template parameter here.
    nanovdb::io::writeGrids<nanovdb::HostBuffer, std::vector>(path.string(), handles, nanovdb::io::Codec::ZIP);
    const auto named = sowilo::make_density_grid(sowilo::load_nvdb_grid(path));
    same_density_geometry(*named, expected);
    check(probe(device, *named, {-1, 2, 3}) == .7f,
          "default NanoVDB grid name selected the first grid instead of density");
    check(probe(device, *sowilo::make_density_grid(sowilo::load_nvdb_grid(path, "auxiliary")), {-1, 2, 3}) == .4f,
          "explicit NanoVDB grid name was ignored");
    rejects_file("unknown NanoVDB grid accepted", "missing");

    // Valid empty and constant-tile-only files have no leaf nodes.
    for (bool tiled : {false, true}) {
        nanovdb::tools::build::FloatGrid sparse(0.f, "density");
        if (tiled) sparse.tree().root().addTile<1>({256, 0, 0}, .2f, false);
        const auto native =
            nanovdb::tools::createNanoGrid(sparse, nanovdb::tools::StatsMode::All, nanovdb::CheckMode::Full);
        nanovdb::io::writeGrid(path.string(), native, nanovdb::io::Codec::ZIP);
        const auto loaded = sowilo::make_density_grid(sowilo::load_nvdb_grid(path));
        const auto no_stats = nanovdb::tools::createNanoGrid(sparse, nanovdb::tools::StatsMode::Disable);
        same_density_geometry(*loaded, sowilo::prepare_density_grid(no_stats, runes::identity_matrix<4>()));
        check(loaded->empty() == !tiled, "empty or tile-only NanoVDB support changed");
        for (const auto c : std::array<int3, 3>{{{256, 0, 0}, {263, 7, 7}, {264, 0, 0}}})
            check(probe(device, *loaded, c) == sparse.tree().getValue({c[0], c[1], c[2]}),
                  "empty or tile-only NanoVDB device density changed");
    }

    nanovdb::tools::build::Int32Grid integers(0, "density");
    nanovdb::io::writeGrid(path.string(), nanovdb::tools::createNanoGrid(integers));
    rejects_file("non-FP32 NanoVDB density accepted");
    nanovdb::tools::build::FloatGrid background(1.f, "density");
    nanovdb::io::writeGrid(path.string(), nanovdb::tools::createNanoGrid(background));
    rejects_file("nonzero NanoVDB background accepted");
    for (float value : {-1.f, std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity()}) {
        nanovdb::tools::build::FloatGrid invalid(0.f, "density");
        invalid.tree().root().addTile<1>({0, 0, 0}, value, false);
        invalid.getAccessor().setValue({0, 16, 0}, .25f);
        nanovdb::io::writeGrid(
            path.string(),
            nanovdb::tools::createNanoGrid(invalid, nanovdb::tools::StatsMode::Disable, nanovdb::CheckMode::Full));
        rejects_file("invalid inactive NanoVDB density accepted from file");
    }
    nanovdb::io::writeGrid(path.string(), handle);
    std::filesystem::resize_file(path, std::filesystem::file_size(path) / 2);
    rejects_file("truncated NanoVDB container accepted");
    // Keep a structurally valid tree, but alter a voxel without updating its full checksum.
    handle.grid<float>()->tree().getFirstLeaf()->setValueOnly(nanovdb::Coord(-1, 2, 3), .9f);
    nanovdb::io::writeGrid(path.string(), handle);
    rejects_file("NanoVDB checksum corruption accepted");
    // A missing checksum must not let a bad child offset reach the tree validator.
    handle.grid<float>()->data()->mChecksum.disable();
    auto *tile = handle.grid<float>()->tree().root().data()->tile(0);
    check(tile->isChild(), "NanoVDB corruption fixture has no child");
    tile->child = std::int64_t(handle.bufferSize());
    nanovdb::io::writeGrid(path.string(), handle);
    rejects_file("out-of-buffer NanoVDB child accepted without a checksum");
}
void reader(Device &device) {
    nanovdb::tools::build::FloatGrid source(0.f, "density");
    auto &root = source.tree().root();
    root.addTile<3>({4096, 0, 0}, .25f, true);
    root.addTile<2>({-256, -256, -256}, .5f, false); // inactive nonzero tile is still density
    root.addTile<1>({16, 0, 0}, 1.f, true);
    auto accessor = source.getAccessor();
    const std::array<nanovdb::Coord, 11> edits{{{-1, -1, -1},
                                                {0, 0, 0},
                                                {7, 7, 7},
                                                {8, 8, 8},
                                                {127, 127, 127},
                                                {128, 128, 128},
                                                {-8, -8, -8},
                                                {-9, -9, -9},
                                                {4095, 1, 1},
                                                {-129, -129, -129},
                                                {24, 0, 0}}};
    for (unsigned i = 0; i < edits.size(); ++i) accessor.setValue(edits[i], .1f * (i + 1));
    auto handle = nanovdb::tools::createNanoGrid(source, nanovdb::tools::StatsMode::Disable);
    const auto bytes = std::span(reinterpret_cast<const std::byte *>(handle.data()), std::size_t(handle.bufferSize()));
    auto grid = sowilo::prepare_density_grid(handle, runes::identity_matrix<4>());
    auto native = handle.grid<float>()->getAccessor();
    nanovdb::math::SampleFromVoxels<decltype(native), 1, false> sample(native);
    std::vector<float3> points;
    for (const auto p : edits)
        for (float d : {0.f, -.25f, .25f, .75f}) points.push_back({p[0] + d, p[1] - d, p[2] + d});
    for (const auto p :
         std::array<float3, 5>{{{4096, 0, 0}, {4200, .5f, .5f}, {-200, -200, -200}, {16, 0, 0}, {1000, 1000, 1000}}})
        points.push_back(p);
    std::mt19937 rng(123);
    std::uniform_real_distribution<float> random(-260.f, 260.f);
    for (unsigned i = 0; i < 96; ++i) points.push_back({random(rng), random(rng), random(rng)});
    auto input = require(device.create_buffer<float3>(points));
    auto data = require(device.create_buffer<std::uint32_t>(grid.nano.words));
    auto output = device.create_buffer<float>(points.size() * 2);
    // One lane deliberately jumps among all node levels to exercise cache replacement.
    Kernel1D kernel = [=](BufferWrite<float> out) {
        sowilo::dsl::NanoAccessor cached(data, grid.nano.root_byte);
        for_(std::uint32_t(points.size()), [&](UInt i) {
            const auto p = input->read(i);
            out.write(i * 2u, cached.get(cast<int3>(floor(p))));
            out.write(i * 2u + 1u, cached.trilinear(p));
        });
    };
    auto pipeline = require(device.compile(kernel));
    CommandEncoder commands;
    require(commands.dispatch(pipeline(output), 1));
    require(require(device.submit(std::move(commands))).wait());
    const auto results = require(output.download());
    for (unsigned i = 0; i < points.size(); ++i) {
        const auto p = points[i];
        const nanovdb::Coord c(int(std::floor(p[0])), int(std::floor(p[1])), int(std::floor(p[2])));
        check(results[2 * i] == native.getValue(c), "cached FP32/tile read differs from NanoVDB");
        check(std::abs(results[2 * i + 1] - sample(nanovdb::Vec3f(p[0], p[1], p[2]))) < 2e-6f,
              "trilinear read differs from NanoVDB");
        auto at = 0u;
        auto lo = grid.hierarchy.bounds.min, hi = grid.hierarchy.bounds.max;
        while (grid.hierarchy.majorants[at].children) {
            const auto mid = (lo + hi) * .5f;
            unsigned child = 0;
            if (p[0] >= mid[0]) {
                child |= 4;
                lo[0] = mid[0];
            } else
                hi[0] = mid[0];
            if (p[1] >= mid[1]) {
                child |= 2;
                lo[1] = mid[1];
            } else
                hi[1] = mid[1];
            if (p[2] >= mid[2]) {
                child |= 1;
                lo[2] = mid[2];
            } else
                hi[2] = mid[2];
            at = grid.hierarchy.majorants[at].children + child;
        }
        check(results[2 * i + 1] <= grid.hierarchy.majorants[at].maximum, "majorant misses interpolation support");
        check(results[2 * i + 1] >= grid.hierarchy.majorants[at].minimum,
              "minorant misses interpolation support/background");
    }
    nanovdb::tools::build::FloatGrid negative(0.f);
    negative.getAccessor().setValue({0, 0, 0}, -1.f);
    auto invalid_grid = nanovdb::tools::createNanoGrid(negative);
    bool rejected = false;
    try {
        (void)sowilo::prepare_density_grid(invalid_grid, runes::identity_matrix<4>());
    } catch (const std::runtime_error &) {
        rejected = true;
    }
    check(rejected, "negative density accepted");
    std::cout << "NanoVDB bytes=" << bytes.size()
              << " majorant bytes=" << grid.hierarchy.majorants.size() * sizeof(sowilo::MajorantNode)
              << " queries=" << points.size() << '\n';
}
#if SOWILO_HAS_OPENVDB
void file_roundtrip(Device &device) {
    openvdb::initialize();
    auto source = openvdb::FloatGrid::create(0.f);
    source->setName("density");
    source->tree().setValue({-1, 2, 3}, .7f);
    source->tree().addTile(2, {256, 0, 0}, .2f, false);
    source->setTransform(openvdb::math::Transform::createLinearTransform(.125));
    const auto path =
        std::filesystem::temp_directory_path() /
        ("sowilo-volume-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) + ".vdb");
    struct Cleanup {
        std::filesystem::path path;
        ~Cleanup() {
            std::error_code e;
            std::filesystem::remove(path, e);
        }
    } cleanup{path};
    for (const auto compression : {openvdb::io::COMPRESS_ZIP, openvdb::io::COMPRESS_BLOSC}) {
        openvdb::io::File compressed(path.string());
        compressed.setCompression(compression);
        compressed.write(openvdb::GridPtrVec{source});
        const auto roundtrip = sowilo::make_density_grid(sowilo::load_vdb_grid(path));
        check(probe(device, *roundtrip, int3{-1, 2, 3}) == .7f, "compressed OpenVDB roundtrip lost density");
    }
    openvdb::io::File(path.string()).write(openvdb::GridPtrVec{source});
    const auto loaded = sowilo::make_density_grid(sowilo::load_vdb_grid(path));
    check(loaded->index_to_object(0, 0) == .125f, "OpenVDB affine transform lost");
    check(loaded->hierarchy.bounds.max[0] > 256.f, "inactive nonzero tile lost");
    check(!loaded->empty(), "VDB density disappeared");
    for (const auto c : std::array<int3, 3>{{{-1, 2, 3}, {256, 0, 0}, {1000, 1000, 1000}}})
        check(probe(device, *loaded, c) == source->tree().getValue({c[0], c[1], c[2]}),
              "imported device value differs from OpenVDB");
    // Read affine coefficients directly: subtracting transformed points loses
    // small voxel scales when the grid has a large translation.
    source->setTransform(openvdb::math::Transform::createLinearTransform(.1));
    source->transform().postTranslate(openvdb::Vec3d(1e12, 0., 0.));
    openvdb::io::File(path.string()).write(openvdb::GridPtrVec{source});
    const auto translated = sowilo::make_density_grid(sowilo::load_vdb_grid(path));
    check(translated->index_to_object(0, 0) == .1f && translated->index_to_object(0, 3) == float(1e12),
          "affine coefficient extraction lost voxel scale");
    source->transform().preScale(openvdb::Vec3d(.5, 2., 3.));
    source->transform().postRotate(.37, openvdb::math::Z_AXIS);
    openvdb::io::File(path.string()).write(openvdb::GridPtrVec{source});
    const auto affine_vdb = sowilo::make_density_grid(sowilo::load_vdb_grid(path));
    const auto nano_path = std::filesystem::path(path).replace_extension(".nvdb");
    Cleanup nano_cleanup{nano_path};
    const auto nano = nanovdb::tools::createNanoGrid<openvdb::FloatGrid, float>(
        *source, nanovdb::tools::StatsMode::Disable, nanovdb::CheckMode::Full);
    nanovdb::io::writeGrid(nano_path.string(), nano, nanovdb::io::Codec::ZIP);
    const auto affine_nano = sowilo::make_density_grid(sowilo::load_nvdb_grid(nano_path));
    same_density_geometry(*affine_vdb, *affine_nano);
    for (const auto c : std::array<int3, 3>{{{-1, 2, 3}, {256, 0, 0}, {1000, 1000, 1000}}})
        check(probe(device, *affine_vdb, c) == probe(device, *affine_nano, c),
              "VDB and NanoVDB file imports disagree on device density");
    bool rejected = false;
    try {
        (void)sowilo::make_density_grid(sowilo::load_vdb_grid(path, "missing"));
    } catch (const std::exception &) {
        rejected = true;
    }
    check(rejected, "unknown VDB grid accepted");
    auto rejects_file = [&](openvdb::GridBase::Ptr grid) {
        grid->setName("density");
        openvdb::io::File(path.string()).write(openvdb::GridPtrVec{grid});
        bool failed = false;
        try {
            (void)sowilo::make_density_grid(sowilo::load_vdb_grid(path));
        } catch (const std::exception &) {
            failed = true;
        }
        check(failed, "unsupported OpenVDB grid was accepted");
    };
    rejects_file(openvdb::Int32Grid::create(0));
    rejects_file(openvdb::FloatGrid::create(1.f));
    source->tree().setValue({-1, 2, 3}, std::numeric_limits<float>::quiet_NaN());
    rejects_file(source);
    source->tree().setValue({-1, 2, 3}, .7f);
    source->setTransform(
        openvdb::math::Transform::createFrustumTransform(openvdb::BBoxd({0, 0, 0}, {10, 10, 10}), .5, 10.));
    rejects_file(source);
}
#endif
} // namespace

int main(int argc, char **argv) {
#if defined(_WIN32)
    _set_abort_behavior(0, _WRITE_ABORT_MSG | _CALL_REPORTFAULT);
#if defined(_DEBUG)
    _CrtSetReportMode(_CRT_ASSERT, _CRTDBG_MODE_FILE);
    _CrtSetReportFile(_CRT_ASSERT, _CRTDBG_FILE_STDERR);
    _CrtSetReportMode(_CRT_ERROR, _CRTDBG_MODE_FILE);
    _CrtSetReportFile(_CRT_ERROR, _CRTDBG_FILE_STDERR);
#endif
#endif
    try {
        auto device = sowilo::test::device(argc > 1 ? argv[1] : "interpreter");
        reader(device);
        addressing_and_tiles(device);
        density_contract();
        density_statistics();
        nano_file_roundtrip(device);
#if SOWILO_HAS_OPENVDB
        file_roundtrip(device);
#endif
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
