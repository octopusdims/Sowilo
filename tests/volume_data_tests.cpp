#include "volume/density_grid.hpp"
#include "volume/vdb/loaders.hpp"
#include "volume/vdb/nano_reader.hpp"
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
        sowilo::gpu::NanoAccessor reader(data, grid.nano.root_byte);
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
    const auto original = sowilo::prepare_density_grid(handle, {});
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
    const auto relocated = sowilo::prepare_density_grid(relocated_handle, {});
    check(probe(device, relocated, {-9, 2, 3}) == .75f, "negative relative child read failed");

    nanovdb::tools::build::FloatGrid tiled(0.f);
    tiled.tree().root().addTile<3>({4096, 0, 0}, .25f, true);
    auto tile = nanovdb::tools::createNanoGrid(tiled, nanovdb::tools::StatsMode::Disable);
    const auto compact = sowilo::prepare_density_grid(tile, {});
    check(compact.nano.words.size() * 4 < 1024 &&
              compact.hierarchy.majorants.size() * sizeof(sowilo::MajorantNode) < 4 * 1024 * 1024,
          "constant 4096-cubed tile lost compact storage or majorants");
}
void density_contract() {
    nanovdb::tools::build::FloatGrid empty(0.f);
    const auto handle = nanovdb::tools::createNanoGrid(empty);
    const auto grid = sowilo::prepare_density_grid(handle, {});
    check(grid.empty() && grid.hierarchy.majorants.size() == 1, "empty grid has nonzero support");
    for (float value : {-1.f, std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity(),
                        std::numeric_limits<float>::max()}) {
        nanovdb::tools::build::FloatGrid source(0.f);
        source.tree().root().addTile<1>({0, 0, 0}, value, false);
        const auto invalid = nanovdb::tools::createNanoGrid(source, nanovdb::tools::StatsMode::Disable);
        bool rejected = false;
        try {
            (void)sowilo::prepare_density_grid(invalid, {});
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
    const auto grid = sowilo::prepare_density_grid(handle, {});
    auto accessor = handle.grid<float>()->getAccessor();
    bool positive_lower = false, interior_zero = false;
    auto visit = [&](auto &self, unsigned index, sowilo::VolumeBounds bounds) -> void {
        const auto &node = grid.hierarchy.majorants[index];
        check(node.minimum >= 0.f && node.average >= node.minimum && node.average <= node.maximum,
              "invalid density statistics ordering");
        if (node.children) {
            const auto mid = (bounds.min + bounds.max) * .5f;
            for (unsigned c = 0; c < 8; ++c)
                self(self, node.children + c,
                     {{c & 4 ? mid.x : bounds.min.x, c & 2 ? mid.y : bounds.min.y, c & 1 ? mid.z : bounds.min.z},
                      {c & 4 ? bounds.max.x : mid.x, c & 2 ? bounds.max.y : mid.y, c & 1 ? bounds.max.z : mid.z}});
            return;
        }
        // Every interpolated value is a convex combination of these corners.
        // Check the full stencil independently of the builder's sparse coverage.
        for (int x = int(std::floor(bounds.min.x)); x <= int(std::ceil(bounds.max.x)); ++x)
            for (int y = int(std::floor(bounds.min.y)); y <= int(std::ceil(bounds.max.y)); ++y)
                for (int z = int(std::floor(bounds.min.z)); z <= int(std::ceil(bounds.max.z)); ++z) {
                    const float value = accessor.getValue({x, y, z});
                    check(value >= node.minimum && value <= node.maximum, "local bounds miss a trilinear corner");
                }
        positive_lower |= node.minimum > 1.f;
        if (bounds.min.x <= -3 && bounds.max.x >= -3 && bounds.min.y <= -3 && bounds.max.y >= -3 &&
            bounds.min.z <= -3 && bounds.max.z >= -3)
            interior_zero |= node.minimum == 0.f;
    };
    visit(visit, 0, grid.hierarchy.bounds);
    check(positive_lower && interior_zero, "local lower bounds lost positive interiors or zero holes");
}
void voxel_aligned_statistics() {
    using namespace sowilo;
    nanovdb::tools::build::FloatGrid source(0.f);
    auto writer = source.getAccessor();
    for (int x = -16; x < 16; ++x)
        for (int y = -8; y < 16; ++y)
            for (int z = -8; z < 8; ++z) writer.setValue({x, y, z}, 2.f + .01f * x);
    const auto handle = nanovdb::tools::createNanoGrid(source, nanovdb::tools::StatsMode::Disable);
    const auto tree = build_density_hierarchy(handle, {.grid = VolumeControlGrid::Voxel8});
    auto reader = handle.grid<float>()->getAccessor();
    bool zero_mean_with_halo = false, mean_differs_from_stencil = false;
    auto visit = [&](auto &self, unsigned index, Vec3 low, Vec3 high) -> void {
        const auto &node = tree.majorants[index];
        if (node.children) {
            const auto mid = (low + high) * .5f;
            for (unsigned c = 0; c < 8; ++c)
                self(self, node.children + c, {c & 4 ? mid.x : low.x, c & 2 ? mid.y : low.y, c & 1 ? mid.z : low.z},
                     {c & 4 ? high.x : mid.x, c & 2 ? high.y : mid.y, c & 1 ? high.z : mid.z});
            return;
        }
        check(std::fmod(low.x, 8.f) == 0.f && std::fmod(low.y, 8.f) == 0.f && std::fmod(low.z, 8.f) == 0.f,
              "control cell is not source-voxel aligned");
        check(high.x - low.x >= 8 && high.y - low.y == high.x - low.x && high.z - low.z == high.x - low.x,
              "voxel control cell has incorrect dimensions");
        double sum = 0., stencil_sum = 0.;
        unsigned count = 0, stencil_count = 0;
        for (int x = int(low.x) - 1; x <= int(high.x) + 1; ++x)
            for (int y = int(low.y) - 1; y <= int(high.y) + 1; ++y)
                for (int z = int(low.z) - 1; z <= int(high.z) + 1; ++z) {
                    const auto v = reader.getValue({x, y, z});
                    check(v >= node.minimum && v <= node.maximum, "aligned bound misses interpolation halo");
                    stencil_sum += v;
                    ++stencil_count;
                    if (x >= low.x && x < high.x && y >= low.y && y < high.y && z >= low.z && z < high.z) {
                        sum += v;
                        ++count;
                    }
                }
        check(std::abs(node.average - sum / count) < 2e-7, "owned 8^3 mean contains halo or excludes zero voxels");
        zero_mean_with_halo |= node.average == 0.f && node.maximum > 0.f;
        mean_differs_from_stencil |= std::abs(node.average - stencil_sum / stencil_count) > .01;
    };
    visit(visit, 0, tree.bounds.min, tree.bounds.max);
    check(zero_mean_with_halo && mean_differs_from_stencil, "aligned fixture misses boundary-mean cases");
    bool rejected = false;
    try {
        (void)build_density_hierarchy(handle, {.resolution = 4, .grid = VolumeControlGrid::Voxel8});
    } catch (const std::invalid_argument &) {
        rejected = true;
    }
    check(rejected, "voxel8 silently accepted a conflicting cell resolution");
}
void sparse_voxel_statistics() {
    using namespace sowilo;
    nanovdb::tools::build::FloatGrid source(0.f);
    auto writer = source.getAccessor();
    writer.setValue({0, 0, 0}, 1.f);
    writer.setValue({4096, 0, 0}, 2.f);
    const auto handle = nanovdb::tools::createNanoGrid(source, nanovdb::tools::StatsMode::Disable);
    for (auto kind : {VolumeControlKind::Constant, VolumeControlKind::TrilinearContinuous,
                      VolumeControlKind::TrilinearDiscontinuous}) {
        const auto tree = build_density_hierarchy(handle, {.kind = kind, .grid = VolumeControlGrid::Voxel8});
        check(tree.majorants.size() < 1024, "sparse voxel control tree expanded empty space");
        const auto &root = tree.majorants.front();
        const double extent = tree.bounds.max.x - tree.bounds.min.x;
        check(std::abs(double(root.average) * extent * extent * extent - 3.) < 1e-6,
              "sparse voxel mean lost owned density");
        check(root.minimum == 0.f && root.maximum >= 2.f, "sparse voxel bounds lost empty space or density");
    }
    nanovdb::tools::build::FloatGrid tiled(0.f);
    tiled.tree().root().addTile<2>({0, 0, 0}, 2.f, false);
    const auto tile = nanovdb::tools::createNanoGrid(tiled, nanovdb::tools::StatsMode::Disable);
    const auto tree = build_density_hierarchy(tile, {.grid = VolumeControlGrid::Voxel8});
    const double extent = tree.bounds.max.x - tree.bounds.min.x;
    check(std::abs(double(tree.majorants.front().average) * extent * extent * extent - 2. * 128 * 128 * 128) < 1e-6,
          "sparse voxel tree lost an inactive constant tile");
}
void same_density_geometry(const sowilo::DensityGrid &a, const sowilo::DensityGrid &b) {
    check(a.index_to_object.values == b.index_to_object.values && a.object_to_index.values == b.object_to_index.values,
          "density affine maps differ");
    for (unsigned i = 0; i < 8; ++i) {
        const auto p = sowilo::volume_corner(a.hierarchy.bounds, i), q = sowilo::volume_corner(b.hierarchy.bounds, i);
        check(p.x == q.x && p.y == q.y && p.z == q.z, "density interpolation bounds differ");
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
    sowilo::Mat4 map;
    for (unsigned i = 0; i < 3; ++i) {
        map(i, i) = .1f;
        map(i, 3) = float(source.map().mVecD[i]);
    }
    const auto expected = sowilo::prepare_density_grid(handle, map);
    for (const auto codec : {nanovdb::io::Codec::NONE, nanovdb::io::Codec::ZIP}) {
        nanovdb::io::writeGrid(path.string(), handle, codec);
        const auto loaded = sowilo::load_nvdb_density(path);
        check(loaded->nano.words == expected.nano.words && loaded->nano.root_byte == expected.nano.root_byte,
              "NanoVDB file roundtrip changed density serialization");
        same_density_geometry(*loaded, expected);
        check(loaded->hierarchy.bounds.max.x > 256.f, "NanoVDB inactive nonzero tile lost");
        for (const auto c : std::array<int3, 3>{{{-1, 2, 3}, {256, 0, 0}, {1000, 1000, 1000}}})
            check(probe(device, *loaded, c) == source.tree().getValue({c[0], c[1], c[2]}),
                  "imported device value differs from NanoVDB source");
    }
    auto rejects_file = [&](const char *message, const std::string &name = "density") {
        bool rejected = false;
        try {
            (void)sowilo::load_nvdb_density(path, name);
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
    const auto named = sowilo::load_nvdb_density(path);
    same_density_geometry(*named, expected);
    check(probe(device, *named, {-1, 2, 3}) == .7f,
          "default NanoVDB grid name selected the first grid instead of density");
    check(probe(device, *sowilo::load_nvdb_density(path, "auxiliary"), {-1, 2, 3}) == .4f,
          "explicit NanoVDB grid name was ignored");
    rejects_file("unknown NanoVDB grid accepted", "missing");

    // Valid empty and constant-tile-only files have no leaf nodes.
    for (bool tiled : {false, true}) {
        nanovdb::tools::build::FloatGrid sparse(0.f, "density");
        if (tiled) sparse.tree().root().addTile<1>({256, 0, 0}, .2f, false);
        const auto native =
            nanovdb::tools::createNanoGrid(sparse, nanovdb::tools::StatsMode::All, nanovdb::CheckMode::Full);
        nanovdb::io::writeGrid(path.string(), native, nanovdb::io::Codec::ZIP);
        const auto loaded = sowilo::load_nvdb_density(path);
        const auto no_stats = nanovdb::tools::createNanoGrid(sparse, nanovdb::tools::StatsMode::Disable);
        same_density_geometry(*loaded, sowilo::prepare_density_grid(no_stats, {}));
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
    auto grid = sowilo::prepare_density_grid(handle, {});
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
        sowilo::gpu::NanoAccessor cached(data, grid.nano.root_byte);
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
            if (p[0] >= mid.x) {
                child |= 4;
                lo.x = mid.x;
            } else
                hi.x = mid.x;
            if (p[1] >= mid.y) {
                child |= 2;
                lo.y = mid.y;
            } else
                hi.y = mid.y;
            if (p[2] >= mid.z) {
                child |= 1;
                lo.z = mid.z;
            } else
                hi.z = mid.z;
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
        (void)sowilo::prepare_density_grid(invalid_grid, {});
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
    openvdb::io::File(path.string()).write(openvdb::GridPtrVec{source});
    const auto loaded = sowilo::load_vdb_density(path);
    check(loaded->index_to_object(0, 0) == .125f, "OpenVDB affine transform lost");
    check(loaded->hierarchy.bounds.max.x > 256.f, "inactive nonzero tile lost");
    check(!loaded->empty(), "VDB density disappeared");
    for (const auto c : std::array<int3, 3>{{{-1, 2, 3}, {256, 0, 0}, {1000, 1000, 1000}}})
        check(probe(device, *loaded, c) == source->tree().getValue({c[0], c[1], c[2]}),
              "imported device value differs from OpenVDB");
    // Read affine coefficients directly: subtracting transformed points loses
    // small voxel scales when the grid has a large translation.
    source->setTransform(openvdb::math::Transform::createLinearTransform(.1));
    source->transform().postTranslate(openvdb::Vec3d(1e12, 0., 0.));
    openvdb::io::File(path.string()).write(openvdb::GridPtrVec{source});
    const auto translated = sowilo::load_vdb_density(path);
    check(translated->index_to_object(0, 0) == .1f && translated->index_to_object(0, 3) == float(1e12),
          "affine coefficient extraction lost voxel scale");
    source->transform().preScale(openvdb::Vec3d(.5, 2., 3.));
    source->transform().postRotate(.37, openvdb::math::Z_AXIS);
    openvdb::io::File(path.string()).write(openvdb::GridPtrVec{source});
    const auto affine_vdb = sowilo::load_vdb_density(path);
    const auto nano_path = std::filesystem::path(path).replace_extension(".nvdb");
    Cleanup nano_cleanup{nano_path};
    const auto nano = nanovdb::tools::createNanoGrid<openvdb::FloatGrid, float>(
        *source, nanovdb::tools::StatsMode::Disable, nanovdb::CheckMode::Full);
    nanovdb::io::writeGrid(nano_path.string(), nano, nanovdb::io::Codec::ZIP);
    const auto affine_nano = sowilo::load_nvdb_density(nano_path);
    same_density_geometry(*affine_vdb, *affine_nano);
    for (const auto c : std::array<int3, 3>{{{-1, 2, 3}, {256, 0, 0}, {1000, 1000, 1000}}})
        check(probe(device, *affine_vdb, c) == probe(device, *affine_nano, c),
              "VDB and NanoVDB file imports disagree on device density");
    bool rejected = false;
    try {
        (void)sowilo::load_vdb_density(path, "missing");
    } catch (const std::exception &) {
        rejected = true;
    }
    check(rejected, "unknown VDB grid accepted");
    auto rejects_file = [&](openvdb::GridBase::Ptr grid) {
        grid->setName("density");
        openvdb::io::File(path.string()).write(openvdb::GridPtrVec{grid});
        bool failed = false;
        try {
            (void)sowilo::load_vdb_density(path);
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
void trilinear_control_bounds() {
    using namespace sowilo;
    nanovdb::tools::build::FloatGrid source(0.f);
    auto accessor = source.getAccessor();
    for (int x = -9; x < 8; ++x)
        for (int y = -4; y < 7; ++y)
            for (int z = -2; z < 6; ++z)
                if ((x * x + 3 * y * y + 5 * z * z) % 7)
                    accessor.setValue({x, y, z}, float(.1 + .007 * (x + 10) * (y + 5) + .002 * z * z));
    auto handle = nanovdb::tools::createNanoGrid(source, nanovdb::tools::StatsMode::Disable);
    const auto grid = prepare_density_grid(handle, {});
    auto native = handle.grid<float>()->getAccessor();
    auto sampler = nanovdb::math::createSampler<1>(native);
    for (auto kind : {VolumeControlKind::TrilinearContinuous, VolumeControlKind::TrilinearDiscontinuous}) {
        const auto prepared = rebuild_density_hierarchy(grid.nano, {kind, 4});
        auto visit = [&](auto &self, unsigned index, Vec3 low, Vec3 high) -> void {
            const auto &node = prepared.majorants[index];
            if (node.children) {
                const auto mid = (low + high) * .5f;
                for (unsigned c = 0; c < 8; ++c)
                    self(self, node.children + c,
                         {(c & 4) ? mid.x : low.x, (c & 2) ? mid.y : low.y, (c & 1) ? mid.z : low.z},
                         {(c & 4) ? high.x : mid.x, (c & 2) ? high.y : mid.y, (c & 1) ? high.z : mid.z});
                return;
            }
            const auto &control = prepared.controls[index];
            for (unsigned x = 0; x <= 4; ++x)
                for (unsigned y = 0; y <= 4; ++y)
                    for (unsigned z = 0; z <= 4; ++z) {
                        const double u[]{x * .25, y * .25, z * .25};
                        double value = 0.;
                        for (unsigned c = 0; c < 8; ++c)
                            value += control.corners[c] * ((c & 4) ? u[0] : 1 - u[0]) * ((c & 2) ? u[1] : 1 - u[1]) *
                                     ((c & 1) ? u[2] : 1 - u[2]);
                        const nanovdb::Vec3d p{low.x + (high.x - low.x) * u[0], low.y + (high.y - low.y) * u[1],
                                               low.z + (high.z - low.z) * u[2]};
                        const double actual = sampler(p), residual = actual - value;
                        check(residual >= control.residual_minimum && residual <= control.residual_maximum,
                              "trilinear residual escaped signed bound");
                        if (kind == VolumeControlKind::TrilinearContinuous && (x == 0 || x == 4) &&
                            (y == 0 || y == 4) && (z == 0 || z == 4))
                            check(std::abs(value - actual) < 2e-7,
                                  "shared corner does not match native density interpolation");
                    }
        };
        visit(visit, 0, grid.hierarchy.bounds.min, grid.hierarchy.bounds.max);
    }
    std::cout << "trilinear signed bounds and shared corners passed\n";
}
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
        voxel_aligned_statistics();
        sparse_voxel_statistics();
        trilinear_control_bounds();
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
