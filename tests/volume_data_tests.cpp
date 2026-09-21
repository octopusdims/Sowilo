#include "volume/density_grid.hpp"
#include "volume/vdb_loader.hpp"
#include "volume/nano_reader.hpp"
#include "test_device.hpp"
#include <nanovdb/tools/CreateNanoGrid.h>
#include <nanovdb/math/SampleFromVoxels.h>
#include <chrono>
#include <cstring>
#include <iostream>
#include <random>
#include <span>
#if SOWILO_HAS_OPENVDB
#include <openvdb/io/File.h>
#endif
using namespace runes;
using sowilo::test::require;
namespace {
void check(bool value, const char *message) { if (!value) throw std::runtime_error(message); }
float probe(Device &device, const sowilo::DensityGrid &grid, int3 coordinate) {
    auto data = require(device.create_buffer<std::uint32_t>(grid.words));
    auto output = device.create_buffer<float>(1);
    Kernel1D kernel = [=](BufferWrite<float> out) {
        sowilo::gpu::NanoAccessor reader(data, grid.root_byte);
        out.write(0u, reader.get(Int3{coordinate}));
    };
    const auto pipeline = require(device.compile(kernel)); CommandEncoder commands;
    require(commands.dispatch(pipeline(output), 1));
    require(require(device.submit(std::move(commands))).wait());
    return require(output.download())[0];
}
void addressing_and_tiles(Device &device) {
    nanovdb::tools::build::FloatGrid source(0.f);
    source.getAccessor().setValue({-9,2,3}, .75f);
    auto handle = nanovdb::tools::createNanoGrid(source, nanovdb::tools::StatsMode::Disable);
    const auto data = reinterpret_cast<const std::byte *>(handle.data());
    const auto original = sowilo::prepare_density_grid(handle, {});
    // Put the root after its children to exercise legal negative 64-bit offsets.
    const auto old_root = original.root_byte, new_root = std::uint32_t(handle.bufferSize());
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
    check(probe(device, relocated, {-9,2,3}) == .75f, "negative relative child read failed");

    nanovdb::tools::build::FloatGrid tiled(0.f);
    tiled.tree().root().addTile<3>({4096,0,0}, .25f, true);
    auto tile = nanovdb::tools::createNanoGrid(tiled, nanovdb::tools::StatsMode::Disable);
    const auto compact = sowilo::prepare_density_grid(tile, {});
    check(compact.words.size()*4 < 1024 && compact.majorants.size() == 1,
          "constant 4096-cubed tile lost compact storage or majorants");
}
void density_contract() {
    nanovdb::tools::build::FloatGrid empty(0.f);
    const auto handle = nanovdb::tools::createNanoGrid(empty);
    const auto grid = sowilo::prepare_density_grid(handle, {});
    check(grid.empty() && grid.majorants.size() == 1, "empty grid has nonzero support");
    for (float value : {-1.f, std::numeric_limits<float>::quiet_NaN(),
                        std::numeric_limits<float>::infinity(), std::numeric_limits<float>::max()}) {
        nanovdb::tools::build::FloatGrid source(0.f);
        source.tree().root().addTile<1>({0,0,0}, value, false);
        const auto invalid = nanovdb::tools::createNanoGrid(source, nanovdb::tools::StatsMode::Disable);
        bool rejected = false;
        try { (void)sowilo::prepare_density_grid(invalid, {}); }
        catch (const std::runtime_error &) { rejected = true; }
        check(rejected, "inactive tile violates the density/majorant contract");
    }
}
void reader(Device &device) {
    nanovdb::tools::build::FloatGrid source(0.f, "density");
    auto &root = source.tree().root();
    root.addTile<3>({4096, 0, 0}, .25f, true);
    root.addTile<2>({-256, -256, -256}, .5f, false); // inactive nonzero tile is still density
    root.addTile<1>({16, 0, 0}, 1.f, true);
    auto accessor = source.getAccessor();
    const std::array<nanovdb::Coord, 11> edits{{{-1,-1,-1},{0,0,0},{7,7,7},{8,8,8},
        {127,127,127},{128,128,128},{-8,-8,-8},{-9,-9,-9},{4095,1,1},{-129,-129,-129},{24,0,0}}};
    for (unsigned i = 0; i < edits.size(); ++i) accessor.setValue(edits[i], .1f * (i + 1));
    auto handle = nanovdb::tools::createNanoGrid(source, nanovdb::tools::StatsMode::Disable);
    const auto bytes = std::span(reinterpret_cast<const std::byte *>(handle.data()), std::size_t(handle.bufferSize()));
    auto grid = sowilo::prepare_density_grid(handle, {});
    auto native = handle.grid<float>()->getAccessor();
    nanovdb::math::SampleFromVoxels<decltype(native), 1, false> sample(native);
    std::vector<float3> points;
    for (const auto p : edits) for (float d : {0.f, -.25f, .25f, .75f})
        points.push_back({p[0] + d, p[1] - d, p[2] + d});
    for (const auto p : std::array<float3, 5>{{{4096,0,0},{4200,.5f,.5f},{-200,-200,-200},{16,0,0},{1000,1000,1000}}})
        points.push_back(p);
    std::mt19937 rng(123);
    std::uniform_real_distribution<float> random(-260.f, 260.f);
    for (unsigned i = 0; i < 96; ++i) points.push_back({random(rng), random(rng), random(rng)});
    auto input = require(device.create_buffer<float3>(points));
    auto data = require(device.create_buffer<std::uint32_t>(grid.words));
    auto output = device.create_buffer<float>(points.size() * 2);
    // One lane deliberately jumps among all node levels to exercise cache replacement.
    Kernel1D kernel = [=](BufferWrite<float> out) {
        sowilo::gpu::NanoAccessor cached(data, grid.root_byte);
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
        auto at = 0u; auto lo = grid.bounds.min, hi = grid.bounds.max;
        while (grid.majorants[at].children) {
            const auto mid = (lo + hi) * .5f;
            unsigned child = 0;
            if (p[0] >= mid.x) { child |= 4; lo.x = mid.x; } else hi.x = mid.x;
            if (p[1] >= mid.y) { child |= 2; lo.y = mid.y; } else hi.y = mid.y;
            if (p[2] >= mid.z) { child |= 1; lo.z = mid.z; } else hi.z = mid.z;
            at = grid.majorants[at].children + child;
        }
        check(results[2 * i + 1] <= grid.majorants[at].maximum, "majorant misses interpolation support");
    }
    nanovdb::tools::build::FloatGrid negative(0.f);
    negative.getAccessor().setValue({0,0,0}, -1.f);
    auto invalid_grid = nanovdb::tools::createNanoGrid(negative);
    bool rejected = false;
    try { (void)sowilo::prepare_density_grid(invalid_grid, {}); }
    catch (const std::runtime_error &) { rejected = true; }
    check(rejected, "negative density accepted");
    std::cout << "NanoVDB bytes=" << bytes.size() << " majorant bytes=" << grid.majorants.size() * sizeof(sowilo::MajorantNode)
              << " queries=" << points.size() << '\n';
}
#if SOWILO_HAS_OPENVDB
void file_roundtrip(Device &device) {
    openvdb::initialize();
    auto source = openvdb::FloatGrid::create(0.f); source->setName("density");
    source->tree().setValue({-1,2,3}, .7f);
    source->tree().addTile(2, {256,0,0}, .2f, false);
    source->setTransform(openvdb::math::Transform::createLinearTransform(.125));
    const auto path = std::filesystem::temp_directory_path() / ("sowilo-volume-" +
        std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) + ".vdb");
    struct Cleanup { std::filesystem::path path; ~Cleanup() { std::error_code e; std::filesystem::remove(path, e); } } cleanup{path};
    openvdb::io::File(path.string()).write(openvdb::GridPtrVec{source});
    const auto loaded = sowilo::load_vdb_density(path);
    check(loaded->index_to_object(0,0) == .125f, "OpenVDB affine transform lost");
    check(loaded->bounds.max.x > 256.f, "inactive nonzero tile lost");
    check(!loaded->empty(), "VDB density disappeared");
    for (const auto c : std::array<int3,3>{{{-1,2,3},{256,0,0},{1000,1000,1000}}})
        check(probe(device, *loaded, c) == source->tree().getValue({c[0],c[1],c[2]}),
              "imported device value differs from OpenVDB");
    // Read affine coefficients directly: subtracting transformed points loses
    // small voxel scales when the grid has a large translation.
    source->setTransform(openvdb::math::Transform::createLinearTransform(.1));
    source->transform().postTranslate(openvdb::Vec3d(1e12, 0., 0.));
    openvdb::io::File(path.string()).write(openvdb::GridPtrVec{source});
    const auto translated = sowilo::load_vdb_density(path);
    check(translated->index_to_object(0,0) == .1f &&
          translated->index_to_object(0,3) == float(1e12), "affine coefficient extraction lost voxel scale");
    bool rejected = false;
    try { (void)sowilo::load_vdb_density(path, "missing"); } catch (const std::exception &) { rejected = true; }
    check(rejected, "unknown VDB grid accepted");
    auto rejects_file = [&](openvdb::GridBase::Ptr grid) {
        grid->setName("density");
        openvdb::io::File(path.string()).write(openvdb::GridPtrVec{grid});
        bool failed = false;
        try { (void)sowilo::load_vdb_density(path); } catch (const std::exception &) { failed = true; }
        check(failed, "unsupported OpenVDB grid was accepted");
    };
    rejects_file(openvdb::Int32Grid::create(0));
    rejects_file(openvdb::FloatGrid::create(1.f));
    source->tree().setValue({-1,2,3}, std::numeric_limits<float>::quiet_NaN());
    rejects_file(source);
    source->tree().setValue({-1,2,3}, .7f);
    source->setTransform(openvdb::math::Transform::createFrustumTransform(
        openvdb::BBoxd({0,0,0},{10,10,10}), .5, 10.));
    rejects_file(source);
}
#endif
}
int main(int argc, char **argv) {
    try {
        auto device = sowilo::test::device(argc > 1 ? argv[1] : "interpreter");
        reader(device);
        addressing_and_tiles(device);
        density_contract();
#if SOWILO_HAS_OPENVDB
        file_roundtrip(device);
#endif
        return 0;
    } catch (const std::exception &e) { std::cerr << e.what() << '\n'; return 1; }
}
