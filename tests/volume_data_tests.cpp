#include "volume/density_grid.hpp"
#include "volume/nano_reader.hpp"
#include "test_device.hpp"
#include <nanovdb/tools/CreateNanoGrid.h>
#include <nanovdb/math/SampleFromVoxels.h>
#include <chrono>
#include <cstring>
#include <iostream>
#include <random>
#if SOWILO_HAS_OPENVDB
#include <openvdb/io/File.h>
#endif
using namespace runes;
using sowilo::test::require;
namespace {
void check(bool value, const char *message) { if (!value) throw std::runtime_error(message); }
void invalid(std::vector<std::byte> bytes, std::size_t at, auto value) {
    std::memcpy(bytes.data() + at, &value, sizeof(value));
    try { (void)sowilo::prepare_density_grid(bytes, {}); }
    catch (const std::runtime_error &) { return; }
    throw std::runtime_error("invalid NanoVDB resource was accepted at " + std::to_string(at));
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
    auto grid = sowilo::prepare_density_grid(bytes, {});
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
    std::vector<std::byte> corrupt(bytes.begin(), bytes.end());
    invalid(corrupt, 0, std::uint64_t{0});
    invalid(corrupt, 32, std::uint64_t{128});
    invalid(corrupt, 672 + 24, std::int64_t{-1000});
    invalid(corrupt, grid.root_byte + 28, 1.f);
    invalid(corrupt, grid.root_byte + 24, std::uint32_t{0xffffffff});
    invalid(corrupt, grid.root_byte + 64 + 8, std::numeric_limits<std::int64_t>::max());
    nanovdb::tools::build::FloatGrid negative(0.f);
    negative.getAccessor().setValue({0,0,0}, -1.f);
    auto invalid_grid = nanovdb::tools::createNanoGrid(negative);
    bool rejected = false;
    try { (void)sowilo::prepare_density_grid({reinterpret_cast<const std::byte *>(invalid_grid.data()),
                                            std::size_t(invalid_grid.bufferSize())}, {}); }
    catch (const std::runtime_error &) { rejected = true; }
    check(rejected, "negative density accepted");
    std::cout << "NanoVDB bytes=" << bytes.size() << " majorant bytes=" << grid.majorants.size() * sizeof(sowilo::MajorantNode)
              << " queries=" << points.size() << '\n';
}
#if SOWILO_HAS_OPENVDB
void file_roundtrip() {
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
    bool rejected = false;
    try { (void)sowilo::load_vdb_density(path, "missing"); } catch (const std::exception &) { rejected = true; }
    check(rejected, "unknown VDB grid accepted");
}
#endif
}
int main(int argc, char **argv) {
    try {
        auto device = sowilo::test::device(argc > 1 ? argv[1] : "interpreter");
        reader(device);
#if SOWILO_HAS_OPENVDB
        file_roundtrip();
#endif
        return 0;
    } catch (const std::exception &e) { std::cerr << e.what() << '\n'; return 1; }
}
