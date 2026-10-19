#include "assets/vdb/loaders.hpp"
#include "assets/vdb/loaded_grid_source.hpp"
#include <stdexcept>
#if SOWILO_HAS_OPENVDB
#include <openvdb/openvdb.h>
#include <openvdb/io/File.h>
#include <nanovdb/tools/CreateNanoGrid.h>
#include <mutex>
#endif
namespace sowilo {
bool openvdb_enabled() { return SOWILO_HAS_OPENVDB; }
namespace {
LoadedScalarGrid load_vdb(const std::filesystem::path &path, const std::string &name) {
#if SOWILO_HAS_OPENVDB
    static std::once_flag initialized;
    std::call_once(initialized, [] { openvdb::initialize(); });
    openvdb::io::File file(path.string());
    file.open(false);
    auto grid = openvdb::gridPtrCast<openvdb::FloatGrid>(file.readGrid(name));
    file.close();
    if (!grid) throw std::runtime_error("volume grid must be an OpenVDB FloatGrid");
    if (!grid->transform().isLinear()) throw std::runtime_error("volume grid transform must be affine");
    Mat4 index_to_object = runes::identity_matrix<4>();
    const auto matrix = grid->transform().baseMap()->getAffineMap()->getMat4();
    for (unsigned r = 0; r < 3; ++r)
        for (unsigned c = 0; c < 4; ++c) index_to_object(r, c) = float(matrix(c, r));
    // No resampling, quantization or densification. Stats are built separately for transport.
    auto handle = nanovdb::tools::createNanoGrid<openvdb::FloatGrid, float>(*grid, nanovdb::tools::StatsMode::Disable);
    grid.reset();
    auto source = std::make_shared<LoadedScalarGrid::Source>();
    source->openvdb = true;
    source->index_to_object = index_to_object;
    source->handle = std::move(handle);
    return LoadedScalarGrid{std::move(source)};
#else
    (void)path;
    (void)name;
    throw std::runtime_error(".vdb import requires SOWILO_ENABLE_OPENVDB=ON");
    return LoadedScalarGrid{};
#endif
}
} // namespace
LoadedScalarGrid load_vdb_grid(const std::filesystem::path &path, const std::string &name) {
    return load_vdb(path, name);
}
std::shared_ptr<const FieldAsset> load_vdb_field(const std::filesystem::path &path, const std::string &name) {
    return load_vdb_grid(path, name).asset();
}
} // namespace sowilo
