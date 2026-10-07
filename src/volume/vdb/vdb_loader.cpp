#include "volume/vdb/loaders.hpp"
#include "volume/density_grid.hpp"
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
template <bool Density> auto load_vdb(const std::filesystem::path &path, const std::string &name) {
#if SOWILO_HAS_OPENVDB
    static std::once_flag initialized;
    std::call_once(initialized, [] { openvdb::initialize(); });
    openvdb::io::File file(path.string());
    file.open(false);
    auto grid = openvdb::gridPtrCast<openvdb::FloatGrid>(file.readGrid(name));
    file.close();
    if (!grid) throw std::runtime_error("volume grid must be an OpenVDB FloatGrid");
    if (!grid->transform().isLinear()) throw std::runtime_error("volume grid transform must be affine");
    if constexpr (Density)
        if (grid->background() != 0.f) throw std::runtime_error("volume density background must be zero");
    Mat4 index_to_object;
    const auto matrix = grid->transform().baseMap()->getAffineMap()->getMat4();
    for (unsigned r = 0; r < 3; ++r)
        for (unsigned c = 0; c < 4; ++c) index_to_object(r, c) = float(matrix(c, r));
    // No resampling, quantization or densification. Stats are built separately for transport.
    auto handle = nanovdb::tools::createNanoGrid<openvdb::FloatGrid, float>(*grid, nanovdb::tools::StatsMode::Disable);
    grid.reset();
    if constexpr (Density)
        return std::make_shared<DensityGrid>(prepare_density_grid(handle, index_to_object));
    else
        return std::make_shared<FieldAsset>(prepare_field_asset(handle, index_to_object));
#else
    (void)path;
    (void)name;
    throw std::runtime_error(".vdb import requires SOWILO_ENABLE_OPENVDB=ON");
    // Keep the template return type available for builds without OpenVDB.
    if constexpr (Density)
        return std::shared_ptr<DensityGrid>{};
    else
        return std::shared_ptr<FieldAsset>{};
#endif
}
} // namespace
std::shared_ptr<const DensityGrid> load_vdb_density(const std::filesystem::path &path, const std::string &name) {
    return load_vdb<true>(path, name);
}
std::shared_ptr<const FieldAsset> load_vdb_field(const std::filesystem::path &path, const std::string &name) {
    return load_vdb<false>(path, name);
}
} // namespace sowilo
