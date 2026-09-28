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
std::shared_ptr<const DensityGrid> load_vdb_density(const std::filesystem::path &path, const std::string &name) {
#if SOWILO_HAS_OPENVDB
    static std::once_flag initialized;
    std::call_once(initialized, [] { openvdb::initialize(); });
    openvdb::io::File file(path.string());
    file.open(false);
    auto grid = openvdb::gridPtrCast<openvdb::FloatGrid>(file.readGrid(name));
    file.close();
    if (!grid) throw std::runtime_error("volume grid must be an OpenVDB FloatGrid");
    if (!grid->transform().isLinear()) throw std::runtime_error("volume grid transform must be affine");
    if (grid->background() != 0.f) throw std::runtime_error("volume density background must be zero");
    Mat4 index_to_object;
    const auto matrix = grid->transform().baseMap()->getAffineMap()->getMat4();
    for (unsigned r = 0; r < 3; ++r)
        for (unsigned c = 0; c < 4; ++c) index_to_object(r, c) = float(matrix(c, r));
    // No resampling, quantization or densification. Stats are built separately for transport.
    auto handle = nanovdb::tools::createNanoGrid<openvdb::FloatGrid, float>(*grid, nanovdb::tools::StatsMode::Disable);
    grid.reset();
    return std::make_shared<DensityGrid>(prepare_density_grid(handle, index_to_object));
#else
    (void)path;
    (void)name;
    throw std::runtime_error(".vdb import requires SOWILO_ENABLE_OPENVDB=ON");
#endif
}
} // namespace sowilo
