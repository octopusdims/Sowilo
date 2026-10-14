#pragma once
#include "volume/vdb/loaded_grid.hpp"
#include <filesystem>
#include <memory>
#include <string>

namespace sowilo {
struct FieldAsset;

// File readers return the scalar grid. Density constraints and the hierarchy
// are applied by make_density_grid.
[[nodiscard]] LoadedScalarGrid load_vdb_grid(const std::filesystem::path &path,
                                             const std::string &grid_name = "density");
[[nodiscard]] LoadedScalarGrid load_nvdb_grid(const std::filesystem::path &path,
                                              const std::string &grid_name = "density");
[[nodiscard]] std::shared_ptr<const FieldAsset> load_vdb_field(const std::filesystem::path &path,
                                                               const std::string &grid_name = "density");
[[nodiscard]] std::shared_ptr<const FieldAsset> load_nvdb_field(const std::filesystem::path &path,
                                                                const std::string &grid_name = "density");
bool openvdb_enabled();
} // namespace sowilo
