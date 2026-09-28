#pragma once
#include <filesystem>
#include <memory>
#include <string>

namespace sowilo {
struct DensityGrid;

// Import and prepare a named scalar field without loading a scene document.
std::shared_ptr<const DensityGrid> load_vdb_density(const std::filesystem::path &path,
                                                    const std::string &grid_name = "density");
std::shared_ptr<const DensityGrid> load_nvdb_density(const std::filesystem::path &path,
                                                     const std::string &grid_name = "density");
bool openvdb_enabled();
} // namespace sowilo
