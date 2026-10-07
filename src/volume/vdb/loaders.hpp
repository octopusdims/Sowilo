#pragma once
#include <filesystem>
#include <memory>
#include <string>

namespace sowilo {
struct DensityGrid;
struct FieldAsset;

// General attributes preserve signed values, inactive tiles and background.
std::shared_ptr<const FieldAsset> load_vdb_field(const std::filesystem::path &path,
                                                 const std::string &grid_name = "density");
std::shared_ptr<const FieldAsset> load_nvdb_field(const std::filesystem::path &path,
                                                  const std::string &grid_name = "density");

// Import and prepare a named scalar field without loading a scene document.
std::shared_ptr<const DensityGrid> load_vdb_density(const std::filesystem::path &path,
                                                    const std::string &grid_name = "density");
std::shared_ptr<const DensityGrid> load_nvdb_density(const std::filesystem::path &path,
                                                     const std::string &grid_name = "density");
bool openvdb_enabled();
} // namespace sowilo
