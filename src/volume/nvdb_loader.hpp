#pragma once
#include <filesystem>
#include <memory>
#include <string>

namespace sowilo {
struct DensityGrid;
std::shared_ptr<const DensityGrid> load_nvdb_density(const std::filesystem::path &path,
                                                  const std::string &grid_name = "density");
} // namespace sowilo
