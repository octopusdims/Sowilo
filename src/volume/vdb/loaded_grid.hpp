#pragma once
#include "volume/field_asset.hpp"
#include <memory>

namespace sowilo {
// Owned file grid. The NanoVDB handle stays private to density adoption; the
// public pixels are the copied scalar asset, not a density hierarchy.
class LoadedScalarGrid {
  public:
    struct Source;
    LoadedScalarGrid() = default;
    explicit LoadedScalarGrid(std::shared_ptr<Source> source) : source_(std::move(source)) {}
    [[nodiscard]] std::shared_ptr<const FieldAsset> asset() const;
    [[nodiscard]] const Source &source() const;

  private:
    std::shared_ptr<Source> source_;
};
} // namespace sowilo
