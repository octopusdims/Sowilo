#pragma once
#include "surface/material.hpp"
#include "texture/program.hpp"
#include <memory>

namespace runes { class Device; }
namespace sowilo {
struct MaterialResources;
// One synchronous build. Material/texture inputs are borrowed until upload
// returns; instance-to-material resolution belongs to the scene caller.
class MaterialPreparation {
    struct Impl;
    std::unique_ptr<Impl> impl_;
public:
    MaterialPreparation(const std::vector<Material> &, TextureInputs, StartupMetrics * = nullptr, bool spectral = false);
    ~MaterialPreparation();
    void add_alpha_program(std::optional<FloatTextureRef>, const std::string &context);
    [[nodiscard]] MaterialResources upload(const runes::Device &) &&;
};
} // namespace sowilo
