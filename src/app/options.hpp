#pragma once
#include <cstdint>
#include <filesystem>
#include <span>
#include <string>
#include <string_view>

namespace sowilo {
struct RenderOptions {
    std::filesystem::path scene, output;
    std::string backend{"vulkan"};
    std::uint32_t width{640}, height{640}, spp{256}, depth{8}, seed{0}, batch_spp{8};
    float exposure{};
    bool preview{};
};
[[nodiscard]] RenderOptions parse_render_options(std::span<const std::string_view>);
} // namespace sowilo
