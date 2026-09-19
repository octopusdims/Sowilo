#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <utility>
#include <vector>

namespace sowilo {

struct RgbaPixels {
    std::uint32_t width{}, height{};
    std::vector<float> pixels; // Four floats per pixel, top-to-bottom rows.
};

// Independent full-chain reference for the streaming mip tests. Keep the
// original weight expressions and accumulation order unchanged.
inline std::vector<RgbaPixels> build_mip_chain(RgbaPixels source) {
    if (!source.width || !source.height || source.pixels.size() % 4 != 0 ||
        source.pixels.size() / 4 != std::uint64_t(source.width) * source.height)
        throw std::invalid_argument("invalid mip source dimensions");
    std::vector<RgbaPixels> chain;
    chain.push_back(std::move(source));
    while (chain.back().width > 1 || chain.back().height > 1) {
        const auto &src = chain.back();
        const auto width = std::max(src.width / 2, 1u), height = std::max(src.height / 2, 1u);
        RgbaPixels level{width, height, std::vector<float>(static_cast<std::size_t>(width) * height * 4)};
        for (std::uint32_t y = 0; y < height; ++y)
            for (std::uint32_t x = 0; x < width; ++x) {
                const double x0 = double(x) * src.width / width, x1 = double(x + 1) * src.width / width;
                const double y0 = double(y) * src.height / height, y1 = double(y + 1) * src.height / height;
                auto *target = &level.pixels[(static_cast<std::size_t>(y) * width + x) * 4];
                for (auto sy = static_cast<std::uint32_t>(y0); sy < std::ceil(y1); ++sy)
                    for (auto sx = static_cast<std::uint32_t>(x0); sx < std::ceil(x1); ++sx) {
                        const auto overlap_x = std::min(x1, double(sx + 1)) - std::max(x0, double(sx));
                        const auto overlap_y = std::min(y1, double(sy + 1)) - std::max(y0, double(sy));
                        const auto weight = static_cast<float>(overlap_x * overlap_y / ((x1 - x0) * (y1 - y0)));
                        const auto *pixel = &src.pixels[(static_cast<std::size_t>(sy) * src.width + sx) * 4];
                        for (unsigned c = 0; c < 4; ++c) target[c] += weight * pixel[c];
                    }
            }
        chain.push_back(std::move(level));
    }
    return chain;
}

} // namespace sowilo
