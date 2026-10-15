#pragma once
#include "scene/volume_table_cursor.hpp"

namespace sowilo {
inline std::uint32_t encode_asset(VolumeTableCursor &cursor, const FieldAsset &asset, const DensityGrid *density = nullptr) {
    using namespace volume_table;
    auto &out = cursor.out;
    auto &asset_rows = cursor.asset_rows;
    auto &assets = cursor.assets;
    if (const auto found = assets.find(&asset); found != assets.end()) {
        if (density) {
            const auto values = asset_rows[found->second][3];
            out.values[values + 1] = row(density->bounds().min);
            out.values[values + 2] = row(density->bounds().max);
        }
        return found->second;
    }
    if (asset.nano.words.empty() || asset.nano.root_byte % 4 ||
        asset.nano.root_byte >= asset.nano.words.size() * 4ull)
        throw std::invalid_argument("volume arena asset has invalid NanoVDB storage");
    if (!std::isfinite(asset.background) || !std::isfinite(asset.range_min) || !std::isfinite(asset.range_max) ||
        asset.range_min > asset.range_max || asset.background < asset.range_min ||
        asset.background > asset.range_max)
        throw std::invalid_argument("volume arena asset has invalid verified range");
    while (out.words.size() % 8) out.words.push_back(0);
    const std::uint64_t base = out.words.size() * 4ull;
    if (base + asset.nano.words.size() * 4ull >= std::uint64_t(invalid))
        throw std::invalid_argument("volume NanoVDB arena exceeds portable 32-bit byte addressing");
    const auto id = index(asset_rows.size()), value = index(out.values.size());
    out.words.insert(out.words.end(), asset.nano.words.begin(), asset.nano.words.end());
    asset_rows.push_back({std::uint32_t(base), asset.nano.root_byte, index(asset.nano.words.size()), value});
    out.values.push_back({asset.background, asset.range_min, asset.range_max, 0});
    out.values.push_back(row(density ? density->bounds().min : Vec3{}));
    out.values.push_back(row(density ? density->bounds().max : Vec3{}));
    assets.emplace(&asset, id);
    out.asset_bytes += asset.nano.words.size() * 4ull;
    return id;
}
} // namespace sowilo
