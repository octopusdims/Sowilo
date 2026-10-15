#pragma once
#include "core/table_encoding.hpp"
#include "assets/field_asset.hpp"
#include <map>
#include <optional>

namespace sowilo {
struct AssetTableCursor {
    PackedTableStorage &out;
    std::vector<runes::uint4> &asset_rows;
    std::map<const FieldAsset *, std::uint32_t> &assets;
    std::uint64_t &asset_bytes;
};
inline std::uint32_t encode_asset(AssetTableCursor cursor, const FieldAsset &asset, std::optional<std::array<Vec3, 2>> support = {}) {
    auto &out = cursor.out;
    auto &asset_rows = cursor.asset_rows;
    auto &assets = cursor.assets;
    if (const auto found = assets.find(&asset); found != assets.end()) {
        if (support) {
            const auto values = asset_rows[found->second][3];
            out.values[values + 1] = row((*support)[0]);
            out.values[values + 2] = row((*support)[1]);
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
    if (base + asset.nano.words.size() * 4ull >= std::uint64_t(std::numeric_limits<std::uint32_t>::max()))
        throw std::invalid_argument("volume NanoVDB arena exceeds portable 32-bit byte addressing");
    const auto id = index(asset_rows.size()), value = index(out.values.size());
    out.words.insert(out.words.end(), asset.nano.words.begin(), asset.nano.words.end());
    asset_rows.push_back({std::uint32_t(base), asset.nano.root_byte, index(asset.nano.words.size()), value});
    out.values.push_back({asset.background, asset.range_min, asset.range_max, 0});
    out.values.push_back(row(support ? (*support)[0] : Vec3{}));
    out.values.push_back(row(support ? (*support)[1] : Vec3{}));
    assets.emplace(&asset, id);
    cursor.asset_bytes += asset.nano.words.size() * 4ull;
    return id;
}
} // namespace sowilo
