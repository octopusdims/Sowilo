#pragma once
#include "texture/graph.hpp"
#include "texture/image.hpp"
#include "texture/checker.hpp"
#include "core/startup_metrics.hpp"
#include <cmath>
#include <stdexcept>

namespace sowilo {
struct TextureRange {
    Vec3 lower, upper;
};
inline std::uint32_t image_pixel_owner(const std::vector<ImageTexture> &images, std::uint32_t i) {
    const auto owner = images.at(i).shared_pixels.value_or(i);
    if (owner >= images.size()) throw std::invalid_argument("shared image index is out of range");
    if (images[i].shared_pixels && images[owner].shared_pixels)
        throw std::invalid_argument("shared image must reference a pixel owner");
    return owner;
}

// One preparation call per upload. Reused within the call, never retained for
// mutable scenes across edits. File-owned pixel assets carry immutable bounds.
inline std::vector<ImageStatistics> prepare_image_statistics(const std::vector<ImageTexture> &images,
                                                             StartupMetrics *metrics = nullptr) {
    StartupTimer timer{metrics, "texture_range_scan"};
    std::vector<ImageStatistics> result(images.size());
    for (std::uint32_t i = 0; i < images.size(); ++i) {
        if (image_pixel_owner(images, i) != i) continue;
        result[i] = image_statistics(images[i]);
        if (metrics) metrics->count(images[i].asset ? "image_statistics_reused" : "image_statistics_scanned");
    }
    return result;
}

// Conservative component-wise bounds, sufficient for reflectance and roughness
// validation without silently clamping the user's texture expression.
inline std::vector<TextureRange> texture_ranges(const std::vector<TextureNode> &nodes,
                                                const std::vector<std::uint32_t> &topology,
                                                const std::vector<ImageTexture> &images,
                                                const std::vector<Checker> &checkers,
                                                std::span<const ImageStatistics> statistics) {
    if (statistics.size() != images.size()) throw std::invalid_argument("image statistics dimensions do not match");
    auto valid = [](Vec3 v) { return finite(v) && v[0] >= 0.f && v[1] >= 0.f && v[2] >= 0.f; };
    std::vector<TextureRange> bounds(nodes.size());
    for (const auto i : topology) {
        const auto &node = nodes[i];
        TextureRange range{node.value, node.value};
        if (node.operation == TextureOperation::Image) {
            const auto owner = image_pixel_owner(images, node.first);
            const auto &s = statistics[owner];
            range = {s.lower, s.upper};
            if (node.value_type == TextureValue::Float) {
                if (node.channel == 4u) {
                    if (!images[owner].has_alpha())
                        throw std::invalid_argument("alpha channel requires an image with an alpha plane");
                    const auto low = s.alpha_lower, high = s.alpha_upper;
                    range = {Vec3{low, low, low}, Vec3{high, high, high}};
                } else {
                    auto scalar = [&](Vec3 b) {
                        const float v = node.channel == 0   ? b[0]
                                        : node.channel == 1 ? b[1]
                                        : node.channel == 2 ? b[2]
                                        : node.channel == 5 ? (b[0] + b[1] + b[2]) / 3.f
                                                            : .2126f * b[0] + .7152f * b[1] + .0722f * b[2];
                        return Vec3{v, v, v};
                    };
                    range = {scalar(range.lower), scalar(range.upper)};
                }
            }
        } else if (node.operation == TextureOperation::Checker) {
            const auto &c = checkers[node.first];
            if (node.value_type == TextureValue::Float &&
                (c.even[0] != c.even[1] || c.even[0] != c.even[2] || c.odd[0] != c.odd[1] || c.odd[0] != c.odd[2]))
                throw std::invalid_argument("float checker channels must agree");
            range = {min(c.even, c.odd), max(c.even, c.odd)};
        } else if (node.operation == TextureOperation::Scale) {
            range = {bounds[node.first].lower * bounds[node.second].lower,
                     bounds[node.first].upper * bounds[node.second].upper};
        } else if (node.operation == TextureOperation::Sqrt) {
            const auto lower = std::sqrt(bounds[node.first].lower[0]), upper = std::sqrt(bounds[node.first].upper[0]);
            range = {{lower, lower, lower}, {upper, upper, upper}};
        }
        if (!valid(range.lower) || !valid(range.upper))
            throw std::invalid_argument("texture product exceeds finite nonnegative float range");
        bounds[i] = range;
    }
    return bounds;
}

inline std::vector<TextureRange> texture_ranges(const std::vector<TextureNode> &nodes,
                                                const std::vector<std::uint32_t> &topology,
                                                const std::vector<ImageTexture> &images,
                                                const std::vector<Checker> &checkers) {
    return texture_ranges(nodes, topology, images, checkers, prepare_image_statistics(images));
}

} // namespace sowilo
