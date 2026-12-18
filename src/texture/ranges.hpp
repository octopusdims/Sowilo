#pragma once
#include "texture/graph.hpp"
#include "texture/expression.hpp"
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
        if (images[i].max_anisotropy < 1 || images[i].max_anisotropy > 16)
            throw std::invalid_argument("image max_anisotropy must be in [1,16]");
        if (image_pixel_owner(images, i) != i) continue;
        result[i] = image_statistics(images[i]);
        if (metrics) metrics->count(images[i].asset ? "image_statistics_reused" : "image_statistics_scanned");
    }
    return result;
}

// Conservative component-wise bounds. Signed data remains linear; the
// material consumer enforces reflectance/roughness bounds at the use site.
inline TextureRange texture_node_range(const TextureNode &node, std::span<const TextureRange> bounds,
                                      const std::vector<ImageTexture> &images,
                                      const std::vector<Checker> &checkers,
                                      std::span<const ImageStatistics> statistics) {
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
        if (!nonnegative(c.even) || !nonnegative(c.odd))
            throw std::invalid_argument("texture product requires finite nonnegative checker colors");
        range = {min(c.even, c.odd), max(c.even, c.odd)};
    } else if (node.operation == TextureOperation::Scale) {
        const auto &a = bounds[node.first], &b = bounds[node.second];
        const auto aa = a.lower * b.lower, ab = a.lower * b.upper;
        const auto ba = a.upper * b.lower, bb = a.upper * b.upper;
        range = {min(min(aa, ab), min(ba, bb)), max(max(aa, ab), max(ba, bb))};
    } else if (node.operation == TextureOperation::Add) {
        range = {bounds[node.first].lower + bounds[node.second].lower,
                 bounds[node.first].upper + bounds[node.second].upper};
    } else if (node.operation == TextureOperation::Mix) {
        const auto &a = bounds[node.first], &b = bounds[node.second], &w = bounds[node.third];
        if (w.lower[0] < 0.f || w.upper[0] > 1.f)
            throw std::invalid_argument("texture mix weight must stay in [0,1]");
        range = {min(texture_expression(node, a.lower, b.lower, w.lower),
                     texture_expression(node, a.lower, b.lower, w.upper)),
                 max(texture_expression(node, a.upper, b.upper, w.lower),
                     texture_expression(node, a.upper, b.upper, w.upper))};
    } else if (texture_arity(node.operation) == 1) {
        const auto &a = bounds[node.first];
        if (node.operation == TextureOperation::Sqrt && !nonnegative(a.lower))
            throw std::invalid_argument("texture sqrt requires nonnegative input values");
        if (node.operation == TextureOperation::Power && !nonnegative(a.lower))
            throw std::invalid_argument("texture power requires nonnegative input values");
        range = {texture_expression(node, a.lower), texture_expression(node, a.upper)};
    }
    if (!finite(range.lower) || !finite(range.upper))
        throw std::invalid_argument("texture expression exceeds finite float range");
    return range;
}

inline std::vector<TextureRange> texture_ranges(const std::vector<TextureNode> &nodes,
                                                const std::vector<std::uint32_t> &topology,
                                                const std::vector<ImageTexture> &images,
                                                const std::vector<Checker> &checkers,
                                                std::span<const ImageStatistics> statistics) {
    if (statistics.size() != images.size()) throw std::invalid_argument("image statistics dimensions do not match");
    std::vector<TextureRange> bounds(nodes.size());
    for (const auto i : topology) {
        bounds[i] = texture_node_range(nodes[i], bounds, images, checkers, statistics);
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
