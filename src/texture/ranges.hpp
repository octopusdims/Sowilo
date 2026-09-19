#pragma once
#include "texture/graph.hpp"
#include "texture/image.hpp"
#include "texture/checker.hpp"
#include <algorithm>

namespace sowilo {
struct TextureRange { Vec3 lower, upper; };
inline std::uint32_t image_pixel_owner(const std::vector<ImageTexture> &images, std::uint32_t i) {
    const auto owner = images.at(i).shared_pixels.value_or(i);
    if (owner >= images.size()) throw std::invalid_argument("shared image index is out of range");
    if (images[i].shared_pixels && images[owner].shared_pixels)
        throw std::invalid_argument("shared image must reference a pixel owner");
    return owner;
}

// Conservative component-wise bounds, sufficient for reflectance and roughness
// validation without silently clamping the user's texture expression.
inline std::vector<TextureRange> texture_ranges(const std::vector<TextureNode> &nodes,
    const std::vector<std::uint32_t> &topology, const std::vector<ImageTexture> &images,
    const std::vector<Checker> &checkers) {
    auto maximum = [](Vec3 a, Vec3 b) { return Vec3{std::max(a.x,b.x), std::max(a.y,b.y), std::max(a.z,b.z)}; };
    auto minimum = [](Vec3 a, Vec3 b) { return Vec3{std::min(a.x,b.x), std::min(a.y,b.y), std::min(a.z,b.z)}; };
    auto product = [](Vec3 a, Vec3 b) { return Vec3{a.x*b.x,a.y*b.y,a.z*b.z}; };
    auto valid = [](Vec3 v) { return finite(v) && v.x >= 0.f && v.y >= 0.f && v.z >= 0.f; };
    std::vector<std::optional<TextureRange>> image_bounds(images.size());
    std::vector<std::optional<std::pair<float, float>>> image_alpha_bounds(images.size());
    std::vector<TextureRange> bounds(nodes.size());
    for (const auto i : topology) {
        const auto &node = nodes[i];
        TextureRange range{node.value, node.value};
        if (node.operation == TextureOperation::Image) {
            const auto owner = image_pixel_owner(images, node.first);
            if (!image_bounds[owner]) {
                const auto &texture = images[owner];
                const auto &image = texture.image;
                if (!image.width || !image.height || texture.pixel_count() != std::uint64_t(image.width) * image.height)
                    throw std::invalid_argument("invalid image dimensions");
                if (!texture.rgba8.empty() && (!image.pixels.empty() || !texture.alpha.empty()))
                    throw std::invalid_argument("image has both packed and floating-point pixels");
                TextureRange r{{1,1,1}, {}};
                for (std::size_t p = 0; p < texture.pixel_count(); ++p) {
                    const auto pixel = texture.pixel(p);
                    if (!valid(pixel) || pixel.x > 1.f || pixel.y > 1.f || pixel.z > 1.f)
                        throw std::invalid_argument("image reflectance must be in [0,1]");
                    r.lower = minimum(r.lower, pixel); r.upper = maximum(r.upper, pixel);
                }
                image_bounds[owner] = r;
                if (texture.has_alpha()) {
                    if (texture.rgba8.empty() && texture.alpha.size() != texture.pixel_count())
                        throw std::invalid_argument("image alpha dimensions do not match");
                    float low = 1.f, high = 0.f;
                    for (std::size_t p = 0; p < texture.pixel_count(); ++p) {
                        const auto value = texture.coverage(p);
                        if (!std::isfinite(value) || value < 0.f || value > 1.f)
                            throw std::invalid_argument("image alpha must be in [0,1]");
                        low = std::min(low, value); high = std::max(high, value);
                    }
                    image_alpha_bounds[owner] = std::pair{low, high};
                }
            }
            range = *image_bounds[owner];
            if (node.value_type == TextureValue::Float) {
                if (node.channel == 4u) {
                    if (!image_alpha_bounds[owner])
                        throw std::invalid_argument("alpha channel requires an image with an alpha plane");
                    const auto [low, high] = *image_alpha_bounds[owner];
                    range = {Vec3{low, low, low}, Vec3{high, high, high}};
                } else {
                    auto scalar = [&](Vec3 b) {
                        const float v = node.channel == 0 ? b.x : node.channel == 1 ? b.y : node.channel == 2 ? b.z :
                            node.channel == 5 ? (b.x+b.y+b.z)/3.f : .2126f*b.x + .7152f*b.y + .0722f*b.z;
                        return Vec3{v,v,v};
                    };
                    range = {scalar(range.lower), scalar(range.upper)};
                }
            }
        } else if (node.operation == TextureOperation::Checker) {
            const auto &c = checkers[node.first];
            if (node.value_type == TextureValue::Float &&
                (c.even.x != c.even.y || c.even.x != c.even.z || c.odd.x != c.odd.y || c.odd.x != c.odd.z))
                throw std::invalid_argument("float checker channels must agree");
            range = {minimum(c.even,c.odd), maximum(c.even,c.odd)};
        } else if (node.operation == TextureOperation::Scale) {
            range = {product(bounds[node.first].lower,bounds[node.second].lower),
                     product(bounds[node.first].upper,bounds[node.second].upper)};
        } else if (node.operation == TextureOperation::Sqrt) {
            const auto lower = std::sqrt(bounds[node.first].lower.x), upper = std::sqrt(bounds[node.first].upper.x);
            range = {{lower,lower,lower},{upper,upper,upper}};
        }
        if (!valid(range.lower) || !valid(range.upper))
            throw std::invalid_argument("texture product exceeds finite nonnegative float range");
        bounds[i] = range;
    }
    return bounds;
}

} // namespace sowilo
