#pragma once

#include "core/math.hpp"
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace sowilo {

enum class TextureValue { Float, Color };
enum class TextureOperation { Constant, Image, Checker, Scale, Sqrt };
template <TextureValue Value> struct TextureRef {
    std::uint32_t index{};
};
using FloatTextureRef = TextureRef<TextureValue::Float>;
using ColorTextureRef = TextureRef<TextureValue::Color>;

struct TextureNode {
    std::string name;
    TextureValue value_type{TextureValue::Color};
    TextureOperation operation{TextureOperation::Constant};
    Vec3 value{};                    // Scalars are replicated into all three channels.
    std::uint32_t first{}, second{}; // Resource index, or operation inputs.
    std::uint32_t channel{};         // Scalars from color images: 0=R, 1=G, 2=B, 3=linear luminance;
                                     // 4=linear alpha coverage, 5=RGB arithmetic mean.
};

// Each material evaluates only its reachable nodes. Large scenes may have any
// number of roots; the explicit per-root limit bounds per-lane device scratch.
inline constexpr std::uint32_t texture_program_capacity = 64;

// Instruction metadata holds the image channel in bits 0..7 and the scalar
// flag in bit 8. Operands and constants have named fields in TextureInstruction.
inline constexpr std::uint32_t texture_meta_scalar_bit = 8;
inline constexpr std::uint32_t texture_meta_channel_mask = 0xffu;
[[nodiscard]] inline constexpr std::uint32_t texture_meta(std::uint32_t channel, bool scalar) noexcept {
    return channel | (scalar ? (1u << texture_meta_scalar_bit) : 0u);
}

inline std::vector<std::uint32_t> texture_topology(const std::vector<TextureNode> &nodes, std::size_t images,
                                                   std::size_t checkers) {
    auto fail = [](const TextureNode &node, const char *message) {
        throw std::invalid_argument("texture '" + node.name + "': " + message);
    };
    if (nodes.size() >= std::numeric_limits<std::uint32_t>::max())
        throw std::invalid_argument("too many texture nodes");
    std::vector<std::vector<std::uint32_t>> parents(nodes.size());
    std::vector<unsigned> inputs(nodes.size());
    std::vector<std::uint32_t> order;
    for (std::uint32_t i = 0; i < nodes.size(); ++i) {
        const auto &node = nodes[i];
        if (node.value_type != TextureValue::Float && node.value_type != TextureValue::Color)
            fail(node, "invalid value type");
        switch (node.operation) {
        case TextureOperation::Constant:
            if (!finite(node.value) || node.value[0] < 0 || node.value[1] < 0 || node.value[2] < 0)
                fail(node, "constant must be finite and nonnegative");
            if (node.value_type == TextureValue::Float &&
                (node.value[0] != node.value[1] || node.value[0] != node.value[2]))
                fail(node, "scalar constant channels must agree");
            break;
        case TextureOperation::Image:
            if (node.first >= images) fail(node, "image index is out of range");
            if (node.channel > 5u) fail(node, "invalid image channel");
            break;
        case TextureOperation::Checker:
            if (node.first >= checkers) fail(node, "checker index is out of range");
            break;
        case TextureOperation::Sqrt:
            if (node.first >= nodes.size()) fail(node, "child index is out of range");
            if (node.value_type != TextureValue::Float || nodes[node.first].value_type != TextureValue::Float)
                fail(node, "sqrt requires a float input and output");
            parents[node.first].push_back(i);
            inputs[i] = 1;
            break;
        case TextureOperation::Scale:
            if (node.first >= nodes.size() || node.second >= nodes.size()) fail(node, "child index is out of range");
            if (node.value_type == TextureValue::Float && (nodes[node.first].value_type != TextureValue::Float ||
                                                           nodes[node.second].value_type != TextureValue::Float))
                fail(node, "float scale requires two float inputs");
            if (node.value_type == TextureValue::Color && nodes[node.first].value_type == TextureValue::Float &&
                nodes[node.second].value_type == TextureValue::Float)
                fail(node, "color scale requires a color input");
            parents[node.first].push_back(i);
            parents[node.second].push_back(i);
            inputs[i] = 2;
            break;
        default:
            fail(node, "invalid operation");
        }
        if (!inputs[i]) order.push_back(i);
    }
    for (std::size_t cursor = 0; cursor < order.size(); ++cursor)
        for (const auto parent : parents[order[cursor]])
            if (--inputs[parent] == 0) order.push_back(parent);
    if (order.size() != nodes.size()) throw std::invalid_argument("texture graph contains a cycle");
    return order;
}

inline std::vector<std::uint32_t> texture_program(const std::vector<TextureNode> &nodes,
                                                  const std::vector<std::uint32_t> &topology, std::uint32_t root) {
    if (root >= nodes.size()) throw std::invalid_argument("texture root index is out of range");
    std::vector<bool> used(nodes.size());
    std::vector<std::uint32_t> pending{root};
    while (!pending.empty()) {
        const auto i = pending.back();
        pending.pop_back();
        if (used[i]) continue;
        used[i] = true;
        if (nodes[i].operation == TextureOperation::Scale) {
            pending.push_back(nodes[i].first);
            pending.push_back(nodes[i].second);
        } else if (nodes[i].operation == TextureOperation::Sqrt)
            pending.push_back(nodes[i].first);
    }
    std::vector<std::uint32_t> result;
    for (auto i : topology)
        if (used[i]) result.push_back(i);
    if (result.size() > texture_program_capacity)
        throw std::invalid_argument("texture '" + nodes[root].name + "': more than 64 reachable nodes");
    return result;
}

} // namespace sowilo
