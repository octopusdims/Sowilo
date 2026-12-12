#pragma once

#include "core/math.hpp"
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>
#include <unordered_set>
#include <array>

namespace sowilo {

enum class TextureValue { Float, Color };
enum class TextureOperation { Constant, Image, Checker, Scale, Sqrt, Add, Mix, Power, Channel, Linearize };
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
    std::uint32_t third{};           // Float blend weight for Mix.
};

inline constexpr unsigned texture_arity(TextureOperation operation) {
    using enum TextureOperation;
    switch (operation) {
    case Sqrt: case Power: case Channel: case Linearize: return 1;
    case Scale: case Add: return 2;
    case Mix: return 3;
    default: return 0;
    }
}
inline std::array<std::uint32_t, 3> texture_children(const TextureNode &node) {
    return {node.first, node.second, node.third};
}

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
        const auto children = texture_children(node);
        inputs[i] = texture_arity(node.operation);
        for (unsigned j = 0; j < inputs[i]; ++j) {
            if (children[j] >= nodes.size()) fail(node, "child index is out of range");
            parents[children[j]].push_back(i);
        }
        switch (node.operation) {
        case TextureOperation::Constant:
            if (!finite(node.value))
                fail(node, "constant must be finite");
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
            if (node.value_type != TextureValue::Float || nodes[node.first].value_type != TextureValue::Float)
                fail(node, "sqrt requires a float input and output");
            break;
        case TextureOperation::Power:
            if (!finite(node.value) || node.value[0] <= 0.f || node.value[1] <= 0.f || node.value[2] <= 0.f)
                fail(node, "power exponents must be finite and positive");
            if (node.value_type == TextureValue::Float &&
                (node.value[0] != node.value[1] || node.value[0] != node.value[2]))
                fail(node, "scalar power exponents must agree");
            [[fallthrough]];
        case TextureOperation::Linearize:
            if (node.value_type != nodes[node.first].value_type)
                fail(node, "unary expression must preserve its input value type");
            break;
        case TextureOperation::Channel:
            if (node.value_type != TextureValue::Float || nodes[node.first].value_type != TextureValue::Color ||
                node.channel > 2u)
                fail(node, "channel requires a color input, float output and an RGB channel");
            break;
        case TextureOperation::Mix:
            if (nodes[node.first].value_type != node.value_type || nodes[node.second].value_type != node.value_type ||
                nodes[node.third].value_type != TextureValue::Float)
                fail(node, "mix requires matching values and a float weight");
            break;
        case TextureOperation::Add:
        case TextureOperation::Scale:
            if (node.value_type == TextureValue::Float && (nodes[node.first].value_type != TextureValue::Float ||
                                                           nodes[node.second].value_type != TextureValue::Float))
                fail(node, node.operation == TextureOperation::Scale ? "float scale requires two float inputs"
                                                                     : "float add requires two float inputs");
            if (node.value_type == TextureValue::Color && nodes[node.first].value_type == TextureValue::Float &&
                nodes[node.second].value_type == TextureValue::Float)
                fail(node, node.operation == TextureOperation::Scale ? "color scale requires a color input"
                                                                     : "color add requires a color input");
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

// Graph validation precedes root compilation. Work and scratch are bounded by
// the reachable program, independently of unrelated textures in the scene.
inline std::vector<std::uint32_t> texture_program(const std::vector<TextureNode> &nodes, std::uint32_t root) {
    if (root >= nodes.size()) throw std::invalid_argument("texture root index is out of range");
    std::unordered_set<std::uint32_t> used;
    std::vector<std::uint32_t> result;
    auto visit = [&](auto &&self, std::uint32_t i) -> void {
        if (!used.insert(i).second) return;
        if (used.size() > texture_program_capacity)
            throw std::invalid_argument("texture '" + nodes[root].name + "': more than 64 reachable nodes");
        const auto &node = nodes.at(i);
        const auto children = texture_children(node);
        for (unsigned j = 0; j < texture_arity(node.operation); ++j) self(self, children[j]);
        result.push_back(i);
    };
    visit(visit, root);
    return result;
}

} // namespace sowilo
