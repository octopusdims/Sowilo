#include "texture/program.hpp"

namespace sowilo {
TexturePrograms::TexturePrograms(TextureInputs inputs, StartupMetrics *metrics) : inputs_{inputs} {
    if (inputs.images.size() > std::numeric_limits<std::uint32_t>::max() ||
        inputs.checkers.size() > std::numeric_limits<std::uint32_t>::max())
        throw std::invalid_argument("GPU textures: resource count exceeds uint32 indexing");
    for (std::uint32_t i = 0; i < inputs.images.size(); ++i) (void)image_pixel_owner(inputs.images, i);
    image_statistics_ = prepare_image_statistics(inputs.images, metrics);
    StartupTimer graph{metrics, "texture_graph_prepare"};
    topology_ = texture_topology(inputs.nodes, inputs.images.size(), inputs.checkers.size());
    bounds_ = texture_ranges(inputs.nodes, topology_, inputs.images, inputs.checkers, image_statistics_);
}
std::pair<std::uint32_t, std::uint32_t> TexturePrograms::compile(
    std::uint32_t root, TextureValue type, const std::string &context) {
    auto valid = [&](bool condition, const char *message) {
        if (!condition) throw std::invalid_argument(context + ": " + message);
    };
    valid(root < inputs_.nodes.size(), "texture root index is out of range");
    valid(inputs_.nodes[root].value_type == type, "texture root has the wrong value type");
    if (roots_.contains(root)) return roots_.at(root);
    const auto program = texture_program(inputs_.nodes, topology_, root);
    valid(nodes_.size() <= std::numeric_limits<std::uint32_t>::max() - program.size(),
          "too many texture instructions");
    const auto range = std::pair{static_cast<std::uint32_t>(nodes_.size()), static_cast<std::uint32_t>(program.size())};
    std::unordered_map<std::uint32_t, std::uint32_t> slots;
    for (const auto i : program) {
        const auto &node = inputs_.nodes[i];
        auto a = node.first, b = node.second;
        if (node.operation == TextureOperation::Scale) {
            a = slots.at(a);
            b = slots.at(b);
        } else if (node.operation == TextureOperation::Sqrt)
            a = slots.at(a);
        slots.emplace(i, static_cast<std::uint32_t>(slots.size()));
        nodes_.push_back({static_cast<std::uint32_t>(node.operation), a, b,
                          texture_meta(node.channel, node.value_type == TextureValue::Float)});
        values_.push_back({node.value[0], node.value[1], node.value[2]});
    }
    roots_.emplace(root, range);
    return range;
}
} // namespace sowilo
