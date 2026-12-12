#include "texture/program.hpp"

namespace sowilo {
TexturePrograms::TexturePrograms(TextureInputs inputs, StartupMetrics *metrics) : inputs_{inputs} {
    if (inputs.images.size() > std::numeric_limits<std::uint32_t>::max() ||
        inputs.checkers.size() > std::numeric_limits<std::uint32_t>::max())
        throw std::invalid_argument("textures: resource count exceeds uint32 indexing");
    for (std::uint32_t i = 0; i < inputs.images.size(); ++i) (void)image_pixel_owner(inputs.images, i);
    image_statistics_ = prepare_image_statistics(inputs.images, metrics);
    StartupTimer graph{metrics, "texture_graph_prepare"};
    const auto topology = texture_topology(inputs.nodes, inputs.images.size(), inputs.checkers.size());
    bounds_ = texture_ranges(inputs.nodes, topology, inputs.images, inputs.checkers, image_statistics_);
}
TextureProgram TexturePrograms::compile(std::uint32_t root, TextureValue type, const std::string &context) {
    auto valid = [&](bool condition, const char *message) {
        if (!condition) throw std::invalid_argument(context + ": " + message);
    };
    valid(root < inputs_.nodes.size(), "texture root index is out of range");
    valid(inputs_.nodes[root].value_type == type, "texture root has the wrong value type");
    if (roots_.contains(root)) return roots_.at(root);
    const auto program = texture_program(inputs_.nodes, root);
    valid(instructions_.size() <= std::numeric_limits<std::uint32_t>::max() - program.size(),
          "too many texture instructions");
    const TextureProgram range{static_cast<std::uint32_t>(instructions_.size()),
                               static_cast<std::uint32_t>(program.size())};
    std::unordered_map<std::uint32_t, std::uint32_t> slots;
    for (const auto i : program) {
        const auto &node = inputs_.nodes[i];
        auto a = node.first, b = node.second;
        auto c = node.third;
        const auto arity = texture_arity(node.operation);
        if (arity >= 1) a = slots.at(a);
        if (arity >= 2) b = slots.at(b);
        if (arity >= 3) c = slots.at(c);
        slots.emplace(i, static_cast<std::uint32_t>(slots.size()));
        instructions_.push_back({static_cast<std::uint32_t>(node.operation), a, b,
                                 texture_meta(node.channel, node.value_type == TextureValue::Float), node.value, c});
    }
    roots_.emplace(root, range);
    return range;
}
} // namespace sowilo
