#include "texture/upload_textures.hpp"
#include <runes/backends/interpreter.hpp>
#include <cmath>
#include <iostream>

// Deliberately no scene, material, application, parser or loader includes.
int main() {
    using namespace sowilo;
    using namespace runes;
    try {
        const std::vector<TextureNode> nodes{
            {.name = "hdr", .value = {2, 3, 4}},
            {.name = "image", .operation = TextureOperation::Image},
            {.name = "checker", .operation = TextureOperation::Checker},
            {.name = "product", .operation = TextureOperation::Scale, .first = 0, .second = 1},
            {.name = "square", .value_type = TextureValue::Float, .value = {4, 4, 4}},
            {.name = "sqrt", .value_type = TextureValue::Float, .operation = TextureOperation::Sqrt, .first = 4}};
        std::vector<ImageTexture> images{{"pixel", {1, 1, {{2.f, 3.f, 4.f}}}}};
        for (bool immutable : {false, true}) {
            if (immutable) {
                images[0].asset = ImageAsset::linear(std::move(images[0].image), {});
                images[0].image = {1, 1, {}};
            }
            const std::vector<Checker> checkers{{"checker", {2, 1, .5f}, {4, 3, 2}}};
            TexturePrograms programs{{nodes, images, checkers}};
            if (programs.image_bounds(0).lower[0] != 2.f || programs.bounds(1).upper[2] != 4.f)
                throw std::runtime_error("HDR image bounds were clamped");
            std::vector<TextureProgram> roots;
            for (unsigned root : {0u, 1u, 2u, 3u, 5u}) roots.push_back(programs.compile(root, nodes[root].value_type));
            if (programs.compile(0, TextureValue::Color) != roots.front())
                throw std::runtime_error("texture program identity was not reused");
            bool rejected = false;
            try {
                (void)programs.compile(0, TextureValue::Float);
            } catch (const std::invalid_argument &) {
                rejected = true;
            }
            if (!rejected) throw std::runtime_error("cached program bypassed the requested type");
            auto device = interpreter::create_device();
            const auto textures = upload_textures(device, programs);
            const Kernel1D kernel = [&](BufferWrite<float3> out) {
                for (unsigned i = 0; i < roots.size(); ++i)
                    out.write(i, sowilo::dsl::texture_value(textures, Value<TextureProgram>{roots[i]},
                                                            Float2{float2{.25f, .25f}}, Float{0.f}, Float{0.f}));
            };
            auto output = device.create_buffer<float3>(roots.size());
            auto pipeline = check_runes(device.compile(kernel));
            CommandEncoder commands;
            check_runes(commands.dispatch(pipeline(output), 1u, 1u));
            check_runes(check_runes(device.submit(std::move(commands))).wait());
            const auto actual = check_runes(output.download());
            const std::array<float3, 5> expected{{{2, 3, 4}, {2, 3, 4}, {2, 1, .5f}, {4, 9, 16}, {2, 2, 2}}};
            for (unsigned i = 0; i < expected.size(); ++i)
                for (unsigned c = 0; c < 3; ++c)
                    if (!std::isfinite(actual[i][c]) || std::abs(actual[i][c] - expected[i][c]) > 1e-6f)
                        throw std::runtime_error("independent texture consumer produced an incorrect value");
        }
        std::cout << "Independent texture compilation, resources and evaluation passed\n";
        return 0;
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
