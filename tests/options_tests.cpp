#include "app/options.hpp"
#include <array>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {
void check(bool pass, const char *message) { if (!pass) throw std::runtime_error(message); }
sowilo::RenderOptions parse(std::initializer_list<std::string_view> args) {
    return sowilo::parse_render_options(std::span(args.begin(), args.size()));
}
void rejects(std::initializer_list<std::string_view> args) {
    bool caught = false;
    try { (void)parse(args); } catch (const std::invalid_argument &) { caught = true; }
    check(caught, "invalid render options accepted");
}
}
int main() {
    try {
        const auto defaults = parse({"scenes/cornell.json"});
        check(defaults.width == 640 && defaults.height == 640 && defaults.spp == 256 && defaults.depth == 8, "defaults");
        check(defaults.output == std::filesystem::path("out/cornell"), "default output prefix");
        const auto custom = parse({"a.json", "--backend", "vulkan", "--size", "1280", "720", "--spp", "24",
            "--depth", "12", "--seed", "4294967295", "--batch-spp", "3", "--exposure", "-1.5", "--preview", "--out", "test/result"});
        check(custom.width == 1280 && custom.height == 720 && custom.spp == 24 && custom.depth == 12 &&
            custom.seed == 0xffffffffu && custom.batch_spp == 3 && custom.exposure == -1.5f && custom.preview, "explicit render options");
        rejects({}); rejects({"--preview"}); rejects({"a.json", "--unknown"});
        rejects({"a.json", "--spp"}); rejects({"a.json", "--spp", "0"});
        rejects({"a.json", "--spp", "-1"}); rejects({"a.json", "--spp", "1.5"});
        rejects({"a.json", "--size", "1"}); rejects({"a.json", "--size", "4294967295", "2"});
        rejects({"a.json", "--seed", "4294967296"}); rejects({"a.json", "--depth", "1025"});
        rejects({"a.json", "--exposure", "nan"}); rejects({"a.json", "--exposure", "inf"});
        rejects({"a.json", "--exposure", "1024"}); rejects({"a.json", "--exposure", "-1075"});
        rejects({"a.json", "--preview", "--preview"}); rejects({"a.json", "--backend", "cuda"});
        rejects({"a.json", "--out", ""}); rejects({"a.json", "--batch-spp", "0"});
        std::cout << "render option tests passed\n";
    } catch (const std::exception &e) { std::cerr << e.what() << '\n'; return 1; }
}
