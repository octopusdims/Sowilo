#include "app/output_plan.hpp"
#include "core/path.hpp"
#include <cwctype>
#include <stdexcept>
#include <string>
#include <system_error>

namespace sowilo {
namespace {
bool alias(const std::filesystem::path &a, const std::filesystem::path &b) {
    auto normalize = [](const std::filesystem::path &path) {
        std::error_code error;
        auto result = std::filesystem::weakly_canonical(std::filesystem::absolute(path), error);
        if (error) result = std::filesystem::absolute(path).lexically_normal();
#ifdef _WIN32
        auto text = result.native();
        for (auto &c : text) c = static_cast<wchar_t>(std::towlower(c));
        result = text;
#endif
        return result;
    };
    if (normalize(a) == normalize(b)) return true;
    std::error_code ec;
    return std::filesystem::equivalent(a, b, ec) && !ec;
}
bool file_is_parent(const std::filesystem::path &file, const std::filesystem::path &child) {
    auto parent = std::filesystem::absolute(child).parent_path();
    while (!parent.empty()) {
        if (alias(file, parent)) return true;
        const auto next = parent.parent_path();
        if (next == parent) break;
        parent = next;
    }
    return false;
}
} // namespace
OutputPlan plan_outputs(const RenderOptions &o, const std::filesystem::path &default_log) {
    auto name = o.output_name.value_or(o.scene.stem());
    if (!is_file_name(name)) throw std::invalid_argument("cannot derive a safe output name");
    std::filesystem::path directory;
    if (o.output_directory) {
        if (o.output_directory->empty()) throw std::invalid_argument("--path requires a directory");
        directory = o.output_directory->lexically_normal();
        auto tail = directory.filename();
        if (tail.empty()) tail = directory.parent_path().filename();
        if (!o.output_name && is_file_name(tail)) name = tail;
    } else
        directory = std::filesystem::path("out") / name;
    auto suffix = [&](std::string ext) {
        auto file = directory / name;
        file += ext;
        return file;
    };
    OutputPlan plan{suffix("." + std::string(film_name(o.film))), suffix(".json"), o.log.value_or(default_log)};
    if (plan.log.empty() || plan.log.filename().empty() || plan.log.filename() == "." || plan.log.filename() == "..")
        throw std::invalid_argument("--log must name a file");
    std::vector files{plan.beauty, plan.record, plan.log};
    for (unsigned i = 0; i < aov_names.size(); ++i)
        if (o.aovs & (1u << i)) {
            auto file = suffix("_" + std::string(aov_names[i]) + "." + std::string(film_name(o.film)));
            plan.aovs.push_back({static_cast<Aov>(i), file});
            files.push_back(file);
        }
    for (std::size_t i = 0; i < files.size(); ++i) {
        if (alias(files[i], o.scene))
            throw std::invalid_argument("output/log must not overwrite the scene: " + files[i].string());
        for (std::size_t j = 0; j < i; ++j)
            if (alias(files[i], files[j]) || file_is_parent(files[i], files[j]) || file_is_parent(files[j], files[i]))
                throw std::invalid_argument("conflicting output/log paths: " + files[i].string());
    }
    return plan;
}
} // namespace sowilo
