#pragma once
#include "core/runes.hpp"
#include <runes/runtime/binding_table.hpp>
#include <any>
#include <bit>
#include <chrono>
#include <list>
#include <mutex>
#include <string>
#include <vector>

namespace sowilo {
struct GeometryResources;
struct PathResources;
struct RenderSettings;
class PreparedSampler;
struct PreparedLightSampler;

// Compare the complete specialization, including alias classes. Neither
// resource identity nor dispatch arguments are part of this key.
struct KernelSpecialization {
    std::vector<std::uint64_t> constants;
    std::vector<std::size_t> layout;
    bool operator==(const KernelSpecialization &) const = default;
};

class RenderPrograms {
    struct Entry {
        std::string name;
        KernelSpecialization key;
        std::any program;
    };
    std::mutex mutex;
    std::list<Entry> entries;
    friend class RenderBindings;
};

// Fixed fields (Film, camera, batch) use typed Kernel arguments. For variable
// banks and optional resources, project each recording-time reference to a
// stable slot. Only the per-render bindings below retain the actual resources.
class RenderBindings {
    runes::BindingTable slots;
    KernelSpecialization key;

    template <class T> void constant(T v) {
        if constexpr (std::is_same_v<T, float>)
            key.constants.push_back(std::bit_cast<std::uint32_t>(v));
        else {
            static_assert(std::is_integral_v<T> || std::is_enum_v<T>);
            key.constants.push_back(static_cast<std::uint64_t>(v));
        }
    }

  public:
    template <class... T> void specialize(T... v) { (constant(v), ...); }
    template <class... T> void resources(const T &...v) { (slots.add(v), ...); }
    [[nodiscard]] const runes::BindingTable &resource_slots() const noexcept { return slots; }
    void geometry(const GeometryResources &);
    void path(const PathResources &, const RenderSettings &);
    void sampler(const PreparedSampler &);
    void light_sampler(const PreparedLightSampler &);

    template <class Compile>
    auto shader(const runes::Device &device, std::string_view name, Compile compile,
                runes::CompilationDiagnostics *diagnostics = nullptr) {
        using Program = runes::UnboundShader<std::invoke_result_t<Compile>>;
        using Clock = std::chrono::steady_clock;
        auto start = Clock::now();
        auto &library = device.program_library<RenderPrograms>();
        key.layout = slots.layout();
        auto report = [&](bool hit) {
            if (!diagnostics) return;
            diagnostics->program_cache_hit = hit;
            diagnostics->program_cache_lookup_ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
        };
        std::unique_lock lock{library.mutex};
        for (auto i = library.entries.begin(); i != library.entries.end(); ++i) {
            if (i->name != name || i->key != key) continue;
            const auto *program = std::any_cast<Program>(&i->program);
            if (!program) continue;
            library.entries.splice(library.entries.begin(), library.entries, i);
            auto result = program->bind(slots);
            report(true);
            return result;
        }
        // A preparation observer may itself request another program.
        lock.unlock();
        const auto lookup = Clock::now() - start;
        auto result = compile();
        if (diagnostics) {
            diagnostics->program_cache_hit = false;
            diagnostics->program_cache_lookup_ms = std::chrono::duration<double, std::milli>(lookup).count();
        }
        Program program{slots, result};
        lock.lock();
        library.entries.push_front({std::string{name}, key, std::move(program)});
        if (library.entries.size() > 32) library.entries.pop_back();
        return result;
    }
};
} // namespace sowilo
