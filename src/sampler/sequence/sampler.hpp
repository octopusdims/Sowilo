#pragma once

#include "sampler/sequence/settings.hpp"
#include "core/dsl_math.hpp"
#include "sampler/sequence/independent.hpp"
#include "sampler/sequence/sobol.hpp"
#include <utility>
#include <variant>
#include <functional>
#include <string_view>

namespace sowilo::dsl {

// Algorithm dispatch happens while recording the kernel. Only the selected
// algorithm contributes state and instructions to the generated program.
class Sampler {
    std::variant<IndependentSampler, SobolSampler> implementation_;
    std::function<void(std::string_view, runes::UInt)> observer_;
    std::string_view event_;

  public:
    explicit Sampler(IndependentSampler sampler) : implementation_{std::move(sampler)} {}
    explicit Sampler(SobolSampler sampler) : implementation_{std::move(sampler)} {}

    // Optional recording instrumentation. With no observer these host-only
    // assignments add no DSL nodes, allocations, captures or random draws.
    using DrawObserver = std::function<void(std::string_view, runes::UInt)>;
    void observe(DrawObserver observer) { observer_ = std::move(observer); }
    void event(std::string_view name) { event_ = name; }

    [[nodiscard]] runes::UInt next_raw() {
        const auto value = std::visit([](auto &sampler) { return sampler.next_raw(); }, implementation_);
        if (observer_) observer_(event_, value);
        return value;
    }
    [[nodiscard]] runes::Float next_1d() { return sowilo::dsl::unit_float(next_raw()); }
    [[nodiscard]] runes::Float2 next_2d() {
        const auto x = next_1d();
        const auto y = next_1d();
        return runes::dsl::make_float2(x, y);
    }
};

} // namespace sowilo::dsl

namespace sowilo {

// Owns algorithm resources for kernel recording; no allocation or upload occurs
// when creating a per-pixel/sample cursor inside a kernel.
class PreparedSampler {
    SamplerKind kind_{SamplerKind::Independent};
    std::uint64_t seed_{};
    runes::ImmutableBuffer<std::uint32_t> directions_;

    friend PreparedSampler prepare_sampler(const runes::Device &, SamplerKind, std::uint64_t);

  public:
    [[nodiscard]] SamplerKind kind() const noexcept { return kind_; }
    [[nodiscard]] std::uint64_t seed() const noexcept { return seed_; }
    [[nodiscard]] const auto &directions() const noexcept { return directions_; }
    [[nodiscard]] sowilo::dsl::Sampler create(runes::UInt pixel, runes::UInt sample) const {
        const auto low = static_cast<std::uint32_t>(seed_);
        const auto high = static_cast<std::uint32_t>(seed_ >> 32);
        if (kind_ == SamplerKind::Sobol)
            return sowilo::dsl::Sampler{sowilo::dsl::SobolSampler{runes::UInt{low}, pixel, sample, high, directions_}};
        return sowilo::dsl::Sampler{sowilo::dsl::IndependentSampler{runes::UInt{low}, pixel, sample, high}};
    }
};

[[nodiscard]] PreparedSampler prepare_sampler(const runes::Device &device, SamplerKind kind, std::uint64_t seed);

} // namespace sowilo
