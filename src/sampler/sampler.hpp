#pragma once

#include "core/render_settings.hpp"
#include "core/dsl_math.hpp"
#include "sampler/independent.hpp"
#include "sampler/sobol.hpp"
#include <utility>
#include <variant>

namespace sowilo::gpu {

// Algorithm dispatch happens while recording the kernel. Only the selected
// algorithm contributes state and instructions to the generated program.
class Sampler {
    std::variant<IndependentSampler, SobolSampler> implementation_;
public:
    explicit Sampler(IndependentSampler sampler) : implementation_{std::move(sampler)} {}
    explicit Sampler(SobolSampler sampler) : implementation_{std::move(sampler)} {}

    [[nodiscard]] runes::UInt next_raw() {
        return std::visit([](auto &sampler) { return sampler.next_raw(); }, implementation_);
    }
    [[nodiscard]] runes::Float next_1d() {
        return gpu::unit_float(next_raw());
    }
    [[nodiscard]] runes::Float2 next_2d() {
        const auto x = next_1d();
        const auto y = next_1d();
        return runes::dsl::make_float2(x, y);
    }
};

} // namespace sowilo::gpu

namespace sowilo {

// Owns algorithm resources for kernel recording; no allocation or upload occurs
// when creating a per-pixel/sample cursor inside a kernel.
class PreparedSampler {
    SamplerKind kind_{SamplerKind::Independent};
    std::uint64_t seed_{};
    runes::Buffer<std::uint32_t> directions_;

    friend PreparedSampler prepare_sampler(const runes::Device &, SamplerKind, std::uint64_t);
public:
    [[nodiscard]] gpu::Sampler create(runes::UInt pixel, runes::UInt sample) const {
        const auto low = static_cast<std::uint32_t>(seed_);
        const auto high = static_cast<std::uint32_t>(seed_ >> 32);
        if (kind_ == SamplerKind::Sobol)
            return gpu::Sampler{gpu::SobolSampler{runes::UInt{low}, pixel, sample, high, directions_}};
        return gpu::Sampler{gpu::IndependentSampler{runes::UInt{low}, pixel, sample, high}};
    }
};

[[nodiscard]] PreparedSampler prepare_sampler(const runes::Device &device, SamplerKind kind, std::uint64_t seed);

} // namespace sowilo
