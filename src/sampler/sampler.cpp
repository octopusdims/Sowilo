#include "sampler/sampler.hpp"
#include "core/runes.hpp"
#include <span>

namespace sowilo {

PreparedSampler prepare_sampler(const runes::Device &device, SamplerKind kind, std::uint64_t seed) {
    PreparedSampler sampler;
    sampler.kind_ = kind;
    sampler.seed_ = seed;
    if (kind == SamplerKind::Sobol)
        sampler.directions_ = check_gpu(device.create_buffer<std::uint32_t>(std::span{sampling::sobol_directions}));
    return sampler;
}

} // namespace sowilo
