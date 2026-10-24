#include "sampler/sequence/sampler.hpp"
#include "core/runes.hpp"
#include <span>
#include <stdexcept>

namespace sowilo {

PreparedSampler prepare_sampler(const runes::Device &device, SamplerKind kind, std::uint64_t seed) {
    PreparedSampler sampler;
    sampler.kind_ = kind;
    sampler.seed_ = seed;
    switch (kind) {
    case SamplerKind::Independent:
        return sampler;
    case SamplerKind::Sobol:
        sampler.directions_ =
            check_runes(device.create_immutable_buffer<std::uint32_t>(std::span{sampling::sobol_directions}));
        return sampler;
    }
    throw std::invalid_argument("unsupported sampler kind");
}

} // namespace sowilo
