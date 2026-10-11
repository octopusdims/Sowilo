// Independent finite model for the SMS estimator contract, before GPU integration.
// This is deliberately not a renderer implementation or an image-quality test.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <optional>
#include <random>
#include <stdexcept>

namespace {
void check(bool value, const char *message) {
    if (!value) throw std::runtime_error(message);
}

struct WaitingTime {
    std::uint64_t trials{};
    bool complete{};

    template <typename Trial> void advance(unsigned budget, Trial trial) {
        for (unsigned i = 0; i < budget && !complete; ++i) {
            if (trials == std::numeric_limits<std::uint64_t>::max())
                throw std::overflow_error("inverse probability counter overflow");
            ++trials; // Includes the successful trial, as well as solver failures.
            complete = trial();
        }
    }

    std::optional<double> value() const {
        if (!complete) return std::nullopt;
        return static_cast<double>(trials);
    }
};

struct Moments {
    double sum{}, squares{};
    std::uint64_t count{};
    void add(double x) {
        sum += x;
        squares += x * x;
        ++count;
    }
    void agrees(double expected) const {
        const auto mean = sum / count;
        const auto variance = std::max(0., squares / count - mean * mean);
        const auto standard_error = std::sqrt(variance / (count - 1));
        check(std::abs(mean - expected) <= 8. * standard_error + 1e-12,
              "finite-model mean disagrees with independently derived expectation");
    }
};

// Duplicate seed slots, unequal root probabilities, failed solves and one
// zero-support root. Root identities intentionally do not encode seed identity.
unsigned root(std::mt19937_64 &rng) {
    const auto word = rng() & 31u;
    if (word < 8u) return 0u;
    if (word < 12u) return 1u;
    if (word < 14u) return 2u;
    return 4u; // Failure, not a fifth physical root.
}

bool probe(unsigned target, std::mt19937_64 &rng, unsigned trials = 32u) {
    bool hit = false;
    for (unsigned i = 0; i < trials; ++i) hit |= root(rng) == target;
    return hit;
}

void resume_contract() {
    for (unsigned batch : {1u, 7u, 64u, 1024u}) {
        WaitingTime state;
        unsigned draws = 0u;
        while (!state.complete) {
            check(!state.value(), "unfinished job exposed a contribution");
            state.advance(batch, [&] { return ++draws == 1004u; });
            // Serialize/resume must retain the waiting time, not restart it.
            const WaitingTime saved = state;
            state = saved;
        }
        check(*state.value() == 1004. && draws == 1004u, "batch boundaries changed the inverse estimate");
        state.advance(batch, [&] {
            throw std::runtime_error("completed job ran again");
            return false;
        });
    }
    WaitingTime cancelled;
    cancelled.advance(128u, [] { return false; });
    check(!cancelled.complete && !cancelled.value() && cancelled.trials == 128u,
          "cancellation published or discarded a partial estimate");
}

void probability_contract() {
    constexpr std::array probability{.25, .125, .0625, 0.};
    constexpr std::array contribution{1., 2., 4., 8.};
    std::array<Moments, 4> sms, pt;
    Moments combined;
    for (unsigned seed = 0; seed < 8u; ++seed) {
        // Initial sample, inverse estimate, ownership probe and PT use separate
        // streams. The probe is never conditioned on a known successful solve.
        std::mt19937_64 initial(101u + seed), inverse(211u + seed), gate(307u + seed), continuation(401u + seed),
            pt_gate(503u + seed);
        for (unsigned sample = 0; sample < 65536u; ++sample) {
            std::array<double, 4> sms_value{}, pt_value{};
            const auto selected = root(initial);
            if (selected < 4u) {
                WaitingTime waiting;
                while (!waiting.complete) waiting.advance(7u, [&] { return root(inverse) == selected; });
                sms_value[selected] = contribution[selected] * *waiting.value() * probe(selected, gate);
            }
            const auto selected_pt = continuation() & 3u;
            pt_value[selected_pt] = 4. * contribution[selected_pt] * !probe(selected_pt, pt_gate);
            double total = 0.;
            for (unsigned r = 0; r < 4u; ++r) {
                sms[r].add(sms_value[r]);
                pt[r].add(pt_value[r]);
                total += sms_value[r] + pt_value[r];
            }
            combined.add(total);
        }
    }
    for (unsigned r = 0; r < 4u; ++r) {
        const auto hit_probability = 1. - std::pow(1. - probability[r], 32.);
        sms[r].agrees(contribution[r] * hit_probability);
        pt[r].agrees(contribution[r] * (1. - hit_probability));
    }
    combined.agrees(15.);
    check(sms[3].sum == 0., "zero-support root entered inverse probability estimation");
}

void conditional_configuration_contract(unsigned policy) {
    auto probe_count = [=](unsigned r) { return policy == 2u || (policy == 1u && (r == 1u || r == 2u)) ? 1u : 32u; };
    constexpr std::array contribution{1., 2., 4., 8.};
    constexpr std::array probe_probability{.25, .125, .0625, 0.};
    auto conditional_root = [](unsigned configuration, std::mt19937_64 &rng) {
        const auto word = rng() & 31u;
        if (configuration == 0u) {
            if (word < 16u) return 0u;
            if (word < 20u) return 1u;
        } else if (word < 8u)
            return 2u;
        return 4u;
    };
    std::array<Moments, 4> sms, pt;
    Moments combined;
    for (unsigned seed = 0; seed < 8u; ++seed) {
        std::mt19937_64 configuration(601u + seed), initial(701u + seed), inverse(809u + seed), gate(907u + seed),
            continuation(1009u + seed), pt_gate(1103u + seed);
        for (unsigned sample = 0; sample < 65536u; ++sample) {
            const auto config = (configuration() & 3u) == 0u ? 0u : 1u;
            const auto q = config == 0u ? .25 : .75;
            const auto selected = conditional_root(config, initial);
            std::array<double, 4> sms_value{}, pt_value{};
            if (selected < 4u) {
                WaitingTime waiting;
                while (!waiting.complete)
                    waiting.advance(3u, [&] { return conditional_root(config, inverse) == selected; });
                sms_value[selected] =
                    contribution[selected] * *waiting.value() / q * probe(selected, gate, probe_count(selected));
            }
            const auto selected_pt = continuation() & 3u;
            pt_value[selected_pt] =
                4. * contribution[selected_pt] * !probe(selected_pt, pt_gate, probe_count(unsigned(selected_pt)));
            double total = 0.;
            for (unsigned r = 0; r < 4u; ++r) {
                sms[r].add(sms_value[r]);
                pt[r].add(pt_value[r]);
                total += sms_value[r] + pt_value[r];
            }
            combined.add(total);
        }
    }
    for (unsigned r = 0; r < 4u; ++r) {
        const auto hit = 1. - std::pow(1. - probe_probability[r], probe_count(r));
        sms[r].agrees(contribution[r] * hit);
        pt[r].agrees(contribution[r] * (1. - hit));
    }
    combined.agrees(15.);
    check(sms[3].sum == 0., "conditional zero-support root entered inverse estimation");
}
} // namespace

int main() {
    try {
        resume_contract();
        probability_contract();
        conditional_configuration_contract(0u);
        conditional_configuration_contract(1u);
        conditional_configuration_contract(2u);
        std::cout << "SMS finite probability and resumable waiting-time contracts passed (8 seeds)\n";
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
