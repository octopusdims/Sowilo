#include "sampler/sequence/sampler.hpp"
#include "core/runes.hpp"
#include <runes/backends/interpreter.hpp>
#include <iostream>
int main() {
    using namespace sowilo; using namespace runes;
    try {
        auto device = interpreter::create_device();
        for (auto kind : {SamplerKind::Independent, SamplerKind::Sobol}) {
            const auto sequence = prepare_sampler(device, kind, 0x123456789abcdef0ull);
            auto output = device.create_buffer<uint4>(32);
            Kernel1D kernel = [&](BufferWrite<uint4> out) {
                const auto id = dispatch_id().x;
                auto cursor = sequence.create(id, UInt{7u});
                const auto a = cursor.next_raw(), b = cursor.next_raw(), c = cursor.next_raw(), d = cursor.next_raw();
                out.write(id, runes::dsl::make_uint4(a, b, c, d));
            };
            auto pipeline = check_runes(device.compile(kernel));
            CommandEncoder commands;
            check_runes(commands.dispatch(pipeline(output), 32u));
            check_runes(check_runes(device.submit(std::move(commands))).wait());
            const auto values = check_runes(output.download());
            for (unsigned i=0; i<32; ++i) {
                sampling::Pcg32 pcg(0x9abcdef0u, i, 7u, 0x12345678u);
                for (unsigned d=0; d<4; ++d) {
                    const auto expected = kind == SamplerKind::Independent ? pcg.next_u32()
                        : sampling::sobol_word(0x123456789abcdef0ull, i, 7u, d);
                    if (values[i][d] != expected) throw std::runtime_error("sequence consumer mismatch");
                }
            }
        }
        std::cout << "Sequence-only consumer passed\n";
    } catch (const std::exception &e) { std::cerr << e.what() << '\n'; return 1; }
}
