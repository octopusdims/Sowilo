#include "core/numerical_diagnostics.hpp"
#include "test_device.hpp"
#include <iostream>

int main(int argc, char **argv) {
    using namespace sowilo;
    using namespace sowilo::gpu;
    using sowilo::test::require;
    try {
        auto device = sowilo::test::device(argc > 1 ? argv[1] : "interpreter");
        auto output = device.create_buffer<runes::uint2>(1);
        unsigned recorded = 0;
        runes::Kernel1D kernel = [&](runes::BufferWrite<runes::uint2> out) {
            Var<std::uint32_t> status = 0u;
            SOWILO_NUMERICAL_FAILURE_IF(status, NumericalFailure::VolumeProposal, (++recorded, Bool{true}));
            SOWILO_NUMERICAL_FAILURE_IF(status, NumericalFailure::PathArithmetic, (++recorded, Bool{true}));
            Var<bool> geometry = false;
            SOWILO_NUMERICAL_FAILURE_IF(geometry, (++recorded, Bool{true}));
            SOWILO_NUMERICAL_FAILURE_IF(geometry, (++recorded, Bool{false}));
            out.write(0u, make_uint2(status.load(), cast<unsigned>(geometry.load())));
        };
        if (recorded != (numerical_checks ? 4u : 0u))
            throw std::runtime_error("disabled diagnostics recorded predicate expressions");
        const auto pipeline = require(device.compile(kernel));
        runes::CommandEncoder commands;
        require(commands.dispatch(pipeline(output), 1u));
        require(require(device.submit(std::move(commands))).wait());
        const auto value = require(output.download())[0];
        const auto expected = numerical_checks ? volume_failure_flag | failure_bit(NumericalFailure::VolumeProposal) |
                                                     failure_bit(NumericalFailure::PathArithmetic)
                                               : 0u;
        if (value[0] != expected || value[1] != unsigned(numerical_checks))
            throw std::runtime_error("diagnostics lost an earlier failure or leaked into a disabled build");
        std::cout << "numerical checks " << (numerical_checks ? "enabled" : "disabled")
                  << ": lazy recording and sticky failure status passed\n";
        return 0;
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
