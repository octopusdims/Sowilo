#pragma once
#include "medium/extinction_interval.hpp"
#include "transport/proposal_interval.hpp"

namespace sowilo::gpu::volume {
// Transport interval. The end is the traversal cursor's; extinction and proposal
// pieces stay with their owners and keep the original initialization order.
struct IntervalEnd {
    Var<float> end;
};
struct Interval : IntervalEnd,
                  MajorantRates,
                  GridExtinctionBounds,
                  ResidualControlValue,
                  ProposalSupport,
                  HomogeneousExtinction,
                  HomogeneousProposal,
                  IntervalFlags {};
} // namespace sowilo::gpu::volume
