#pragma once
#include <cstddef>
namespace sowilo {
struct UploadBatchOptions {
    std::size_t batch_bytes{32u << 20};
    std::size_t max_in_flight{2};
    std::size_t transient_bytes{256u << 20};
    std::size_t max_commands{256};
    std::size_t preparation_tasks{2};
};

} // namespace sowilo
