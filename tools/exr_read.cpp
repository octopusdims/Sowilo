#include <tinyexr.h>

#include <bit>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>

// A tiny CPU-only bridge for compare_exr.py. TinyEXR returns interleaved RGBA
// without display transfer; the portable wire format is little-endian u32
// width/height followed by IEEE-754 binary32 RGBA pixels, in decoded row order.
int main(int argc, char **argv) {
    if (argc != 3) {
        std::cerr << "usage: sowilo_exr_read INPUT.exr OUTPUT.rgba\n";
        return 2;
    }
    static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);
    float *pixels = nullptr;
    int width = 0, height = 0;
    const char *error = nullptr;
    if (LoadEXR(&pixels, &width, &height, argv[1], &error) != TINYEXR_SUCCESS) {
        if (error) {
            std::cerr << error << '\n';
            FreeEXRErrorMessage(error);
        }
        return 1;
    }
    const std::unique_ptr<float, decltype(&std::free)> owned{pixels, &std::free};
    if (!pixels || width <= 0 || height <= 0) {
        std::cerr << "EXR has no pixels\n";
        return 1;
    }
    std::ofstream out(argv[2], std::ios::binary);
    auto write_word = [&](std::uint32_t word) {
        const char bytes[] = {static_cast<char>(word), static_cast<char>(word >> 8u),
            static_cast<char>(word >> 16u), static_cast<char>(word >> 24u)};
        out.write(bytes, 4);
    };
    write_word(static_cast<std::uint32_t>(width));
    write_word(static_cast<std::uint32_t>(height));
    const auto count = static_cast<std::uint64_t>(width) * static_cast<std::uint64_t>(height) * 4u;
    if constexpr (std::endian::native == std::endian::little) {
        if (count > static_cast<std::uint64_t>(std::numeric_limits<std::streamsize>::max()) / sizeof(float)) {
            std::cerr << "EXR output exceeds stream size\n";
            return 1;
        }
        out.write(reinterpret_cast<const char *>(pixels), static_cast<std::streamsize>(count * sizeof(float)));
    } else {
        for (std::uint64_t i = 0; i < count; ++i) write_word(std::bit_cast<std::uint32_t>(pixels[i]));
    }
    out.close();
    if (!out) {
        std::cerr << "failed to write decoded EXR\n";
        return 1;
    }
}
