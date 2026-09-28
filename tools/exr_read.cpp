#include <tinyexr.h>

#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>

// A tiny CPU-only bridge for compare_exr.py. TinyEXR returns interleaved RGBA
// without display transfer; the portable wire format is little-endian u32
// width/height followed by IEEE-754 binary32 RGBA pixels, in decoded row order.
int main(int argc, char **argv) {
    if (argc != 3 && argc != 4) {
        std::cerr << "usage: sowilo_exr_read INPUT.exr OUTPUT.rgba [METADATA.json]\n";
        return 2;
    }
    auto same_file = [](const char *a, const char *b) {
        std::error_code error;
        return std::filesystem::equivalent(a, b, error) ||
               std::filesystem::absolute(a).lexically_normal() == std::filesystem::absolute(b).lexically_normal();
    };
    if (same_file(argv[1], argv[2]) || (argc == 4 && (same_file(argv[1], argv[3]) || same_file(argv[2], argv[3])))) {
        std::cerr << "EXR input, pixel output and metadata output must be separate files\n";
        return 2;
    }
    static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);
    // Optional source colorimetry for asset conversion. The pixel payload remains
    // raw linear RGB, preserving compare_exr.py's existing measurement contract.
    if (argc == 4) {
        EXRVersion version{};
        if (ParseEXRVersionFromFile(&version, argv[1]) != TINYEXR_SUCCESS) return 1;
        EXRHeader header;
        InitEXRHeader(&header);
        const std::unique_ptr<EXRHeader, decltype(&FreeEXRHeader)> owned_header{&header, FreeEXRHeader};
        const char *error = nullptr;
        if (ParseEXRHeaderFromFile(&header, &version, argv[1], &error) != TINYEXR_SUCCESS) {
            if (error) {
                std::cerr << error << '\n';
                FreeEXRErrorMessage(error);
            }
            return 1;
        }
        const EXRAttribute *chromaticities = nullptr;
        for (int i = 0; i < header.num_custom_attributes; ++i) {
            const auto &attribute = header.custom_attributes[i];
            if (std::strcmp(attribute.name, "chromaticities") == 0) {
                if (chromaticities || std::strcmp(attribute.type, "chromaticities") != 0 || attribute.size != 32) {
                    std::cerr << "invalid EXR chromaticities attribute\n";
                    return 1;
                }
                chromaticities = &attribute;
            }
        }
        std::ofstream metadata(argv[3]);
        metadata << std::setprecision(std::numeric_limits<float>::max_digits10) << "{\"chromaticities\":";
        if (chromaticities) {
            metadata << '[';
            for (int i = 0; i < 8; ++i) {
                const auto *v = chromaticities->value + 4 * i;
                const auto bits = std::uint32_t(v[0]) | (std::uint32_t(v[1]) << 8u) | (std::uint32_t(v[2]) << 16u) |
                                  (std::uint32_t(v[3]) << 24u);
                const float value = std::bit_cast<float>(bits);
                if (!std::isfinite(value)) {
                    std::cerr << "non-finite EXR chromaticities\n";
                    return 1;
                }
                if (i) metadata << ',';
                metadata << value;
            }
            metadata << ']';
        } else
            metadata << "null";
        metadata << "}\n";
        metadata.close();
        if (!metadata) {
            std::cerr << "failed to write EXR metadata\n";
            return 1;
        }
    }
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
        const char bytes[] = {static_cast<char>(word), static_cast<char>(word >> 8u), static_cast<char>(word >> 16u),
                              static_cast<char>(word >> 24u)};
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
