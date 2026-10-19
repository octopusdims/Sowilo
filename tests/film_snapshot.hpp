#pragma once

#include "film/film.hpp"
#include <bit>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <string_view>

namespace sowilo::test {

// Optional test evidence only. Reading completed films adds no sampler draws or
// device work; explicit little-endian words retain every FP32 bit, including -0.
inline void snapshot_film(std::string_view name, const Film &film) {
    const auto *directory = std::getenv("SOWILO_FILM_SNAPSHOT_DIR");
    if (!directory || !*directory) return;
    std::string filename{name};
    for (auto &c : filename)
        if (!(c >= 'a' && c <= 'z') && !(c >= 'A' && c <= 'Z') && !(c >= '0' && c <= '9') && c != '-') c = '_';
    const auto path = std::filesystem::path{directory} / (filename + ".film");
    std::filesystem::create_directories(path.parent_path());
    if (std::filesystem::exists(path)) throw std::runtime_error("film snapshot already exists: " + path.string());
    std::ofstream stream(path, std::ios::binary);
    stream.exceptions(std::ios::badbit | std::ios::failbit);
    auto word = [&](std::uint32_t value) {
        for (unsigned shift = 0; shift < 32; shift += 8) stream.put(static_cast<char>((value >> shift) & 0xffu));
    };
    auto vector = [&](Vec3 value) {
        word(std::bit_cast<std::uint32_t>(value[0]));
        word(std::bit_cast<std::uint32_t>(value[1]));
        word(std::bit_cast<std::uint32_t>(value[2]));
    };
    stream.write("SOWILOF1", 8);
    word(film.width());
    word(film.height());
    word(film.samples_per_pixel());
    for (std::size_t i = 0; i != film.sums().size(); ++i) {
        vector(film.sums()[i]);
        vector(film.residual(i));
        vector(film.average(i));
    }
}

} // namespace sowilo::test
