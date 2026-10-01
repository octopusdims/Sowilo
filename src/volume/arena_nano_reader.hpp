#pragma once
#include "core/dsl_math.hpp"
#include "volume/vdb/nano_layout.hpp"
#include <runes/runtime.hpp>
#include <array>

namespace sowilo::gpu::volume {
class ArenaNanoAccessor {
    runes::Buffer<std::uint32_t> words;
    UInt base, root;
    UInt nodes[3]{0u, 0u, 0u};
    UInt3 keys[3]{runes::uint3{}, runes::uint3{}, runes::uint3{}};
    UInt *root_searches{};
    UInt word(U byte) const { return words->read((base + byte) >> 2u); }
    Float value(U byte) const { return bitcast<float>(word(byte)); }
    void insert(unsigned level, U node, const UInt3 &coord) {
        const unsigned masks[]{7, 127, 4095};
        nodes[level] = node;
        keys[level] = make_uint3(extract<0>(coord) & ~masks[level], extract<1>(coord) & ~masks[level],
                                 extract<2>(coord) & ~masks[level]);
    }
    Bool cached(unsigned level, const UInt3 &coord) const {
        const unsigned masks[]{7, 127, 4095};
        const auto key = make_uint3(extract<0>(coord) & ~masks[level], extract<1>(coord) & ~masks[level],
                                    extract<2>(coord) & ~masks[level]);
        return (nodes[level] != 0u) & (extract<0>(key) == extract<0>(keys[level])) &
               (extract<1>(key) == extract<1>(keys[level])) & (extract<2>(key) == extract<2>(keys[level]));
    }

  public:
    using State = std::array<UInt4, 3>;
    ArenaNanoAccessor(runes::Buffer<std::uint32_t> buffer, U base_byte, U root_byte, UInt *searches = nullptr)
        : words(buffer), base(base_byte), root(root_byte), root_searches(searches) {}
    void restore(const State &state) {
        for (unsigned i = 0; i < 3; ++i) {
            nodes[i] = extract<0>(state[i]);
            keys[i] = make_uint3(extract<1>(state[i]), extract<2>(state[i]), extract<3>(state[i]));
        }
    }
    State state() const {
        auto level = [&](unsigned i) {
            return make_uint4(nodes[i], extract<0>(keys[i]), extract<1>(keys[i]), extract<2>(keys[i]));
        };
        return {level(0), level(1), level(2)};
    }
    // Invalidate only traversal caches; the immutable grid/root stay bound.
    // Keep construction separate so existing kernels record the same initial IR.
    void reset() {
        for (unsigned i = 0; i < 3; ++i) {
            nodes[i] = 0u;
            keys[i] = runes::uint3{};
        }
    }
    Float get(const Int3 &ijk) {
        using namespace nano_layout;
        const auto c = bitcast<runes::uint3>(ijk);
        const auto x = extract<0>(c), y = extract<1>(c), z = extract<2>(c);
        UInt node = 0u, level = 3u;
        Float result = value(UInt{root + root_background});
        if_else(
            cached(0, c),
            [&] {
                node = nodes[0];
                level = 0u;
            },
            [&] {
                if_else(
                    cached(1, c),
                    [&] {
                        node = nodes[1];
                        level = 1u;
                    },
                    [&] {
                        if_(cached(2, c), [&] {
                            node = nodes[2];
                            level = 2u;
                        });
                    });
            });
        if_(level == 3u, [&] {
            if (root_searches) *root_searches += 1u;
            // NanoVDB's 64-bit root key, split into two words for portable Metal/Vulkan IR.
            const auto kx = x >> 12u, ky = y >> 12u, kz = z >> 12u;
            const auto low = kz | (ky << 21u), high = (ky >> 11u) | (kx << 10u);
            for_(word(UInt{root + root_count}), [&](UInt i) {
                const auto tile = root + root_size + i * root_tile_size;
                if_((word(tile) == low) & (word(tile + 4u) == high), [&] {
                    if_else((word(tile + root_child) | word(tile + root_child + 4u)) != 0u,
                            [&] {
                                // Official conversion supplies relative offsets. Modular byte
                                // addition is exact within the admitted (<4 GiB) buffer.
                                node = root + word(tile + root_child);
                                level = 2u;
                                insert(2, node, c);
                            },
                            [&] { result = value(tile + root_value); });
                    break_();
                });
            });
        });
        for (int l = 2; l >= 1; --l) {
            const unsigned log = l == 2 ? 5 : 4, shift = l == 2 ? 7 : 3, mask = l == 2 ? 4095 : 127;
            if_(level == unsigned(l), [&] {
                const auto n =
                    (((x & mask) >> shift) << (2 * log)) | (((y & mask) >> shift) << log) | ((z & mask) >> shift);
                const auto tile = node + (l == 2 ? upper_table : lower_table) + n * 8u;
                const auto child_bit =
                    (word(node + (l == 2 ? upper_mask : lower_mask) + (n >> 5u) * 4u) >> (n & 31u)) & 1u;
                if_else(
                    child_bit != 0u,
                    [&] {
                        node = node + word(tile);
                        level = unsigned(l - 1);
                        insert(l - 1, node, c);
                    },
                    [&] {
                        result = value(tile);
                        level = 3u;
                    });
            });
        }
        if_(level == 0u, [&] {
            const auto n = ((x & 7u) << 6u) | ((y & 7u) << 3u) | (z & 7u);
            result = value(node + leaf_values + n * 4u);
        });
        return result;
    }
    Float trilinear(V3 p) {
        const auto base = floor(p), fraction = p - base;
        const auto ijk = cast<runes::int3>(base);
        Float result = 0.f;
        for_(8u, [&](UInt corner) {
            const auto x = (corner >> 2u) & 1u, y = (corner >> 1u) & 1u, z = corner & 1u;
            Float wx = 1.f - extract<0>(fraction), wy = 1.f - extract<1>(fraction), wz = 1.f - extract<2>(fraction);
            if_(x != 0u, [&] { wx = extract<0>(fraction); });
            if_(y != 0u, [&] { wy = extract<1>(fraction); });
            if_(z != 0u, [&] { wz = extract<2>(fraction); });
            const auto weight = wx * wy * wz;
            result += get(ijk + cast<runes::int3>(make_uint3(x, y, z))) * weight;
        });
        return result;
    }
};
} // namespace sowilo::gpu::volume
