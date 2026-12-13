#pragma once
#include "core/shader.hpp"
#include "core/dsl_math.hpp"
#include "assets/vdb/nano_layout.hpp"
#include <runes/runtime.hpp>
#include "field/nano_cache.hpp"

namespace sowilo::dsl::volume {
class ArenaNanoAccessor {
    runes::ImmutableBuffer<std::uint32_t> words;
    UInt base, root;
    Var<std::uint32_t> *root_searches{};
    UInt word(UInt byte) const { return words->read((base + byte) >> 2u); }
    Float value(UInt byte) const { return bitcast<float>(word(byte)); }
    void insert(unsigned level, UInt node, const UInt3 &coord) {
        const unsigned masks[]{7, 127, 4095};
        state.levels[level].node_byte = node;
        state.levels[level].key = make_uint3(coord.x & ~masks[level], coord.y & ~masks[level], coord.z & ~masks[level]);
    }
    Bool cached(unsigned level, const UInt3 &coord) const {
        const unsigned masks[]{7, 127, 4095};
        const auto key = make_uint3(coord.x & ~masks[level], coord.y & ~masks[level], coord.z & ~masks[level]);
        return all(state.levels[level].node_byte != 0u, key.x == state.levels[level].key.x,
                   key.y == state.levels[level].key.y, key.z == state.levels[level].key.z);
    }

  public:
    Var<NanoAccessorState> state;
    ArenaNanoAccessor(runes::ImmutableBuffer<std::uint32_t> buffer, UInt base_byte, UInt root_byte,
                      Var<std::uint32_t> *searches = nullptr)
        : words(buffer), base(base_byte), root(root_byte), root_searches(searches) {}
    Float get(const Int3 &ijk) {
        using namespace nano_layout;
        const auto c = bitcast<runes::uint3>(ijk);
        const auto x = c.x, y = c.y, z = c.z;
        Var node = 0u, level = 3u;
        Var result = value(UInt{root + root_background});
        $if (cached(0, c)) {
            node = state.levels[0].node_byte;
            level = 0u;
        } $else {
            $if (cached(1, c)) {
                node = state.levels[1].node_byte;
                level = 1u;
            } $else {
                $if (cached(2, c)) {
                    node = state.levels[2].node_byte;
                    level = 2u;
                };
            };
        };
        $if (level == 3u) {
            if (root_searches) *root_searches += 1u;
            // NanoVDB's 64-bit root key, split into two words for portable Metal/Vulkan IR.
            const auto kx = x >> 12u, ky = y >> 12u, kz = z >> 12u;
            const auto low = kz | (ky << 21u), high = (ky >> 11u) | (kx << 10u);
            $for (i, word(UInt{root + root_count})) {
                const auto tile = root + root_size + i * root_tile_size;
                $if (all(word(tile) == low, word(tile + 4u) == high)) {
                    $if ((word(tile + root_child) | word(tile + root_child + 4u)) != 0u) {
                        // Official conversion supplies relative offsets. Modular byte
                        // addition is exact within the admitted (<4 GiB) buffer.
                        node = root + word(tile + root_child);
                        level = 2u;
                        insert(2, node, c);
                    } $else {
                        result = value(tile + root_value);
                    };
                    $break;
                };
            };
        };
        for (int l = 2; l >= 1; --l) {
            const unsigned log = l == 2 ? 5 : 4, shift = l == 2 ? 7 : 3, mask = l == 2 ? 4095 : 127;
            $if (level == unsigned(l)) {
                const auto n =
                    (((x & mask) >> shift) << (2 * log)) | (((y & mask) >> shift) << log) | ((z & mask) >> shift);
                const auto tile = node + (l == 2 ? upper_table : lower_table) + n * 8u;
                const auto child_bit =
                    (word(node + (l == 2 ? upper_mask : lower_mask) + (n >> 5u) * 4u) >> (n & 31u)) & 1u;
                $if (child_bit != 0u) {
                    node += word(tile);
                    level = unsigned(l - 1);
                    insert(l - 1, node, c);
                } $else {
                    result = value(tile);
                    level = 3u;
                };
            };
        }
        $if (level == 0u) {
            const auto n = ((x & 7u) << 6u) | ((y & 7u) << 3u) | (z & 7u);
            result = value(node + leaf_values + n * 4u);
        };
        return result;
    }
    Float trilinear(Float3 p) {
        const auto base = floor(p), fraction = p - base;
        const auto ijk = cast<runes::int3>(base);
        Var result = 0.f;
        $for (corner, 8u) {
            const auto x = (corner >> 2u) & 1u, y = (corner >> 1u) & 1u, z = corner & 1u;
            Var wx = 1.f - fraction.x, wy = 1.f - fraction.y, wz = 1.f - fraction.z;
            $if (x != 0u) {
                wx = fraction.x;
            };
            $if (y != 0u) {
                wy = fraction.y;
            };
            $if (z != 0u) {
                wz = fraction.z;
            };
            const auto weight = wx * wy * wz;
            result += get(ijk + cast<runes::int3>(make_uint3(x, y, z))) * weight;
        };
        return result;
    }
};
} // namespace sowilo::dsl::volume
