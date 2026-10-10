#pragma once

#include "core/dsl_math.hpp"

namespace sowilo::gpu::manifold::blocks {

inline Float component(V4 value, U column) {
    Var<float> result = extract<0>(value);
    if_(column == 1u, [&] { result.store(extract<1>(value)); });
    if_(column == 2u, [&] { result.store(extract<2>(value)); });
    if_(column == 3u, [&] { result.store(extract<3>(value)); });
    return result.load();
}
inline Bool finite(V4 value) {
    return isfinite(extract<0>(value)) & isfinite(extract<1>(value)) & isfinite(extract<2>(value)) &
           isfinite(extract<3>(value));
}
inline Float maximum_absolute(V4 value) {
    return maximum(maximum(absolute(extract<0>(value)), absolute(extract<1>(value))),
                   maximum(absolute(extract<2>(value)), absolute(extract<3>(value))));
}
inline Float dot(V4 a, V4 b) {
    return extract<0>(a) * extract<0>(b) + extract<1>(a) * extract<1>(b) + extract<2>(a) * extract<2>(b) +
           extract<3>(a) * extract<3>(b);
}
struct Matrix {
    runes::Array<runes::float4, 4> rows;
    void store(const Matrix &other) {
        for_(4u, [&](UInt i) { rows.write(i, other.rows.read(i)); });
    }
};
inline Float4 multiply(const Matrix &matrix, V4 vector) {
    return make_float4(dot(matrix.rows.read(UInt{0u}), vector), dot(matrix.rows.read(UInt{1u}), vector),
                       dot(matrix.rows.read(UInt{2u}), vector), dot(matrix.rows.read(UInt{3u}), vector));
}
inline Matrix multiply(const Matrix &a, const Matrix &b) {
    Matrix result;
    for_(4u, [&](UInt i) {
        const auto row = a.rows.read(i);
        result.rows.write(
            i, scale(b.rows.read(UInt{0u}), extract<0>(row)) + scale(b.rows.read(UInt{1u}), extract<1>(row)) +
                   scale(b.rows.read(UInt{2u}), extract<2>(row)) + scale(b.rows.read(UInt{3u}), extract<3>(row)));
    });
    return result;
}
inline Matrix subtract(const Matrix &a, const Matrix &b) {
    Matrix result;
    for_(4u, [&](UInt i) { result.rows.write(i, a.rows.read(i) - b.rows.read(i)); });
    return result;
}
struct Inverse {
    Matrix matrix;
    Var<bool> valid{false}, arithmetic{false};
};
inline Inverse inverse(const Matrix &input) {
    Inverse result;
    Var<float> magnitude = 0.f;
    for_(4u, [&](UInt i) {
        const auto row = input.rows.read(i);
        magnitude.store(maximum(magnitude.load(), maximum_absolute(row)));
        if_(!finite(row), [&] { result.arithmetic.store(true); });
        result.matrix.rows.write(i, runes::float4{});
    });
    if_(!result.arithmetic.load() & (magnitude.load() > 0.f), [&] {
        Matrix a, b;
        for_(4u, [&](UInt i) {
            const auto row = input.rows.read(i);
            a.rows.write(i, make_float4(extract<0>(row) / magnitude.load(), extract<1>(row) / magnitude.load(),
                                        extract<2>(row) / magnitude.load(), extract<3>(row) / magnitude.load()));
            Var<float> x = 0.f, y = 0.f, z = 0.f, w = 0.f;
            if_(i == 0u, [&] { x.store(1.f); });
            if_(i == 1u, [&] { y.store(1.f); });
            if_(i == 2u, [&] { z.store(1.f); });
            if_(i == 3u, [&] { w.store(1.f); });
            b.rows.write(i, make_float4(x.load(), y.load(), z.load(), w.load()));
        });
        result.valid.store(true);
        for_(4u, [&](UInt column) {
            Var<std::uint32_t> pivot = column;
            Var<float> largest = 0.f;
            for_(column, 4u, 1u, [&](UInt row) {
                const auto value = absolute(component(a.rows.read(row), column));
                if_(!isfinite(value), [&] { result.arithmetic.store(true); });
                if_(value > largest.load(), [&] {
                    largest.store(value);
                    pivot.store(row);
                });
            });
            if_(result.arithmetic.load() | !(largest.load() > 0.f) | !isfinite(largest.load()), [&] {
                if_(!isfinite(largest.load()), [&] { result.arithmetic.store(true); });
                result.valid.store(false);
                break_();
            });
            const auto ar = a.rows.read(column), br = b.rows.read(column);
            a.rows.write(column, a.rows.read(pivot.load()));
            b.rows.write(column, b.rows.read(pivot.load()));
            a.rows.write(pivot.load(), ar);
            b.rows.write(pivot.load(), br);
            const auto divisor = component(a.rows.read(column), column);
            auto divide = [&](V4 row) {
                return make_float4(extract<0>(row) / divisor, extract<1>(row) / divisor, extract<2>(row) / divisor,
                                   extract<3>(row) / divisor);
            };
            a.rows.write(column, divide(a.rows.read(column)));
            b.rows.write(column, divide(b.rows.read(column)));
            for_(4u, [&](UInt row) {
                if_(row != column, [&] {
                    const auto factor = component(a.rows.read(row), column);
                    a.rows.write(row, a.rows.read(row) - scale(a.rows.read(column), factor));
                    b.rows.write(row, b.rows.read(row) - scale(b.rows.read(column), factor));
                });
            });
        });
        if_(result.valid.load(), [&] {
            for_(4u, [&](UInt i) {
                const auto row = b.rows.read(i);
                const auto scaled = make_float4(extract<0>(row) / magnitude.load(), extract<1>(row) / magnitude.load(),
                                                extract<2>(row) / magnitude.load(), extract<3>(row) / magnitude.load());
                if_(!finite(scaled), [&] {
                    result.valid.store(false);
                    result.arithmetic.store(true);
                });
                result.matrix.rows.write(i, scaled);
            });
        });
    });
    return result;
}

} // namespace sowilo::gpu::manifold::blocks
