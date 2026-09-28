#include "film/response.hpp"

namespace sowilo {
namespace {
using Matrix = std::array<double, 9>;
Matrix product(const Matrix &a, const Matrix &b) {
    Matrix result{};
    for (unsigned r = 0; r < 3; ++r)
        for (unsigned c = 0; c < 3; ++c)
            for (unsigned k = 0; k < 3; ++k) result[r * 3 + c] += a[r * 3 + k] * b[k * 3 + c];
    return result;
}
} // namespace

FilmResponse prepare_film_response(const FilmSettings &film) {
    validate_film(film);
    FilmResponse result{film.iso / 100.f, film.max_component, {}};
    if (film.white_balance == 0.f) return result;
    // CIE daylight locus, with the same temperature-to-CCT correction as PBRT.
    const double temperature = film.white_balance * (1.4388 / 1.4380), inverse = 1. / temperature;
    const double x = temperature <= 7000. ? ((-4.607e9 * inverse + 2.9678e6) * inverse + 99.11) * inverse + .244063
                                          : ((-2.0064e9 * inverse + 1.9018e6) * inverse + 247.48) * inverse + .23704;
    const double y = -3 * x * x + 2.87 * x - .275;
    const auto denominator = .0241 + .2562 * x - .7341 * y;
    const auto m1 = (-1.3515 - 1.7703 * x + 5.9114 * y) / denominator;
    const auto m2 = (.0300 - 31.4424 * x + 30.0717 * y) / denominator;
    // Integrals of the CIE daylight basis S0/S1/S2 against the CIE 1931
    // matching functions at 1 nm over 360..830 nm, including the 0.01 scale.
    std::array<double, 3> source{102.46088279398458 + 1.879149310085326 * m1 + 2.132817361096758 * m2,
                                 106.76691420782383 + 1.930293024562951 * m1 + .764238703378657 * m2,
                                 123.70893172753790 + 34.82573321682377 * m1 - 2.354173965225211 * m2};
    const auto source_y = source[1];
    for (auto &v : source) v /= source_y;
    const std::array<double, 3> target{.3127 / .329, 1., (1. - .3127 - .329) / .329};
    const Matrix bradford{.8951, .2664, -.1614, -.7502, 1.7135, .0367, .0389, -.0685, 1.0296};
    const Matrix inverse_bradford{.986992905466712,    -.14705425642099,  .159962651663731,
                                  .432305269723395,    .518360271536777,  .0492912282128556,
                                  -.00852866457517733, .0400428216540849, .96848669578755};
    Matrix corrected = bradford;
    for (unsigned r = 0; r < 3; ++r) {
        double from = 0., to = 0.;
        for (unsigned c = 0; c < 3; ++c) {
            from += bradford[r * 3 + c] * source[c];
            to += bradford[r * 3 + c] * target[c];
        }
        for (unsigned c = 0; c < 3; ++c) corrected[r * 3 + c] *= to / from;
    }
    Matrix to_xyz{};
    for (unsigned i = 0; i < 9; ++i) to_xyz[i] = xyz_from_rgb[i];
    const Matrix to_rgb{3.2409699419,   -1.53738317757, -.498610760293, -.969243636281, 1.87596750151,
                        .0415550574072, .055630079697,  -.203976958889, 1.05697151424};
    const auto adaptation = product(to_rgb, product(inverse_bradford, product(corrected, to_xyz)));
    result.white_balance.emplace();
    for (unsigned i = 0; i < 9; ++i) (*result.white_balance)[i] = static_cast<float>(adaptation[i]);
    return result;
}
} // namespace sowilo
