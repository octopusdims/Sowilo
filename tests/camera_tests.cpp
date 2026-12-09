#include "camera/perspective.hpp"
#include "core/pcg.hpp"
#include "sampler/filter/sampling.hpp"
#include "test_device.hpp"
#include <iostream>
#include <limits>
#include <vector>

namespace {
using namespace sowilo;
using sowilo::test::require;
void check(bool ok, const char *message) {
    if (!ok) throw std::runtime_error(message);
}
void near(float a, float b, const char *message, float tolerance = 5e-5f) {
    check(std::isfinite(a) && std::abs(a - b) <= tolerance * (1.f + std::abs(b)), message);
}
void near(Vec3 a, Vec3 b, const char *message) {
    near(a[0], b[0], message);
    near(a[1], b[1], message);
    near(a[2], b[2], message);
}
template <class F> void rejects(F &&f) {
    try {
        f();
    } catch (const std::invalid_argument &) {
        return;
    }
    throw std::runtime_error("invalid camera accepted");
}
void rays(runes::Device &device) {
    using namespace runes;
    constexpr unsigned width = 8, height = 6, count = 4096;
    std::vector<float4> samples;
    sampling::Pcg32 rng{19, 3, 5};
    for (unsigned i = 0; i < count; ++i) samples.push_back({rng.next(), rng.next(), rng.next(), rng.next()});
    samples[0] = {.5f, .5f, .5f, .5f}; // The concentric map must handle its origin without dividing by zero.
    const auto input = require(device.create_buffer<float4>(samples));
    auto origins = device.create_buffer<float4>(count);
    auto directions = device.create_buffer<float3>(count);
    for (bool cropped : {false, true})
        for (bool flipped : {false, true})
            for (bool lens : {false, true}) {
                Camera camera{{1, 2, 3}, {1, 2, 4}, {0, 1, 0}, 90.f};
                camera.horizontal_flip = flipped;
                camera.lens_radius = lens ? .5f : 0.f;
                camera.focal_distance = 10.f;
                camera.clipping_range = std::array{2.f, 14.f};
                if (cropped) camera.screen_window = std::array<float, 4>{-.5f, 1.5f, -.25f, 1.f};
                const auto data = perspective_data(camera);
                const auto buffer = require(device.create_buffer<float4>(std::span{data}));
                auto bounds = device.create_buffer<float2>(count);
                Kernel1D kernel = [&](BufferRead<float4> random, BufferWrite<float4> origin,
                                      BufferWrite<float3> direction, BufferWrite<float2> ray_bounds) {
                    const auto id = dispatch_id().x;
                    const auto s = random.read(id);
                    const auto ray =
                        sowilo::dsl::perspective_ray(buffer, id % width, (id / width) % height, UInt{width}, UInt{height},
                                             extract<0>(s), extract<1>(s), lens, extract<2>(s), extract<3>(s));
                    origin.write(id, sowilo::dsl::pack(ray.ray.origin, ray.cone_spread));
                    direction.write(id, ray.ray.direction);
                    const auto clipped = sowilo::dsl::clip_camera_ray(ray.ray, CameraKind::Perspective, buffer);
                    ray_bounds.write(id, sowilo::dsl::make_float2(clipped.t_min, clipped.t_max));
                };
                const auto pipeline = require(device.compile(kernel));
                CommandEncoder commands;
                require(commands.dispatch(pipeline(input, origins, directions, bounds), count, 64u));
                require(require(device.submit(std::move(commands))).wait());
                const auto o = require(origins.download());
                const auto d = require(directions.download());
                const auto ranges = require(bounds.download());
                double mean_x = 0., mean_y = 0., radius_squared = 0.;
                for (unsigned i = 0; i < count; ++i) {
                    const auto u = (i % width + samples[i][0]) / width,
                               v = ((i / width) % height + samples[i][1]) / height;
                    const float fx =
                        (flipped ? -1.f : 1.f) * (cropped ? -.5f + 2.f * u : (2.f * u - 1.f) * width / height);
                    const float fy = cropped ? 1.f - 1.25f * v : 1.f - 2.f * v;
                    const Vec3 origin{o[i][0], o[i][1], o[i][2]}, direction{d[i][0], d[i][1], d[i][2]};
                    near(o[i][3], cropped ? .25f : 2.f / height, "screen-window pixel footprint");
                    near(length(direction), 1.f, "camera ray is normalized");
                    near((origin + direction * ranges[i][0])[2], camera.position[2] + 2.f, "near clip plane");
                    near((origin + direction * ranges[i][1])[2], camera.position[2] + 14.f, "far clip plane");
                    if (!lens) {
                        near(origin, camera.position, "pinhole origin");
                        near(direction, checked_normalize({fx, fy, 1}), "pinhole crop and horizontal orientation");
                    } else {
                        const auto offset = origin - camera.position;
                        near(offset[2], 0.f, "lens lies in camera plane");
                        check(dot(offset, offset) <= .25001f, "lens sample outside aperture");
                        near(origin + direction * (10.f / direction[2]),
                             camera.position + Vec3{10.f * fx, 10.f * fy, 10.f},
                             "thin-lens rays meet the pinhole ray on the focal plane");
                        mean_x += offset[0];
                        mean_y += offset[1];
                        radius_squared += dot(offset, offset);
                    }
                }
                if (lens) {
                    near(float(mean_x / count), 0.f, "uniform disk mean X", .02f);
                    near(float(mean_y / count), 0.f, "uniform disk mean Y", .02f);
                    near(float(radius_squared / count), .125f, "uniform disk radial second moment", .01f);
                }
            }
}
void invalid() {
    Camera good{{0, 0, 0}, {0, 0, 1}, {0, 1, 0}, 45};
    for (float value : {-1.f, std::numeric_limits<float>::infinity()}) {
        auto bad = good;
        bad.lens_radius = value;
        rejects([&] { (void)perspective_data(bad); });
    }
    for (float value : {0.f, -1.f, std::numeric_limits<float>::quiet_NaN()}) {
        auto bad = good;
        bad.focal_distance = value;
        rejects([&] { (void)perspective_data(bad); });
    }
    for (auto window : {std::array<float, 4>{1, 1, -1, 1},
                        {1, -1, -1, 1},
                        {-1, 1, 1, -1},
                        {-1, std::numeric_limits<float>::infinity(), -1, 1}}) {
        auto bad = good;
        bad.screen_window = window;
        rejects([&] { (void)perspective_data(bad); });
    }
}
void projections(runes::Device &device) {
    using namespace runes;
    for (auto kind : {CameraKind::Orthographic, CameraKind::Panorama}) {
        Camera camera{{1, 2, 3}, {1, 2, 4}, {0, 1, 0}, 45};
        camera.kind = kind;
        camera.orthographic_scale = 4;
        camera.fov_degrees = 0; // Neither projection uses a perspective field of view.
        const auto data = perspective_data(camera);
        const auto buffer = require(device.create_buffer<float4>(std::span{data}));
        auto output = device.create_buffer<float4>(16);
        Kernel1D kernel = [&](BufferWrite<float4> out) {
            const auto i = dispatch_id().x;
            const auto sample =
                sowilo::dsl::camera_ray(kind, buffer, i % 4u, i / 4u, UInt{4u}, UInt{2u}, Float{.5f}, Float{.5f});
            out.write(2u * i, sowilo::dsl::pack(sample.ray.origin, sample.cone_width));
            out.write(2u * i + 1u, sowilo::dsl::pack(sample.ray.direction, sample.cone_spread));
        };
        const auto pipeline = require(device.compile(kernel));
        CommandEncoder commands;
        require(commands.dispatch(pipeline(output), 8u));
        require(require(device.submit(std::move(commands))).wait());
        const auto values = require(output.download());
        for (unsigned i = 0; i < 8; ++i) {
            Vec3 o{values[2 * i][0], values[2 * i][1], values[2 * i][2]},
                d{values[2 * i + 1][0], values[2 * i + 1][1], values[2 * i + 1][2]};
            if (kind == CameraKind::Orthographic) {
                near(o, {float(2 * int(i % 4) - 2), float(3 - 2 * int(i / 4)), 3}, "orthographic origin");
                near(d, {0, 0, 1}, "orthographic rays parallel");
                near(values[2 * i][3], 2, "orthographic finite footprint");
            } else {
                const double longitude = 2 * std::acos(-1.) * ((i % 4 + .5) / 4 - .5),
                             latitude = std::acos(-1.) * (.5 - (i / 4 + .5) / 2);
                near(o, camera.position, "panorama origin");
                near(d,
                     {float(std::cos(latitude) * std::sin(longitude)), float(std::sin(latitude)),
                      float(std::cos(latitude) * std::cos(longitude))},
                     "panorama longitude latitude");
            }
        }
    }
}
void filters(runes::Device &device) {
    using namespace runes;
    constexpr unsigned count = 32768;
    for (const auto settings :
         {FilterSettings{.kind = FilterKind::Box, .radius = 2}, FilterSettings{.kind = FilterKind::Tent, .radius = 2},
          FilterSettings{.kind = FilterKind::Gaussian, .radius = 2},
          FilterSettings{.kind = FilterKind::Mitchell, .radius = 2},
          FilterSettings{.kind = FilterKind::Gaussian, .radius = .001f, .alpha = .001f}}) {
        const auto kind = settings.kind;
        auto active = settings;
        // Unused parameters must not constrain the selected reconstruction kernel.
        if (kind != FilterKind::Gaussian) active.alpha = 0;
        if (kind != FilterKind::Mitchell) active.b = active.c = -1;
        const auto filter = prepare_filter(device, active);
        auto output = device.create_buffer<float2>(count);
        Kernel1D kernel = [&](BufferWrite<float2> out) {
            const auto i = dispatch_id().x;
            const auto sample = sowilo::dsl::sample_filter(filter, (cast<float>(i) + .5f) / float(count));
            out.write(i, sowilo::dsl::make_float2(sample.offset - .5f, sample.weight));
        };
        const auto pipeline = require(device.compile(kernel));
        CommandEncoder commands;
        require(commands.dispatch(pipeline(output), count));
        require(require(device.submit(std::move(commands))).wait());
        const auto values = require(output.download());
        double mean = 0, weight = 0, second = 0;
        bool negative = false;
        for (auto v : values) {
            check(std::isfinite(v[0]) && std::isfinite(v[1]) && std::abs(v[0]) <= 2, "finite filter support");
            weight += v[1];
            mean += v[0] * v[1];
            second += v[0] * v[0] * v[1];
            negative |= v[1] < 0;
        }
        near(float(weight / count), 1, "filter integrates constants", .001f);
        near(float(mean / count), 0, "even filter mean", .001f);
        if (kind == FilterKind::Box) near(float(second / count), 4.f / 3, "box second moment");
        if (kind == FilterKind::Tent) near(float(second / count), 2.f / 3, "tent second moment");
        if (kind == FilterKind::Mitchell) {
            check(negative, "Mitchell preserves negative lobes");
            near(float(second / count), 1.f / 9, "Mitchell second moment", .002f);
        }
    }
}
} // namespace
int main(int argc, char **argv) {
    try {
        auto device = sowilo::test::device(argc > 1 ? argv[1] : "interpreter");
        invalid();
        rays(device);
        projections(device);
        filters(device);
        std::cout << "camera orientation, crop, lens distribution and focal plane passed\n";
        return 0;
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
