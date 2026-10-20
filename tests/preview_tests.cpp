#include "app/preview.hpp"
#include "core/runes.hpp"
#include <chrono>
#include <cstdlib>
#include <iostream>
#include <thread>
#include "app/device.hpp"

int main() {
    using namespace sowilo;
    try {
#if defined(SOWILO_TEST_PREVIEW_METAL) || defined(SOWILO_TEST_PREVIEW_VULKAN) || defined(SOWILO_TEST_PREVIEW_CPU)
#ifdef SOWILO_TEST_PREVIEW_METAL
        constexpr auto backend = "metal";
#elif defined(SOWILO_TEST_PREVIEW_CPU)
        constexpr auto backend = "cpu";
#else
        constexpr auto backend = "vulkan";
#endif
        runes::Context context;
        register_native_backends(context);
        const auto device = check_runes(create_backend_device(context, backend));
        if (!Preview::available()) throw std::runtime_error("preview-enabled target reported unavailable");
        constexpr unsigned width = 48, height = 32;
        std::vector<Vec3> sums;
        for (unsigned y = 0; y < height; ++y)
            for (unsigned x = 0; x < width; ++x) sums.push_back({float(x) / width * 3.f, float(y) / height * 3.f, .1f});
        const Film film{width, height, sums, 2u};
        const ToneSettings settings{.exposure_ev = .7f};
        const auto before = display_pixels(film, settings);
        const auto device_film = DeviceFilmView::upload(device, film);
        Preview preview{device, width, height};
        bool rejected = false;
        try {
            (void)preview.present(DeviceFilmView::upload(device, Film{1u, 1u, {Vec3{1, 0, 0}}, 1u}));
        } catch (const std::invalid_argument &) {
            rejected = true;
        }
        if (!rejected) throw std::runtime_error("preview accepted a changed render resolution");
        unsigned frames = 0;
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(8);
        while (preview.poll() && frames < 3 && std::chrono::steady_clock::now() < deadline) {
            const ToneSettings frame_settings{.exposure_ev = frames == 2 ? 300.f : .7f,
                                              .mapping = frames == 1 ? ToneMapping::Reinhard : ToneMapping::Standard};
            if (preview.present(device_film, frame_settings)) {
                ++frames;
                if (frames == 1) preview.resize(173, 91);
                if (frames == 2) preview.resize(67, 109);
            } else
                std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
        if (frames != 3) throw std::runtime_error("preview did not present three actual frames");
        (void)preview.poll(); // Paint the final handed-off frame before closing.
        if (film.width() != width || film.height() != height || display_pixels(film, settings) != before)
            throw std::runtime_error("display resizing changed the fixed-resolution film");
        preview.close();
        if (preview.open() || preview.poll() || preview.present(device_film))
            throw std::runtime_error("closed preview remained active");
        std::cout << "Three native presentations, two display resizes and programmatic close passed\n";
#else
        if (Preview::available()) throw std::runtime_error("headless target unexpectedly enables preview");
        try {
            Preview preview{runes::Device{}, 48, 32};
        } catch (const std::runtime_error &) {
            std::cout << "Headless preview reports unavailable without window dependencies\n";
            return 0;
        }
        throw std::runtime_error("headless preview constructor unexpectedly succeeded");
#endif
        return 0;
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
