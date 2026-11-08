#include "film/device_film.hpp"
#include "film/display.hpp"
#include "core/runes.hpp"
#include <runes/backends/interpreter.hpp>
#include <iostream>
namespace {
void check(bool value,const char *message) { if(!value) throw std::runtime_error(message); }
template<class F> void rejects(F f) {
    try { f(); } catch(const std::exception &) {return;}
    throw std::runtime_error("invalid film publication accepted");
}
}
int main() {
    using namespace sowilo; using namespace runes;
    try {
        auto device=interpreter::create_device();
        DeviceFilmView retained;
        {
            const std::vector<float3> pixels{{2,4,6}};
            auto sums = check_runes(device.create_buffer<float3>(std::span{pixels}));
            const std::vector<float3> zeros(1);
            auto residuals = check_runes(device.create_buffer<float3>(std::span{zeros}));
            FilmPublication producer{sums, residuals, 1, 1};
            rejects([&]{(void)producer.view();});
            rejects([&]{producer.publish_completed(0);});
            producer.publish_completed(2);
            auto first=producer.view();
            check(first.download().average(0)[1]==2,"independent producer resolution");
            Display display{device,1,1};
            (void)display.convert(first);
            check(display.statistics().downloaded_bytes==0,"second producer displays without CPU readback");
            producer.invalidate();
            check(!first.valid(),"writing invalidates existing view");
            rejects([&]{(void)first.download();});
            rejects([&]{(void)producer.view();});
            // This producer publishes only after the upload has completed.
            check_runes(sums.upload(std::span{pixels}));
            producer.publish_completed(1);
            auto second=producer.view();
            producer.publish_completed(2);
            check(!second.valid(),"replacement publication invalidates previous view");
            retained=producer.view();
            const std::vector<std::uint32_t> errors{1};
            auto status = check_runes(device.create_buffer<std::uint32_t>(std::span{errors}));
            FilmPublication failed{sums, residuals, 1, 1, status};
            failed.publish_completed(1);
            rejects([&]{(void)failed.view().download();});
            failed.invalidate();
            rejects([&]{(void)failed.view();});
            rejects([&] { FilmPublication no_residuals{sums, {}, 1, 1}; });
            rejects([&] { FilmPublication wrong{sums, residuals, 2, 1}; });
        }
        check(retained.valid() && retained.download().average(0)[2]==3,"view retains published storage");
        std::cout<<"Independent Film producer lifecycle passed\n";
    }catch(const std::exception &e){std::cerr<<e.what()<<'\n';return 1;}
}
