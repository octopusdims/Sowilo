#include "sampler/filter/sampling.hpp"
#include <runes/backends/interpreter.hpp>
#include <iostream>
int main() {
    using namespace sowilo; using namespace runes;
    try {
        auto device=interpreter::create_device();
        for (auto kind:{FilterKind::Box,FilterKind::Tent,FilterKind::Gaussian,FilterKind::Mitchell}) {
            const FilterSettings settings{kind,2.f,.001f,0.f,1.f};
            const auto filter=prepare_filter(device,settings);
            auto output=device.create_buffer<float4>(4096);
            Kernel1D kernel=[&](BufferWrite<float4> out) {
                using namespace sowilo::dsl;
                const auto u=(cast<float>(dispatch_id().x)+.5f)/4096.f;
                const auto x=(u*2.f-1.f)*2.5f;
                const auto sample=sample_filter(filter,u);
                out.write(dispatch_id().x,make_float4(x,sowilo::dsl::filter_value(settings,x),sample.offset,sample.weight));
            };
            auto pipeline = check_runes(device.compile(kernel));
            CommandEncoder commands;
            check_runes(commands.dispatch(pipeline(output), 4096u));
            check_runes(check_runes(device.submit(std::move(commands))).wait());
            double integral=0;
            for (auto v : check_runes(output.download())) {
                if(!std::isfinite(v[1]) || std::abs(v[1]-sowilo::filter_value(settings,double(v[0])))>3e-6)
                    throw std::runtime_error("CPU/DSL filter kernel mismatch");
                if(!std::isfinite(v[2]) || std::abs(v[2]-.5f)>settings.radius || !std::isfinite(v[3]))
                    throw std::runtime_error("filter sample outside support");
                integral+=v[3]/4096.;
            }
            if(std::abs(integral-1.)>.003) throw std::runtime_error("signed filter reconstruction normalization");
        }
        std::cout<<"Filter-only consumer passed\n";
    }catch(const std::exception &e){std::cerr<<e.what()<<'\n';return 1;}
}
