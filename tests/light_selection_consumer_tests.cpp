#include "sampler/light/selection.hpp"
#include "core/runes.hpp"
#include <runes/backends/interpreter.hpp>
#include <iostream>
#include <cmath>
int main() {
    using namespace sowilo; using namespace runes;
    try {
        auto device = interpreter::create_device();
        const std::array<HostLight,3> records{{{LightKind::Area,0,{}, {},1.},
            {LightKind::Environment,0,{}, {},2.}, {LightKind::Analytic,0,{}, {},3.}}};
        const LightSelectionInput input{records,1,{-1,-1,-1},{1,1,1}};
        for (auto kind : {LightSamplerKind::Uniform,LightSamplerKind::Power,LightSamplerKind::Bvh}) {
            const auto sampler = prepare_light_sampler(device,input,kind);
            auto output = device.create_buffer<float4>(4096);
            Kernel1D kernel = [&](BufferWrite<float4> out) {
                using namespace sowilo::dsl;
                const auto id=dispatch_id().x;
                const auto selected=sample_light_source(sampler,Float3{float3{0,0,2}},sampling::pcg_hash(id));
                out.write(id,make_float4(cast<float>(selected.id),selected.pmf,
                    light_source_pmf(sampler,selected.id,Float3{float3{0,0,2}}),0.f));
            };
            auto pipeline = check_runes(device.compile(kernel));
            CommandEncoder commands;
            check_runes(commands.dispatch(pipeline(output), 4096u));
            check_runes(check_runes(device.submit(std::move(commands))).wait());
            std::array<unsigned,3> counts{};
            for (auto v : check_runes(output.download())) {
                if (!std::isfinite(v[0]) || v[0]<0 || v[0]>2) throw std::runtime_error("invalid selected ID");
                const unsigned id=unsigned(v[0]); ++counts[id];
                const double p=kind==LightSamplerKind::Uniform?1./3.:(id+1)/6.;
                if (!std::isfinite(v[1]) || !std::isfinite(v[2]) || std::abs(v[1]-p)>1e-6 || std::abs(v[2]-p)>1e-6)
                    throw std::runtime_error("selection PMF mismatch");
            }
            for (unsigned i=0;i<3;++i) {
                const double p=kind==LightSamplerKind::Uniform?1./3.:(i+1)/6.;
                if(std::abs(counts[i]/4096.-p)>.04) throw std::runtime_error("selection frequencies mismatch");
            }
        }
        std::cout << "Light-selection-only consumer passed\n";
    } catch(const std::exception &e) {std::cerr<<e.what()<<'\n';return 1;}
}
