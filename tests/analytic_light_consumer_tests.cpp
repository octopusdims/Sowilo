#include "light/analytic_sampling.hpp"
#include "core/runes.hpp"
#include <runes/backends/interpreter.hpp>
#include <iostream>
int main() {
    using namespace sowilo; using namespace runes;
    try {
        auto device = interpreter::create_device();
        auto output = device.create_buffer<float4>(1);
        for (auto kind : {AnalyticLightKind::Point, AnalyticLightKind::Spot, AnalyticLightKind::Directional})
            for (float distance : {0.f, 2.f, 4.f})
                for (float cosine : {.4f, .7f, 1.f})
                    for (bool hard : {false, true}) {
                        const float outer=.5f, inner=hard ? outer : .9f;
                        Kernel1D kernel = [&](BufferWrite<float4> out) {
                            using namespace sowilo::dsl;
                            Var<bool> valid=false, finite=false;
                            Var<float3> wi=float3{}, radiance=float3{};
                            sample_analytic_light(Float{float(kind)},Float4{float4{0,0,0,float(kind)}},
                                Float4{float4{std::sqrt(1-cosine*cosine),0,cosine,outer}},
                                Float4{float4{8,4,2,inner}},[&]{return Float3{float3{0,0,distance}};},
                                {valid,finite,wi,radiance},[](Float){},[]{},[]{});
                            out.write(0u,make_float4(extract<0>(radiance.load()),cast<float>(valid.load()),
                                                   cast<float>(finite.load()),analytic_light_pdf().value));
                        };
                        auto pipeline = check_runes(device.compile(kernel));
                        CommandEncoder commands;
                        check_runes(commands.dispatch(pipeline(output), 1u));
                        check_runes(check_runes(device.submit(std::move(commands))).wait());
                        const auto result = check_runes(output.download())[0];
                        const bool directional=kind==AnalyticLightKind::Directional;
                        float falloff=1;
                        if(kind==AnalyticLightKind::Spot) {
                            const float t=hard ? float(cosine>=outer) : std::clamp((cosine-outer)/(inner-outer),0.f,1.f);
                            falloff=t*t*t*t;
                        }
                        const float expected=directional ? 8 : distance>0 ? 8*falloff/(distance*distance) : 0;
                        if(std::abs(result[0]-expected)>1e-5f || result[1]!=float(directional || (distance>0 && falloff>0)) ||
                           result[2]!=float(!directional) || result[3]!=1)
                            throw std::runtime_error("analytic conditional sample mismatch");
                    }
        std::cout << "Analytic light-only consumer passed\n";
    }catch(const std::exception &e){std::cerr<<e.what()<<'\n';return 1;}
}
