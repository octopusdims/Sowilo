#include "volume/functional_sampling.hpp"
#include "volume/density_grid.hpp"
#include "test_device.hpp"
#include <nanovdb/tools/CreateNanoGrid.h>
#include <array>
#include <cmath>
#include <iostream>
using namespace sowilo;
using namespace runes;
using sowilo::test::require;
namespace {
void check(bool ok,const std::string &why) { if (!ok) throw std::runtime_error(why); }
void near(double a,double b,double tolerance,const std::string &why) {
    check(std::isfinite(a)&&std::abs(a-b)<=tolerance,why+": "+std::to_string(a)+" != "+std::to_string(b));
}
void sampling_test(Device &device,unsigned count,bool grid,bool emission_only,bool emit=true,
    FunctionalSamplingSettings settings={}) {
    Medium medium{.name="test",.kind=grid?MediumKind::Grid:MediumKind::Homogeneous,
        .sigma_a={.12f,.24f,.36f},.sigma_s={.18f,.16f,.14f},.emission={.4f,.2f,.1f}};
    if (emission_only) { medium.sigma_a={}; medium.sigma_s={}; }
    if (!emit) medium.emission={};
    if (grid) {
        nanovdb::tools::build::FloatGrid source(0.f); auto access=source.getAccessor();
        for (int x=0;x<8;++x) for (int y=0;y<8;++y) for (int z=0;z<8;++z)
            access.setValue({x,y,z},.2f+.2f*x);
        auto handle=nanovdb::tools::createNanoGrid(source,nanovdb::tools::StatsMode::Disable);
        auto density=std::make_shared<DensityGrid>(prepare_density_grid(handle,{}));
        // One loose cell forces both positive and negative residuals.
        density->majorants.resize(1); density->majorants[0].children=0;
        density->majorants[0].average=.9f; medium.grid=density;
    }
    const std::array media{medium};
    const std::array regions{Volume{.name="slab",.medium_index=0,.bounds={{0,0,0},{7,7,7}}}};
    const auto volumes=upload_volumes(device,media,regions);
    constexpr unsigned fields=7;
    auto output=device.create_buffer<float3>(count*fields);
    auto errors=device.create_buffer<std::uint32_t>(count);
    std::vector<float3> proposal,guide;
    for (auto mode:{TransmittanceKind::ResidualRatio,TransmittanceKind::Ratio,TransmittanceKind::Delta}) {
        Kernel1D kernel=[=](BufferWrite<float3> out,BufferWrite<std::uint32_t> status) {
            using namespace sowilo::gpu;
            const auto id=dispatch_id().x; UInt invalid=0u;
            Float3 beta=float3{1,1,1};
            const auto result=volume::sample_functional(volumes,Float3{float3{-2,3,3}},Float3{float3{1,0,0}},
                Float{9.f},beta,sampling::pcg_hash(id+5297u),invalid,UInt{0u},mode,Bool{true},
                [](F t) { return 1.f+.25f*t; },nullptr,Float3{float3{.01f,.5f,1.f}},settings);
            Float3 escape=float3{},scatter=float3{};
            if_else(result.collision.scattered,[&]{scatter=beta;},[&]{escape=beta;});
            out.write(id*fields,escape); out.write(id*fields+1u,scatter); out.write(id*fields+2u,result.emission);
            out.write(id*fields+3u,make_float3(result.collision.distance,result.distance_denominator,result.escape_probability));
            // Independent functional evaluation must match endpoint tracking for
            // the same realization, including overlapping analytic attenuation.
            volume::Walker walker(volumes,Float3{float3{-2,3,3}},Float3{float3{1,0,0}},Float{9.f});
            const auto seed=sampling::pcg_hash(id+1309u);
            const auto values=volume::evaluate_function(walker,Float{9.f},seed,invalid,mode,Float{2.1f},Float{9.f});
            const auto terminal=volume::transmittance(volumes,Float3{float3{-2,3,3}},Float3{float3{1,0,0}},Float{9.f},
                seed,invalid,UInt{0u},mode,{.roulette=false});
            out.write(id*fields+4u,values.second-terminal);
            const auto prefix=volume::transmittance(volumes,Float3{float3{-2,3,3}},Float3{float3{1,0,0}},Float{2.1f},
                seed,invalid,UInt{0u},mode,{.roulette=false});
            out.write(id*fields+5u,values.first-prefix);
            out.write(id*fields+6u,result.guide_factor);
            status.write(id,invalid);
        };
        const auto pipeline=require(device.compile(kernel)); CommandEncoder commands;
        require(commands.dispatch(pipeline(output,errors),count)); require(require(device.submit(std::move(commands))).wait());
        const auto pixels=require(output.download()); const auto flags=require(errors.download());
        std::array<std::array<double,3>,3> sums{},squares{};
        if (proposal.empty()) { proposal.resize(count); guide.resize(count); }
        for (unsigned i=0;i<count;++i) {
            check(flags[i]==0,"functional sampling numerical failure at "+std::to_string(i));
            for (unsigned c=0;c<3;++c) {
                near(pixels[i*fields+4][c],0,5e-6,"functional endpoint agrees with canonical tracking");
                near(pixels[i*fields+5][c],0,5e-6,"functional interior agrees with canonical tracking");
                if (mode==TransmittanceKind::ResidualRatio) {
                    proposal[i][c]=pixels[i*fields+3][c]; guide[i][c]=pixels[i*fields+6][c];
                } else {
                    near(pixels[i*fields+3][c],proposal[i][c],0,"all modes must use exactly the same distance PDF/sample");
                    near(pixels[i*fields+6][c],guide[i][c],0,"guide spectral propagation must be estimator independent");
                }
                for (unsigned f=0;f<3;++f) {
                    const auto value=pixels[i*fields+f][c]; check(std::isfinite(value)&&value>=0,"invalid contribution");
                    sums[f][c]+=value; squares[f][c]+=double(value)*value;
                }
            }
        }
        for (unsigned c=0;c<3;++c) {
            const double extinction=emission_only?0:std::array{.3,.4,.5}[c], optical=grid?6.4:7.;
            const double tr=std::exp(-extinction*optical), integral=extinction>0?(1-tr)/extinction:optical;
            const std::array expected{tr,(emission_only?0:std::array{.18,.16,.14}[c])*integral,
                (emit?std::array{.4,.2,.1}[c]:0)*integral};
            for (unsigned f=0;f<3;++f) {
                const auto mean=sums[f][c]/count,variance=std::max(0.,squares[f][c]/count-mean*mean);
                near(mean,expected[f],6*std::sqrt(variance/count)+2e-4,"analytic mean mode="+
                    std::string(transmittance_name(mode))+" field="+std::to_string(f));
            }
        }
        std::cout << "functional grid=" << grid << " source_only=" << emission_only << " emit=" << emit << " mode=" << transmittance_name(mode)
            << " samples=" << count << " passed\n";
    }
}
void phase_position_test(Device &device,unsigned count) {
    nanovdb::tools::build::FloatGrid source(0.f); auto access=source.getAccessor();
    for (int x=0;x<8;++x) for (int y=0;y<8;++y) for (int z=0;z<8;++z) access.setValue({x,y,z},1.f);
    auto handle=nanovdb::tools::createNanoGrid(source,nanovdb::tools::StatsMode::Disable);
    auto density=std::make_shared<DensityGrid>(prepare_density_grid(handle,{}));
    density->majorants.resize(1); density->majorants[0].children=0; density->majorants[0].average=.9f;
    const std::array media{Medium{.name="thin translated slab",.kind=MediumKind::Grid,.sigma_s={333,333,333},.grid=density}};
    Volume region{.medium_index=0}; region.object_to_world(0,0)=.001f; region.object_to_world(0,3)=2048.f;
    const std::array regions{region}; const auto volumes=upload_volumes(device,media,regions);
    auto output=device.create_buffer<uint2>(count);
    Kernel1D kernel=[=](BufferWrite<uint2> out) {
        using namespace sowilo::gpu;
        const auto id=dispatch_id().x; UInt invalid=0u,witness=0u;
        const Float3 origin=float3{2048.f-.002f,3,3},direction=float3{1,0,0};
        Float3 beta=float3{1,1,1};
        const auto sample=volume::sample_functional(volumes,origin,direction,Float{.02f},beta,
            sampling::pcg_hash(id+389u),invalid);
        if_(sample.collision.scattered,[&] {
            volume::PhaseMixture phase(volumes,origin+scale(direction,sample.collision.distance));
            const auto pdf=phase.evaluate(direction,direction).pdf;
            if_((maximum_component(beta)>0.f)&!has_measure(pdf,PdfMeasure::SolidAngle),[&]{invalid=4u;});
        });
        const auto t=.02f*(cast<float>(id)+.5f)/float(count);
        volume::PhaseMixture probe(volumes,origin+scale(direction,t));
        volume::Walker ray(volumes,origin,direction,Float{.02f});
        const auto local=ray.coefficients(t).scattering;
        if_((maximum_component(local)>0.f)&(maximum_component(probe.scattering_coefficient())==0.f),[&]{witness=1u;});
        out.write(id,make_uint2(invalid,witness));
    };
    const auto pipeline=require(device.compile(kernel)); CommandEncoder commands;
    require(commands.dispatch(pipeline(output),count)); require(require(device.submit(std::move(commands))).wait());
    unsigned witnesses=0;
    for (const auto value:require(output.download())) {
        check(value[0]==0,"positive distance weight with an empty phase distribution"); witnesses+=value[1];
    }
    check(witnesses>0,"translated fixture did not expose local/world coordinate rounding disagreement");
    std::cout << "phase position consistency witnesses=" << witnesses << '\n';
}
}
int main(int argc,char **argv) {
    try {
        const std::string backend=argc>1?argv[1]:"interpreter";
        auto device=sowilo::test::device(backend); const unsigned count=backend=="interpreter"?2048:32768;
        sampling_test(device,count,false,false); sampling_test(device,count,true,false);
        sampling_test(device,count,true,true);
        sampling_test(device,count,true,false,false);
        sampling_test(device,count,true,false,true,{4,3});
        phase_position_test(device,count);
        return 0;
    } catch (const std::exception &e) { std::cerr << e.what() << '\n'; return 1; }
}
