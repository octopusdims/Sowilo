#include "volume/guided_phase.hpp"
#include "test_device.hpp"
#include <array>
#include <cmath>
#include <iostream>
#include <limits>
#include <numbers>
#include <vector>
using namespace sowilo;
using namespace runes;
using sowilo::test::require;
namespace {
constexpr double pi=std::numbers::pi;
void check(bool c,const char *m){if(!c)throw std::runtime_error(m);}
void near(double v,double e,double t,const char *m){
    if(!std::isfinite(v)||std::abs(v-e)>t)
        throw std::runtime_error(std::string(m)+": "+std::to_string(v)+" expected "+std::to_string(e));
}
struct Moments{
    double sum{},square{};
    void add(double v){sum+=v;square+=v*v;}
    void expect(double target,unsigned count,const char *message)const{
        const auto mean=sum/count,variance=std::max(0.,square/count-mean*mean);
        near(mean,target,7.*std::sqrt(variance/count)+3e-5,message);
    }
};
gpu::Bool same_bits(gpu::V3 a,gpu::V3 b){
    using namespace gpu;
    return (bitcast<unsigned>(extract<0>(a))==bitcast<unsigned>(extract<0>(b)))&
           (bitcast<unsigned>(extract<1>(a))==bitcast<unsigned>(extract<1>(b)))&
           (bitcast<unsigned>(extract<2>(a))==bitcast<unsigned>(extract<2>(b)));
}
struct Fixture{
    std::array<Medium,2> media;
    std::array<Volume,2> regions;
    Fixture(){
        auto dual=std::make_shared<MediumPhase>();dual->kind=PhaseKind::DualHg;
        dual->g1=field_constant(.6f);dual->g2=field_constant(-.5f);dual->weight=field_constant(.25f);
        auto first=std::make_shared<MediumMaterial>();first->extinction={.2f,.6f,0.f};first->phase=dual;
        auto second=std::make_shared<MediumMaterial>();second->extinction={.4f,.1f,0.f};
        second->anisotropy=field_constant(-.2f);
        media[0].kind=media[1].kind=MediumKind::Homogeneous;media[0].material=first;media[1].material=second;
        regions[0].medium_index=0;regions[1].medium_index=1;
        for(auto &r:regions)r.bounds={{-2,-2,-2},{2,2,2}};
    }
};
EnvironmentDistribution environment(bool flat=false){
    Environment e;e.image.width=64;e.image.height=32;
    for(unsigned y=0;y<32;++y)for(unsigned x=0;x<64;++x){
        const float value=flat?2.f:(std::cos(2.*pi*(x+.5)/64)>0.?16.f:1.f);
        e.image.pixels.push_back({value,value,value});
    }
    return make_environment_distribution(e);
}
HostDirectionGuide cache(bool flat=false){
    DirectionGuideConfig c;c.resolution={1,1,1};
    return make_direction_guide({},environment(flat),{{-1,-1,-1},{1,1,1}},c);
}
double hg(double cosine,double g){
    const auto d=(1.-g)*(1.-g)+2.*g*(1.-cosine);
    return (1.-g)*(1.+g)/(4.*pi*d*std::sqrt(d));
}
void mixture_contract(Device &device,unsigned count){
    const Fixture fixture;const auto volumes=upload_compact_volumes(device,fixture.media,fixture.regions);
    const auto prepared=cache();const auto guide=upload_direction_guide(device,prepared);
    const auto b=direction_guide_slope(prepared,{});const double bound=1.+length(b),mean_g=-.215;
    check(prepared.angular_enabled&&b.x>0.f,"fixture has no nonuniform angular proxy");
    const auto output=device.create_buffer<float4>(count*4+6);
    Kernel1D kernel=[=](BufferWrite<float4> out){
        using namespace gpu;using namespace gpu::volume;
        const auto id=dispatch_id().x;const Float3 position=float3{},incoming=float3{0,0,1};
        const PhaseMixture physical(volumes,position,UInt{0u},true);
        const GuidedPhaseMixture guided(volumes,position,guide);
        UInt state=sampling::pcg_hash(id+13981u);
        const auto component=random(state),u=random(state),v=random(state);
        const UInt original_state=state;
        const auto seed=guide_sample_seed(0x1234567812345678ull,UInt{0u},id,UInt{0u});
        const auto wi=guided.sample(incoming,component,u,v,seed);
        const auto evaluation=guided.evaluate(incoming,wi),original=physical.evaluate(incoming,wi);
        out.write(id*4u,pack(wi,evaluation.pdf.value));
        const auto cosine=2.f*random(state)-1.f,azimuth=2.f*pi*random(state);
        const auto radial=sqrt(maximum(1.f-cosine*cosine,0.f));
        const auto uniform=make_float3(radial*cos(azimuth),cosine,radial*sin(azimuth));
        const auto integral=guided.evaluate(incoming,uniform);
        out.write(id*4u+1u,pack(scale(integral.value,4.f*pi),integral.pdf.value*(4.f*pi)));
        out.write(id*4u+2u,pack(evaluation.value,cast<float>(same_bits(evaluation.value,original.value))));
        UInt independent=seed;
        const GuideDraws draws{random(independent),random(independent),random(independent),random(independent)};
        const auto reconstructed=guided.sample_with_draws(incoming,component,u,v,draws);
        UInt expected_state=original_state;
        random(expected_state);random(expected_state);
        out.write(id*4u+3u,make_float4(cast<float>(same_bits(wi,reconstructed)),physical.proposal_first_moment(),
                    cast<float>(state==expected_state),cast<float>(guided.guide_active())));
        if_(id==0u,[&]{
            const GuideDraws accepted{Float{0.f},Float{.9f},Float{.7f},Float{.35f}};
            const GuideDraws rejected{Float{0x1.fffffep-1f},Float{.9f},Float{.7f},Float{.35f}};
            const auto first=physical.sample(incoming,Float{0.f},Float{0.f},Float{.2f});
            const auto fallback=physical.sample(incoming,rejected.component,rejected.u,rejected.v);
            const auto a=guided.sample_with_draws(incoming,Float{0.f},Float{0.f},Float{.2f},accepted);
            const auto r=guided.sample_with_draws(incoming,Float{0.f},Float{0.f},Float{.2f},rejected);
            const auto ae=guided.evaluate(incoming,a),re=guided.evaluate(incoming,r);
            out.write(count*4u,pack(a,ae.pdf.value));
            out.write(count*4u+1u,pack(r,re.pdf.value));
            out.write(count*4u+2u,make_float4(cast<float>(same_bits(a,first)),cast<float>(same_bits(r,fallback)),
                cast<float>(!same_bits(first,fallback)),cast<float>(same_bits(guided.scattering_coefficient(),physical.scattering_coefficient()))));
            const Float3 nan_direction=float3{std::numeric_limits<float>::quiet_NaN(),0,1};
            const auto failed=guided.evaluate(nan_direction,incoming);
            out.write(count*4u+3u,pack(failed.value,failed.pdf.value));
            out.write(count*4u+4u,pack(guided.sample(nan_direction,Float{.1f},Float{.2f},Float{.3f},seed),
                                     cast<float>(failed.pdf.measure)));
            out.write(count*4u+5u,make_float4(
                cast<float>(guide_sample_seed(3ull,UInt{2u},UInt{3u},UInt{4u})!=
                            guide_sample_seed(0x100000003ull,UInt{2u},UInt{3u},UInt{4u})),0.f,0.f,0.f));
        });
    };
    check(!kernel.build_error(),"K1 mixture recording failed");
    std::cout<<"K1 mixture compiling IR_nodes="<<kernel.ir_function().nodes.size()<<std::endl;
    const auto shader=require(device.compile(kernel,{.initial_threadgroup={64,1,1}}));CommandEncoder commands;
    require(commands.dispatch(shader(output),count));require(require(device.submit(std::move(commands))).wait());
    const auto values=require(output.download());std::array<Moments,3> sample_mean,physical_integral;Moments normalization;
    auto expected_pdf=[&](const float4 &sample){
        const double first=.25*hg(sample[2],.6)+.75*hg(sample[2],-.5),second=hg(sample[2],-.2);
        return (.6*first+.4*second)*(1.+(b.x*sample[0]+b.y*sample[1]+b.z*sample[2]-mean_g*b.z)/bound);
    };
    for(unsigned i=0;i<count;++i){
        const auto sample=values[i*4],integral=values[i*4+1],physical=values[i*4+2],contract=values[i*4+3];
        near(length(Vec3{sample[0],sample[1],sample[2]}),1.,3e-6,"K1 sample is not normalized");
        near(sample[3],expected_pdf(sample),4e-6,"K1 full PDF omits acceptance/fallback or HG components");
        const auto first=.25*hg(sample[2],.6)+.75*hg(sample[2],-.5),second=hg(sample[2],-.2);
        near(physical[0],(.2*first+.4*second)/.6,3e-6,"K1 changed physical red phase");
        near(physical[1],(.6*first+.1*second)/.7,3e-6,"K1 changed physical green phase");
        check(physical[2]==0.f&&physical[3]==1.f,"K1 changed physical RGB bits/zero channel");
        check(contract[0]==1.f&&contract[2]==1.f&&contract[3]==1.f,"K1 independent guide stream shifted path draws or reconstructed differently");
        near(contract[1],mean_g,3e-6,"scalar proposal first moment uses the wrong RGB/lobe masses");
        for(unsigned c=0;c<3;++c){sample_mean[c].add(sample[c]);physical_integral[c].add(integral[c]);}
        normalization.add(integral[3]);
    }
    // HG E[omega omega^T] has transverse (1-E[g^2])/3 and axial
    // (1+2E[g^2])/3. This is independent of the tested implementation.
    constexpr double eg2=.15*.36+.45*.25+.4*.04;
    const double transverse=(1.-eg2)/3.,axial=(1.+2.*eg2)/3.-mean_g*mean_g;
    sample_mean[0].expect(transverse*b.x/bound,count,"K1 sampled x moment differs from analytic PDF");
    sample_mean[1].expect(transverse*b.y/bound,count,"K1 sampled y moment differs from analytic PDF");
    sample_mean[2].expect(mean_g+axial*b.z/bound,count,"K1 sampled HG moment differs from analytic PDF");
    normalization.expect(1.,count,"K1 full PDF is not normalized");
    for(unsigned c=0;c<3;++c)physical_integral[c].expect(c==2?0.:1.,count,"K1 physical RGB normalization changed");
    const auto forced=values[count*4+2];
    check(forced[0]==1.f&&forced[1]==1.f&&forced[2]==1.f&&forced[3]==1.f,"forced accept/independent fallback contract failed");
    near(values[count*4][3],expected_pdf(values[count*4]),4e-6,"accepted direction has conditional instead of full PDF");
    near(values[count*4+1][3],expected_pdf(values[count*4+1]),4e-6,"fallback direction has conditional instead of full PDF");
    for(unsigned row:{count*4+3,count*4+4})for(unsigned c=0;c<3;++c)
        check(std::isnan(values[row][c]),"K1 masked nonfinite physical angular input");
    check(values[count*4+3][3]==0.f&&values[count*4+4][3]==float(gpu::PdfMeasure::None),
          "failed physical angular input acquired a positive PDF");
    check(values[count*4+5][0]==1.f,"guide RNG ignored high render-seed bits");
    std::cout<<"K1 exact normalization/full RGB dual-HG PDF, first/second moments, acceptance/fallback and RNG isolation passed\n";
}
void identity_and_support(Device &device){
    const Fixture fixture;const auto volumes=upload_compact_volumes(device,fixture.media,fixture.regions);
    const auto flat=upload_direction_guide(device,cache(true)),active=upload_direction_guide(device,cache());
    check(flat.enabled&&!flat.angular_enabled,"flat fixture has no host angular bypass");
    const auto output=device.create_buffer<float4>(8);
    auto record_identity=[&](bool wrapped){
        return Kernel1D{[=](BufferWrite<float4> out){
            using namespace gpu;using namespace gpu::volume;
            const auto id=dispatch_id().x;const Float3 incoming=float3{0,0,1},position=float3{};
            UInt state=sampling::pcg_hash(id+971u);const auto component=random(state),u=random(state),v=random(state);
            if(wrapped){
                const GuidedPhaseMixture phase(volumes,position,flat);
                const auto wi=phase.sample(incoming,component,u,v);
                out.write(id,pack(wi,phase.evaluate(incoming,wi).pdf.value));
            }else{
                const PhaseMixture phase(volumes,position);
                const auto wi=phase.sample(incoming,component,u,v);
                out.write(id,pack(wi,phase.evaluate(incoming,wi).pdf.value));
            }
        }};
    };
    auto physical=record_identity(false),guided=record_identity(true);
    check(!physical.build_error()&&!guided.build_error(),"identity kernel recording failed");
    std::cout<<"flat phase recording: physical_nodes="<<physical.ir_function().nodes.size()
             <<" guided_nodes="<<guided.ir_function().nodes.size()
             <<" physical_captures="<<physical.captures().size()
             <<" guided_captures="<<guided.captures().size()<<'\n';
    check(physical.ir_function().nodes.size()==guided.ir_function().nodes.size()&&
          physical.captures().size()==guided.captures().size(),"flat guiding recorded extra IR/resources before DCE");
    auto run=[&](auto &kernel,unsigned dispatch_count=8u){
        const auto shader=require(device.compile(kernel));CommandEncoder commands;
        require(commands.dispatch(shader(output),dispatch_count));require(require(device.submit(std::move(commands))).wait());
        return require(output.download());
    };
    const auto old=run(physical),flat_values=run(guided);
    check(old==flat_values,"flat guiding changed phase directions/PDF bits");
    Kernel1D support=[=](BufferWrite<float4> out){
        using namespace gpu;using namespace gpu::volume;
        const Float3 incoming=float3{0,0,1},outside=float3{1.5f,0,0};
        const PhaseMixture base(volumes,outside);const GuidedPhaseMixture wrapper(volumes,outside,active);
        const auto a=base.sample(incoming,Float{.2f},Float{.4f},Float{.6f});
        const auto b=wrapper.sample(incoming,Float{.2f},Float{.4f},Float{.6f},UInt{912u});
        out.write(0u,make_float4(cast<float>(same_bits(a,b)),cast<float>(!wrapper.guide_active()),
            base.evaluate(incoming,a).pdf.value,wrapper.evaluate(incoming,b).pdf.value));
        const RayPoint point{Float3{float3{-1.5f,0,0}},Float3{float3{1,0,0}},Float{1.5f},Float{4.f}};
        const PhaseMixture ray(volumes,point);const GuidedPhaseMixture guided_ray(volumes,point,active);
        const auto rv=ray.evaluate(incoming,a),gv=guided_ray.evaluate(incoming,a);
        out.write(1u,make_float4(cast<float>(same_bits(rv.value,gv.value)),cast<float>(guided_ray.guide_active()),gv.pdf.value,0.f));
        const RayPoint failed_point{Float3{float3{std::numeric_limits<float>::infinity(),0,0}},
            Float3{float3{1,0,0}},Float{0.f},Float{1.f}};
        const GuidedPhaseMixture failed(volumes,failed_point,active);
        const auto e=failed.evaluate(incoming,incoming);
        out.write(2u,pack(e.value,e.pdf.value));
        out.write(3u,pack(failed.sample(incoming,Float{.2f},Float{.4f},Float{.6f},UInt{13u}),
                          cast<float>(failed.guide_active())));
    };
    const auto support_values=run(support,1u);
    check(support_values[0][0]==1.f&&support_values[0][1]==1.f&&support_values[0][2]==support_values[0][3],
          "outside-cache guiding changed physical phase");
    check(support_values[1][0]==1.f&&support_values[1][1]==1.f&&support_values[1][2]>0.f,
          "RayPoint guiding changed physical RGB/support");
    for(unsigned row:{2u,3u})for(unsigned c=0;c<3;++c)
        check(std::isnan(support_values[row][c]),"guide masked failed physical RayPoint");
    check(support_values[2][3]==0.f&&support_values[3][3]==0.f,"failed physical RayPoint enabled guiding");
    std::cout<<"flat phase bit/IR identity, outside support and failed physical RayPoint passed\n";
}
void overflow_first_moment(Device &device){
    const Fixture fixture;std::vector<Volume> regions(66,fixture.regions[0]);regions.back().medium_index=1;
    const auto volumes=upload_compact_volumes(device,fixture.media,regions);
    check(bool(volumes.runtime),"overflow fixture did not use runtime tables");
    const auto runtime=*volumes.runtime;const auto output=device.create_buffer<float4>(1);
    Kernel1D kernel=[=](BufferWrite<float4> out){
        using namespace gpu;using namespace gpu::volume;
        const RuntimePhaseMixture phase(runtime.tables,runtime.aggregate,Float3{float3{}},UInt{0u},nullptr,true);
        out.write(0u,make_float4(phase.proposal_first_moment(),cast<float>(phase.overflowed()),
                               cast<float>(phase.cached_regions()),cast<float>(!phase.geometry_failed())));
    };
    check(!kernel.build_error(),"overflow first moment recording failed");
    const auto shader=require(device.compile(kernel));CommandEncoder commands;
    require(commands.dispatch(shader(output),1u));require(require(device.submit(std::move(commands))).wait());
    const auto row=require(output.download())[0];
    const auto expected=(65.*(-.225)+(2./3.)*(-.2))/(65.+2./3.);
    near(row[0],expected,3e-6,"overflow first moment omitted an HG/RGB region");
    check(row[1]==1.f&&row[2]==64.f&&row[3]==1.f,"overflow first moment did not exercise the complete traversal fallback");
    std::cout<<"complete scalar HG first moment survives region-cache overflow\n";
}
}
int main(int argc,char **argv){try{
    const std::string backend=argc>1?argv[1]:"vulkan";auto device=sowilo::test::device(backend);
    mixture_contract(device,backend=="interpreter"?4096u:65536u);
    identity_and_support(device);overflow_first_moment(device);return 0;
}catch(const std::exception &e){std::cerr<<e.what()<<'\n';return 1;}}
