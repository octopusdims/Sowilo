#include "volume/transport.hpp"
#include "integrator/mega_path.hpp"
#include "renderer/resources.hpp"
#include "test_device.hpp"
#include <chrono>
#include <iostream>
#include <numbers>
using namespace runes;
using namespace sowilo;
using sowilo::test::require;
namespace {
void check(bool b, const std::string &s) { if (!b) throw std::runtime_error(s); }
void near(float a, float b, float tolerance, const std::string &s) {
    check(std::isfinite(a) && std::abs(a-b) <= tolerance, s+": "+std::to_string(a)+" expected "+std::to_string(b));
}
HostScene slab() {
    HostScene host;
    host.media.push_back({.name="fog",.kind=MediumKind::Homogeneous,.sigma_a={.2f,.3f,.4f},.sigma_s={.4f,.2f,.1f}});
    host.volumes.push_back({.name="slab",.medium_index=0,.bounds={{-10,-10,0},{10,10,2}}});
    return host;
}
void transport(Device &device, unsigned count) {
    const auto start = std::chrono::steady_clock::now();
    auto host = slab();
    auto homogeneous = upload_volumes(device,host);
    host.media[0].sigma_a = host.media[0].sigma_a*.5f; host.media[0].sigma_s = host.media[0].sigma_s*.5f;
    host.volumes.push_back(host.volumes[0]);
    auto overlap = upload_volumes(device,host);
    auto output = device.create_buffer<float3>(count*4);
    auto status = device.create_buffer<std::uint32_t>(count);
    Kernel1D kernel = [=](BufferWrite<float3> out,BufferWrite<std::uint32_t> error) {
        using namespace sowilo::gpu;
        const auto id = dispatch_id().x;
        UInt invalid = 0u;
        const Float3 origin = float3{0,0,-1}, direction = float3{0,0,1};
        out.write(id*4u,volume::transmittance(homogeneous,origin,direction,Float{4.f},id,invalid));
        out.write(id*4u+1u,volume::transmittance(overlap,origin,direction,Float{4.f},id,invalid));
        Float3 beta = float3{1,1,1};
        const auto event = volume::sample(homogeneous,origin,direction,Float{4.f},beta,sampling::pcg_hash(id),invalid);
        Float3 escape = float3{}, scatter = float3{};
        if_else(event.scattered,[&] { scatter=beta; },[&] { escape=beta; });
        out.write(id*4u+2u,escape); out.write(id*4u+3u,scatter);
        error.write(id,invalid);
    };
    const auto pipeline = require(device.compile(kernel));
    CommandEncoder commands;
    require(commands.dispatch(pipeline(output,status),count));
    require(require(device.submit(std::move(commands))).wait());
    const auto values = require(output.download());
    const auto errors = require(status.download());
    std::array<double,3> escaped{}, scattered{};
    const std::array<float,3> extinction{.6f,.5f,.5f}, sigma_s{.4f,.2f,.1f};
    for (unsigned i=0;i<count;++i) {
        check(errors[i]==0,"medium traversal/majorant failure");
        for (unsigned c=0;c<3;++c) {
            const auto exact = std::exp(-extinction[c]*2);
            near(values[i*4][c],exact,2e-6f,"analytic RGB transmittance");
            near(values[i*4+1][c],exact,2e-6f,"additive overlapping media");
            escaped[c]+=values[i*4+2][c]; scattered[c]+=values[i*4+3][c];
        }
    }
    for (unsigned c=0;c<3;++c) {
        const auto tr = std::exp(-extinction[c]*2);
        near(float(escaped[c]/count),tr,.035f,"RGB weighted tracking escape");
        near(float(scattered[c]/count),sigma_s[c]/extinction[c]*(1-tr),.035f,"RGB weighted tracking scattering");
    }
    std::cout << "transport samples=" << count
              << " elapsed_ms=" << std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count() << '\n';
}
void hg(Device &device,unsigned count) {
    auto output = device.create_buffer<float3>(count);
    Kernel1D kernel = [=](BufferWrite<float3> out) {
        using namespace sowilo::gpu;
        const auto id=dispatch_id().x;
        UInt state = sampling::pcg_hash(id);
        const auto u=volume::random(state),v=volume::random(state);
        const Float3 w=float3{0,0,1};
        out.write(id,make_float3(extract<2>(volume::sample_phase(w,Float{-.85f},u,v)),
            extract<2>(volume::sample_phase(w,Float{0.f},u,v)),extract<2>(volume::sample_phase(w,Float{.85f},u,v))));
    };
    auto pipeline=require(device.compile(kernel)); CommandEncoder commands;
    require(commands.dispatch(pipeline(output),count)); require(require(device.submit(std::move(commands))).wait());
    std::array<double,3> sum{};
    for (auto p:require(output.download())) for (unsigned c=0;c<3;++c) sum[c]+=p[c];
    for (unsigned c=0;c<3;++c) near(float(sum[c]/count),float(int(c)-1)*.85f,.025f,"HG mean cosine");
}
void phase_mixture(Device &device,unsigned count) {
    auto host=slab();
    host.media[0].sigma_a={}; host.media[0].sigma_s={1,0,0}; host.media[0].g=.7f;
    host.media.push_back({.name="blue",.kind=MediumKind::Homogeneous,.sigma_s={0,.5f,2},.g=-.4f});
    host.volumes.push_back(host.volumes[0]); host.volumes[1].medium_index=1;
    const auto volumes=upload_volumes(device,host);
    auto output=device.create_buffer<float4>(count);
    Kernel1D kernel=[=](BufferWrite<float4> out) {
        using namespace sowilo::gpu;
        const auto id=dispatch_id().x; UInt state=sampling::pcg_hash(id);
        volume::PhaseMixture mixture(volumes,Float3{float3{0,0,1}});
        const auto component=volume::random(state),u=volume::random(state),v=volume::random(state);
        const Float3 w=float3{0,0,1};
        const auto wi=mixture.sample(w,component,u,v);
        const auto evaluation=mixture.evaluate(w,wi);
        out.write(id,make_float4(extract<2>(wi),extract<0>(evaluation.value),extract<2>(evaluation.value),evaluation.pdf.value));
    };
    const auto pipeline=require(device.compile(kernel)); CommandEncoder commands;
    require(commands.dispatch(pipeline(output),count)); require(require(device.submit(std::move(commands))).wait());
    double mean_cosine=0;
    auto phase=[](double cosine,double g) { const double d=1+g*g-2*g*cosine; return (1-g*g)/(4*std::numbers::pi*d*std::sqrt(d)); };
    for (const auto sample:require(output.download())) {
        mean_cosine+=sample[0];
        const auto red=float(phase(sample[0],.7)),blue=float(phase(sample[0],-.4));
        near(sample[1],red,2e-5f,"overlap RGB red phase"); near(sample[2],blue,2e-5f,"overlap RGB blue phase");
        near(sample[3],(red+2*blue)/3,2e-5f,"full mixture proposal PDF");
    }
    near(float(mean_cosine/count),(.7f-2*.4f)/3,.035f,"sampled anisotropic mixture");
}
Vec3 mean(const Film &film) {
    Vec3 sum{}; for (std::size_t i=0;i<film.sums().size();++i) sum=sum+film.average(i);
    return sum/float(film.sums().size());
}
void renders(Device &device,bool native) {
    auto host=slab(); host.camera={{0,0,-1},{0,0,1},{0,1,0},.01f};
    host.media[0].sigma_s={};
    Environment env; env.image={1,1,{{1,1,1}}}; host.environment=env;
    RenderSettings settings{.seed=42,.depth=0,.validate_numerics=true};
    auto geometry=upload_scene(device,host);
    check(!geometry.accel.valid(),"pure volume scene built an acceleration structure");
    auto resources=prepare_render_resources(device,host,settings);
    MegaPathIntegrator full(device,geometry,resources,2,2,settings);
    (void)full.render_batch(4); auto film=full.film();
    const auto average=mean(film);
    near(average.x,std::exp(-.4f),1e-5f,"pure absorption camera outside");
    near(average.y,std::exp(-.6f),1e-5f,"pure absorption RGB green");
    MegaPathIntegrator split(device,geometry,resources,2,2,settings);
    (void)split.render_batch(1,{1,1,1}); (void)split.render_batch(3,{2,2,1});
    const auto split_film=split.gpu_film().download();
    for (unsigned i=0;i<4;++i) {
        const auto a=film.sums()[i],b=split_film.sums()[i];
        check(a.x==b.x && a.y==b.y && a.z==b.z,"volume batching/Film download changed samples");
    }
    host.camera.position={0,0,1}; host.camera.target={0,0,2};
    resources=prepare_render_resources(device,host,settings);
    MegaPathIntegrator inside(device,geometry,resources,1,1,settings);
    (void)inside.render_batch(1); near(mean(inside.film()).x,std::exp(-.2f),1e-5f,"camera inside volume");
    host.volumes[0].object_to_world(2,2)=2.f;
    resources=prepare_render_resources(device,host,settings);
    MegaPathIntegrator scaled(device,geometry,resources,1,1,settings);
    (void)scaled.render_batch(1); near(mean(scaled.film()).x,std::exp(-.6f),1e-5f,"nonuniform volume scale uses world metres");
    // Conservative homogeneous scattering under a constant environment is a furnace.
    host=slab(); host.camera={{0,0,1},{0,0,2},{0,1,0},30.f}; host.environment=env;
    host.media[0].sigma_a={}; host.media[0].sigma_s={.4f,.4f,.4f}; host.media[0].g=.3f;
    settings.depth=16; resources=prepare_render_resources(device,host,settings);
    MegaPathIntegrator furnace(device,geometry,resources,4,4,settings);
    const auto timing=furnace.render_batch(native ? 512 : 32);
    const auto m=mean(furnace.film());
    near(m.x,1.f,native ? .04f : .12f,"multiple scattering NEE/MIS furnace");
    std::cout << "furnace=" << m.x << " compile_ms=" << furnace.compile_ms() << " batch_ms=" << timing.cpu_ms << '\n';
    if (native) {
        // A real emissive surface clips medium integration to the closest intersection.
        host=slab(); host.camera={{0,0,-1},{0,0,1},{0,1,0},.01f}; host.media[0].sigma_s={};
        host.meshes.push_back(make_quad_mesh({-4,-4,1},{4,-4,1},{4,4,1},{-4,4,1}));
        host.materials.push_back({.name="matte",.kind=MaterialKind::Matte,.color={.5f,.5f,.5f}});
        host.emitters.push_back({"emitter",{1,1,1},true});
        host.instances.push_back({.name="surface",.mesh_index=0,.material_index=0,.emitter_index=0u});
        geometry=upload_scene(device,host); settings.depth=0;
        resources=prepare_render_resources(device,host,settings);
        MegaPathIntegrator mixed(device,geometry,resources,2,2,settings);
        (void)mixed.render_batch(2); near(mean(mixed.film()).x,std::exp(-.2f),1e-5f,"surface clips volume distance");

        // Primary and non-unit area shadow segments each cross a one-metre slab.
        host=HostScene{}; host.camera={{0,0,5},{0,0,0},{0,1,0},.01f};
        host.meshes.push_back(make_quad_mesh({-20,-20,0},{20,-20,0},{20,20,0},{-20,20,0}));
        host.meshes.push_back(make_quad_mesh({-1,-1,10},{1,-1,10},{1,1,10},{-1,1,10}));
        host.materials.push_back({.name="matte",.kind=MaterialKind::Matte,.color={.5f,.5f,.5f}});
        host.emitters.push_back({"light",{20,20,20},true});
        host.instances.push_back({.name="receiver",.mesh_index=0,.material_index=0});
        host.instances.push_back({.name="light",.mesh_index=1,.material_index=0,.emitter_index=0u});
        geometry=upload_scene(device,host); settings.depth=1;
        resources=prepare_render_resources(device,host,settings);
        MegaPathIntegrator clear(device,geometry,resources,4,4,settings);
        (void)clear.render_batch(256); const auto reference=mean(clear.film());
        host.media.push_back({.name="filter",.kind=MediumKind::Homogeneous,.sigma_a={.2f,.5f,.8f}});
        host.volumes.push_back({.name="slab",.medium_index=0,.bounds={{-20,-20,1},{20,20,2}}});
        resources=prepare_render_resources(device,host,settings);
        MegaPathIntegrator filtered(device,geometry,resources,4,4,settings);
        (void)filtered.render_batch(256); const auto actual=mean(filtered.film());
        check(reference.x>0,"area shadow reference is black");
        near(actual.x/reference.x,std::exp(-.4f),.004f,"area shadow metric distance/red");
        near(actual.y/reference.y,std::exp(-1.f),.004f,"area shadow metric distance/green");
        near(actual.z/reference.z,std::exp(-1.6f),.004f,"area shadow metric distance/blue");
    }
}
}
int main(int argc,char **argv) {
    try {
        const std::string backend=argc>1?argv[1]:"interpreter";
        auto device=sowilo::test::device(backend); const bool native=backend!="interpreter";
        transport(device,native?32768:4096); hg(device,native?65536:4096);
        phase_mixture(device,native?32768:4096); renders(device,native);
        return 0;
    } catch (const std::exception &e) { std::cerr << e.what() << '\n'; return 1; }
}
