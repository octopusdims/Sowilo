#include "integrator/manifold.hpp"
#include "integrator/manifold_lighting.hpp"
#include "integrator/mega_path.hpp"
#include "renderer/resources.hpp"
#include "scene/gpu_scene.hpp"
#include "surface/gpu_materials.hpp"
#include "test_device.hpp"
#include "volume/phase.hpp"

#include <cmath>
#include <iostream>
#include <numbers>
#include <span>
#include <string>
#include <vector>

namespace {
using namespace sowilo;
using namespace runes;
using sowilo::test::require;
namespace gpu = sowilo::gpu;

void check(bool value, const std::string &message) {
    if (!value) throw std::runtime_error(message);
}
void near(double actual, double expected, const std::string &message, double tolerance = 3e-4) {
    check(std::isfinite(actual) && std::abs(actual-expected) <= tolerance*(1.+std::abs(expected)),
        message+": actual="+std::to_string(actual)+", expected="+std::to_string(expected));
}

HostScene slab() {
    HostScene host;
    host.materials.push_back({.name="glass", .kind=MaterialKind::Dielectric,
        .roughness=0.f, .ior=1.5f});
    host.meshes.push_back(make_box_mesh({-10,-10,1}, {10,10,2}));
    // Room boxes are wound inward; this instance represents a solid slab.
    host.instances.push_back({.name="slab", .reverse_orientation=true});
    return host;
}

struct Result {
    bool valid;
    unsigned vertices;
    Vec3 direction, last_direction;
    float geometry, transmission;
};

std::vector<Result> connections(Device &device, const HostScene &host, std::span<const float4> queries) {
    const auto scene = upload_scene(device, host);
    const auto materials = upload_materials(device, host);
    const auto input = require(device.create_buffer<float4>(queries));
    auto output = device.create_buffer<float4>(queries.size()*2);
    auto status = device.create_buffer<uint2>(queries.size());
    Kernel1D kernel = [=](BufferRead<float4> input, BufferWrite<float4> output, BufferWrite<uint2> status) {
        const auto i = dispatch_id().x;
        const auto query = input.read(i);
        gpu::Surface receiver{gpu::Float3{runes::float3{}}, gpu::Float3{runes::float3{}}, gpu::Float3{runes::float3{}},
            gpu::Float3{runes::float3{}}, gpu::Float2{runes::float2{}}, gpu::Float{0.f}, gpu::Float{0.f}};
        receiver.position = float3{0,0,0};
        receiver.ng = receiver.ns = receiver.wo = float3{0,0,1};
        receiver.uv = float2{};
        receiver.footprint_u = receiver.footprint_v = 0.f;
        const gpu::manifold::Target target{
            make_float3(extract<0>(query), extract<1>(query), extract<2>(query)), Float3{float3{0,0,-1}}};
        const auto result = gpu::manifold::solve(scene, materials, receiver, target,
            cast<unsigned>(extract<3>(query)));
        output.write(i*2u, gpu::pack(result.direction, result.geometry));
        output.write(i*2u+1u, gpu::pack(result.last_direction, result.transmission));
        status.write(i, make_uint2(cast<unsigned>(result.valid), result.vertices));
    };
    const auto pipeline = require(device.compile(kernel));
    CommandEncoder commands;
    require(commands.dispatch(pipeline(input, output, status), static_cast<unsigned>(queries.size())));
    require(require(device.submit(std::move(commands))).wait());
    const auto values = require(output.download());
    const auto flags = require(status.download());
    std::vector<Result> result;
    for (std::size_t i=0; i<queries.size(); ++i) {
        const auto &a = values[i*2], &b = values[i*2+1];
        result.push_back({flags[i][0]!=0, flags[i][1], {a[0],a[1],a[2]}, {b[0],b[1],b[2]}, a[3],b[3]});
    }
    return result;
}

struct SlabReference { double sine, cosine, geometry, transmission; };
SlabReference slab_reference(double offset, double eta) {
    // Snell's law reduces a parallel slab to a scalar radial mapping. Its
    // analytic derivative converts annular receiver solid angle to target area.
    const double radius = std::abs(offset);
    double lo = 0., hi = std::numbers::pi/2.;
    for (unsigned i=0; i<80; ++i) {
        const double theta = (lo+hi)*.5;
        const double theta_glass = std::asin(std::sin(theta)/eta);
        if (2.*std::tan(theta)+std::tan(theta_glass) < radius) lo = theta;
        else hi = theta;
    }
    const double theta = (lo+hi)*.5;
    const double sine = std::sin(theta), cosine = std::cos(theta);
    const double cosine_glass = std::sqrt(1.-sine*sine/(eta*eta));
    const double derivative = 2./(cosine*cosine)+cosine/(eta*std::pow(cosine_glass,3));
    const double geometry = radius==0 ? 1./std::pow(2.+1./eta,2) : sine/(radius*derivative);
    const double rs = (cosine-eta*cosine_glass)/(cosine+eta*cosine_glass);
    const double rp = (eta*cosine-cosine_glass)/(eta*cosine+cosine_glass);
    const double fresnel = .5*(rs*rs+rp*rp);
    return {std::copysign(sine,offset), cosine, geometry, (1.-fresnel)*(1.-fresnel)};
}

void check_slab(const Result &actual, double offset, double eta, const std::string &label) {
    const auto expected = slab_reference(offset, eta);
    check(actual.valid, label+" has a refracted connection");
    check(actual.vertices==2u, label+" crosses both slab interfaces");
    near(actual.direction.x, expected.sine, label+" initial Snell direction");
    near(actual.direction.y, 0., label+" radial plane");
    near(actual.direction.z, expected.cosine, label+" initial direction cosine");
    near(actual.last_direction.x, expected.sine, label+" parallel outgoing direction");
    near(actual.last_direction.z, expected.cosine, label+" outgoing direction cosine");
    near(actual.geometry, expected.geometry, label+" solid-angle/area Jacobian");
    near(actual.transmission, expected.transmission, label+" Fresnel and reciprocal eta factors");
    near(actual.geometry*actual.transmission, expected.geometry*expected.transmission,
        label+" transmitted irradiance per unit source radiance and area");
}

void planar_connections(Device &device) {
    auto host = slab();
    const std::vector<float4> queries{{0,0,3,2}, {.25f,0,3,2}, {.8f,0,3,2},
        {1.5f,0,3,2}, {-1.f,0,3,2}, {0,0,3,0}, {0,0,3,1}};
    const auto result = connections(device,host,queries);
    for (unsigned i=0; i<5; ++i) check_slab(result[i],queries[i][0],1.5,"slab "+std::to_string(i));
    check(!result[5].valid && !result[6].valid, "insufficient path depth cannot connect through both interfaces");

    host.materials[0].roughness = .1f;
    check(!connections(device,host,std::span{queries}.first(1))[0].valid,
        "rough dielectric is outside the smooth manifold strategy");
}

void boundary_orientation(Device &device) {
    auto host = slab();
    host.materials[0].ior = 2.f;
    host.media.push_back({.name="glass", .kind=MediumKind::Vacuum, .ior=1.5f});
    host.instances[0].medium_interface = MediumInterface{0u,~0u};
    host.instances[0].object_to_world(0,0) = -1.f;
    host.instances[0].source_orientation = true;
    const std::vector<float4> queries{{0,0,3,2}, {.8f,0,3,2}};
    const auto result = connections(device,host,queries);
    for (unsigned i=0; i<queries.size(); ++i)
        check_slab(result[i],queries[i][0],1.5,"mirrored medium boundary "+std::to_string(i));
}

void curved_derivatives(Device &device) {
    HostScene host;
    host.materials.push_back({.name="glass", .kind=MaterialKind::Dielectric, .roughness=0.f, .ior=1.5f});
    Mesh mesh;
    const auto triangle = [&](auto &&self, Vec3 a, Vec3 b, Vec3 c, unsigned depth) -> void {
        if (depth) {
            const auto ab = normalize(a+b), bc = normalize(b+c), ca = normalize(c+a);
            self(self,a,ab,ca,depth-1); self(self,ab,b,bc,depth-1);
            self(self,ca,bc,c,depth-1); self(self,ab,bc,ca,depth-1);
            return;
        }
        const auto base = static_cast<unsigned>(mesh.vertices.size());
        for (const auto n : {a,b,c}) mesh.vertices.push_back({.position=Vec3{0,0,1.5f}+n*.45f,
            .normal=n, .has_normal=true});
        mesh.triangles.push_back({base,base+1u,base+2u});
    };
    for (float x : {-1.f,1.f}) for (float y : {-1.f,1.f}) for (float z : {-1.f,1.f}) {
        const Vec3 a{x,0,0}, b{0,y,0}, c{0,0,z};
        if (dot(cross(b-a,c-a),a)>0.f) triangle(triangle,a,b,c,3);
        else triangle(triangle,a,c,b,3);
    }
    host.meshes.push_back(std::move(mesh));
    host.instances.push_back({.name="smooth sphere"});
    const auto scene = upload_scene(device,host);
    const auto materials = upload_materials(device,host);
    auto output = device.create_buffer<float4>(27);
    auto status = device.create_buffer<uint2>(9);
    Kernel1D kernel = [=](BufferWrite<float4> output, BufferWrite<uint2> status) {
        const auto i = dispatch_id().x;
        gpu::Surface receiver{Float3{float3{}}, Float3{float3{0,0,1}}, Float3{float3{0,0,1}},
            Float3{float3{0,0,1}}, Float2{float2{}}, Float{0.f}, Float{0.f}};
        const auto central = gpu::normalized(Float3{float3{.079f,.041f,1.f}});
        const gpu::Frame frame{central};
        Float3 direction = central;
        if_(i>0u,[&] {
            Float h = .001f;
            if_(i>4u,[&] { h = .0005f; });
            const auto axis = (i-1u)%4u;
            Float3 tangent = frame.tangent;
            if_(axis>=2u,[&] { tangent = frame.bitangent; });
            if_((axis%2u)==1u,[&] { h = -h; });
            direction = gpu::normalized(central+gpu::scale(tangent,h));
        });
        const auto path = gpu::manifold::walk(scene,materials,receiver,
            gpu::manifold::Target{Float3{float3{0,0,3}},Float3{float3{0,0,-1}}},direction,UInt{2u},
            [](gpu::V3,gpu::V3,gpu::V3,const gpu::Hit &,bool) {});
        output.write(i*3u,gpu::pack(path.position,Float{0.f}));
        output.write(i*3u+1u,gpu::pack(path.dpdu,Float{0.f}));
        output.write(i*3u+2u,gpu::pack(path.dpdv,Float{0.f}));
        status.write(i,make_uint2(cast<unsigned>(path.valid),path.vertices));
    };
    const auto pipeline = require(device.compile(kernel));
    CommandEncoder commands;
    require(commands.dispatch(pipeline(output,status),9u));
    require(require(device.submit(std::move(commands))).wait());
    const auto values = require(output.download());
    for (const auto flag : require(status.download()))
        check(flag[0]!=0u && flag[1]==2u,"curved finite-difference rays cross both sphere surfaces");
    // Central differences use only traced positions, independently of the
    // propagated normal and ray derivatives under test. Two scales expose
    // both a missing curvature term and an unstable finite-difference probe.
    for (unsigned scale=0; scale<2; ++scale) for (unsigned axis=0; axis<2; ++axis) {
        const unsigned plus = 1u+4u*scale+2u*axis, minus = plus+1u;
        const double h = scale==0 ? .001 : .0005;
        for (unsigned component=0; component<3; ++component) {
            const double difference = (values[plus*3u][component]-values[minus*3u][component])/(2.*h);
            near(values[axis+1u][component],difference,
                "curved endpoint derivative "+std::to_string(scale)+"/"+std::to_string(axis)+"/"+
                    std::to_string(component),.002);
        }
    }
}

HostScene lit_slab(float eta) {
    auto host = slab();
    host.materials[0].ior = eta;
    host.camera = {{0,0,.5f}, {0,0,0}, {0,1,0}};
    host.camera.kind = CameraKind::Orthographic;
    host.camera.orthographic_scale = 1e-4f;
    host.materials.push_back({.name="receiver", .kind=MaterialKind::Matte, .color={.6f,.8f,1.f}});
    host.materials.push_back({.name="black", .kind=MaterialKind::Matte, .color={}});
    host.meshes.push_back(make_quad_mesh({-10,-10,0}, {10,-10,0}, {10,10,0}, {-10,10,0}));
    host.instances.push_back({.name="receiver", .mesh_index=1u, .material_index=1u});
    host.meshes.push_back(make_quad_mesh({-.2f,-1,3}, {-.2f,1,3}, {1.8f,1,3}, {1.8f,-1,3}));
    host.emitters.push_back({"area", {2.f,1.f,.5f}, false});
    host.instances.push_back({.name="area", .mesh_index=2u, .material_index=2u, .emitter_index=0u});
    return host;
}

Vec3 render_mean(Device &device, const HostScene &host, bool mnee, unsigned spp) {
    const auto scene = upload_scene(device,host);
    const RenderSettings settings{.seed=6719, .depth=3, .validate_numerics=true, .mnee=mnee};
    const auto resources = prepare_render_resources(device,host,settings);
    MegaPathIntegrator integrator(device,scene,resources,8,8,settings);
    (void)integrator.render_batch(spp);
    check(integrator.numerical_failure_pixels()==0, "manifold render has no numerical failures");
    const auto film = integrator.film();
    Vec3 sum{};
    for (std::size_t i=0; i<film.sums().size(); ++i) sum = sum+film.average(i);
    return sum/static_cast<float>(film.sums().size());
}

Vec3 area_reference(double eta, Vec3 absorption = {}) {
    constexpr unsigned resolution = 128;
    double red = 0., green = 0., blue = 0.;
    for (unsigned y=0; y<resolution; ++y) for (unsigned x=0; x<resolution; ++x) {
        const double u = -.2+2.*(x+.5)/resolution, v = -1.+2.*(y+.5)/resolution;
        const auto path = slab_reference(std::hypot(u,v),eta);
        const double glass_distance = 1./std::sqrt(1.-path.sine*path.sine/(eta*eta));
        const double weight = path.geometry*path.transmission*path.cosine;
        red += weight*std::exp(-absorption.x*glass_distance);
        green += weight*std::exp(-absorption.y*glass_distance);
        blue += weight*std::exp(-absorption.z*glass_distance);
    }
    const double scale = 4./(resolution*resolution*std::numbers::pi);
    // Source radiance times Lambertian reflectance, before the shared 1/pi.
    return {static_cast<float>(red*scale*1.2), static_cast<float>(green*scale*.8),
        static_cast<float>(blue*scale*.5)};
}

void radiance_near(Vec3 actual, Vec3 expected, const std::string &label, double relative_tolerance) {
    const auto channel = [&](double a, double e, const char *name) {
        check(std::isfinite(a) && std::abs(a-e) <= relative_tolerance*e,
            label+"/"+name+": actual="+std::to_string(a)+", expected="+std::to_string(e));
    };
    channel(actual.x,expected.x,"red");
    channel(actual.y,expected.y,"green");
    channel(actual.z,expected.z,"blue");
}

void lighting(Device &device) {
    // Three scattering events admit diffuse -> transmission -> transmission
    // and exclude the extra events needed for reflected slab contributions.
    auto host = lit_slab(1.5f);
    radiance_near(render_mean(device,host,true,512),area_reference(1.5),
        "refracted area lighting agrees with independent quadrature",.012);

    host = lit_slab(1.f);
    const auto expected = area_reference(1.);
    const auto manifold = render_mean(device,host,true,512);
    const auto ordinary = render_mean(device,host,false,4096);
    radiance_near(manifold,expected,"index-matched MNEE does not double-count emitter hits",.012);
    radiance_near(ordinary,expected,"index-matched ordinary paths preserve energy",.025);
    radiance_near(manifold,ordinary,"MNEE and ordinary path estimates agree",.035);

    host = lit_slab(1.5f);
    host.meshes.push_back(make_quad_mesh({-10,-10,2.5f}, {10,-10,2.5f},
        {10,10,2.5f}, {-10,10,2.5f}));
    host.instances.push_back({.name="occluder", .mesh_index=3u, .material_index=2u});
    const auto blocked = render_mean(device,host,true,8);
    near(blocked.x,0.,"opaque final segment blocks red",1e-7);
    near(blocked.y,0.,"opaque final segment blocks green",1e-7);
    near(blocked.z,0.,"opaque final segment blocks blue",1e-7);

    host = lit_slab(1.5f);
    const Vec3 absorption{.15f,.3f,.45f};
    host.media.push_back({.name="absorbing glass", .kind=MediumKind::Homogeneous,
        .sigma_a=absorption, .ior=1.5f});
    host.instances[0].medium_interface = MediumInterface{0u,~0u};
    radiance_near(render_mean(device,host,true,512),area_reference(1.5,absorption),
        "bent segments obey Beer-Lambert absorption inside glass",.012);
}

void volume_receiver(Device &device) {
    auto host = lit_slab(1.5f);
    host.instances.erase(host.instances.begin()+1); // The scattering vertex has no receiver surface.
    host.media.push_back({.name="fog", .kind=MediumKind::Homogeneous, .sigma_s={.2f,.2f,.2f}, .g=.6f});
    host.media.push_back({.name="glass", .kind=MediumKind::Vacuum, .ior=1.5f});
    host.instances[0].medium_interface = MediumInterface{1u,0u};
    host.camera.medium_index = 0u;
    const auto scene = upload_scene(device,host);
    const auto resources = prepare_render_resources(device,host,RenderSettings{.mnee=true});
    constexpr unsigned count = 16384;
    auto output = device.create_buffer<float3>(count);
    auto status = device.create_buffer<std::uint32_t>(count);
    Kernel1D kernel = [=](BufferWrite<float3> output,BufferWrite<std::uint32_t> status) {
        const auto i = dispatch_id().x;
        UInt state = sampling::pcg_hash(i+379u), invalid = 0u;
        gpu::Surface receiver{Float3{float3{}}, Float3{float3{}}, Float3{float3{}},
            Float3{float3{0,0,1}}, Float2{float2{}}, Float{0.f}, Float{0.f}};
        const auto connection = gpu::manifold::sample(scene,resources.materials,resources.lights,
            resources.light_sampler,receiver,UInt{2u},sampling::pcg_step(state),
            gpu::volume::random(state),gpu::volume::random(state));
        Float3 radiance = float3{};
        if_else(connection.path.valid,[&] {
            const auto incident = gpu::manifold::incident_radiance(scene,resources.materials,resources.volumes,
                receiver,connection,UInt{2u},UInt{1u},sampling::pcg_step(state),
                invalid,gpu::volume::TransmittanceMethod{},{});
            const gpu::volume::PhaseMixture phase(resources.volumes,receiver.position,UInt{1u});
            radiance = incident*phase.evaluate(Float3{float3{0,0,1}},connection.path.direction).value;
        },[&] { invalid = 1u; });
        output.write(i,radiance); status.write(i,invalid);
    };
    const auto pipeline = require(device.compile(kernel));
    CommandEncoder commands;
    require(commands.dispatch(pipeline(output,status),count));
    require(require(device.submit(std::move(commands))).wait());
    double red = 0., green = 0., blue = 0.;
    for (const auto value : require(output.download())) { red+=value[0]; green+=value[1]; blue+=value[2]; }
    for (const auto flag : require(status.download())) check(flag==0u,"fixed volume connections remain valid");

    constexpr unsigned resolution = 128;
    constexpr double g = .6;
    double reference = 0.;
    for (unsigned y=0; y<resolution; ++y) for (unsigned x=0; x<resolution; ++x) {
        const double u = -.2+2.*(x+.5)/resolution, v = -1.+2.*(y+.5)/resolution;
        const auto path = slab_reference(std::hypot(u,v),1.5);
        const double phase = (1.-g*g)/(4.*std::numbers::pi*std::pow(1.+g*g-2.*g*path.cosine,1.5));
        reference += path.geometry*path.transmission*phase*std::exp(-.2*2./path.cosine);
    }
    reference *= 4./(resolution*resolution);
    // Conditional on a real scattering vertex: its collision weight already
    // contains sigma_s, so the source connection includes only normalized phase.
    radiance_near({static_cast<float>(red/count),static_cast<float>(green/count),static_cast<float>(blue/count)},
        {static_cast<float>(2.*reference),static_cast<float>(reference),static_cast<float>(.5*reference)},
        "fixed fog receiver phase and bent air-segment extinction",.025);
}
} // namespace

int main(int argc, char **argv) {
    try {
        auto device = sowilo::test::device(argc>1 ? argv[1] : "vulkan");
        check(device.capabilities().ray_tracing, "manifold tests require hardware ray queries");
        planar_connections(device);
        boundary_orientation(device);
        curved_derivatives(device);
        lighting(device);
        volume_receiver(device);
        std::cout << "manifold connection tests passed\n";
        return 0;
    } catch (const std::exception &error) { std::cerr << error.what() << '\n'; return 1; }
}
