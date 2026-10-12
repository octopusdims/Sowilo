#include "manifold_mapped_scene.hpp"
#include "manifold_curved_scene.hpp"
#include "integrator/sms.hpp"
#include "integrator/sms_mapped_solver.hpp"
#include <nlohmann/json.hpp>
#include <fstream>

namespace {
using namespace sowilo::test::manifold_fixture;
using Json = nlohmann::json;

Json constraint_profile(Device &device, bool derivatives) {
    const auto host = mapped_glass_scene(3u);
    const auto scene = upload_geometry(device, host);
    const auto materials = upload_materials(device, host);
    constexpr unsigned count = 8192u;
    auto output = device.create_buffer<float4>(count * 13u);
    Kernel1D kernel = [=](BufferWrite<float4> out) {
        using namespace gpu;
        namespace ms = sms_mapped_solver;
        const auto id = dispatch_id().x;
        Surface receiver{Float3{float3{}},
                         Float3{float3{0, 0, 1}},
                         Float3{float3{0, 0, 1}},
                         Float3{float3{0, 0, 1}},
                         Float2{float2{}},
                         Float{0.f},
                         Float{0.f}};
        receiver.manifold_width.store(.001f);
        receiver.manifold_spread.store(.01f);
        const manifold::Target target{Float3{float3{0, 0, 2}}, Float3{float3{0, 0, -1}}};
        manifold::Chain chain;
        chain.rough = chain.mapped = true;
        chain.count.store(1u);
        chain.rough_mask.store(1u);
        chain.vertices.write(UInt{0u}, uint2{0u, 0u});
        chain.offsets.values.write(UInt{0u}, normalized(Float3{float3{.08f, -.13f, 1.f}}));
        ms::Vertices vertices;
        const auto u = .2f + cast<float>(id % 64u) * .001f;
        const Hit hit{Bool{true}, Float{0.f}, UInt{0u}, UInt{0u}, make_float2(u, Float{.3f})};
        vertices.write(scene, UInt{0u}, hit);
        const auto delta = vertices.positions.read(UInt{0u}) - receiver.position.load();
        const auto length = sqrt(dot3(delta, delta));
        const auto vertex =
            manifold::interaction(scene, materials, hit, normalized(delta), true, true, .001f + length * .01f);
        chain.pieces.write(UInt{0u},
                           make_uint2(UInt{0u}, manifold::mapping_frame_piece(vertex.surface, vertex.material)));
        chain.mapping_points.write(UInt{0u}, mapping_point(vertex.surface));
        ms::initialize_cones(scene, materials, receiver, target, chain, vertices);
        const auto c =
            ms::constraint(scene, materials, receiver, target, chain, vertices, UInt{0u}, length, derivatives);
        out.write(id * 13u, c.residual.load());
        if (derivatives)
            for_(4u, [&](UInt row) {
                out.write(id * 13u + 1u + row, c.lower.rows.read(row));
                out.write(id * 13u + 5u + row, c.diagonal.rows.read(row));
                out.write(id * 13u + 9u + row, c.upper.rows.read(row));
            });
    };
    const auto pipeline = require(device.compile(kernel));
    Json samples = Json::array();
    constexpr unsigned repeats = 64u;
    for (unsigned run = 0u; run < 8u; ++run) {
        CommandEncoder commands;
        for (unsigned repeat = 0u; repeat < repeats; ++repeat)
            require(commands.dispatch(pipeline(output), DispatchSize::one(count), {64, 1, 1}));
        auto submission = require(device.submit(std::move(commands)));
        require(submission.wait());
        const auto timing = require(submission.profile());
        check(timing.gpu_ms.has_value(), "constraint profiling requires GPU timestamps");
        if (run) samples.push_back(*timing.gpu_ms / repeats);
    }
    const auto values = require(output.download());
    for (unsigned i = 0u; i < count; ++i)
        for (unsigned j = 0u; j < (derivatives ? 13u : 1u); ++j)
            for (unsigned c = 0u; c < 4u; ++c) check(std::isfinite(values[i * 13u + j][c]), "profile output is finite");
    return {
        {"vertices", count}, {"repeats_per_submission", repeats}, {"gpu_ms", samples}, {"full_jacobian", derivatives}};
}

Json render_profile(Device &device, unsigned trials, bool counters, bool curved = false) {
    auto host = curved ? curved_glass() : mapped_glass_scene(3u);
    if (curved) {
        host.camera = {{0, -.2f, .25f}, {0, 0, .1f}, {0, 1, 0}};
        host.camera.kind = CameraKind::Orthographic;
    }
    host.camera.orthographic_scale = curved ? .7f : .5f;
    const auto scene = upload_scene(device, host);
    RenderSettings settings{.seed = 92854u,
                            .depth = curved ? 3u : 2u,
                            .mnee = true,
                            .manifold_method = ManifoldMethod::Sms,
                            .sms_trial_batch = trials};
    settings.manifold_statistics = counters;
    const auto resources = prepare_render_resources(device, host, settings);
    MegaPathIntegrator integrator(device, scene, resources, 32u, 32u, settings);
    const auto result = integrator.render_batch(32u);
    check(integrator.numerical_failure_pixels() == 0u, "profile render is finite");
    const auto q = integrator.sms_statistics();
    Json pixels = Json::array();
    const auto film = integrator.film();
    for (std::size_t i = 0u; i < film.sums().size(); ++i) {
        const auto p = film.average(i);
        pixels.push_back({p.x, p.y, p.z});
    }
    return {{"trial_batch", trials},
            {"instrumented", counters},
            {"spp", 32},
            {"pixels", pixels},
            {"cpu_ms", result.cpu_ms},
            {"gpu_ms", result.gpu_ms ? Json(*result.gpu_ms) : Json(nullptr)},
            {"compile_ms", integrator.compile_ms()},
            {"dispatches", q.dispatches},
            {"inverse_resumes", q.inverse_resume_dispatches},
            {"jobs", q.session_inverse_jobs},
            {"trials", q.session_inverse_trials},
            {"maximum_wait", q.session_maximum_trials},
            {"execution", q.execution}};
}

// Isolate the two dominant solve distributions without timing atomics. The
// plane footprint matches the curved benchmark camera; endpoints cover its
// small area emitter. These are throughput measurements, not estimator output.
Json curved_trials(Device &device, bool allocation) {
    const auto host = curved_glass();
    const auto scene = upload_scene(device, host);
    const RenderSettings settings{.depth = 3u, .mnee = true, .manifold_method = ManifoldMethod::Sms};
    const auto resources = prepare_render_resources(device, host, settings);
    constexpr unsigned count = 8192u;
    auto output = device.create_buffer<uint4>(count);
    Kernel1D kernel = [=](BufferWrite<uint4> out) {
        using namespace gpu;
        const auto id = dispatch_id().x;
        Var<std::uint32_t> rng = sampling::pcg_hash(id + 7919u);
        const auto x = (random(rng) - .5f) * .7f;
        const auto y = (random(rng) - .5f) * (.7f / .6f);
        const Surface receiver{make_float3(x, y, Float{.1f}),
                               Float3{float3{0, 0, 1}},
                               Float3{float3{0, 0, 1}},
                               Float3{float3{0, -.8f, .6f}},
                               Float2{float2{}},
                               Float{0.f},
                               Float{0.f}};
        const manifold::Target target{make_float3((random(rng) - .5f) * .03f, (random(rng) - .5f) * .03f, Float{3.f}),
                                      Float3{float3{0, 0, -1}}};
        auto configuration = sms::sample_configuration(scene, resources.materials, resources.manifold_seeds, UInt{2u},
                                                       sampling::pcg_step(rng));
        const auto root = sms::sample_root(scene, resources.materials, resources.manifold_seeds, receiver, target,
                                           UInt{2u}, rng, nullptr, allocation ? nullptr : &configuration);
        out.write(id, make_uint4(cast<std::uint32_t>(root.valid.load()), root.failure.load(), root.chain.count.load(),
                                 manifold::event_mask(root.chain)));
    };
    const auto pipeline = require(device.compile(kernel));
    Json times = Json::array();
    for (unsigned run = 0u; run < 8u; ++run) {
        CommandEncoder commands;
        for (unsigned repeat = 0u; repeat < 8u; ++repeat)
            require(commands.dispatch(pipeline(output), DispatchSize::one(count), {64, 1, 1}));
        auto submission = require(device.submit(std::move(commands)));
        require(submission.wait());
        const auto timing = require(submission.profile());
        check(timing.gpu_ms.has_value(), "trial profiling requires GPU timestamps");
        if (run) times.push_back(*timing.gpu_ms / 8u);
    }
    Json histogram = Json::object();
    for (const auto v : require(output.download())) {
        const auto key =
            std::to_string(v[0]) + ":" + std::to_string(v[1]) + ":" + std::to_string(v[2]) + ":" + std::to_string(v[3]);
        histogram[key] = histogram.value(key, 0u) + 1u;
    }
    return {{"allocation", allocation},
            {"count", count},
            {"gpu_ms", times},
            {"histogram_key", "valid:failure:chain_length:event_mask"},
            {"histogram", histogram}};
}
} // namespace

int main(int argc, char **argv) {
    try {
        if (argc < 4 || argc > 5)
            throw std::invalid_argument(
                "usage: manifold_profile backend output.json revision [all|constraints|curved]");
        const std::string_view mode = argc > 4 ? argv[4] : "all";
        if (mode != "all" && mode != "constraints" && mode != "curved")
            throw std::invalid_argument("unknown profiling mode");
        auto device = sowilo::test::device(argv[1]);
        Json report{{"revision", argv[3]}, {"device", device.name()}, {"complete", false}};
        auto save = [&] {
            std::ofstream out(argv[2]);
            out << report.dump(2) << '\n';
            check(bool(out), "profile output");
        };
        if (mode == "curved") {
            for (bool allocation : {false, true}) {
                report["trials"].push_back(curved_trials(device, allocation));
                save();
                std::cout << "curved trials allocation=" << allocation << std::endl;
            }
        }
        if (mode != "curved")
            for (bool derivatives : {false, true}) {
                report["constraints"].push_back(constraint_profile(device, derivatives));
                save();
                std::cout << "constraints derivatives=" << derivatives << std::endl;
            }
        if (mode == "all" || mode == "curved") {
            for (unsigned trials : {1u, 8u, 64u}) {
                report["renders"].push_back(render_profile(device, trials, false, mode == "curved"));
                save();
                std::cout << "render trials=" << trials << std::endl;
            }
            report["renders"].push_back(render_profile(device, 8u, true, mode == "curved"));
        }
        report["complete"] = true;
        save();
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
