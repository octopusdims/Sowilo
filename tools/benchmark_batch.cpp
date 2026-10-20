#include "film/statistics.hpp"
#include "app/device.hpp"
#include "assets/mesh.hpp"
#include <chrono>
#include <iomanip>
#include <iostream>
#ifdef _WIN32
#define NOMINMAX
#include <windows.h>
#include <psapi.h>
#endif

using namespace sowilo;
using Clock = std::chrono::steady_clock;
template<class T> T require(std::expected<T,runes::Error> r) {
    if (!r) throw std::runtime_error(r.error().describe());
    return std::move(*r);
}
void require(std::expected<void,runes::Error> r) { if(!r) throw std::runtime_error(r.error().describe()); }
double elapsed(Clock::time_point start) { return std::chrono::duration<double,std::milli>(Clock::now()-start).count(); }

int main(int argc, char **argv) {
    try {
        const std::string backend=argc>1?argv[1]:"cpu";
        const std::size_t count=argc>2?std::stoull(argv[2]):2*1024*1024;
        if (!count || count > 10000000) throw std::invalid_argument("count must be in [1,10000000]");
        runes::Context context;
        register_native_backends(context,4,argc>3?argv[3]:"");
        auto device=require(create_backend_device(context,backend));
        std::vector<Vec3> sums(count), low(count,Vec3{.01f,-.02f,.03f});
        for (std::size_t i=0;i<count;++i) sums[i]={float(i%197+1),float(i%67+1),float(i%43+1)};
        Film film{static_cast<unsigned>(count),1,std::move(sums),7,std::move(low)};
        auto view = DeviceFilmView::upload(device, film);
        auto workspace=FilmStatisticsWorkspace::create(device,count);
        auto start=Clock::now();
        FilmStatistics statistics{device,view,workspace};
        const auto prepare=elapsed(start);
        const auto reference=[&] {
            const auto snapshot=view.download();
            double total=0;
            for(std::size_t i=0;i<count;++i) total+=luminance(snapshot.average(i));
            return total;
        };
        const auto candidate=[&] {
            runes::CommandEncoder commands;
            require(statistics.encode(commands));
            auto sum=require(commands.download(workspace.luminance_sum));
            auto invalid=require(commands.download(workspace.invalid_count));
            require(require(device.submit(std::move(commands))).wait());
            if(require(invalid.wait())[0]) throw std::runtime_error("unexpected invalid pixels");
            return double(require(sum.wait())[0]);
        };
        const auto expected=reference();
        const auto check=[&](double value) {
            if(!std::isfinite(value) || std::abs(value-expected)>1e-6+1e-5*std::abs(expected))
                throw std::runtime_error("Film luminance exceeded the fixed error bound");
        };
        check(candidate());
        std::cout << std::setprecision(10) << "{\"backend\":" << std::quoted(backend)
            << ",\"device\":" << std::quoted(device.name()) << ",\"elements\":" << count
            << ",\"threads\":4,\"film_prepare_ms\":" << prepare
            << ",\"film_reference_download_bytes\":" << count*32 << ",\"film_candidate_download_bytes\":8"
            << ",\"film_intermediate_buffer_bytes\":" << (count+runes::algorithms::reduction_workspace_size(count))*8
            << ",\"film_reference_luminance\":" << expected << ",\"samples\":[";
        bool comma=false;
        const auto record=[&](const char *workload,unsigned round,unsigned sample,bool optimized,double ms) {
            if(comma) std::cout << ',';
            comma=true;
            std::cout << "{\"workload\":" << std::quoted(workload) << ",\"round\":" << round << ",\"sample\":" << sample
                << ",\"candidate\":" << (optimized?"true":"false") << ",\"wall_ms\":" << ms
                << ",\"elements_per_second\":" << count/(ms*.001) << '}';
        };
        for(unsigned round=0;round<2;++round) {
            check(reference());check(candidate());
            for(unsigned sample=0;sample<7;++sample) for(unsigned position=0;position<2;++position) {
                const bool optimized=(sample+position)%2 != 0;
                start=Clock::now();
                const auto value=optimized?candidate():reference();
                const auto ms=elapsed(start);
                check(value);record("film_statistics",round,sample,optimized,ms);
            }
        }
        // Representative host packing with the same record/plane layouts and
        // projections as upload_geometry. Upload/validation/BVH are excluded.
        std::vector<Vertex> vertices(count);
        for(std::size_t i=0;i<count;++i)
            vertices[i]={Vec3{float(i%197),float(i%67),float(i%43)},Vec3{.1f,.2f,.3f},Vec2{.25f,.75f},i%2==0,i%3==0};
        std::vector<Vec3> positions(count);
        std::vector<runes::float4> normals(count);
        std::vector<Vec2> uv(count);
        const auto normal=[](const Vertex &v) {
            const auto n=v.has_normal?v.normal:Vec3{};
            return runes::float4{n[0],n[1],n[2],float((v.has_normal?1:0)|(v.has_uv?2:0))};
        };
        const auto pack=[&](bool optimized) {
            if(optimized)
                runes::algorithms::host_map(std::tuple{std::span<const Vertex>{vertices}},
                    std::tuple{std::span{positions},std::span{normals},std::span{uv}},
                    [&](const Vertex &v) { return std::tuple{v.position,normal(v),v.has_uv?v.uv:Vec2{}}; });
            else {
                for(std::size_t i=0;i<count;++i) positions[i]=vertices[i].position;
                for(std::size_t i=0;i<count;++i) normals[i]=normal(vertices[i]);
                for(std::size_t i=0;i<count;++i) uv[i]=vertices[i].has_uv?vertices[i].uv:Vec2{};
            }
        };
        const auto verify=[&] {
            for(std::size_t i=0;i<count;++i)
                if(positions[i]!=vertices[i].position || normals[i]!=normal(vertices[i]) || uv[i]!=(vertices[i].has_uv?vertices[i].uv:Vec2{}))
                    throw std::runtime_error("geometry packing mismatch");
        };
        pack(false);verify();pack(true);verify();
        for(unsigned round=0;round<2;++round) {
            pack(false);pack(true);
            for(unsigned sample=0;sample<7;++sample) for(unsigned position=0;position<2;++position) {
                const bool optimized=(sample+position)%2 != 0;
                start=Clock::now();pack(optimized);
                const auto ms=elapsed(start);
                verify();record("host_geometry_pack",round,sample,optimized,ms);
            }
        }
        std::cout << "],\"geometry_plane_bytes\":" << count*40 << ",\"geometry_vertex_bytes\":" << count*sizeof(Vertex);
#ifdef _WIN32
        PROCESS_MEMORY_COUNTERS counters{};
        if(GetProcessMemoryInfo(GetCurrentProcess(),&counters,sizeof(counters)))
            std::cout << ",\"peak_working_set_bytes\":" << counters.PeakWorkingSetSize;
#endif
        std::cout << "}\n";
    } catch(const std::exception &e) { std::cerr<<e.what()<<'\n';return 1; }
}
