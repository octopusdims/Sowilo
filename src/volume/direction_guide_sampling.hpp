#pragma once
#include "volume/direction_guide.hpp"
#include "sampling/pdf.hpp"

namespace sowilo::gpu::volume {
struct DirectionGuideCell {
    Float3 slope = runes::float3{};
    Float fluence = 0.f;
    Bool valid = false;
    Bool failed = false;
};
// One compact row lookup per event. There is no angular CDF, binary search,
// direction binning, or per-event light/bin scan.
class DirectionGuide {
    const GpuDirectionGuide &guide_;
public:
    explicit DirectionGuide(const GpuDirectionGuide &guide):guide_(guide){}
    DirectionGuideCell lookup(V3 position) const {
        DirectionGuideCell result;
        if(!guide_.enabled)return result;
        const auto low=guide_.table->read(0u),high=guide_.table->read(1u),inverse=guide_.table->read(2u);
        result.valid=finite3(position)&
            (extract<0>(position)>=extract<0>(low))&(extract<0>(position)<=extract<0>(high))&
            (extract<1>(position)>=extract<1>(low))&(extract<1>(position)<=extract<1>(high))&
            (extract<2>(position)>=extract<2>(low))&(extract<2>(position)<=extract<2>(high));
        if_(result.valid,[&]{
            const auto nx=cast<unsigned>(extract<3>(low)),ny=cast<unsigned>(extract<3>(high));
            const auto nz=cast<unsigned>(extract<3>(inverse));
            const auto relative=(position-xyz(low))*xyz(inverse);
            auto index=[&](F coordinate,U count) {
                return cast<unsigned>(minimum(maximum(coordinate*cast<float>(count),0.f),cast<float>(count-1u)));
            };
            const auto x=index(extract<0>(relative),nx),y=index(extract<1>(relative),ny),z=index(extract<2>(relative),nz);
            const auto row=guide_.table->read(direction_guide_header_rows+(z*ny+y)*nx+x);
            result.slope=xyz(row);result.fluence=extract<3>(row);
            result.failed=!finite3(result.slope)|!isfinite(result.fluence)|(result.fluence<=0.f)|
                (result.fluence>1.f)|(dot3(result.slope,result.slope)>direction_guide_max_slope*direction_guide_max_slope);
        });
        return result;
    }
    Bool valid_at(V3 position) const {return lookup(position).valid;}
    Float fluence(V3 position) const {return lookup(position).fluence;}
    // Inspection density of L(omega)/(4*pi), not the production phase-product PDF.
    Pdf pdf(V3 position,V3 wi) const {
        Float value=0.f;
        if(!guide_.enabled)return solid_angle_pdf(value);
        const auto current=lookup(position);
        const auto extent=maximum(absolute(extract<0>(wi)),maximum(absolute(extract<1>(wi)),absolute(extract<2>(wi))));
        if_(current.valid&!current.failed&finite3(wi)&(extent>0.f),[&]{
            const auto direction=normalized(make_float3(extract<0>(wi)/extent,extract<1>(wi)/extent,extract<2>(wi)/extent));
            value=(1.f+dot3(current.slope,direction))/(4.f*pi);
        });
        return solid_angle_pdf(value);
    }
};
} // namespace sowilo::gpu::volume
