#include "medium/material_runtime.hpp"
#include "medium/material_table.hpp"
#include "core/runes.hpp"
#include <runes/interpreter.hpp>
#include <iostream>
int main() {
    using namespace sowilo; using namespace runes;
    try {
        auto device = interpreter::create_device();
        for (unsigned variant : {0u,1u}) {
            PackedTableStorage storage;
            storage.meta.resize(9);
            storage.values.resize(20);
            std::vector<uint4> assets, fields, materials;
            std::map<const FieldAsset *, std::uint32_t> asset_ids;
            std::map<FieldKey, std::uint32_t> field_ids;
            std::map<MaterialKey, std::uint32_t> material_ids;
            std::map<std::array<std::uint32_t,4>,std::uint32_t> constants;
            std::uint64_t asset_bytes{},field_bytes{};
            AssetTableCursor ac{storage,assets,asset_ids,asset_bytes};
            FieldTableCursor fc{storage,fields,field_ids,constants,field_bytes,ac};
            MaterialTableCursor mc{storage,materials,material_ids,fc};
            MediumMaterial material{.extinction={2,4,6},.albedo=field_constant(Vec3{.25f,.5f,.75f})};
            const auto id = encode_material(mc,material,runes::identity_matrix<4>());
            const auto asset_base=static_cast<unsigned>(storage.meta.size());
            storage.meta.push_back({777,0,0,0});
            const auto field_base=static_cast<unsigned>(storage.meta.size());
            storage.meta.insert(storage.meta.end(),fields.begin(),fields.end());
            const auto material_base=static_cast<unsigned>(storage.meta.size());
            storage.meta.insert(storage.meta.end(),materials.begin(),materials.end());
            const MediumTableLayout layout = variant == 0 ?
                MediumTableLayout{{{5,1},{6,3}},{7,0},{8,2}} :
                MediumTableLayout{{{8,0},{7,1}},{6,2},{5,3}};
            storage.meta[layout.fields.assets.row][layout.fields.assets.component]=asset_base;
            storage.meta[layout.fields.fields.row][layout.fields.fields.component]=field_base;
            storage.meta[layout.materials.row][layout.materials.component]=material_base;
            storage.meta[layout.blackbody.row][layout.blackbody.component]=999;
            const std::vector<std::uint32_t> dummy{0};
            auto words = check_runes(device.create_buffer<std::uint32_t>(std::span{dummy}));
            auto meta = check_runes(device.create_buffer<uint4>(std::span{storage.meta}));
            auto values = check_runes(device.create_buffer<float4>(std::span{storage.values}));
            MediumRecordingCapabilities recording;
            recording.region_flags=volume_table::Material;
            recording.nonconstant_fields=false;
            MediumTableView tables{words,meta,values,recording,layout};
            // Compare the domain adapter with the original load/extract order.
            // Both use this consumer's directory, without importing scene layout.
            auto record_material = [&](bool domain_api) {
                return Kernel1D{[&](BufferWrite<uint4> out) {
                    using namespace sowilo::dsl; using namespace sowilo::dsl::volume;
                    const UInt flags{volume_table::Material}, material_id=dispatch_id().x, zero{0};
                    const MediumDataView medium{tables,flags,material_id,zero,zero,zero,zero,zero};
                    if (domain_api) out.write(0u,medium.material(1));
                    else {
                        const auto header=meta->read(layout.materials.row);
                        if (variant==0)
                            out.write(0u,meta->read(extract<0>(header)+material_id*volume_table::material_meta_stride+1u));
                        else
                            out.write(0u,meta->read(extract<2>(header)+material_id*volume_table::material_meta_stride+1u));
                    }
                }};
            };
            if (ir::stable_hash(record_material(true).ir_function()) !=
                ir::stable_hash(record_material(false).ir_function()))
                throw std::runtime_error("material directory changed recording order");
            auto output=device.create_buffer<float4>(4);
            Kernel1D kernel=[&](BufferWrite<float4> out) {
                using namespace sowilo::dsl; using namespace sowilo::dsl::volume;
                const UInt flags{volume_table::Material}, material_id{id}, zero{0};
                const MediumDataView medium{tables,flags,material_id,zero,zero,zero,zero,zero};
                const auto result=runtime_coefficients(medium,Float3{float3{}},Float{1.f},false);
                out.write(0u,pack(result.extinction.load(),Float{0.f}));
                out.write(1u,pack(result.scattering.load(),Float{0.f}));
                out.write(2u,pack(result.absorption.load(),Float{0.f}));
                out.write(3u,make_float4(cast<float>(extract<0>(table_asset(tables,zero))),
                                       cast<float>(tables.layout.blackbody.read(tables.meta)),
                                       extract<0>(phase_first_moment(runtime_phase(medium,Float3{float3{}}),Float3{float3{0,0,1}}).direction),Float{0.f}));
            };
            auto pipeline = check_runes(device.compile(kernel));
            CommandEncoder commands;
            check_runes(commands.dispatch(pipeline(output), 1u));
            check_runes(check_runes(device.submit(std::move(commands))).wait());
            const auto actual = check_runes(output.download());
            const std::array<float4,4> expected{{{2,4,6,0},{.5f,2,4.5f,0},{1.5f,2,1.5f,0},{777,999,0,0}}};
            for(unsigned i=0;i<4;++i) for(unsigned c=0;c<4;++c)
                if(std::abs(actual[i][c]-expected[i][c])>1e-6f)
                    throw std::runtime_error("independent field/medium layout mismatch");
        }
        std::cout << "Field and medium consumer with custom directories passed\n";
    }catch(const std::exception &e){std::cerr<<e.what()<<'\n';return 1;}
}
