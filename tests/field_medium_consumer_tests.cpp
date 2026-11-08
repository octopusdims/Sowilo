#include "medium/material_runtime.hpp"
#include "medium/material_table.hpp"
#include "medium/upload_programs.hpp"
#include "core/runes.hpp"
#include <runes/backends/interpreter.hpp>
#include <iostream>

int main() {
    using namespace sowilo;
    using namespace runes;
    try {
        auto device = interpreter::create_device();
        for (unsigned variant : {0u, 1u}) {
            HostMediumTables storage;
            // Independent consumers choose their own logical record identities.
            // Neither host nor device code knows a scene directory or byte layout.
            if (variant) storage.fields.push_back({0, 0, volume_table::Constant, {-2, -2, -2}, {-2, -2, -2}});
            std::map<const FieldAsset *, std::uint32_t> asset_ids;
            std::map<FieldKey, std::uint32_t> field_ids;
            std::map<MaterialKey, std::uint32_t> material_ids;
            std::map<std::array<std::uint32_t, 4>, std::uint32_t> constants;
            std::uint64_t asset_bytes{}, field_bytes{};
            AssetTableCursor ac{storage, asset_ids, asset_bytes};
            FieldTableCursor fc{storage, field_ids, constants, field_bytes, ac};
            MaterialTableCursor mc{storage, material_ids, fc};
            MediumMaterial material{.extinction = {2, 4, 6}, .albedo = field_constant(Vec3{.25f, .5f, .75f})};
            const auto id = encode_material(mc, material, runes::identity_matrix<4>());
            MediumRecordingCapabilities recording;
            const auto programs = upload_medium_programs(device, storage);
            MediumTableView tables{programs, recording};
            auto records = device.create_buffer<MediumProgram>(1);
            auto output = device.create_buffer<float4>(4);
            Kernel1D kernel = [&](BufferWrite<float4> out, BufferWrite<MediumProgram> record) {
                using namespace sowilo::dsl;
                using namespace sowilo::dsl::volume;
                const MediumDataView medium{
                    tables, Value<MediumInstance>{MediumInstance{.flags = volume_table::Material, .material = id}}};
                record.write(0u, medium.material());
                const auto result = runtime_coefficients(medium, Float3{float3{}}, Float{1.f}, false);
                out.write(0u, pack(result.extinction.load(), Float{0.f}));
                out.write(1u, pack(result.scattering.load(), Float{0.f}));
                out.write(2u, pack(result.absorption.load(), Float{0.f}));
                out.write(
                    3u,
                    pack(phase_first_moment(runtime_phase(medium, Float3{float3{}}), Float3{float3{0, 0, 1}}).direction,
                         Float{0.f}));
            };
            auto pipeline = check_runes(device.compile(kernel));
            CommandEncoder commands;
            check_runes(commands.dispatch(pipeline(output, records), 1u));
            check_runes(check_runes(device.submit(std::move(commands))).wait());
            const auto uploaded = check_runes(records.download())[0];
            if (uploaded.extinction != storage.materials[id].extinction ||
                uploaded.phase != storage.materials[id].phase ||
                uploaded.extinction_mean != storage.materials[id].extinction_mean || uploaded.g2 != ~0u)
                throw std::runtime_error("independent medium record round trip failed");
            const auto actual = check_runes(output.download());
            const std::array<float4, 4> expected{{{2, 4, 6, 0}, {.5f, 2, 4.5f, 0}, {1.5f, 2, 1.5f, 0}, {0, 0, 0, 0}}};
            for (unsigned i = 0; i < 4; ++i)
                for (unsigned c = 0; c < 4; ++c)
                    if (actual[i][c] != expected[i][c])
                        throw std::runtime_error("independent field/medium record mismatch");
        }
        std::cout << "Independent typed field and medium consumer passed\n";
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
