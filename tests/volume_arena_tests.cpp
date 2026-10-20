#include "scene/volume_arena.hpp"
#include "medium/material_runtime.hpp"
#include "medium/density_grid.hpp"
#include "test_device.hpp"
#include <nanovdb/tools/CreateNanoGrid.h>
#include <nanovdb/math/SampleFromVoxels.h>
#include <array>
#include <bit>
#include <chrono>
#include <iostream>
#include <limits>
#include <string>

using namespace sowilo;
using namespace runes;
using sowilo::test::require;
namespace {
void check(bool value, const char *message) {
    if (!value) throw std::runtime_error(message);
}
void near(float value, float expected, float tolerance, const char *message) {
    if (!std::isfinite(value) || std::abs(value - expected) > tolerance) throw std::runtime_error(message);
}
template <class F> void rejects(F call, const char *message) {
    bool rejected = false;
    try {
        call();
    } catch (const std::exception &) {
        rejected = true;
    }
    check(rejected, message);
}
struct Fixture {
    nanovdb::GridHandle<nanovdb::HostBuffer> density_handle, attribute_handle;
    std::shared_ptr<DensityGrid> density;
    std::shared_ptr<FieldAsset> attribute;
    std::shared_ptr<MediumMaterial> material;
    Medium medium;
    Fixture() {
        nanovdb::tools::build::FloatGrid grid(0.f);
        auto d = grid.getAccessor();
        for (int x = 0; x <= 4; ++x)
            for (int y = 0; y <= 1; ++y)
                for (int z = 0; z <= 1; ++z) d.setValue({x, y, z}, .2f * (x + 1));
        density_handle = nanovdb::tools::createNanoGrid(grid);
        nanovdb::tools::build::FloatGrid attribute_grid(-.25f);
        auto a = attribute_grid.getAccessor();
        for (int x = 0; x <= 4; ++x)
            for (int y = 0; y <= 1; ++y)
                for (int z = 0; z <= 1; ++z) a.setValue({x, y, z}, float(x) * .25f);
        attribute_handle = nanovdb::tools::createNanoGrid(attribute_grid);
        Mat4 original = runes::identity_matrix<4>();
        original(0, 0) = 1.f / 1024;
        original(0, 3) = 1000000;
        density = std::make_shared<DensityGrid>(prepare_density_grid(density_handle, original));
        attribute = std::make_shared<FieldAsset>(prepare_field_asset(attribute_handle, original));
        Mat4 independent = runes::identity_matrix<4>();
        independent(0, 3) = 1.f / 4096;
        const auto scalar = field_grid({attribute, independent});
        material = std::make_shared<MediumMaterial>();
        material->extinction_field = field_color_ramp(scalar, {{-.25f, {.1f, .3f, .7f}}, {1.f, {1.1f, .8f, .2f}}});
        material->albedo = field_rgb(field_remap(scalar, .4f, .4f), field_constant(.6f), field_constant(.2f));
        auto phase = std::make_shared<MediumPhase>();
        phase->kind = PhaseKind::DualHg;
        phase->g1 = field_remap(scalar, .4f, .1f);
        phase->g2 = field_constant(-.4f);
        phase->weight = field_remap(scalar, .6f, .2f);
        material->phase = phase;
        medium.kind = MediumKind::Grid;
        medium.grid = density;
        medium.material = material;
        medium.density_scale = 2.f;
    }
};
VolumeControlSettings controls() {
    VolumeControlSettings result;
    return result;
}
void packing_and_validation(Fixture &fixture) {
    const std::array media{fixture.medium};
    std::vector<Volume> regions(1);
    regions[0].medium_index = 0;
    const auto first = pack_volume_tables(media, regions, controls());
    check(first.meta[0][1] == 1 && first.meta[1][1] == 2,
          "arena did not keep density and signed attribute as unique assets");
    const auto asset_bytes = first.asset_bytes, field_bytes = first.field_bytes, cell_bytes = first.cell_bytes;
    regions.resize(256);
    for (unsigned i = 0; i < regions.size(); ++i) {
        regions[i].object_to_world(1, 3) = float(i) * 4.f;
        regions[i].medium_index = 0;
    }
    const auto many = pack_volume_tables(media, regions, controls());
    check(many.asset_bytes == asset_bytes && many.words.size() == first.words.size(),
          "instances duplicated NanoVDB arena storage");
    check(many.field_bytes == field_bytes && many.cell_bytes == cell_bytes,
          "instances duplicated shared field programs/control cells");
    check(many.meta[0][3] == 1 && many.meta[1][3] == first.meta[1][3],
          "instances duplicated bound material descriptors");
    check(many.meta.size() <= first.meta.size() + 255 * volume_table::region_meta_stride &&
              many.values.size() <= first.values.size() + 255 * volume_table::region_value_stride,
          "volume instance storage exceeds fixed region table cost");
    auto bad = many;
    bad.meta[1][0] = std::numeric_limits<unsigned>::max();
    rejects([&] { validate_volume_tables(bad); }, "arena validator admitted out-of-range descriptor base");
    bad = many;
    bad.meta[bad.meta[1][0]][0] = 4;
    rejects([&] { validate_volume_tables(bad); }, "arena validator admitted misaligned NanoVDB asset");
    bad = many;
    bad.meta[bad.meta[0][0]][2] = bad.meta[0][3];
    rejects([&] { validate_volume_tables(bad); }, "arena validator admitted dangling material ID");
    Medium overflow = fixture.medium;
    overflow.density_scale = std::numeric_limits<float>::max();
    rejects([&] { (void)pack_volume_tables(std::span<const Medium>{&overflow, 1}, regions); },
            "arena admitted overflowing density intermediate");
}
// Exercise malformed storage before descriptor dereferences, plus references
// crossing each major table section. Keep the original exception diagnostics.
void validation_boundaries(Fixture &fixture) {
    const auto host = pack_volume_tables(std::array{fixture.medium}, std::array{Volume{}});
    validate_volume_tables(host);
    validate_volume_tables(pack_volume_tables({}, {}));
    auto rejects_with = [&](auto corrupt, const char *expected) {
        auto bad = host;
        corrupt(bad);
        try {
            validate_volume_tables(bad);
        } catch (const std::invalid_argument &error) {
            check(std::string(error.what()) == expected, "volume validation diagnostic changed");
            return;
        }
        throw std::runtime_error("volume validator admitted malformed tables");
    };
    rejects_with([](auto &t) { t.meta.resize(volume_table::header_rows - 1); },
                 "volume tables have invalid header/storage");
    rejects_with([](auto &t) { t.values.clear(); }, "volume tables have invalid header/storage");
    rejects_with([](auto &t) { t.words.clear(); }, "volume tables have invalid header/storage");
    rejects_with([](auto &t) { t.meta[0][1] = volume_table::invalid; }, "volume meta range out of bounds");
    rejects_with([](auto &t) { t.values[0][0] = std::numeric_limits<float>::infinity(); },
                 "volume table contains nonfinite value");
    rejects_with([](auto &t) { t.meta[t.meta[1][0]][3] = volume_table::invalid; },
                 "volume value range out of bounds");
    rejects_with([](auto &t) { t.meta[t.meta[1][2]][2] = volume_table::invalid; },
                 "volume value range out of bounds");
    rejects_with([](auto &t) { t.meta[t.meta[0][2]][0] = t.meta[1][3]; },
                 "volume material field reference invalid");
    rejects_with([](auto &t) { t.regions.clear(); }, "volume BVH metadata count differs from region table");
    rejects_with([](auto &t) { t.meta[t.meta[0][0] + 1][1] = 0; },
                 "volume region lacks a tracking control cell");
    rejects_with([](auto &t) { t.emitter_regions.push_back({}); },
                 "volume emitter BVH metadata count differs from table");
    rejects_with([](auto &t) { t.meta[2][2] = static_cast<unsigned>(t.values.size()); },
                 "volume value range out of bounds");
}
void thermal_support(Fixture &fixture) {
    Medium medium;
    medium.kind = MediumKind::Homogeneous;
    medium.sigma_s = {.3f, .4f, .5f};
    medium.temperature_grid = fixture.density;
    medium.temperature_offset = -6000.f;
    const std::array regions{Volume{.bounds = {{0, 0, 0}, {1, 1, 1}}}};
    auto flags = [&](const Medium &m) {
        const auto host = pack_volume_tables(std::array{m}, regions);
        return host.meta[host.meta[0][0]][0];
    };
    check((flags(medium) & (volume_table::Thermal | volume_table::Emissive)) == 0,
          "legacy pure scattering advertises absorption-driven thermal support");
    medium.sigma_a = {.1f, 0, 0};
    check((flags(medium) & volume_table::Thermal) != 0, "legacy absorption loses thermal support");
    auto invalid_thermal = pack_volume_tables(std::array{medium}, regions);
    invalid_thermal.meta[2][2] = volume_table::invalid;
    rejects([&] { validate_volume_tables(invalid_thermal); }, "thermal region admitted without blackbody LUT");
    auto material = std::make_shared<MediumMaterial>();
    material->extinction = {.3f, .4f, .5f};
    material->albedo = field_constant(Vec3{1, 1, 1});
    medium.material = material;
    check((flags(medium) & (volume_table::Thermal | volume_table::Emissive)) == 0,
          "conservative material advertises absorption-driven thermal support");
    material->extinction = {0.f, .4f, 0.f};
    material->albedo = field_constant(Vec3{0.f, 1.f, 0.f});
    check((flags(medium) & volume_table::Thermal) == 0,
          "extinction and absorption support in different channels must not produce thermal emission");
    material->albedo = field_constant(Vec3{1.f, .5f, 1.f});
    check((flags(medium) & volume_table::Thermal) != 0, "green-channel absorption loses thermal support");
    material->extinction = {0.f, 0.f, std::numeric_limits<float>::denorm_min()};
    material->albedo = field_constant(Vec3{1.f, 1.f, .75f});
    check((flags(medium) & volume_table::Thermal) != 0,
          "per-unit absorption underflow must not remove conservative thermal support");
    material->albedo.reset();
    rejects([&] { (void)flags(medium); }, "missing material albedo must still be rejected by arena validation");
    material->extinction = {.3f, .4f, .5f};
    material->albedo = field_constant(Vec3{1, 1, 1});
    medium.emission = {.01f, 0, 0};
    check((flags(medium) & volume_table::Emissive) != 0 && (flags(medium) & volume_table::Thermal) == 0,
          "independent emission was removed with thermal support");
}
void emitter_cross_references() {
    Medium medium;
    medium.kind = MediumKind::Homogeneous;
    medium.emission = {1.f, 1.f, 1.f};
    auto host = pack_volume_tables(std::array{medium}, std::array{Volume{.bounds = {{0, 0, 0}, {1, 1, 1}}}});
    check(host.meta[2][1] == 1, "emitter fixture lacks a proposal");
    auto &emitter = host.meta[host.meta[2][0]];
    const auto base = static_cast<unsigned>(host.values.size());
    emitter[0] = base;
    emitter[1] = 9;
    host.values.push_back({0.f, 1.f, 1.f, std::bit_cast<float>(1u)});
    for (unsigned i = 0; i < 8; ++i) host.values.push_back({i / 8.f, (i + 1) / 8.f, 1.f, 0.f});
    validate_volume_tables(host);
    auto bad = host;
    bad.values[base + 2][0] = 0.f;
    rejects([&] { validate_volume_tables(bad); }, "overlapping sibling CDF admitted");
    bad = host;
    bad.values[base + 8][1] = .99f;
    rejects([&] { validate_volume_tables(bad); }, "incomplete parent CDF admitted");
    bad = host;
    bad.values[base][3] = 0.f;
    rejects([&] { validate_volume_tables(bad); }, "unreachable emitter nodes admitted");
    bad = host;
    bad.values[emitter[2] + 6][1] = .5f;
    rejects([&] { validate_volume_tables(bad); }, "inconsistent emitter properties admitted");
    bad = host;
    bad.meta[bad.meta[0][0] + 2][0] = volume_table::invalid;
    rejects([&] { validate_volume_tables(bad); }, "missing reverse emitter reference admitted");
}
void recording_capabilities(Device &device, Fixture &fixture) {
    const VolumeRecordingCapabilities fallback;
    check(fallback.region_flags == ~0u && fallback.field_opcode_mask == ~0u && fallback.nonconstant_fields &&
              fallback.nonconstant_material_fields == std::array{true, true, true, true, true},
          "manually assembled volume tables do not conservatively record every capability");
    const std::array regions{Volume{.bounds = {{0, 0, 0}, {1, 1, 1}}}};
    auto verify = [&](const char *name, const HostVolumeTables &host, const GpuVolumeTables &uploaded) {
        // Both variants retain the same uploaded buffers. Record and execute
        // separately so the generic reference cannot inflate one combined IR.
        constexpr unsigned points = 4, rows = 5;
        std::array<std::vector<uint4>, 2> result;
        std::array<std::size_t, 2> nodes{}, captures{};
        for (unsigned variant = 0; variant < 2; ++variant) {
            auto tables = uploaded;
            if (variant == 0) tables.recording = VolumeRecordingCapabilities{};
            const auto output = device.create_buffer<uint4>(points * rows);
            Kernel1D kernel = [=](BufferWrite<uint4> out) {
                using namespace sowilo::dsl;
                using namespace sowilo::dsl::volume;
                const auto id = dispatch_id().x;
                const auto local = make_float3(.125f + cast<float>(id) * .25f, Float{.5f}, Float{.5f});
                TableRegion region(tables, UInt{0u});
                const auto density = runtime_density(region, local);
                const auto c = runtime_coefficients(region, local, density);
                const auto phase = runtime_phase(region, local);
                auto bits = [&](V3 v, F w) {
                    return make_uint4(bitcast<unsigned>(extract<0>(v)), bitcast<unsigned>(extract<1>(v)),
                                      bitcast<unsigned>(extract<2>(v)), bitcast<unsigned>(w));
                };
                out.write(id * rows, bits(c.extinction.load(), density));
                out.write(id * rows + 1u, bits(c.scattering.load(), phase.g1));
                out.write(id * rows + 2u, bits(c.absorption.load(), phase.g2));
                out.write(id * rows + 3u, bits(c.emission.load(), phase.weight));
                out.write(
                    id * rows + 4u,
                    make_uint4(cast<unsigned>((phase.kind == static_cast<unsigned>(PhaseKind::DualHg))), 0u, 0u, 0u));
            };
            check(!kernel.build_error(), "capability parity kernel recording failed");
            nodes[variant] = kernel.ir_function().nodes.size();
            captures[variant] = kernel.captures().size();
            std::cout << "arena capabilities case=" << name << " variant=" << (variant ? "derived" : "generic")
                      << " IR_nodes=" << nodes[variant] << " captures=" << captures[variant] << std::endl;
            const auto shader =
                require(device.compile(kernel, {.fast_math = false, .initial_threadgroup = {64, 1, 1}}));
            CommandEncoder commands;
            require(commands.dispatch(shader(output), points));
            require(require(device.submit(std::move(commands))).wait());
            result[variant] = require(output.download());
        }
        for (unsigned row = 0; row < points * rows; ++row)
            for (unsigned c = 0; c < 4; ++c) {
                if (row % rows < 4u)
                    check(std::isfinite(std::bit_cast<float>(result[0][row][c])) &&
                              std::isfinite(std::bit_cast<float>(result[1][row][c])),
                          "capability parity fixture produced a nonfinite coefficient or phase parameter");
                if (result[0][row][c] != result[1][row][c])
                    throw std::runtime_error(std::string("recording capability bit mismatch case=") + name +
                                             " row=" + std::to_string(row) + " component=" + std::to_string(c));
            }
        check(nodes[1] < nodes[0], "derived volume capabilities did not reduce recorded IR");
        check(captures[1] <= captures[0], "recording specialization added a buffer capture");
        check(host.meta[0][1] == 1u, "capability parity fixture must contain one physical region");
        return result[1];
    };
    Medium legacy;
    legacy.kind = MediumKind::Homogeneous;
    legacy.sigma_a = {.1f, .2f, .3f};
    legacy.sigma_s = {.2f, .1f, .05f};
    legacy.g = .15f;
    legacy.emission = {.01f, .02f, .03f};
    const auto legacy_host = pack_volume_tables(std::array{legacy}, regions);
    const auto legacy_tables = upload_volume_tables(device, legacy_host);
    check(legacy_tables.recording.region_flags == (volume_table::ScatteringSupport | volume_table::Emissive) &&
              !legacy_tables.recording.nonconstant_fields && legacy_tables.recording.field_opcode_mask == 0u &&
              legacy_tables.recording.nonconstant_material_fields == std::array{false, false, false, false, false},
          "legacy homogeneous upload advertises nonexistent material, density or thermal capabilities");
    const auto legacy_result = verify("legacy", legacy_host, legacy_tables);
    check(legacy_result[1][3] == std::bit_cast<unsigned>(legacy.g) && legacy_result[2][3] == 0u &&
              legacy_result[3][3] == std::bit_cast<unsigned>(1.f) && legacy_result[4][0] == 0u,
          "legacy specialization changed single-HG defaults");

    auto material = std::make_shared<MediumMaterial>();
    material->extinction = {.3f, .6f, .9f};
    material->albedo = field_constant(Vec3{.2f, .4f, .8f});
    auto phase = std::make_shared<MediumPhase>();
    phase->kind = PhaseKind::DualHg;
    phase->g1 = field_constant(.3f);
    phase->g2 = field_constant(-.4f);
    phase->weight = field_constant(.6f);
    material->phase = phase;
    Medium constant = legacy;
    constant.material = material;
    const auto constant_host = pack_volume_tables(std::array{constant}, regions);
    const auto constant_tables = upload_volume_tables(device, constant_host);
    check(constant_tables.recording.region_flags ==
                  (volume_table::Material | volume_table::ScatteringSupport | volume_table::Emissive) &&
              !constant_tables.recording.nonconstant_fields && constant_tables.recording.field_opcode_mask == 0u &&
              constant_tables.recording.nonconstant_material_fields == std::array{false, false, false, false, false},
          "constant material upload retained nonconstant fields or omitted material support");
    const auto constant_result = verify("constant-material", constant_host, constant_tables);
    check(constant_result[1][3] == std::bit_cast<unsigned>(.3f) &&
              constant_result[2][3] == std::bit_cast<unsigned>(-.4f) &&
              constant_result[3][3] == std::bit_cast<unsigned>(.6f) && constant_result[4][0] == 1u,
          "constant material role shortcut lost dual-HG raw parameters");

    const auto variable_host = pack_volume_tables(std::array{fixture.medium}, regions, controls());
    const auto variable_tables = upload_volume_tables(device, variable_host);
    const auto opcode = [](VolumeFieldOp op) { return 1u << unsigned(op); };
    const auto expected_opcodes = opcode(VolumeFieldOp::Constant) | opcode(VolumeFieldOp::Grid) |
                                  opcode(VolumeFieldOp::Remap) | opcode(VolumeFieldOp::ColorRamp) |
                                  opcode(VolumeFieldOp::Rgb);
    check(variable_tables.recording.region_flags ==
                  (volume_table::Grid | volume_table::Material | volume_table::ExtinctionVarying |
                   volume_table::ScatteringVarying | volume_table::ScatteringSupport) &&
              variable_tables.recording.nonconstant_fields &&
              variable_tables.recording.field_opcode_mask == expected_opcodes &&
              variable_tables.recording.nonconstant_material_fields == std::array{true, true, true, false, true},
          "variable material upload failed to distinguish dynamic roles from constant g2");
    const auto variable_result = verify("variable-material", variable_host, variable_tables);
    check(variable_result[1][3] != variable_result[3u * 5u + 1u][3] && variable_result[4][0] == 1u,
          "variable capability parity fixture did not exercise spatial anisotropy");

    // The original input is homogeneous, but independent emission expands to
    // a density Grid source region. Density and field Grid capabilities differ.
    Medium source = legacy;
    source.emission_grid = fixture.density;
    const auto source_host = pack_volume_tables(std::array{source}, regions);
    const auto source_tables = upload_volume_tables(device, source_host);
    check(source.kind == MediumKind::Homogeneous && source_host.meta[0][1] == 2u &&
              source_tables.recording.may_have_region(volume_table::Grid) &&
              source_tables.recording.may_have_region(volume_table::Emissive) &&
              !source_tables.recording.may_have_region(volume_table::Material) &&
              !source_tables.recording.nonconstant_fields && source_tables.recording.field_opcode_mask == 0u,
          "homogeneous input hid its expanded independent emission Grid source capability");

    Medium thermal = legacy;
    thermal.temperature_grid = fixture.density;
    thermal.temperature_offset = -6000.f;
    const auto thermal_host = pack_volume_tables(std::array{thermal}, regions);
    const auto thermal_tables = upload_volume_tables(device, thermal_host);
    check(thermal_tables.recording.may_have_region(volume_table::Thermal) &&
              thermal_tables.recording.may_have_region(volume_table::TemperatureVarying) &&
              !thermal_tables.recording.may_have_region(volume_table::Grid) &&
              !thermal_tables.recording.may_have_region(volume_table::Material) &&
              !thermal_tables.recording.nonconstant_fields && thermal_tables.recording.field_opcode_mask == 0u,
          "homogeneous thermal upload conflated temperature assets, density grids and material fields");
    std::cout << "arena upload capabilities, independent source expansion and generic/derived bit parity passed\n";
}
// The comparison changes only the opcode recording summary. Uploaded buffers,
// all other summaries and the physical query body remain identical.
void field_opcode_capabilities(Device &device, unsigned configuration) {
    check(configuration < 3u, "unknown field opcode capability configuration");
    nanovdb::tools::build::FloatGrid attribute_grid(-.25f);
    auto writer = attribute_grid.getAccessor();
    for (int x = 0; x <= 4; ++x)
        for (int y = 0; y <= 1; ++y)
            for (int z = 0; z <= 1; ++z) writer.setValue({x, y, z}, float(x) * .25f);
    const auto handle = nanovdb::tools::createNanoGrid(attribute_grid);
    const auto asset = std::make_shared<FieldAsset>(prepare_field_asset(handle, runes::identity_matrix<4>()));
    Mat4 placement = runes::identity_matrix<4>();
    placement(0, 3) = .25f;
    const auto scalar = field_grid({asset, placement});
    auto material = std::make_shared<MediumMaterial>();
    auto descriptor = std::make_shared<MediumPhase>();
    descriptor->g1 = field_constant(.2f);
    if (configuration < 2u) {
        material->extinction_field =
            field_color_ramp(scalar, {{-.25f, {.2f, .7f, 1.4f}}, {.4f, {1.4f, .35f, .6f}}, {1.f, {.5f, 1.2f, .3f}}});
        material->albedo = field_color_ramp(scalar, {{-.25f, {.9f, .2f, .1f}}, {1.f, {.1f, .35f, .95f}}});
        if (configuration == 1u) {
            descriptor->kind = PhaseKind::DualHg;
            descriptor->g2 = field_constant(-.4f);
            descriptor->weight = field_constant(.6f);
        }
    } else {
        // No ColorRamp, Remap or Rgb: the shared ramp guard must admit ScalarRamp.
        material->extinction = {.2f, .7f, 1.4f};
        material->albedo = field_constant(Vec3{.6f, .4f, .2f});
        descriptor->g1 = field_scalar_ramp(scalar, {{-.25f, -.4f}, {1.f, .6f}});
    }
    material->phase = descriptor;
    Medium medium;
    medium.kind = MediumKind::Homogeneous;
    medium.material = material;
    const std::array regions{Volume{.bounds = {{0, 0, 0}, {1, 1, 1}}}};
    const auto host = pack_volume_tables(std::array{medium}, regions);
    const auto uploaded = upload_volume_tables(device, host);
    const auto opcode = [](VolumeFieldOp op) { return 1u << unsigned(op); };
    check(uploaded.recording.field_opcode_mask ==
              (opcode(VolumeFieldOp::Grid) |
               opcode(configuration < 2u ? VolumeFieldOp::ColorRamp : VolumeFieldOp::ScalarRamp)),
          "field opcode summary differs from the final nonconstant programs");
    check(!uploaded.recording.may_have_region(volume_table::Grid | volume_table::Thermal | volume_table::Emissive),
          "attribute-only homogeneous fixture advertises density or emission support");
    auto bad = host;
    for (unsigned i = 0; i < bad.meta[1][3]; ++i) {
        const auto field = bad.meta[bad.meta[1][2] + i];
        if (field[1]) {
            bad.meta[field[0]][0] = unsigned(VolumeFieldOp::Rgb) + 1u;
            rejects([&] { (void)upload_volume_tables(device, bad); },
                    "upload admitted an unknown opcode before summary derivation");
            break;
        }
    }
    constexpr unsigned points = 4, rows = 5;
    std::array<std::vector<uint4>, 2> result;
    std::array<std::size_t, 2> nodes{}, captures{};
    for (unsigned variant = 0; variant < 2; ++variant) {
        auto tables = uploaded;
        if (variant == 0) tables.recording.field_opcode_mask = ~0u;
        const auto output = device.create_buffer<uint4>(points * rows);
        Kernel1D kernel = [=](BufferWrite<uint4> out) {
            using namespace sowilo::dsl;
            using namespace sowilo::dsl::volume;
            const auto id = dispatch_id().x;
            Var<runes::float3> local = make_float3(.125f + cast<float>(id) * .25f, Float{.5f}, Float{.5f});
            if_(id == 3u, [&] { local.store(float3{3e10f, 3e10f, 3e10f}); });
            TableRegion region(tables, UInt{0u});
            const auto density = runtime_density(region, local.load());
            const auto c = runtime_coefficients(region, local.load(), density);
            const auto properties = runtime_phase(region, local.load());
            auto bits = [&](V3 value, F w) {
                return make_uint4(bitcast<unsigned>(extract<0>(value)), bitcast<unsigned>(extract<1>(value)),
                                  bitcast<unsigned>(extract<2>(value)), bitcast<unsigned>(w));
            };
            out.write(id * rows, bits(c.extinction.load(), density));
            out.write(id * rows + 1u, bits(c.scattering.load(), properties.g1));
            out.write(id * rows + 2u, bits(c.absorption.load(), properties.g2));
            out.write(id * rows + 3u, bits(c.emission.load(), properties.weight));
            out.write(
                id * rows + 4u,
                make_uint4(cast<unsigned>((properties.kind == static_cast<unsigned>(PhaseKind::DualHg))), 0u, 0u, 0u));
        };
        check(!kernel.build_error(), "field opcode capability kernel recording failed");
        nodes[variant] = kernel.ir_function().nodes.size();
        captures[variant] = kernel.captures().size();
        std::cout << "field opcode config=" << configuration << " variant=" << variant << " IR_nodes=" << nodes[variant]
                  << " captures=" << captures[variant] << " compiling" << std::endl;
        const auto start = std::chrono::steady_clock::now();
        const auto shader = require(device.compile(kernel, {.fast_math = false, .initial_threadgroup = {64, 1, 1}}));
        const auto compile_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
        std::cout << "field opcode config=" << configuration << " variant=" << variant
                  << " host_compile_ms=" << compile_ms << " dispatch" << std::endl;
        CommandEncoder commands;
        require(commands.dispatch(shader(output), points));
        require(require(device.submit(std::move(commands))).wait());
        result[variant] = require(output.download());
        std::cout << "field opcode config=" << configuration << " variant=" << variant << " completed" << std::endl;
    }
    for (unsigned row = 0; row < points * rows; ++row)
        for (unsigned channel = 0; channel < 4; ++channel) {
            if (row % rows < 4u)
                check(std::isfinite(std::bit_cast<float>(result[0][row][channel])) &&
                          std::isfinite(std::bit_cast<float>(result[1][row][channel])),
                      "field opcode fixture produced a nonfinite physical coefficient/phase parameter");
            check(result[0][row][channel] == result[1][row][channel],
                  "opcode summary changed physical coefficient/phase raw bits");
        }
    check(nodes[1] < nodes[0], "field opcode summary did not reduce recorded IR");
    check(captures[1] <= captures[0], "field opcode summary added a GPU resource capture");
    check(result[1][4][0] == unsigned(configuration == 1u), "field fixture lost its single/dual HG kind");
    check(result[1][0][3] == std::bit_cast<unsigned>(1.f), "attribute grid was treated as physical density");
    for (unsigned point = 0; point < points; ++point)
        for (unsigned channel = 0; channel < 3; ++channel)
            check(result[1][point * rows + 3u][channel] == 0u, "opcode specialization introduced emission");
    if (configuration < 2u)
        check(result[1][0][0] != result[1][rows][0] && result[1][1][0] != result[1][rows + 1u][0],
              "color capability fixture did not exercise spatial extinction and scattering");
    else
        check(result[1][1][3] != result[1][rows + 1u][3], "scalar capability fixture did not exercise spatial HG");
    std::cout << "field opcode physical/raw phase bit parity passed config=" << configuration << std::endl;
}

void field_node_capabilities(Device &device, unsigned node_count) {
    check(node_count == 2u || node_count == 7u || node_count == 64u, "unknown field capacity fixture");
    check(VolumeRecordingCapabilities{}.max_field_nodes == volume_field_node_limit,
          "manual volume tables no longer retain full64 field capacity");
    nanovdb::tools::build::FloatGrid raw(-.25f);
    auto accessor = raw.getAccessor();
    for (int x = 0; x <= 4; ++x)
        for (int y = 0; y <= 1; ++y)
            for (int z = 0; z <= 1; ++z) accessor.setValue({x, y, z}, float(x) * .25f);
    const auto handle = nanovdb::tools::createNanoGrid(raw);
    const auto asset = std::make_shared<FieldAsset>(prepare_field_asset(handle, runes::identity_matrix<4>()));
    const auto scalar = field_grid({asset, runes::identity_matrix<4>()});
    auto primary = std::make_shared<MediumMaterial>();
    primary->extinction_field = field_color_ramp(scalar, {{-.25f, {.1f, .3f, .7f}}, {1.f, {1.1f, .8f, .2f}}});
    primary->albedo = field_constant(Vec3{.7f, .6f, .5f});
    primary->anisotropy = field_constant(.2f);
    VolumeFieldRef long_field = scalar;
    for (unsigned i = 1; i < node_count; ++i) long_field = field_remap(long_field, .9f, .01f);
    check(validate_volume_field(long_field) == node_count, "capacity fixture did not keep its full graph");
    auto secondary = std::make_shared<MediumMaterial>();
    secondary->extinction = {.2f, .3f, .4f};
    secondary->albedo = field_constant(Vec3{.8f, .7f, .6f});
    secondary->anisotropy = long_field;
    std::array<Medium, 2> media;
    media[0].kind = MediumKind::Homogeneous;
    media[0].material = primary;
    media[1].kind = MediumKind::Homogeneous;
    media[1].material = secondary;
    std::array<Volume, 2> regions;
    regions[0].bounds = {{0, 0, 0}, {4, 1, 1}};
    regions[1].bounds = {{0, 0, 0}, {4, 1, 1}};
    regions[1].medium_index = 1u;
    regions[1].object_to_world(0, 3) = 100.f;
    auto host = pack_volume_tables(media, regions);
    const auto region_base = host.meta[0][0], material_base = host.meta[0][2];
    const auto primary_material = host.meta[region_base][2];
    const auto secondary_material = host.meta[region_base + volume_table::region_meta_stride][2];
    const auto field_id = host.meta[material_base + secondary_material * volume_table::material_meta_stride][2];
    // Retain the complete program while removing its last material reference.
    // The summary must cover fields unrelated to every current material role.
    host.meta[material_base + secondary_material * volume_table::material_meta_stride][2] =
        host.meta[material_base + primary_material * volume_table::material_meta_stride][2];
    const auto fields_base = host.meta[1][2];
    const auto field = host.meta[fields_base + field_id];
    check(field[1] == node_count, "packed orphan field has the wrong node count");
    for (unsigned material = 0; material < host.meta[0][3]; ++material) {
        const auto a = host.meta[material_base + material * volume_table::material_meta_stride];
        const auto b = host.meta[material_base + material * volume_table::material_meta_stride + 1u];
        check(a[0] != field_id && a[1] != field_id && a[2] != field_id && b[0] != field_id &&
                  (b[1] != unsigned(PhaseKind::DualHg) || a[3] != field_id),
              "long capacity program is still selected by a material role");
    }
    validate_volume_tables(host);
    const auto uploaded = upload_volume_tables(device, host);
    check(uploaded.recording.max_field_nodes == node_count, "capacity summary omitted an unrelated packed field");
    check(!uploaded.recording.may_have_nonconstant_material_field(volume_table::MaterialFieldRole::G1),
          "orphan field incorrectly changed the material-role summary");
    check(host.meta[1][1] == 1u && uploaded.recording.nonconstant_fields &&
              uploaded.recording.may_have_region(volume_table::Material) &&
              !uploaded.recording.may_have_region(volume_table::Grid | volume_table::Thermal | volume_table::Emissive),
          "capacity fixture lost shared independent attribute support");
    auto bad = host;
    bad.meta[fields_base + field_id][1] = volume_field_node_limit + 1u;
    rejects([&] { (void)upload_volume_tables(device, bad); }, "capacity summary admitted a65-node program");
    bad = host;
    bad.meta[field[0] + volume_table::field_node_meta_stride][1] = 1u;
    rejects([&] { (void)upload_volume_tables(device, bad); }, "capacity summary admitted an unordered input");
    bad = host;
    bad.values[field[2]][0] = bad.values[field[2] + 1u][0] + 1.f;
    rejects([&] { (void)upload_volume_tables(device, bad); }, "capacity summary skipped an unused field range");
    bad = host;
    bad.values[field[2]][0] = std::numeric_limits<float>::infinity();
    rejects([&] { (void)upload_volume_tables(device, bad); }, "capacity summary admitted a nonfinite unused field");
    bad = host;
    bad.meta[field[0]][0] = unsigned(VolumeFieldOp::Rgb) + 1u;
    rejects([&] { (void)upload_volume_tables(device, bad); }, "capacity summary skipped an unused opcode");
    if (node_count == volume_field_node_limit)
        rejects([&] { field_remap(long_field, .9f, .01f); }, "field graph limit no longer rejects65 nodes");
    constexpr unsigned points = 4, rows = 5;
    const unsigned derived_capacity = node_count == 2u ? 2u : node_count == 7u ? 8u : 64u;
    std::array<std::vector<uint4>, 2> results;
    std::array<std::size_t, 2> nodes{}, captures{}, allocations{}, elements{};
    for (unsigned variant = 0; variant < 2; ++variant) {
        auto tables = uploaded;
        if (variant == 0u) tables.recording.max_field_nodes = volume_field_node_limit;
        const auto output = device.create_buffer<uint4>(points * rows);
        Kernel1D kernel = [=](BufferWrite<uint4> out) {
            using namespace sowilo::dsl;
            using namespace sowilo::dsl::volume;
            const auto id = dispatch_id().x;
            Var<runes::float3> local = make_float3(.125f + cast<float>(id) * .25f, Float{.5f}, Float{.5f});
            if_(id == 3u, [&] { local.store(float3{3e10f, 3e10f, 3e10f}); });
            TableRegion region(tables, UInt{0u});
            const auto density = runtime_density(region, local.load());
            const auto coefficients = runtime_coefficients(region, local.load(), density);
            const auto phase = runtime_phase(region, local.load());
            const auto orphan = runtime_field_value(tables, UInt{field_id}, local.load());
            auto bits = [&](V3 value, F w) {
                return make_uint4(bitcast<unsigned>(extract<0>(value)), bitcast<unsigned>(extract<1>(value)),
                                  bitcast<unsigned>(extract<2>(value)), bitcast<unsigned>(w));
            };
            out.write(id * rows, bits(coefficients.extinction.load(), density));
            out.write(id * rows + 1u, bits(coefficients.scattering.load(), phase.g1));
            out.write(id * rows + 2u, bits(coefficients.absorption.load(), phase.g2));
            out.write(id * rows + 3u, bits(coefficients.emission.load(), phase.weight));
            out.write(id * rows + 4u, bits(orphan, phase.g1));
        };
        check(!kernel.build_error(), "field capacity kernel recording failed");
        nodes[variant] = kernel.ir_function().nodes.size();
        captures[variant] = kernel.captures().size();
        const auto expected_capacity = variant == 0u ? volume_field_node_limit : derived_capacity;
        for (const auto &allocation : kernel.ir_function().private_allocations) {
            check(allocation.element_type == runes::ir::type_of<float3>() && allocation.count == expected_capacity,
                  "field VM did not record the selected static private element count");
            ++allocations[variant];
            elements[variant] += allocation.count;
        }
        check(allocations[variant] > 0, "capacity fixture did not record a field VM private array");
        std::cout << "field capacity nodes=" << node_count << " variant=" << variant
                  << " capacity=" << expected_capacity << " private_allocations=" << allocations[variant]
                  << " private_float3_elements=" << elements[variant]
                  << " logical_private_bytes=" << elements[variant] * 3u * sizeof(float)
                  << " IR_nodes=" << nodes[variant] << " captures=" << captures[variant] << " compiling" << std::endl;
        const auto start = std::chrono::steady_clock::now();
        const auto shader = require(device.compile(kernel, {.fast_math = false, .initial_threadgroup = {64, 1, 1}}));
        std::cout << "field capacity nodes=" << node_count << " variant=" << variant << " host_compile_ms="
                  << std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count()
                  << " dispatch" << std::endl;
        CommandEncoder commands;
        require(commands.dispatch(shader(output), points));
        require(require(device.submit(std::move(commands))).wait());
        results[variant] = require(output.download());
        std::cout << "field capacity nodes=" << node_count << " variant=" << variant << " completed" << std::endl;
    }
    check(allocations[0] == allocations[1] && nodes[0] == nodes[1] && captures[0] == captures[1] && captures[1] == 3u,
          "capacity specialization changed VM count, IR or fixed table resources");
    check(node_count == 64u ? elements[0] == elements[1] : elements[1] < elements[0],
          "private element cost did not follow the conservative bucket");
    for (unsigned row = 0; row < points * rows; ++row)
        for (unsigned channel = 0; channel < 4; ++channel) {
            check(std::isfinite(std::bit_cast<float>(results[0][row][channel])) &&
                      std::isfinite(std::bit_cast<float>(results[1][row][channel])),
                  "field capacity fixture produced a nonfinite value");
            check(results[0][row][channel] == results[1][row][channel],
                  "private field capacity changed coefficient/phase/orphan raw bits");
        }
    check(results[1][0][0] != results[1][rows][0] && results[1][4][0] != results[1][rows + 4u][0],
          "capacity fixture did not evaluate spatial extinction and its complete orphan program");
    auto official = handle.grid<float>()->getAccessor();
    nanovdb::math::SampleFromVoxels<decltype(official), 1, false> sample(official);
    for (unsigned point = 0; point < points; ++point) {
        float expected = point == 3u ? -.25f : sample(nanovdb::Vec3f(.125f + float(point) * .25f, .5f, .5f));
        for (unsigned i = 1; i < node_count; ++i) expected = expected * .9f + .01f;
        near(std::bit_cast<float>(results[1][point * rows + 4u][0]), expected, 3e-6f,
             "complete capacity program differs from official NanoVDB plus independent FP32 chain");
        check(results[1][point * rows][3] == std::bit_cast<unsigned>(1.f),
              "attribute field unexpectedly became density");
        for (unsigned channel = 0; channel < 3; ++channel)
            check(results[1][point * rows + 3u][channel] == 0u, "capacity specialization introduced emission");
    }
    std::cout << "field capacity private-allocation and raw-bit parity passed nodes=" << node_count << std::endl;
}

void runtime_program(Device &device, Fixture &fixture) {
    const std::array media{fixture.medium};
    std::size_t ir_nodes = 0;
    for (const unsigned count : std::array{1u, 8u, 64u, 256u}) {
        std::vector<Volume> regions(count);
        for (unsigned i = 0; i < count; ++i) regions[i].object_to_world(1, 3) = float(i) * 4.f;
        const auto host = pack_volume_tables(media, regions, controls());
        const auto tables = upload_volume_tables(device, host);
        const auto output = device.create_buffer<float4>(count * 6);
        Kernel1D kernel = [=](BufferWrite<float4> out) {
            using namespace sowilo::dsl;
            using namespace sowilo::dsl::volume;
            const auto id = dispatch_id().x;
            TableRegion region(tables, id);
            const auto local = Float3{float3{1.25f, .5f, .5f}};
            const auto density = runtime_density(region, local);
            const auto c = runtime_coefficients(region, local, density, false);
            const auto phase = runtime_phase(region, local);
            out.write(id * 6u, pack(c.extinction.load(), density));
            out.write(id * 6u + 1u, pack(c.scattering.load(), phase.g1));
            out.write(id * 6u + 2u, pack(c.absorption.load(), phase.weight));
            const auto attr = extract<1>(region.material());
            out.write(id * 6u + 3u,
                      pack(runtime_field_value(tables, attr, Float3{float3{3e10f, 3e10f, 3e10f}}), Float{0.f}));
            out.write(id * 6u + 4u, region.cell_value(UInt{0u}, 0));
            out.write(id * 6u + 5u, region.cell_value(UInt{0u}, 1));
        };
        check(!kernel.build_error(), "runtime arena kernel recording failed");
        check(kernel.captures().size() == 3, "runtime arena did not use fixed three descriptors");
        if (ir_nodes)
            check(kernel.ir_function().nodes.size() == ir_nodes, "runtime material IR grew with scene instance count");
        ir_nodes = kernel.ir_function().nodes.size();
        auto shader = require(device.compile(kernel));
        CommandEncoder commands;
        require(commands.dispatch(shader(output), count));
        require(require(device.submit(std::move(commands))).wait());
        const auto values = require(output.download());
        auto a = fixture.attribute_handle.grid<float>()->getAccessor();
        nanovdb::math::SampleFromVoxels<decltype(a), 1, false> sample(a);
        const float scalar = sample(nanovdb::Vec3f(1.f, .5f, .5f)); // Independent placement maps 1.25 -> 1.
        const auto t = (scalar + .25f) / 1.25f;
        const auto extinction = (Vec3{.1f, .3f, .7f} * (1.f - t) + Vec3{1.1f, .8f, .2f} * t) * .9f;
        const auto albedo = Vec3{scalar * .4f + .4f, .6f, .2f};
        for (unsigned i = 0; i < count; ++i) {
            near(values[i * 6][3], .9f, 2e-6f, "arena density differs from NanoVDB");
            const Vec3 e{values[i * 6][0], values[i * 6][1], values[i * 6][2]};
            near(length(e - extinction), 0.f, 3e-6f, "runtime extinction/transform differs from independent reference");
            const float av[]{albedo[0], albedo[1], albedo[2]}, ex[]{extinction[0], extinction[1], extinction[2]};
            for (unsigned c = 0; c < 3; ++c) {
                near(values[i * 6 + 1][c], ex[c] * av[c], 2e-6f, "runtime scattering does not use local albedo");
                near(values[i * 6 + 2][c], ex[c] * (1.f - av[c]), 2e-6f,
                     "runtime absorption does not use local albedo");
                check(values[i * 6 + 4][c] >= values[i * 6][c] && values[i * 6 + 5][c] <= values[i * 6][c],
                      "runtime extinction exceeds packed composed bounds");
            }
            near(values[i * 6 + 1][3], scalar * .4f + .1f, 2e-6f, "runtime g1 lost independent field placement");
            near(values[i * 6 + 2][3], scalar * .6f + .2f, 2e-6f, "runtime dual-HG weight differs from material");
            near(values[i * 6 + 3][0], .3f, 2e-6f, "out-of-address-domain runtime field lost background");
        }
    }
    std::cout << "arena unique uploads, fixed descriptors/IR and runtime material programs passed\n";
}
void homogeneous_background(Device &device, Fixture &fixture) {
    Medium medium;
    medium.kind = MediumKind::Homogeneous;
    medium.material = fixture.material;
    const std::array media{medium};
    const std::array regions{Volume{.bounds = {{0, 0, 0}, {1, 1, 1}}}};
    const auto host = pack_volume_tables(media, regions);
    const auto tables = upload_volume_tables(device, host);
    const auto output = device.create_buffer<float4>(1);
    Kernel1D kernel = [=](BufferWrite<float4> out) {
        using namespace sowilo::dsl;
        using namespace sowilo::dsl::volume;
        TableRegion region(tables, UInt{0u});
        const auto p = Float3{float3{.5f, .5f, .5f}};
        out.write(0u, pack(runtime_extinction(region, p, Float{1.f}), cast<float>(region.cell_count)));
    };
    auto shader = require(device.compile(kernel));
    CommandEncoder commands;
    require(commands.dispatch(shader(output), 1u));
    require(require(device.submit(std::move(commands))).wait());
    const auto value = require(output.download())[0];
    near(value[0], .1f, 2e-6f, "independent background extinction without density was dropped");
    near(value[1], .3f, 2e-6f, "independent background extinction RGB mismatch");
    check(value[3] == 1.f, "homogeneous varying extinction lacks control cell");
}
} // namespace
int main(int argc, char **argv) {
    try {
        const std::string selected = argc > 2 ? argv[2] : "all";
        bool matched = false;
        check(argc <= 3, "field opcode capability selectors take no configuration argument");
        Fixture fixture;
        if (selected == "all" || selected == "original") {
            matched = true;
            packing_and_validation(fixture);
            validation_boundaries(fixture);
            thermal_support(fixture);
            emitter_cross_references();
        }
        auto device = sowilo::test::device(argc > 1 ? argv[1] : "interpreter");
        if (selected == "all" || selected == "original") {
            recording_capabilities(device, fixture);
            runtime_program(device, fixture);
            homogeneous_background(device, fixture);
        }
        const std::array names{"field-opcodes-color-single", "field-opcodes-color-dual", "field-opcodes-scalar"};
        for (unsigned configuration = 0; configuration < names.size(); ++configuration) {
            if (selected != "all" && selected != names[configuration]) continue;
            matched = true;
            field_opcode_capabilities(device, configuration);
        }
        const std::array capacity_names{"field-capacity-2", "field-capacity-7", "field-capacity-64"};
        const std::array capacity_counts{2u, 7u, 64u};
        for (unsigned configuration = 0; configuration < capacity_names.size(); ++configuration) {
            if (selected != "all" && selected != capacity_names[configuration]) continue;
            matched = true;
            field_node_capabilities(device, capacity_counts[configuration]);
        }
        check(matched, "unknown arena capability contract selection");
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
