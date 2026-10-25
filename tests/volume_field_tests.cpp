#include "reference/field_sampling.hpp"
#include "medium/density_grid.hpp"
#include "assets/vdb/loaders.hpp"
#include "test_device.hpp"
#include <nanovdb/tools/CreateNanoGrid.h>
#include <nanovdb/io/IO.h>
#include <nanovdb/math/SampleFromVoxels.h>
#include <chrono>
#include <iostream>
#include <limits>
#if SOWILO_HAS_OPENVDB
#include <openvdb/openvdb.h>
#include <openvdb/io/File.h>
#endif

using namespace runes;
using namespace sowilo;
using namespace sowilo::dsl;
using sowilo::test::require;
namespace {
void check(bool value, const char *message) {
    if (!value) throw std::runtime_error(message);
}
template <class F> void rejects(F &&call, const char *message) {
    bool rejected = false;
    try {
        call();
    } catch (const std::exception &) {
        rejected = true;
    }
    check(rejected, message);
}
std::vector<float3> evaluate(Device &device, const ReferenceField &field, const std::vector<float3> &positions) {
    const auto input = require(device.create_buffer<float3>(positions));
    const auto output = device.create_buffer<float3>(positions.size());
    Kernel1D kernel = [=](BufferWrite<float3> out) {
        const auto i = dispatch_id().x;
        out.write(i, volume::field_value(field, input->read(i)));
    };
    const auto pipeline = require(device.compile(kernel));
    CommandEncoder commands;
    require(commands.dispatch(pipeline(output), positions.size()));
    require(require(device.submit(std::move(commands))).wait());
    return require(output.download());
}
void host_contracts() {
    check(field_constant(.3f)->constant_value() == Vec3{.3f, .3f, .3f}, "scalar constant not replicated");
    const auto color = field_rgb(field_constant(.2f), field_constant(.3f), field_constant(.4f));
    check(color->constant() && color->constant_value() == Vec3{.2f, .3f, .4f}, "RGB constant folding failed");
    const auto ramp = field_color_ramp(field_constant(.5f), {{0.f, {0, 0, 0}}, {1.f, {1, .5f, 0}}});
    check(ramp->constant_value() == Vec3{.5f, .25f, 0}, "constant ramp bounds failed");
    check(field_scalar_ramp(field_constant(2.f), {{0.f, .2f}, {1.f, .8f}})->constant_value()[0] == .8f,
          "ramp does not hold endpoint outside range");
    rejects([&] { field_remap(color, 1.f, 0.f); }, "color input accepted by scalar remap");
    rejects([&] { field_constant(std::numeric_limits<float>::infinity()); }, "nonfinite constant accepted");
    rejects([&] { field_remap(field_constant(2.f), 2e38f, -3e38f); }, "overflowed remap product accepted");
    rejects([&] { field_scalar_ramp(field_constant(0.f), {{1.f, 0.f}, {1.f, 1.f}}); },
            "duplicate ramp positions accepted");
    auto mixed_scalar = std::make_shared<VolumeField>(*field_scalar_ramp(field_constant(.5f), {{0, 0}, {1, 1}}));
    mixed_scalar->color_points = {{0, {2, 2, 2}}, {1, {3, 3, 3}}};
    rejects([&] { validate_volume_field(mixed_scalar); }, "scalar ramp accepted unrelated color knots");
    auto mixed_color = std::make_shared<VolumeField>(*ramp);
    mixed_color->scalar_points = {{0, 2}, {1, 3}};
    rejects([&] { validate_volume_field(mixed_color); }, "color ramp accepted unrelated scalar knots");
    auto chain = field_constant(0.f);
    for (unsigned i = 1; i < volume_field_node_limit; ++i) chain = field_remap(chain, 1.f, 0.f);
    check(validate_volume_field(chain) == volume_field_node_limit, "field node limit count is incorrect");
    rejects([&] { field_remap(chain, 1.f, 0.f); }, "unbounded field graph accepted");
    auto cycle = std::make_shared<VolumeField>();
    cycle->op = VolumeFieldOp::Remap;
    cycle->inputs[0] = cycle;
    rejects([&] { validate_volume_field(cycle); }, "cyclic field accepted");
    cycle->inputs[0].reset();
    auto forged = std::make_shared<VolumeField>();
    forged->value = {1, 1, 1};
    rejects([&] { validate_volume_field(forged); }, "forged constant range accepted");
    forged->value = {};
    forged->type = static_cast<VolumeFieldType>(999);
    rejects([&] { validate_volume_field(forged); }, "unknown field type accepted");
    forged->type = VolumeFieldType::Scalar;
    forged->op = static_cast<VolumeFieldOp>(999);
    rejects([&] { validate_volume_field(forged); }, "unknown field operation accepted");
    auto remapped = std::make_shared<VolumeField>(*field_remap(field_constant(1.f), .5f, .2f));
    remapped->upper = {0, 0, 0};
    remapped->lower = {0, 0, 0};
    rejects([&] { validate_volume_field(remapped); }, "forged derived range accepted");

    nanovdb::tools::build::FloatGrid background(-.25f, "attribute");
    auto empty = nanovdb::tools::createNanoGrid(background, nanovdb::tools::StatsMode::Disable);
    const auto constant = prepare_field_asset(empty, runes::identity_matrix<4>());
    check(constant.constant() && constant.background == -.25f, "signed constant background rejected");
    rejects([&] { prepare_density_grid(empty, runes::identity_matrix<4>()); },
            "attribute background accepted as density");
    background.getAccessor().setValue({0, 0, 0}, -1.f);
    background.getAccessor().setValue({1, 0, 0}, 1.f);
    const auto range_grid = nanovdb::tools::createNanoGrid(background, nanovdb::tools::StatsMode::Disable);
    const auto signal =
        field_grid({std::make_shared<const FieldAsset>(prepare_field_asset(range_grid, runes::identity_matrix<4>())),
                    runes::identity_matrix<4>()});
    const auto reversed = field_remap(signal, -2.f, 1.f);
    check(reversed->lower == Vec3{-1, -1, -1} && reversed->upper == Vec3{3, 3, 3},
          "negative remap must reverse and order input bounds");
    const auto flat = field_remap(signal, 0.f, .5f);
    check(flat->constant() && flat->constant_value() == Vec3{.5f, .5f, .5f},
          "zero remap must collapse a varying input range");
    const std::vector<ScalarRampPoint> points{{-2, 100}, {-1, 2}, {0, -4}, {1, 3}, {2, 200}};
    const auto scalar_range = field_scalar_ramp(signal, points);
    check(scalar_range->lower == Vec3{-4, -4, -4} && scalar_range->upper == Vec3{3, 3, 3},
          "scalar ramp bounds must include interior extrema and exclude unreachable knots");
    const auto clipped = field_scalar_ramp(field_remap(signal, .25f, 0.f), points);
    check(clipped->lower == Vec3{-4, -4, -4} && clipped->upper == Vec3{-2.25f, -2.25f, -2.25f},
          "ramp bounds must interpolate clipped interval endpoints");
    const auto color_range = field_color_ramp(
        signal, {{-2, {100, 100, 100}}, {-1, {2, 4, 6}}, {0, {-4, 8, 1}}, {1, {3, -2, 5}}, {2, {200, 200, 200}}});
    check(color_range->lower == Vec3{-4, -2, 1} && color_range->upper == Vec3{3, 8, 6},
          "color ramp bounds must track independent channel extrema");
    for (float invalid : {std::numeric_limits<float>::infinity(), std::numeric_limits<float>::quiet_NaN()}) {
        nanovdb::tools::build::FloatGrid source(0.f);
        source.tree().root().addTile<1>({0, 0, 0}, invalid, false);
        auto handle = nanovdb::tools::createNanoGrid(source, nanovdb::tools::StatsMode::Disable);
        rejects([&] { prepare_field_asset(handle, runes::identity_matrix<4>()); },
                "nonfinite inactive attribute tile accepted");
    }
}
void attributes_and_expressions(Device &device) {
    nanovdb::tools::build::FloatGrid source(-.2f, "attribute");
    source.tree().root().addTile<2>({-256, -256, -256}, -.8f, false);
    source.tree().root().addTile<3>({4096, 0, 0}, 2.f, true);
    auto writer = source.getAccessor();
    writer.setValue({0, 0, 0}, 1.f);
    writer.setValue({1, 0, 0}, .5f);
    writer.setValue({0, 1, 0}, -.5f);
    writer.setValue({0, 0, 1}, .7f);
    auto handle = nanovdb::tools::createNanoGrid(source, nanovdb::tools::StatsMode::Disable, nanovdb::CheckMode::Full);
    Mat4 index_to_object = runes::identity_matrix<4>();
    index_to_object(0, 0) = 2.f;
    index_to_object(1, 1) = .5f;
    index_to_object(0, 3) = 4.f;
    index_to_object(2, 3) = -3.f;
    const auto asset = std::make_shared<const FieldAsset>(prepare_field_asset(handle, index_to_object));
    check(asset->range_min == -.8f && asset->range_max == 2.f, "attribute bounds omit background/inactive tile");
    Mat4 placement = runes::identity_matrix<4>();
    placement(0, 3) = -2.f;
    placement(1, 3) = 3.f;
    placement(2, 2) = 2.f;
    const auto grid = field_grid({asset, placement});
    auto forged_grid = std::make_shared<VolumeField>(*grid);
    forged_grid->lower = forged_grid->upper = Vec3{};
    rejects([&] { validate_volume_field(forged_grid); }, "forged grid range accepted");
    const auto normal = field_remap(grid, .5f, .5f);
    const auto color = field_color_ramp(normal, {{0.f, {0, .2f, 1}}, {.5f, {.2f, 1, .2f}}, {1.f, {1, .1f, 0}}});
    const auto rgb = field_rgb(normal, field_remap(grid, -.25f, .4f), grid);
    const auto scalar_ramp = field_scalar_ramp(grid, {{-1.f, -.8f}, {0.f, 0.f}, {2.f, .8f}});
    FieldUploadCache uploads(device);
    FieldAsset invalid_empty;
    rejects([&] { uploads.asset_buffer(invalid_empty); }, "empty field asset accepted by upload cache");
    rejects([&] { uploads.asset_buffer(invalid_empty); }, "failed asset upload corrupts cache retry");
    const auto prepared = upload_field(grid, uploads);
    const auto prepared_color = upload_field(color, uploads);
    const auto prepared_rgb = upload_field(rgb, uploads);
    const auto prepared_scalar = upload_field(scalar_ramp, uploads);
    check(uploads.bytes == asset->nano.words.size() * 4, "field graph duplicates asset uploads");
    check(upload_field(grid, uploads).expression == prepared.expression, "same field graph prepared twice");
    const std::vector<float3> index_points{{0, 0, 0},          {.25f, .25f, .25f}, {1.25f, .5f, .5f},
                                           {-200, -200, -200}, {4200, .25f, .25f}, {1000, 1000, 1000}};
    std::vector<float3> points;
    for (const auto p : index_points) points.push_back((transform_point(placement * index_to_object, (p))));
    auto native = handle.grid<float>()->getAccessor();
    nanovdb::math::SampleFromVoxels<decltype(native), 1, false> sample(native);
    const auto results = evaluate(device, prepared, points);
    const auto colors = evaluate(device, prepared_color, points);
    const auto rgbs = evaluate(device, prepared_rgb, points);
    const auto scalars = evaluate(device, prepared_scalar, points);
    const auto outside = evaluate(
        device, prepared,
        {{3e10f, 3e10f, 3e10f},
         {std::numeric_limits<float>::max(), std::numeric_limits<float>::max(), std::numeric_limits<float>::max()}});
    check(outside[0][0] == asset->background && outside[1][0] == asset->background,
          "out-of-address-domain field query does not preserve background");
    for (unsigned i = 0; i < points.size(); ++i) {
        const auto p = index_points[i];
        const float expected = sample(nanovdb::Vec3f(p[0], p[1], p[2]));
        check(std::abs(results[i][0] - expected) < 2e-6f, "transformed attribute differs from official NanoVDB");
        check(results[i][0] == results[i][1] && results[i][0] == results[i][2], "scalar device result not replicated");
        const float t = .5f * expected + .5f;
        check(std::abs(rgbs[i][0] - t) < 2e-6f && std::abs(rgbs[i][1] - (-.25f * expected + .4f)) < 2e-6f &&
                  std::abs(rgbs[i][2] - expected) < 2e-6f,
              "RGB compose or affine remap failed");
        const float x = std::clamp(t, 0.f, 1.f);
        const Vec3 a = x < .5f ? Vec3{0, .2f, 1} : Vec3{.2f, 1, .2f};
        const Vec3 b = x < .5f ? Vec3{.2f, 1, .2f} : Vec3{1, .1f, 0};
        const float fraction = x < .5f ? x * 2.f : (x - .5f) * 2.f;
        const Vec3 expected_color = a * (1.f - fraction) + b * fraction;
        check(length((colors[i]) - expected_color) < 3e-6f, "color ramp differs from reference");
        const float expected_g = expected < 0.f ? expected * .8f : expected * .4f;
        check(std::abs(scalars[i][0] - expected_g) < 2e-6f, "scalar ramp differs from reference");
    }
    FieldUploadCache constant_uploads(device);
    const auto folded = upload_field(field_remap(grid, 0.f, .6f), constant_uploads);
    check(folded.constant && folded.constant_value[0] == .6f && constant_uploads.bytes == 0,
          "constant subgraph still uploads the grid");

    Mat4 large_transform = runes::identity_matrix<4>();
    large_transform(0, 0) = 1.f / 1024;
    large_transform(0, 3) = 1000000;
    const auto offset_asset = std::make_shared<FieldAsset>(prepare_field_asset(handle, large_transform));
    FieldUploadCache offset_uploads(device);
    const auto offset_field = upload_field(field_grid({offset_asset, placement}), offset_uploads);
    const auto rebound = bind_field(offset_field, placement * large_transform);
    const auto index_values = evaluate(device, rebound, index_points);
    for (unsigned i = 0; i < index_points.size(); ++i)
        check(std::abs(index_values[i][0] - results[i][0]) < 2e-6f,
              "field frame binding loses local detail at large original grid offsets");
    check(offset_uploads.bytes == offset_asset->nano.words.size() * 4,
          "field frame binding duplicates immutable asset upload");
    Mat4 tiny_placement = runes::identity_matrix<4>();
    tiny_placement(0, 3) = 1.f / 4096;
    const auto tiny_field = upload_field(field_grid({offset_asset, tiny_placement}), offset_uploads);
    const auto tiny_bound = bind_field(tiny_field, large_transform);
    const auto tiny_values = evaluate(device, tiny_bound, index_points);
    for (unsigned i = 0; i < index_points.size(); ++i) {
        const auto p = index_points[i];
        const auto expected = sample(nanovdb::Vec3f(p[0] - .25f, p[1], p[2]));
        check(std::abs(tiny_values[i][0] - expected) < 2e-6f,
              "tiny independent field placement is lost near a large original translation");
    }
    check(tiny_bound.expression->nodes.back().material_to_index(0, 3) == -.25f,
          "full field transform chain was rounded before cancellation");

    const auto path =
        std::filesystem::temp_directory_path() /
        ("sowilo-field-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) + ".nvdb");
    struct Cleanup {
        std::filesystem::path path;
        ~Cleanup() {
            std::error_code e;
            std::filesystem::remove(path, e);
        }
    } cleanup{path};
    nanovdb::io::writeGrid(path.string(), handle);
    const auto imported = load_nvdb_field(path, "attribute");
    check(imported->background == -.2f && imported->range_min == -.8f && imported->range_max == 2.f,
          "general attribute file import loses signed range");
    rejects([&] { (void)make_density_grid(load_nvdb_grid(path, "attribute")); },
            "signed attribute file accepted as density");
#if SOWILO_HAS_OPENVDB
    const auto vdb_path = std::filesystem::path(path).replace_extension(".vdb");
    Cleanup vdb_cleanup{vdb_path};
    openvdb::initialize();
    auto vdb = openvdb::FloatGrid::create(-.2f);
    vdb->setName("attribute");
    vdb->getAccessor().setValue({0, 0, 0}, 1.f);
    vdb->tree().addTile(1, {16, 0, 0}, -.8f, false);
    vdb->transform().postScale(openvdb::Vec3d(2, .5, 1));
    vdb->transform().postTranslate(openvdb::Vec3d(4, 0, -3));
    openvdb::io::File file(vdb_path.string());
    file.write(openvdb::GridPtrVec{vdb});
    file.close();
    const auto vdb_import = load_vdb_field(vdb_path, "attribute");
    check(vdb_import->background == -.2f && vdb_import->range_min == -.8f && vdb_import->range_max == 1.f,
          "OpenVDB attribute import loses signed range");
    check(vdb_import->index_to_object == index_to_object, "OpenVDB attribute import loses original transform");
    const auto vdb_prepared = upload_field(field_grid({vdb_import, runes::identity_matrix<4>()}), uploads);
    const auto vdb_values = evaluate(device, vdb_prepared, {{4, 0, -3}, {36, 0, -3}, {2004, 500, 997}});
    check(vdb_values[0][0] == 1.f && vdb_values[1][0] == -.8f && vdb_values[2][0] == -.2f,
          "OpenVDB imported attribute differs from its source values");
    rejects([&] { (void)make_density_grid(load_vdb_grid(vdb_path, "attribute")); },
            "signed VDB attribute accepted as density");
#endif
    std::cout << "signed attribute, background, inactive tile, transforms, bounded DAG and asset sharing passed\n";
}
} // namespace
int main(int argc, char **argv) {
    try {
        host_contracts();
        auto device = sowilo::test::device(argc > 1 ? argv[1] : "interpreter");
        attributes_and_expressions(device);
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
