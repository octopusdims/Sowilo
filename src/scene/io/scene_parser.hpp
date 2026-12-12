#pragma once
#include "scene/io/json.hpp"
#include "scene/scene.hpp"
#include "texture/ranges.hpp"
#include <map>
#include <memory>
#include <vector>
#include <unordered_set>

namespace sowilo {
struct MaterialGraph;
}

namespace sowilo::scene_io {
// One parser owns the scene and its name/asset tables. Only parse() is public:
// section order establishes the references needed by the following sections.
class SceneParser {
  public:
    SceneParser(const Json &document, const std::filesystem::path &source, const std::string &root,
                StartupMetrics *metrics)
        : document{document}, source{source}, root{root}, metrics{metrics} {}
    [[nodiscard]] HostScene parse();

  private:
    const Json &document;
    const std::filesystem::path &source;
    const std::string &root;
    HostScene scene;
    StartupMetrics *metrics;
    Names medium_names, texture_names;
    Names material_names, emitter_names, mesh_names, instance_names;
    Names light_link_names;
    Names volume_field_names, volume_material_names;
    std::vector<std::uint8_t> volume_field_states;
    unsigned volume_field_depth{};
    std::map<std::pair<std::filesystem::path, std::string>, std::shared_ptr<const FieldAsset>> field_assets;
    std::map<std::pair<std::filesystem::path, std::string>, std::shared_ptr<const DensityGrid>> density_grids;
    std::vector<std::uint32_t> texture_order;
    std::vector<TextureRange> texture_bounds;
    std::unordered_set<std::uint32_t> validated_texture_roots;

    void parse_integrator();
    void parse_camera();
    void parse_film();
    std::uint32_t medium_reference(const Json &value, const std::string &where);
    void validate_root(std::uint32_t i, const std::string &where, bool bounded = true);
    FloatTextureRef float_texture(const Json &value, const std::string &key, const std::string &where,
                                  bool bounded = true);
    ColorTextureRef color_texture(const Json &value, const std::string &key, const std::string &where);
    VolumeFieldRef volume_field(const Json &value, const std::string &where);
    std::shared_ptr<const DensityGrid> density_asset(const std::filesystem::path &path, const std::string &name,
                                                     const std::string &where);
    void preload_shared_density_fields();
    VolumeFieldRef volume_field_definition(std::uint32_t index);
    void parse_volume_materials();
    void parse_media();
    void parse_volumes();
    void parse_lights();
    std::uint32_t receiver_light_links(const Json &record, const std::string &where);
    void parse_textures();
    MaterialGraph parse_materials();
    void parse_emitters();
    void parse_geometry();
    void parse_instances(const MaterialGraph &material_graph);
    std::optional<MediumInterface> parse_medium_interface(const Json &record, std::uint32_t material_index,
                                                         const MaterialGraph &graph, const std::string &where);
    void parse_point_instance_batches(const MaterialGraph &material_graph);
    void parse_environment();
};
} // namespace sowilo::scene_io
