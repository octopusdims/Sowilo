#pragma once

#include "camera/camera.hpp"
#include "core/error.hpp"
#include "scene/render_settings.hpp"
#include "core/startup_metrics.hpp"
#include "film/response.hpp"
#include "film/tone_settings.hpp"
#include "assets/mesh.hpp"
#include "surface/area_emitter.hpp"
#include "light/analytic.hpp"
#include "light/environment.hpp"
#include "surface/material.hpp"
#include "texture/checker.hpp"
#include "texture/image.hpp"
#include "scene/placed_volume.hpp"

#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

namespace sowilo {

struct Instance {
    std::string name;
    std::uint32_t mesh_index{};
    std::uint32_t material_index{};
    std::optional<std::uint32_t> emitter_index;
    Mat4 object_to_world = runes::identity_matrix<4>();
    Mat4 world_to_object = runes::identity_matrix<4>();
    // Per-instance stochastic cutout override; falls back to the material's.
    std::optional<FloatTextureRef> alpha_texture;
    bool source_orientation{};
    bool reverse_orientation{};
    std::optional<MediumInterface> medium_interface;
    Vec3 velocity{}; // World-space metres/second, relative to transform at t=0.
    std::uint32_t light_link_mask{}; // Membership in optional surface receiver groups.
    bool camera_visible{true};
};
struct HostScene {
    std::filesystem::path source_path;
    // The source scale is retained for reporting only. Camera and instance transforms
    // already produce metre coordinates; mesh object-space values remain untouched.
    float source_meters_per_unit{1.f};
    Camera camera;
    FilmSettings film;
    // Scene-owned render setup. Command-line flags override these only when present.
    RenderSettings settings{};
    std::uint32_t spp{64};
    ToneSettings display{};
    std::uint32_t aovs{};
    std::optional<std::filesystem::path> output_file;
    std::vector<Mesh> meshes;
    std::vector<Instance> instances;
    std::vector<Medium> media;
    std::vector<Volume> volumes;
    // World placement for boundary/camera medium identities, separate from additive volumes.
    std::vector<Volume> boundary_regions;
    std::vector<Material> materials;
    std::vector<Checker> checkers;
    std::vector<ImageTexture> images;
    std::vector<TextureNode> textures;
    std::vector<AreaEmitter> emitters;
    std::vector<AnalyticLight> lights;
    std::optional<Environment> environment;
    std::optional<Environment> camera_environment;
    // Named volume nodes are immutable and shareable across materials/media.
    std::vector<VolumeFieldRef> volume_fields;
    std::vector<std::shared_ptr<const MediumMaterial>> volume_materials;
};

// Reads and validates a sowilo.scene document. Effective color mode is checked separately.
[[nodiscard]] HostScene load_scene(const std::filesystem::path &path, StartupMetrics *metrics = nullptr);

} // namespace sowilo
