#include "renderer/volume_direct_strategy.hpp"
#include <cmath>
#include <iostream>
#include <stdexcept>

int main() {
    using namespace sowilo;
    using Kind = VolumeDirectSamplingKind;
    try {
        HostScene scene;
        HostLightSet lights;
        auto check = [](bool condition) {
            if (!condition) throw std::runtime_error("direct sampling compatibility contract");
        };
        for (const auto requested : {Kind::Collision, Kind::DistanceEquiangularMis, Kind::Auto}) {
            const auto decision = choose_volume_direct_sampling(requested, scene, lights, {});
            check(decision.effective == (requested == Kind::Auto ? Kind::Collision : requested));
            check(!std::isfinite(decision.optical_depth_bound));
            check(decision.reason == (requested == Kind::Auto        ? "auto-no-validated-policy"
                                      : requested == Kind::Collision ? "explicit-collision"
                                                                     : "explicit-distance-equiangular-mis"));
        }
        // The old rule automatically enabled MIS for a small point/spot scene.
        // Scene shape must not silently re-enable that unvalidated heuristic.
        Medium medium;
        medium.kind = MediumKind::Homogeneous;
        medium.sigma_s = {.25f, .1f, 0.f};
        scene.media.push_back(medium);
        scene.volumes.push_back({.medium_index = 0, .bounds = {{0, 0, 0}, {1, 1, 1}}});
        scene.lights.push_back({.kind = AnalyticLightKind::Spot, .position = {2, 1, 3}, .intensity = {4, 2, 0}});
        const auto decision =
            choose_volume_direct_sampling(Kind::Auto, scene, make_light_set(scene, {}), scene.volumes);
        check(decision.effective == Kind::Collision && decision.reason == "auto-no-validated-policy");
        bool rejected = false;
        try {
            (void)choose_volume_direct_sampling(static_cast<Kind>(~0u), scene, lights, {});
        } catch (const std::invalid_argument &) {
            rejected = true;
        }
        check(rejected);
        std::cout << "direct sampling compatibility passed\n";
        return 0;
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
