// Deterministic, self-generated smoke fixture; no external assets are required.
#include <openvdb/openvdb.h>
#include <openvdb/io/File.h>
#include <cmath>
#include <filesystem>
#include <iostream>
int main(int argc, char **argv) {
    try {
        if (argc != 2 && argc != 3) {
            std::cerr << "Usage: sowilo_volume_fixture OUTPUT.vdb [ATTRIBUTES.vdb]\n";
            return 2;
        }
        openvdb::initialize();
        auto grid = openvdb::FloatGrid::create(0.f);
        grid->setName("density");
        grid->setGridClass(openvdb::GRID_FOG_VOLUME);
        auto transform = openvdb::math::Transform::createLinearTransform(.04);
        transform->postTranslate(openvdb::Vec3d(0., -1.2, 0.));
        grid->setTransform(transform);
        auto access = grid->getAccessor();
        for (int y = 0; y < 72; ++y)
            for (int x = -28; x <= 28; ++x)
                for (int z = -28; z <= 28; ++z) {
                    const double h = y / 72., cx = 7. * std::sin(h * 10.), cz = 5. * std::sin(h * 14.);
                    const double radius = 5. + h * 13.,
                                 r2 = ((x - cx) * (x - cx) + (z - cz) * (z - cz)) / (radius * radius);
                    const double modulation = .55 + .45 * std::sin(x * .43 + y * .27) * std::sin(z * .37 - y * .19);
                    const float density = float(3. * std::exp(-2. * r2) * (1. - h) * modulation * std::min(1., y / 4.));
                    if (density > .008f) access.setValue({x, y, z}, density);
                }
        const std::filesystem::path path{argv[1]};
        if (!path.parent_path().empty()) std::filesystem::create_directories(path.parent_path());
        openvdb::io::File(path.string()).write(openvdb::GridPtrVec{grid});
        std::cout << "Wrote " << path.string() << " (density FloatGrid)\n";
        if (argc == 3) {
            auto height = openvdb::FloatGrid::create(0.f);
            auto direction = openvdb::FloatGrid::create(-.5f);
            height->setName("height");
            direction->setName("direction");
            // Attribute voxels are twice as wide as density voxels. Their
            // original transform is retained independently by each binding.
            auto attributes_transform = openvdb::math::Transform::createLinearTransform(.08);
            attributes_transform->postTranslate(openvdb::Vec3d(0., -1.2, 0.));
            height->setTransform(attributes_transform);
            direction->setTransform(attributes_transform->copy());
            auto height_access = height->getAccessor();
            auto direction_access = direction->getAccessor();
            for (int y = 0; y <= 36; ++y)
                for (int x = -16; x <= 16; ++x)
                    for (int z = -16; z <= 16; ++z) {
                        height_access.setValue({x, y, z}, y / 36.f);
                        direction_access.setValue({x, y, z}, y / 36.f - .5f);
                    }
            const std::filesystem::path attributes_path{argv[2]};
            if (!attributes_path.parent_path().empty())
                std::filesystem::create_directories(attributes_path.parent_path());
            openvdb::io::File(attributes_path.string()).write(openvdb::GridPtrVec{height, direction});
            std::cout << "Wrote " << attributes_path.string() << " (height and signed direction FloatGrids)\n";
        }
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
