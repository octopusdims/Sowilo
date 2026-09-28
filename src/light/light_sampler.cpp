#include "light/light_sampler.hpp"
#include "core/runes.hpp"
#include <algorithm>
#include <limits>

namespace sowilo {
namespace {
constexpr float minimum_branch_probability = 0x1p-20f;
Vec3 lower(Vec3 a, Vec3 b) { return {std::min(a.x, b.x), std::min(a.y, b.y), std::min(a.z, b.z)}; }
Vec3 upper(Vec3 a, Vec3 b) { return {std::max(a.x, b.x), std::max(a.y, b.y), std::max(a.z, b.z)}; }
std::vector<double> normalized_power(const HostLightSet &lights) {
    double total = 0.;
    for (const auto &light : lights.lights) {
        if (!std::isfinite(light.power) || light.power < 0.)
            throw std::invalid_argument("light power exceeds supported range");
        total += light.power;
    }
    if (!std::isfinite(total)) throw std::invalid_argument("light power exceeds supported range");
    std::vector<double> result;
    result.reserve(lights.lights.size());
    for (const auto &light : lights.lights)
        result.push_back(total > 0. ? light.power / total : 1. / lights.lights.size());
    return result;
}

GpuPowerLightSampler prepare_power(const runes::Device &device, const HostLightSet &lights) {
    GpuPowerLightSampler result;
    if (lights.lights.empty()) return result;
    const auto power = normalized_power(lights);
    std::vector<runes::uint4> links;
    std::vector<float> probabilities, pmf(lights.lights.size());
    std::vector<double> node_power;
    const auto build = [&](auto &&self, std::size_t begin, std::size_t end) -> std::uint32_t {
        const auto index = static_cast<std::uint32_t>(links.size());
        links.push_back({~0u, ~0u, ~0u, ~0u});
        probabilities.push_back(.5f);
        node_power.push_back(0.);
        if (end - begin == 1) {
            links[index][3] = static_cast<std::uint32_t>(begin);
            node_power[index] = power[begin];
            return index;
        }
        const auto middle = begin + (end - begin) / 2;
        const auto left = self(self, begin, middle), right = self(self, middle, end);
        links[index][0] = left;
        links[index][1] = right;
        const double total = node_power[left] + node_power[right];
        node_power[index] = total;
        probabilities[index] = std::clamp(total > 0. ? static_cast<float>(node_power[left] / total) : .5f,
                                          minimum_branch_probability, 1.f - minimum_branch_probability);
        return index;
    };
    result.root = build(build, 0, lights.lights.size());
    const auto accumulate = [&](auto &&self, std::uint32_t node, float probability) -> void {
        const auto &link = links[node];
        if (link[3] != invalid_light_id) {
            pmf[link[3]] = probability;
            return;
        }
        self(self, link[0], probability * probabilities[node]);
        self(self, link[1], probability * (1.f - probabilities[node]));
    };
    accumulate(accumulate, result.root, 1.f);
    result.links = check_gpu(device.create_buffer<runes::uint4>(links));
    result.left_probability = check_gpu(device.create_buffer<float>(probabilities));
    result.pmf = check_gpu(device.create_buffer<float>(pmf));
    return result;
}

GpuBvhLightSampler prepare_bvh(const runes::Device &device, const HostLightSet &lights) {
    GpuBvhLightSampler result;
    if (lights.lights.empty()) return result;
    result.environment = lights.environment_id != invalid_light_id;
    const auto lo = lights.scene_lower, hi = lights.scene_upper;
    result.coordinate_scale = std::max(
        {std::abs(lo.x), std::abs(lo.y), std::abs(lo.z), std::abs(hi.x), std::abs(hi.y), std::abs(hi.z), 1e-10f});
    for (const auto &light : lights.lights)
        for (const auto p : {light.lower, light.upper})
            result.coordinate_scale = std::max({result.coordinate_scale, std::abs(p.x), std::abs(p.y), std::abs(p.z)});
    const auto power = normalized_power(lights);
    struct Item {
        Vec3 lower, upper;
        double power;
        std::uint32_t id;
    };
    std::vector<Item> items;
    for (std::size_t i = 0; i < lights.lights.size(); ++i) {
        const auto &light = lights.lights[i];
        items.push_back({light.lower / result.coordinate_scale, light.upper / result.coordinate_scale, power[i],
                         static_cast<std::uint32_t>(i)});
    }
    // Partition by identity, so the environment's position in the light set is
    // not an ordering contract between selection and light-type dispatch.
    if (result.environment) {
        const auto environment = std::find_if(items.begin(), items.end(),
                                              [&](const Item &item) { return item.id == lights.environment_id; });
        std::iter_swap(environment, items.end() - 1);
    }
    std::vector<runes::float4> lower_power, upper_bounds;
    std::vector<runes::uint4> links;
    std::vector<std::uint32_t> leaves(items.size());
    const auto inf = std::numeric_limits<float>::infinity();
    const auto build = [&](auto &&self, std::size_t begin, std::size_t end, std::uint32_t parent) -> std::uint32_t {
        const auto index = static_cast<std::uint32_t>(links.size());
        links.push_back({~0u, ~0u, parent, ~0u});
        lower_power.push_back({});
        upper_bounds.push_back({});
        Vec3 lower_bound{inf, inf, inf}, upper_bound{-inf, -inf, -inf};
        double sum = 0.;
        for (auto j = begin; j < end; ++j) {
            lower_bound = lower(lower_bound, items[j].lower);
            upper_bound = upper(upper_bound, items[j].upper);
            sum += items[j].power;
        }
        lower_power[index] = {lower_bound.x, lower_bound.y, lower_bound.z, static_cast<float>(sum)};
        upper_bounds[index] = {upper_bound.x, upper_bound.y, upper_bound.z, 0};
        if (end - begin == 1) {
            links[index][3] = items[begin].id;
            leaves[items[begin].id] = index;
            return index;
        }
        auto middle = begin + (end - begin) / 2;
        if (parent == invalid_light_id && result.environment)
            middle = end - 1;
        else {
            const auto extent = upper_bound - lower_bound;
            unsigned axis = extent.y > extent.x ? 1 : 0;
            if (extent.z > (axis ? extent.y : extent.x)) axis = 2;
            const auto coordinate = [axis](const Item &item) {
                return axis == 0   ? item.lower.x + item.upper.x
                       : axis == 1 ? item.lower.y + item.upper.y
                                   : item.lower.z + item.upper.z;
            };
            std::stable_sort(items.begin() + begin, items.begin() + end,
                             [&](const Item &a, const Item &b) { return coordinate(a) < coordinate(b); });
        }
        const auto left = self(self, begin, middle, index), right = self(self, middle, end, index);
        links[index][0] = left;
        links[index][1] = right;
        return index;
    };
    result.root = build(build, 0, items.size(), invalid_light_id);
    result.lower_power = check_gpu(device.create_buffer<runes::float4>(lower_power));
    result.upper = check_gpu(device.create_buffer<runes::float4>(upper_bounds));
    result.links = check_gpu(device.create_buffer<runes::uint4>(links));
    result.leaves = check_gpu(device.create_buffer<std::uint32_t>(leaves));
    return result;
}
} // namespace

GpuLightSampler prepare_light_sampler(const runes::Device &device, const HostLightSet &lights, LightSamplerKind kind) {
    GpuLightSampler result;
    result.count = static_cast<std::uint32_t>(lights.lights.size());
    switch (kind) {
    case LightSamplerKind::Uniform:
        result.distribution = GpuUniformLightSampler{};
        break;
    case LightSamplerKind::Power:
        result.distribution = prepare_power(device, lights);
        break;
    case LightSamplerKind::Bvh:
        result.distribution = prepare_bvh(device, lights);
        break;
    }
    return result;
}
} // namespace sowilo
