#include "FeatureInput.h"

#include <cmath>
#include <cstring>
#include <limits>
#include <map>
#include <stdexcept>

#include "sensor_msgs/msg/point_field.hpp"

namespace stereo_recon {
namespace {
double Missing() { return std::numeric_limits<double>::quiet_NaN(); }
int64_t Stamp(const builtin_interfaces::msg::Time& time) {
  return int64_t{time.sec} * 1000000000LL + time.nanosec;
}
}  // namespace
FeatureFrame ReadFeatures(const sensor_msgs::msg::PointCloud& m,
                          const FeatureChannels& c, size_t max_points) {
  if (m.points.size() > max_points)
    throw std::invalid_argument("Feature point limit exceeded");
  std::map<std::string, const std::vector<float>*> channels;
  for (const auto& channel : m.channels) {
    if (channel.values.size() != m.points.size() ||
        !channels.emplace(channel.name, &channel.values).second)
      throw std::invalid_argument("Feature channel length or duplicate name");
  }
  auto value = [&](const std::string& name, size_t i, double fallback) {
    const auto it = channels.find(name);
    return it == channels.end() ? fallback
                                : static_cast<double>((*it->second)[i]);
  };
  FeatureFrame result{Stamp(m.header.stamp), m.header.frame_id, {}};
  result.observations.reserve(m.points.size());
  for (size_t i = 0; i < m.points.size(); ++i) {
    const auto& p = m.points[i];
    result.observations.push_back({{p.x, p.y, p.z},
                                   value(c.u, i, Missing()),
                                   value(c.v, i, Missing()),
                                   value(c.depth, i, Missing()),
                                   value(c.disparity, i, Missing()),
                                   value(c.confidence, i, 1.0)});
  }
  return result;
}
FeatureFrame ReadFeatures(const sensor_msgs::msg::PointCloud2& m,
                          const FeatureChannels& c, size_t max_points) {
  const uint64_t count = uint64_t{m.width} * m.height;
  if (count > max_points || m.is_bigendian || m.point_step == 0 ||
      m.row_step < uint64_t{m.width} * m.point_step ||
      m.data.size() < uint64_t{m.row_step} * m.height)
    throw std::invalid_argument(
        "Feature cloud layout, endian or point limit invalid");
  using Field = sensor_msgs::msg::PointField;
  std::map<std::string, uint32_t> fields;
  for (const auto& field : m.fields) {
    if (field.datatype != Field::FLOAT32 || field.count != 1) continue;
    if (uint64_t{field.offset} + sizeof(float) > m.point_step ||
        !fields.emplace(field.name, field.offset).second)
      throw std::invalid_argument("Feature field offset or duplicate name");
  }
  FeatureFrame result{Stamp(m.header.stamp), m.header.frame_id, {}};
  result.observations.reserve(count);
  for (uint32_t y = 0; y < m.height; ++y)
    for (uint32_t x = 0; x < m.width; ++x) {
      const auto* record =
          m.data.data() + uint64_t{y} * m.row_step + uint64_t{x} * m.point_step;
      auto value = [&](const std::string& name, double fallback) {
        const auto it = fields.find(name);
        if (it == fields.end()) return fallback;
        float scalar;
        std::memcpy(&scalar, record + it->second, sizeof(scalar));
        return static_cast<double>(scalar);
      };
      result.observations.push_back(
          {{value("x", Missing()), value("y", Missing()),
            value("z", Missing())},
           value(c.u, Missing()),
           value(c.v, Missing()),
           value(c.depth, Missing()),
           value(c.disparity, Missing()),
           value(c.confidence, 1.0)});
    }
  return result;
}
}  // namespace stereo_recon
