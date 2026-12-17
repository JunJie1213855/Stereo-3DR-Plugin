#ifndef STEREO_RECON_INCLUDE_FEATUREINPUT_H_
#define STEREO_RECON_INCLUDE_FEATUREINPUT_H_
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "Eigen/Core"
#include "sensor_msgs/msg/point_cloud.hpp"
#include "sensor_msgs/msg/point_cloud2.hpp"

namespace stereo_recon {
// Explicit channel names avoid treating VINS normalized z=1 as metric depth.
struct FeatureChannels {
  std::string u = "u", v = "v", depth = "depth";
  std::string disparity = "disparity", confidence = "confidence";
};
struct FeatureObservation {
  Eigen::Vector3d point;
  double u, v, depth, disparity, confidence;
};
struct FeatureFrame {
  int64_t stamp_ns;
  std::string frame_id;
  std::vector<FeatureObservation> observations;
};
FeatureFrame ReadFeatures(const sensor_msgs::msg::PointCloud& message,
                          const FeatureChannels& channels, size_t max_points);
FeatureFrame ReadFeatures(const sensor_msgs::msg::PointCloud2& message,
                          const FeatureChannels& channels, size_t max_points);
}  // namespace stereo_recon
#endif  // STEREO_RECON_INCLUDE_FEATUREINPUT_H_
