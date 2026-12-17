#include <cmath>
#include <limits>
#include <stdexcept>

#include "FeatureGuidance.h"
#include "FeatureInput.h"
#include "Reconstruction.h"
#include "gtest/gtest.h"
#include "sensor_msgs/point_cloud2_iterator.hpp"
namespace stereo_recon {
namespace {
cv::Mat Dense() { return cv::Mat(60, 100, CV_32F, cv::Scalar(8)); }
cv::Mat Color() { return cv::Mat(60, 100, CV_8U, cv::Scalar(100)); }
TEST(FeatureGuidance, ImprovesAnchorAndLeavesDistantPixelsUnchanged) {
  FeatureGuidanceStats stats;
  const auto input = Dense();
  const auto output =
      GuideDisparity(input, Color(), {{30, 30, 10, 1}}, {}, &stats);
  EXPECT_FLOAT_EQ(output.at<float>(30, 30), 9.f);
  EXPECT_FLOAT_EQ(output.at<float>(30, 40), 8.f);
  EXPECT_FLOAT_EQ(input.at<float>(30, 30), 8.f);
  EXPECT_EQ(stats.accepted, 1u);
  EXPECT_GT(stats.corrected, 1u);
}
TEST(FeatureGuidance, EmptyFeaturesPreserveDenseOutput) {
  FeatureGuidanceStats stats;
  const auto input = Dense();
  EXPECT_EQ(cv::norm(input, GuideDisparity(input, Color(), {}, {}, &stats),
                     cv::NORM_INF),
            0);
}
TEST(FeatureGuidance, RejectsOutliersLowConfidenceAndOutOfImageAnchors) {
  FeatureGuidanceStats stats;
  const auto output =
      GuideDisparity(Dense(), Color(),
                     {{30, 30, 30, 1},
                      {30, 30, 9, .1},
                      {-1, 0, 1, 1},
                      {2, 0, 8, 1},
                      {30, 30, 9, std::numeric_limits<double>::quiet_NaN()}},
                     {}, &stats);
  EXPECT_EQ(stats.accepted, 0u);
  EXPECT_EQ(stats.rejected, 5u);
  EXPECT_EQ(cv::norm(output, Dense(), cv::NORM_INF), 0);
}
TEST(FeatureGuidance, DisparityAndColorEdgesBlockPropagation) {
  auto input = Dense(), color = Color();
  input.colRange(32, 100).setTo(14);
  color.colRange(0, 29).setTo(255);
  FeatureGuidanceStats stats;
  const auto output =
      GuideDisparity(input, color, {{30, 30, 10, 1}}, {}, &stats);
  EXPECT_FLOAT_EQ(output.at<float>(30, 30), 9);
  EXPECT_FLOAT_EQ(output.at<float>(30, 32), 14);
  EXPECT_FLOAT_EQ(output.at<float>(30, 28), 8);
}
TEST(FeatureGuidance, ConflictingObservationsDoNotOverwriteEachOther) {
  FeatureGuidanceStats stats;
  const auto output = GuideDisparity(
      Dense(), Color(), {{30, 30, 8, 1}, {30, 30, 10, 1}}, {}, &stats);
  EXPECT_EQ(stats.accepted, 0u);
  EXPECT_EQ(cv::norm(output, Dense(), cv::NORM_INF), 0);
}
TEST(FeatureGuidance, FillingRequiresOptInAndOnlyFillsObservedPixel) {
  auto input = Dense();
  input.at<float>(30, 30) = input.at<float>(30, 31) =
      std::numeric_limits<float>::quiet_NaN();
  FeatureGuidanceStats stats;
  FeatureGuidanceParameters parameters;
  auto output =
      GuideDisparity(input, Color(), {{30, 30, 9, 1}}, parameters, &stats);
  EXPECT_TRUE(std::isnan(output.at<float>(30, 30)));
  parameters.fill_invalid = true;
  output = GuideDisparity(input, Color(), {{30, 30, 9, 1}}, parameters, &stats);
  EXPECT_FLOAT_EQ(output.at<float>(30, 30), 9);
  EXPECT_TRUE(std::isnan(output.at<float>(30, 31)));
  EXPECT_EQ(stats.filled, 1u);
}
TEST(FeatureGuidance, CorrectionMagnitudeIsBoundedAndParametersValidated) {
  FeatureGuidanceStats stats;
  FeatureGuidanceParameters parameters;
  parameters.max_correction = .25;
  const auto output =
      GuideDisparity(Dense(), Color(), {{30, 30, 10, 1}}, parameters, &stats);
  EXPECT_FLOAT_EQ(output.at<float>(30, 30), 8.125);
  parameters.strength = 2;
  EXPECT_THROW(GuideDisparity(Dense(), Color(), {}, parameters, &stats),
               std::invalid_argument);
}
TEST(FeatureInput, ExplicitDepthChannelsDoNotInferDepthFromNormalizedZ) {
  sensor_msgs::msg::PointCloud message;
  message.header.frame_id = "left";
  message.header.stamp.sec = 2;
  geometry_msgs::msg::Point32 point;
  point.x = .1;
  point.y = .2;
  point.z = 1;
  message.points.push_back(point);
  const auto features = ReadFeatures(message, {}, 10);
  ASSERT_EQ(features.observations.size(), 1u);
  EXPECT_TRUE(std::isnan(features.observations[0].depth));
  EXPECT_EQ(features.stamp_ns, 2000000000LL);
  sensor_msgs::msg::ChannelFloat32 depth;
  depth.name = "depth";
  depth.values = {2};
  message.channels.push_back(depth);
  EXPECT_EQ(ReadFeatures(message, {}, 10).observations[0].depth, 2);
  message.channels[0].values.clear();
  EXPECT_THROW(ReadFeatures(message, {}, 10), std::invalid_argument);
  EXPECT_THROW(ReadFeatures(message, {}, 0), std::invalid_argument);
}
TEST(FeatureInput, PointCloud2ChecksLayoutAndReadsExplicitFields) {
  sensor_msgs::msg::PointCloud2 message;
  message.header.frame_id = "left";
  sensor_msgs::PointCloud2Modifier modifier(message);
  using Field = sensor_msgs::msg::PointField;
  modifier.setPointCloud2Fields(3, "u", 1, Field::FLOAT32, "v", 1,
                                Field::FLOAT32, "depth", 1, Field::FLOAT32);
  modifier.resize(1);
  sensor_msgs::PointCloud2Iterator<float> u(message, "u"), v(message, "v"),
      d(message, "depth");
  *u = 30;
  *v = 40;
  *d = 2;
  const auto observation = ReadFeatures(message, {}, 10).observations[0];
  EXPECT_EQ(observation.u, 30);
  EXPECT_EQ(observation.depth, 2);
  EXPECT_TRUE(std::isnan(observation.point.z()));
  message.data.pop_back();
  EXPECT_THROW(ReadFeatures(message, {}, 10), std::invalid_argument);
}
TEST(FeatureGeometry, PinholeAndFisheyeUseMetricOpticalDepth) {
  for (const auto& model : {"radtan", "equidistant"}) {
    CameraCalibration camera{cv::Size(320, 240),
                             cv::Matx33d(200, 0, 160, 0, 200, 120, 0, 0, 1),
                             cv::Mat::zeros(4, 1, CV_64F), model};
    auto baseline = Eigen::Isometry3d::Identity();
    baseline.translation().x() = -.1;
    const StereoRectifier rectifier(camera, camera, baseline,
                                    Eigen::Isometry3d::Identity(), 0);
    const auto point = rectifier.UnprojectLeftPixel(160, 120, 2);
    EXPECT_NEAR(point.x(), 0, 1e-8);
    EXPECT_NEAR(point.y(), 0, 1e-8);
    EXPECT_NEAR(point.z(), 2, 1e-8);
    const double u =
        std::string(model) == "equidistant" ? 160 + 200 * std::atan(0.5) : 260;
    const auto off_axis = rectifier.UnprojectLeftPixel(u, 120, 2);
    EXPECT_NEAR(off_axis.x(), 1, 1e-6);
    EXPECT_NEAR(off_axis.z(), 2, 1e-6);
    EXPECT_NEAR(rectifier.body_from_left_rect().translation().norm(), 0, 1e-8);
  }
}
}  // namespace
}  // namespace stereo_recon
