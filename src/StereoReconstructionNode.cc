#include <algorithm>
#include <atomic>
#include <chrono>
#include <cinttypes>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <exception>
#include <filesystem>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "Eigen/Geometry"
#include "FeatureGuidance.h"
#include "FeatureInput.h"
#include "RawCloudWriter.h"
#include "Reconstruction.h"
#include "StereoMatch.h"
#include "SurfaceMesh.h"
#include "TexturedMesh.h"
#include "TsdfMap.h"
#include "cv_bridge/cv_bridge.h"
#include "geometry_msgs/msg/pose_stamped.hpp"
#include "geometry_msgs/msg/transform_stamped.hpp"
#include "message_filters/subscriber.h"
#include "message_filters/sync_policies/exact_time.h"
#include "message_filters/synchronizer.h"
#include "nav_msgs/msg/odometry.hpp"
#include "opencv2/core.hpp"
#include "rclcpp/rclcpp.hpp"
#include "sensor_msgs/msg/camera_info.hpp"
#include "sensor_msgs/msg/point_field.hpp"
#include "sensor_msgs/point_cloud2_iterator.hpp"
#include "std_msgs/msg/bool.hpp"
#include "std_msgs/msg/header.hpp"
#include "std_msgs/msg/string.hpp"
#include "std_srvs/srv/trigger.hpp"
#include "tf2_ros/static_transform_broadcaster.h"
#include "visualization_msgs/msg/marker.hpp"

namespace stereo_recon {
using Image = sensor_msgs::msg::Image;
using Odometry = nav_msgs::msg::Odometry;
using Trigger = std_srvs::srv::Trigger;
using SyncPolicy = message_filters::sync_policies::ExactTime<Image, Image>;

class StereoReconstructionNode final : public rclcpp::Node {
 public:
  StereoReconstructionNode() : Node("stereo_reconstruction") {
    // 初始化顺序：先确定标定和几何约定，再创建后端与 ROS 接口，最后启动线程。
    LoadParameters();
    CreateRectifier();
    CreateMatcher();
    LoadFeatures();
    CreateRosInterfaces();
    try {
      worker_ = std::thread(&StereoReconstructionNode::RunWorker, this);
    } catch (...) {
      Stop();
      throw;
    }
    RCLCPP_INFO(get_logger(),
                "Stereo reconstruction: %s, %dx%d, pose %s <- %s, exact stereo "
                "sync, fusion=%s",
                matcher_->name().c_str(), rectifier_->size().width,
                rectifier_->size().height, fixed_frame_.c_str(),
                body_frame_.c_str(), fusion_method_.c_str());
    if (raw_cloud_) {
      RCLCPP_INFO(get_logger(),
                  "World cloud export: all processed frames, voxel=%.3f m "
                  "(0=all), frame=%s, file=%s",
                  raw_cloud_->voxel_size(), fixed_frame_.c_str(),
                  raw_cloud_->path().c_str());
    }
  }

  ~StereoReconstructionNode() override { Stop(); }
  void Stop() {
    {
      std::lock_guard<std::mutex> lock(state_mutex_);
      stopping_ = true;
    }
    condition_.notify_all();
    if (worker_.joinable()) {
      worker_.join();
      RCLCPP_INFO(get_logger(),
                  "Reconstruction stopped: processed=%" PRIu64
                  " keyframes=%" PRIu64 " queue_drops=%" PRIu64
                  " missing_pose=%" PRIu64,
                  processed_.load(), fused_.load(), dropped_.load(),
                  missing_pose_.load());
      RCLCPP_INFO(get_logger(),
                  "Stereo pairs skipped during initialization=%" PRIu64,
                  initialization_skipped_.load());
    }
    {
      std::lock_guard<std::mutex> lock(raw_cloud_mutex_);
      if (raw_cloud_ && raw_cloud_->frames() > 0) {
        RCLCPP_INFO(get_logger(),
                    "Raw world cloud: %" PRIu64 " points, %" PRIu64
                    " frames, %s",
                    raw_cloud_->points(), raw_cloud_->frames(),
                    raw_cloud_->path().c_str());
      }
    }
  }

 private:
  struct Job {
    Image::ConstSharedPtr left, right;
    uint64_t generation;
  };

  void LoadFeatures() {
    features_enabled_ = declare_parameter<bool>("features.enabled", false);
    feature_topic_ =
        declare_parameter<std::string>("input.feature_topic", "/vio/features");
    feature_type_ =
        declare_parameter<std::string>("features.message_type", "point_cloud");
    feature_mode_ =
        declare_parameter<std::string>("features.mode", "rectified_uv_depth");
    feature_frame_ =
        declare_parameter<std::string>("features.frame_id", left_frame_);
    feature_required_ = declare_parameter<bool>("features.required", false);
    feature_wait_ = declare_parameter<double>("features.wait_sec", 0.02);
    const double tolerance =
        declare_parameter<double>("features.tolerance_sec", 0.001);
    if (!std::isfinite(feature_wait_) || feature_wait_ < 0 ||
        feature_wait_ > 10 || !std::isfinite(tolerance) || tolerance < 0 ||
        tolerance > 1)
      throw std::invalid_argument("Invalid feature timing");
    feature_tolerance_ = static_cast<int64_t>(tolerance * 1e9);
    feature_capacity_ = DeclarePositiveInt("features.cache_size", 100);
    feature_max_points_ = DeclarePositiveInt("features.max_points", 5000);
    guidance_.radius = declare_parameter<int>("features.radius", 3);
    guidance_.strength = declare_parameter<double>("features.strength", 0.5);
    guidance_.min_confidence =
        declare_parameter<double>("features.min_confidence", 0.8);
    guidance_.max_residual =
        declare_parameter<double>("features.max_residual", 3.0);
    guidance_.max_correction =
        declare_parameter<double>("features.max_correction", 2.0);
    guidance_.edge_threshold =
        declare_parameter<double>("features.edge_threshold", 1.0);
    guidance_.color_sigma =
        declare_parameter<double>("features.color_sigma", 20.0);
    guidance_.fill_invalid =
        declare_parameter<bool>("features.fill_invalid", false);
    feature_channels_.u =
        declare_parameter<std::string>("features.channels.u", "u");
    feature_channels_.v =
        declare_parameter<std::string>("features.channels.v", "v");
    feature_channels_.depth =
        declare_parameter<std::string>("features.channels.depth", "depth");
    feature_channels_.disparity = declare_parameter<std::string>(
        "features.channels.disparity", "disparity");
    feature_channels_.confidence = declare_parameter<std::string>(
        "features.channels.confidence", "confidence");
    FeatureGuidanceStats stats;
    GuideDisparity(cv::Mat(1, 1, CV_32F, cv::Scalar(1)),
                   cv::Mat(1, 1, CV_8U, cv::Scalar(0)), {}, guidance_, &stats);
    if (features_enabled_ &&
        (feature_topic_.empty() || feature_frame_.empty() ||
         (feature_type_ != "point_cloud" && feature_type_ != "point_cloud2")))
      throw std::invalid_argument(
          "Invalid features.topic/frame_id/message_type");
    const std::vector<std::string> modes = {"rectified_uv_depth",
                                            "rectified_uv_disparity",
                                            "raw_uv_depth",
                                            "left_camera_points",
                                            "world_points",
                                            "imu_points",
                                            "uv_only"};
    if (std::find(modes.begin(), modes.end(), feature_mode_) == modes.end())
      throw std::invalid_argument("Unsupported features.mode");
    if (features_enabled_ && feature_mode_ == "world_points" &&
        feature_frame_ != fixed_frame_)
      throw std::invalid_argument(
          "world_points features.frame_id must equal frames.world");
    if (features_enabled_ && feature_mode_ == "imu_points" &&
        feature_frame_ != body_frame_)
      throw std::invalid_argument(
          "imu_points features.frame_id must equal frames.imu");
  }

  void CacheFeatures(FeatureFrame frame) {
    if (frame.frame_id != feature_frame_) {
      RCLCPP_WARN_THROTTLE(get_logger(), diagnostic_clock_, 5000,
                           "Rejecting feature frame '%s'; expected '%s'",
                           frame.frame_id.c_str(), feature_frame_.c_str());
      return;
    }
    std::lock_guard<std::mutex> lock(state_mutex_);
    if (!input_ready_) return;
    feature_cache_[frame.stamp_ns] =
        std::make_shared<const FeatureFrame>(std::move(frame));
    while (feature_cache_.size() > feature_capacity_)
      feature_cache_.erase(feature_cache_.begin());
    condition_.notify_all();
  }

  std::shared_ptr<const FeatureFrame> WaitForFeatures(const Job& job) {
    if (!features_enabled_) return {};
    const int64_t stamp = rclcpp::Time(job.left->header.stamp).nanoseconds();
    std::shared_ptr<const FeatureFrame> frame;
    std::unique_lock<std::mutex> lock(state_mutex_);
    condition_.wait_for(
        lock, std::chrono::duration<double>(feature_wait_), [&] {
          auto next = feature_cache_.lower_bound(stamp), best = next;
          if (next != feature_cache_.begin()) {
            const auto prev = std::prev(next);
            if (best == feature_cache_.end() ||
                stamp - prev->first <= best->first - stamp)
              best = prev;
          }
          if (best != feature_cache_.end() &&
              std::abs(best->first - stamp) <= feature_tolerance_)
            frame = best->second;
          return stopping_ || job.generation != generation_ ||
                 static_cast<bool>(frame);
        });
    return frame;
  }

  std::vector<DisparityAnchor> MakeAnchors(
      const FeatureFrame& frame,
      const Eigen::Isometry3d* world_from_imu) const {
    std::vector<DisparityAnchor> anchors;
    const auto& p = rectifier_->left_projection();
    const auto& right = rectifier_->right_projection();
    const double bf = -right(0, 3);
    for (const auto& observation : frame.observations) {
      Eigen::Vector3d point;
      double u = observation.u, v = observation.v, d = observation.disparity;
      if (feature_mode_ == "uv_only") continue;
      if (feature_mode_ == "rectified_uv_disparity") {
        if (!std::isfinite(d) || d <= 0) continue;
        point = Eigen::Vector3d((u - p(0, 2)) * bf / d / p(0, 0),
                                (v - p(1, 2)) * bf / d / p(1, 1), bf / d);
      } else if (feature_mode_ == "rectified_uv_depth") {
        point = Eigen::Vector3d((u - p(0, 2)) * observation.depth / p(0, 0),
                                (v - p(1, 2)) * observation.depth / p(1, 1),
                                observation.depth);
      } else if (feature_mode_ == "raw_uv_depth") {
        if (!std::isfinite(u) || !std::isfinite(v) ||
            !std::isfinite(observation.depth) || observation.depth <= 0)
          continue;
        point = rectifier_->UnprojectLeftPixel(u, v, observation.depth);
      } else if (feature_mode_ == "left_camera_points") {
        point = rectifier_->RectifyLeftPoint(observation.point);
      } else if (feature_mode_ == "imu_points") {
        point = rectifier_->body_from_left_rect().inverse() * observation.point;
      } else {
        if (!world_from_imu) continue;
        point =
            (*world_from_imu * rectifier_->body_from_left_rect()).inverse() *
            observation.point;
      }
      if (!point.allFinite() || point.z() < min_depth_ ||
          point.z() > max_depth_)
        continue;
      u = p(0, 0) * point.x() / point.z() + p(0, 2);
      v = p(1, 1) * point.y() / point.z() + p(1, 2);
      d = bf / point.z();
      if (u < 0 || v < 0 || u > rectifier_->size().width - 1 ||
          v > rectifier_->size().height - 1 || u - d < 0 ||
          u - d > rectifier_->size().width - 1)
        continue;
      const int x = cvRound(u), y = cvRound(v);
      if (!rectifier_->left_mask().at<uint8_t>(y, x) ||
          !rectifier_->right_mask().at<uint8_t>(
              y, static_cast<int>(std::floor(u - d))) ||
          !rectifier_->right_mask().at<uint8_t>(
              y, static_cast<int>(std::ceil(u - d))))
        continue;
      anchors.push_back({u, v, d, observation.confidence});
    }
    return anchors;
  }

  int DeclarePositiveInt(const std::string& name, int default_value) {
    const int value = declare_parameter<int>(name, default_value);
    if (value <= 0) {
      throw std::invalid_argument(name + " must be positive");
    }
    return value;
  }

  // 配置只在启动时读取；地图保存路径除外，它可由服务调用时动态读取。
  void LoadParameters() {
    publish_clouds_ = declare_parameter<bool>("output.publish_clouds", false);
    publish_mesh_ = declare_parameter<bool>("output.publish_mesh", true);
    mesh_publish_period_ =
        declare_parameter<double>("output.mesh_publish_period_sec", 2.0);
    if (!std::isfinite(mesh_publish_period_) || mesh_publish_period_ <= 0)
      throw std::invalid_argument(
          "output.mesh_publish_period_sec must be positive");
    declare_parameter<std::string>("output.mesh_path", "/tmp/stereo_mesh.ply");
    texture_enabled_ = declare_parameter<bool>("texture.enabled", true);
    texture_max_frames_ = DeclarePositiveInt("texture.max_keyframes", 64);
    texture_keep_snapshots_ =
        DeclarePositiveInt("texture.keep_live_snapshots", 4);
    texture_period_ =
        declare_parameter<double>("texture.publish_period_sec", 5.0);
    if (!std::isfinite(texture_period_) || texture_period_ <= 0)
      throw std::invalid_argument(
          "texture.publish_period_sec must be positive");
    texture_parameters_.min_view_cosine =
        declare_parameter<double>("texture.min_view_cosine", 0.3);
    texture_parameters_.depth_tolerance =
        declare_parameter<double>("texture.depth_tolerance", 0.05);
    texture_parameters_.relative_depth_tolerance =
        declare_parameter<double>("texture.relative_depth_tolerance", 0.01);
    texture_parameters_.image_border =
        declare_parameter<int>("texture.image_border", 2);
    TextureMesh({}, {},
                texture_parameters_);  // Validate even before the first frame.
    texture_directory_ = declare_parameter<std::string>("texture.directory",
                                                        "/tmp/stereo_textured");
    if (texture_directory_.empty())
      throw std::invalid_argument("texture.directory is empty");
    texture_session_ = std::to_string(
        std::chrono::steady_clock::now().time_since_epoch().count());
    publish_images_ = declare_parameter<bool>("output.publish_images", true);
    ready_topic_ = declare_parameter<std::string>("input.ready_topic", "");
    input_ready_ = ready_topic_.empty();
    fixed_frame_ = declare_parameter<std::string>("frames.world", "world");
    body_frame_ = declare_parameter<std::string>("frames.imu", "imu");
    pose_child_frame_ =
        declare_parameter<std::string>("input.pose_child_frame", body_frame_);
    if (pose_child_frame_.empty() || pose_child_frame_ == fixed_frame_)
      throw std::invalid_argument(
          "input.pose_child_frame must be a non-world frame");
    left_frame_ = declare_parameter<std::string>("frames.left_rectified",
                                                 "cam0_rect_optical_frame");
    right_frame_ = declare_parameter<std::string>("frames.right_rectified",
                                                  "cam1_rect_optical_frame");
    if (fixed_frame_.empty() || body_frame_.empty() || left_frame_.empty() ||
        right_frame_.empty() || fixed_frame_ == body_frame_ ||
        left_frame_ == right_frame_ || left_frame_ == body_frame_ ||
        right_frame_ == body_frame_ || left_frame_ == fixed_frame_ ||
        right_frame_ == fixed_frame_) {
      throw std::invalid_argument(
          "World, body and rectified camera frame names must be distinct and "
          "nonempty");
    }
    min_depth_ = declare_parameter<double>("depth.min", 0.3);
    max_depth_ = declare_parameter<double>("depth.max", 10.0);
    pixel_stride_ = DeclarePositiveInt("output.pixel_stride", 2);
    const double raw_voxel_size =
        declare_parameter<double>("output.cloud_voxel_size", 0.05);
    if (declare_parameter<bool>("output.export_cloud", false)) {
      raw_cloud_ = std::make_unique<RawCloudWriter>(
          declare_parameter<std::string>("output.cloud_path",
                                         "/tmp/stereo_raw_world.ply"),
          raw_voxel_size);
    } else {
      declare_parameter<std::string>("output.cloud_path",
                                     "/tmp/stereo_raw_world.ply");
    }
    queue_capacity_ = DeclarePositiveInt("input.max_pending_frames", 4);
    pose_buffer_ = std::make_unique<PoseBuffer>(
        DeclarePositiveInt("input.pose_cache_size", 400));
    const double tolerance =
        declare_parameter<double>("input.pose_tolerance_sec", 0.0);
    pose_wait_sec_ = declare_parameter<double>("input.pose_wait_sec", 0.3);
    map_publish_period_sec_ =
        declare_parameter<double>("output.map_publish_period_sec", 0.5);
    if (!std::isfinite(min_depth_) || !std::isfinite(max_depth_) ||
        min_depth_ <= 0 || max_depth_ <= min_depth_ ||
        !std::isfinite(tolerance) || tolerance < 0 || tolerance > 1 ||
        !std::isfinite(pose_wait_sec_) || pose_wait_sec_ < 0 ||
        !std::isfinite(map_publish_period_sec_) ||
        map_publish_period_sec_ <= 0) {
      throw std::invalid_argument(
          "Invalid depth limits, pose timing or map publish period");
    }
    pose_tolerance_ns_ = static_cast<int64_t>(tolerance * 1e9);
    const double voxel_size =
        declare_parameter<double>("tsdf.voxel_size", 0.05);
    const size_t max_voxels = DeclarePositiveInt("tsdf.max_voxels", 500000);
    fusion_method_ = "tsdf";
    TsdfParameters tsdf;
    tsdf.voxel_size = voxel_size;
    tsdf.max_voxels = max_voxels;
    tsdf.truncation_distance =
        declare_parameter<double>("tsdf.truncation_distance", 0.15);
    tsdf.max_weight =
        static_cast<float>(declare_parameter<double>("tsdf.max_weight", 100.0));
    tsdf.min_weight =
        static_cast<float>(declare_parameter<double>("tsdf.min_weight", 1.0));
    tsdf.integration_stride = DeclarePositiveInt("tsdf.integration_stride", 2);
    if (fusion_method_ == "tsdf") {
      tsdf_map_ = std::make_unique<TsdfMap>(tsdf);
    } else if (fusion_method_ == "voxel") {
      map_ = std::make_unique<VoxelMap>(voxel_size, max_voxels);
    } else {
      throw std::invalid_argument("fusion_method must be tsdf or voxel");
    }
    keyframes_ = std::make_unique<KeyframeSelector>(
        declare_parameter<double>("tsdf.keyframe_translation", 0.1),
        declare_parameter<double>("tsdf.keyframe_rotation_deg", 5.0) *
            std::acos(-1.0) / 180.0);
    declare_parameter<std::string>("output.map_path", "/tmp/stereo_map.pcd");
  }

  // t_a_b 表示把 B 坐标变换到
  // A。这里从相机/IMU/机体外参得到原左目到机体的变换。
  void CreateRectifier() {
    const auto left = ReadCamera("camera.left");
    const auto right = ReadCamera("camera.right");
    const auto imu_from_left = ReadTransform("extrinsics.T_imu_left");
    rectifier_ = std::make_unique<StereoRectifier>(
        left, right, ReadTransform("extrinsics.T_right_left"), imu_from_left,
        declare_parameter<double>("camera.rectification_alpha", 0.0));
    const auto reference =
        declare_parameter<std::string>("input.pose_reference", "imu");
    if (reference == "imu") {
      pose_to_imu_.setIdentity();
    } else if (reference == "left_camera") {
      pose_to_imu_ = imu_from_left.inverse();
    } else if (reference == "left_rectified_camera") {
      pose_to_imu_ = rectifier_->body_from_left_rect().inverse();
    } else if (reference == "custom") {
      pose_to_imu_ = ReadTransform("extrinsics.T_imu_pose").inverse();
    } else {
      throw std::invalid_argument(
          "input.pose_reference must be imu, left_camera, "
          "left_rectified_camera or custom");
    }
  }

  // 三种后端都遵守同一接口：原图分辨率、浮点像素视差、无效值 NaN。
  void CreateMatcher() {
    SgbmParameters p;
    p.min_disparity =
        declare_parameter<int>("stereo.sgbm.min_disparity", p.min_disparity);
    p.num_disparities = declare_parameter<int>("stereo.sgbm.num_disparities",
                                               p.num_disparities);
    p.block_size =
        declare_parameter<int>("stereo.sgbm.block_size", p.block_size);
    p.uniqueness_ratio = declare_parameter<int>("stereo.sgbm.uniqueness_ratio",
                                                p.uniqueness_ratio);
    p.speckle_window_size = declare_parameter<int>(
        "stereo.sgbm.speckle_window_size", p.speckle_window_size);
    p.speckle_range =
        declare_parameter<int>("stereo.sgbm.speckle_range", p.speckle_range);
    p.disp12_max_diff = declare_parameter<int>("stereo.sgbm.disp12_max_diff",
                                               p.disp12_max_diff);
    p.pre_filter_cap =
        declare_parameter<int>("stereo.sgbm.pre_filter_cap", p.pre_filter_cap);
    IgevParameters igev;
    igev.engine_path =
        declare_parameter<std::string>("stereo.igev.engine_path", "");
    igev.left_input_name = declare_parameter<std::string>(
        "stereo.igev.left_input_name", igev.left_input_name);
    igev.right_input_name = declare_parameter<std::string>(
        "stereo.igev.right_input_name", igev.right_input_name);
    igev.output_name = declare_parameter<std::string>("stereo.igev.output_name",
                                                      igev.output_name);
    igev.input_width =
        declare_parameter<int>("stereo.igev.input_width", igev.input_width);
    igev.input_height =
        declare_parameter<int>("stereo.igev.input_height", igev.input_height);
    igev.padding_multiple = declare_parameter<int>(
        "stereo.igev.padding_multiple", igev.padding_multiple);
    igev.padding_mode = declare_parameter<std::string>(
        "stereo.igev.padding_mode", igev.padding_mode);
    igev.device_id =
        declare_parameter<int>("stereo.igev.device_id", igev.device_id);
    S2m2Parameters s2m2;
    s2m2.engine_path =
        declare_parameter<std::string>("stereo.s2m2.engine_path", "");
    s2m2.left_input_name = declare_parameter<std::string>(
        "stereo.s2m2.left_input_name", s2m2.left_input_name);
    s2m2.right_input_name = declare_parameter<std::string>(
        "stereo.s2m2.right_input_name", s2m2.right_input_name);
    s2m2.output_name = declare_parameter<std::string>("stereo.s2m2.output_name",
                                                      s2m2.output_name);
    s2m2.visibility_output_name = declare_parameter<std::string>(
        "stereo.s2m2.visibility_output_name", s2m2.visibility_output_name);
    s2m2.confidence_output_name = declare_parameter<std::string>(
        "stereo.s2m2.confidence_output_name", s2m2.confidence_output_name);
    s2m2.input_width =
        declare_parameter<int>("stereo.s2m2.input_width", s2m2.input_width);
    s2m2.input_height =
        declare_parameter<int>("stereo.s2m2.input_height", s2m2.input_height);
    s2m2.device_id =
        declare_parameter<int>("stereo.s2m2.device_id", s2m2.device_id);
    s2m2.min_confidence = declare_parameter<double>(
        "stereo.s2m2.min_confidence", s2m2.min_confidence);
    s2m2.min_visibility = declare_parameter<double>(
        "stereo.s2m2.min_visibility", s2m2.min_visibility);
    matcher_ = CreateStereoMatch(
        declare_parameter<std::string>("stereo.backend", "sgbm"), p, igev,
        s2m2);
    matcher_->ValidateInputSize(rectifier_->size());
    // Bound OpenCV's CPU pool so dense stereo leaves CPU time for VIO.
    cv::setNumThreads(DeclarePositiveInt("stereo.opencv_threads", 2));
  }

  // 图像回调只排队；推理在独立线程完成，避免阻塞 IMU 和里程计回调。
  void CreateRosInterfaces() {
    if (!ready_topic_.empty()) {
      ready_sub_ = create_subscription<std_msgs::msg::Bool>(
          ready_topic_, rclcpp::QoS(1).reliable().transient_local(),
          [this](std_msgs::msg::Bool::ConstSharedPtr message) {
            std::lock_guard<std::mutex> lock(state_mutex_);
            if (input_ready_ && !message->data) ResetLocked();
            const bool changed = input_ready_ != message->data;
            input_ready_ = message->data;
            if (changed) {
              RCLCPP_INFO(get_logger(),
                          "Odometry initialization %s; stereo input %s",
                          input_ready_ ? "ready" : "pending",
                          input_ready_ ? "enabled" : "paused");
            }
          });
    }
    if (features_enabled_) {
      if (feature_type_ == "point_cloud") {
        feature_sub_ = create_subscription<sensor_msgs::msg::PointCloud>(
            feature_topic_, rclcpp::SensorDataQoS(),
            [this](sensor_msgs::msg::PointCloud::ConstSharedPtr message) {
              try {
                CacheFeatures(ReadFeatures(*message, feature_channels_,
                                           feature_max_points_));
              } catch (const std::exception& error) {
                RCLCPP_WARN_THROTTLE(get_logger(), diagnostic_clock_, 5000,
                                     "Invalid feature message: %s",
                                     error.what());
              }
            });
      } else {
        feature2_sub_ = create_subscription<sensor_msgs::msg::PointCloud2>(
            feature_topic_, rclcpp::SensorDataQoS(),
            [this](sensor_msgs::msg::PointCloud2::ConstSharedPtr message) {
              try {
                CacheFeatures(ReadFeatures(*message, feature_channels_,
                                           feature_max_points_));
              } catch (const std::exception& error) {
                RCLCPP_WARN_THROTTLE(get_logger(), diagnostic_clock_, 5000,
                                     "Invalid feature message: %s",
                                     error.what());
              }
            });
      }
    }
    status_pub_ = create_publisher<std_msgs::msg::String>(
        "stereo/status", rclcpp::QoS(1).reliable().transient_local());
    const auto image_qos = rclcpp::SensorDataQoS().keep_last(10);
    left_pub_ = create_publisher<Image>("stereo/left/image_rect", image_qos);
    right_pub_ = create_publisher<Image>("stereo/right/image_rect", image_qos);
    disparity_pub_ = create_publisher<Image>("stereo/disparity", image_qos);
    depth_pub_ = create_publisher<Image>("stereo/depth", image_qos);
    left_info_pub_ = create_publisher<sensor_msgs::msg::CameraInfo>(
        "stereo/left/camera_info", image_qos);
    right_info_pub_ = create_publisher<sensor_msgs::msg::CameraInfo>(
        "stereo/right/camera_info", image_qos);
    points_pub_ = create_publisher<sensor_msgs::msg::PointCloud2>(
        "stereo/points", image_qos);
    world_points_pub_ = create_publisher<sensor_msgs::msg::PointCloud2>(
        "stereo/points_world", image_qos);
    map_pub_ = create_publisher<sensor_msgs::msg::PointCloud2>(
        "stereo/map", rclcpp::QoS(1).reliable().transient_local());
    texture_pub_ = create_publisher<std_msgs::msg::String>(
        "stereo/textured_mesh", rclcpp::QoS(1).reliable().transient_local());
    mesh_pub_ = create_publisher<visualization_msgs::msg::Marker>(
        "stereo/mesh", rclcpp::QoS(1).reliable().transient_local());
    static_tf_ = std::make_unique<tf2_ros::StaticTransformBroadcaster>(this);
    static_tf_->sendTransform(std::vector<geometry_msgs::msg::TransformStamped>{
        MakeCameraTransform(left_frame_,
                            pose_to_imu_ * rectifier_->body_from_left_rect()),
        MakeCameraTransform(
            right_frame_, pose_to_imu_ * rectifier_->body_from_right_rect())});
    left_sub_.subscribe(
        this,
        declare_parameter<std::string>("input.left_topic", "/cam0/image_raw"),
        image_qos.get_rmw_qos_profile());
    right_sub_.subscribe(
        this,
        declare_parameter<std::string>("input.right_topic", "/cam1/image_raw"),
        image_qos.get_rmw_qos_profile());
    synchronizer_ = std::make_unique<message_filters::Synchronizer<SyncPolicy>>(
        SyncPolicy(DeclarePositiveInt("input.stereo_queue_size", 20)),
        left_sub_, right_sub_);
    synchronizer_->registerCallback(
        std::bind(&StereoReconstructionNode::OnStereo, this,
                  std::placeholders::_1, std::placeholders::_2));
    odom_sub_ = create_subscription<Odometry>(
        declare_parameter<std::string>("input.pose_topic", "/vio/odometry"),
        rclcpp::QoS(200).best_effort(),
        std::bind(&StereoReconstructionNode::OnOdometry, this,
                  std::placeholders::_1));
    service_group_ =
        create_callback_group(rclcpp::CallbackGroupType::MutuallyExclusive);
    clear_service_ = create_service<Trigger>(
        "stereo/clear_map",
        [this](const std::shared_ptr<Trigger::Request>,
               std::shared_ptr<Trigger::Response> response) {
          std::lock_guard<std::mutex> lock(state_mutex_);
          ResetLocked();
          response->success = true;
          response->message =
              "Cleared map, keyframes, pose cache and pending frames";
        },
        rmw_qos_profile_services_default, service_group_);
    save_service_ = create_service<Trigger>(
        "stereo/save_map",
        [this](const std::shared_ptr<Trigger::Request>,
               std::shared_ptr<Trigger::Response> response) {
          std::vector<ColorPoint> points;
          {
            std::lock_guard<std::mutex> lock(map_mutex_);
            points = MapPointsLocked();
          }
          if (points.empty()) {
            response->success = false;
            response->message = "Map is empty; no file was written";
            return;
          }
          try {
            const auto path = get_parameter("output.map_path").as_string();
            SavePointCloud(path, points);
            response->success = true;
            response->message =
                "Saved " + std::to_string(points.size()) + " points to " + path;
          } catch (const std::exception& error) {
            response->success = false;
            response->message = error.what();
          }
        },
        rmw_qos_profile_services_default, service_group_);
    raw_cloud_service_ = create_service<Trigger>(
        "stereo/save_raw_cloud",
        [this](const std::shared_ptr<Trigger::Request>,
               std::shared_ptr<Trigger::Response> response) {
          std::lock_guard<std::mutex> lock(raw_cloud_mutex_);
          if (!raw_cloud_ || raw_cloud_->points() == 0) {
            response->success = false;
            response->message =
                "Raw export disabled or empty; enable raw_cloud_export at "
                "startup";
            return;
          }
          try {
            raw_cloud_->Flush();
            response->success = true;
            response->message =
                "Saved " + std::to_string(raw_cloud_->points()) +
                " unfused world points from " +
                std::to_string(raw_cloud_->frames()) + " processed frames to " +
                raw_cloud_->path() + " (frame=" + fixed_frame_ +
                ", voxel_m=" + std::to_string(raw_cloud_->voxel_size()) + ")";
          } catch (const std::exception& error) {
            response->success = false;
            response->message = error.what();
          }
        },
        rmw_qos_profile_services_default, service_group_);
    mesh_service_ = create_service<Trigger>(
        "stereo/save_mesh",
        [this](const std::shared_ptr<Trigger::Request>,
               std::shared_ptr<Trigger::Response> response) {
          try {
            const auto snapshot = GetMeshSnapshot();
            const auto& mesh = snapshot.mesh;
            if (mesh->triangles.empty()) {
              response->success = false;
              response->message =
                  "No observed TSDF triangles; no file was written";
              return;
            }
            const auto path = get_parameter("output.mesh_path").as_string();
            SaveSurfaceMesh(path, *mesh);
            response->success = true;
            response->message =
                "Saved " + std::to_string(mesh->vertices.size()) +
                " vertices, " + std::to_string(mesh->triangles.size()) +
                " triangles to " + path;
          } catch (const std::exception& error) {
            response->success = false;
            response->message = error.what();
          }
        },
        rmw_qos_profile_services_default, service_group_);
    texture_service_ = create_service<Trigger>(
        "stereo/save_textured_mesh",
        [this](const std::shared_ptr<Trigger::Request>,
               std::shared_ptr<Trigger::Response> response) {
          try {
            if (!texture_enabled_)
              throw std::runtime_error(
                  "Enable texture.enabled before reconstruction");
            const auto snapshot = GetMeshSnapshot();
            if (snapshot.mesh->triangles.empty())
              throw std::runtime_error("TSDF mesh is empty");
            if (snapshot.texture_frames.empty())
              throw std::runtime_error("No retained texture keyframes");
            const auto textured = TextureMesh(
                *snapshot.mesh, snapshot.texture_frames, texture_parameters_);
            const auto directory =
                std::filesystem::path(texture_directory_) / texture_session_ /
                ("export_" +
                 std::to_string(texture_export_counter_.fetch_add(1)));
            const auto manifest =
                SaveTexturedMesh(directory.string(), textured);
            response->success = true;
            response->message = "Saved " +
                                std::to_string(textured.textured_faces) + "/" +
                                std::to_string(textured.faces.size()) +
                                " textured triangles; " + manifest;
          } catch (const std::exception& error) {
            response->success = false;
            response->message = error.what();
          }
        },
        rmw_qos_profile_services_default, service_group_);
    texture_group_ =
        create_callback_group(rclcpp::CallbackGroupType::MutuallyExclusive);
    texture_timer_ = create_wall_timer(
        std::chrono::duration<double>(texture_period_),
        std::bind(&StereoReconstructionNode::PublishTexturedMesh, this),
        texture_group_);
    mesh_group_ =
        create_callback_group(rclcpp::CallbackGroupType::MutuallyExclusive);
    mesh_timer_ = create_wall_timer(
        std::chrono::duration<double>(mesh_publish_period_),
        std::bind(&StereoReconstructionNode::PublishMesh, this), mesh_group_);
    map_stamp_ = now();
    map_timer_ = create_wall_timer(
        std::chrono::duration<double>(map_publish_period_sec_),
        std::bind(&StereoReconstructionNode::PublishMap, this));
  }

  CameraCalibration ReadCamera(const std::string& prefix) {
    const auto resolution = declare_parameter<std::vector<int64_t>>(
        prefix + ".resolution", std::vector<int64_t>{});
    const auto k = declare_parameter<std::vector<double>>(
        prefix + ".intrinsics", std::vector<double>{});
    const auto d = declare_parameter<std::vector<double>>(
        prefix + ".distortion_coeffs", std::vector<double>{});
    if (resolution.size() != 2 || k.size() != 4 ||
        (d.size() != 4 && d.size() != 5 && d.size() != 8) ||
        resolution[0] <= 0 || resolution[1] <= 0 || resolution[0] > 20000 ||
        resolution[1] > 20000) {
      throw std::invalid_argument("Missing or invalid calibration for " +
                                  prefix);
    }
    const auto model =
        declare_parameter<std::string>(prefix + ".model", "pinhole");
    const auto distortion =
        declare_parameter<std::string>(prefix + ".distortion_model", "radtan");
    if ((model == "fisheye" &&
         (distortion != "equidistant" || d.size() != 4)) ||
        (model == "pinhole" && distortion != "radtan" &&
         distortion != "plumb_bob") ||
        (model != "pinhole" && model != "fisheye")) {
      throw std::invalid_argument(
          "Camera model and distortion model disagree: " + prefix);
    }
    return {cv::Size(static_cast<int>(resolution[0]),
                     static_cast<int>(resolution[1])),
            cv::Matx33d(k[0], 0, k[2], 0, k[1], k[3], 0, 0, 1),
            cv::Mat(d).clone(), distortion};
  }

  Eigen::Isometry3d ReadTransform(const std::string& name) {
    return TransformFromRowMajor(
        declare_parameter<std::vector<double>>(name, std::vector<double>{}));
  }

  geometry_msgs::msg::TransformStamped MakeCameraTransform(
      const std::string& frame, const Eigen::Isometry3d& transform) {
    geometry_msgs::msg::TransformStamped message;
    message.header.stamp = now();
    message.header.frame_id = pose_child_frame_;
    message.child_frame_id = frame;
    message.transform.translation.x = transform.translation().x();
    message.transform.translation.y = transform.translation().y();
    message.transform.translation.z = transform.translation().z();
    const Eigen::Quaterniond q(transform.linear());
    message.transform.rotation.x = q.x();
    message.transform.rotation.y = q.y();
    message.transform.rotation.z = q.z();
    message.transform.rotation.w = q.w();
    return message;
  }

  // 调用者必须持有 state_mutex_；统一锁顺序为 state→map，反向获取会死锁。
  // generation 让正在 GPU 上计算的旧任务失效，清空后不会把旧结果写回地图。
  void ResetLocked() {
    ++generation_;
    {
      std::lock_guard<std::mutex> lock(raw_cloud_mutex_);
      if (raw_cloud_) raw_cloud_->Clear();
    }
    jobs_.clear();
    pose_buffer_->Clear();
    feature_cache_.clear();
    last_image_stamp_.reset();
    last_pose_stamp_.reset();
    {
      std::lock_guard<std::mutex> lock(map_mutex_);
      if (tsdf_map_)
        tsdf_map_->Clear();
      else if (map_)
        map_->Clear();
      keyframes_->Clear();
      map_stamp_ = now();
      map_dirty_ = true;
      mesh_dirty_ = mesh_publish_dirty_ = true;
      ++mesh_revision_;
      cached_mesh_.reset();
      texture_frames_.clear();
      last_texture_revision_ = std::numeric_limits<uint64_t>::max();
      std_msgs::msg::String clear_texture;
      texture_pub_->publish(clear_texture);
      visualization_msgs::msg::Marker clear;
      clear.header.frame_id = fixed_frame_;
      clear.ns = "tsdf_surface";
      clear.id = 0;
      clear.action = visualization_msgs::msg::Marker::DELETE;
      mesh_pub_->publish(clear);
    }
    condition_.notify_all();
  }

  void OnStereo(const Image::ConstSharedPtr& left,
                const Image::ConstSharedPtr& right) {
    const int64_t stamp = rclcpp::Time(left->header.stamp).nanoseconds();
    std::lock_guard<std::mutex> lock(state_mutex_);
    if (!input_ready_) {
      ++initialization_skipped_;
      return;
    }
    if (last_image_stamp_ && stamp < *last_image_stamp_) {
      ResetLocked();
      RCLCPP_WARN(get_logger(),
                  "Image time moved backwards; reconstruction state cleared");
    }
    last_image_stamp_ = stamp;
    // 推理落后时丢弃最旧任务，保留新图像；队列有界，避免延迟持续增长。
    while (jobs_.size() >= queue_capacity_) {
      jobs_.pop_front();
      ++dropped_;
    }
    jobs_.push_back({left, right, generation_.load()});
    condition_.notify_all();
  }

  void OnOdometry(const Odometry::ConstSharedPtr message) {
    if (message->header.frame_id != fixed_frame_ ||
        message->child_frame_id != pose_child_frame_) {
      RCLCPP_WARN_THROTTLE(
          get_logger(), *get_clock(), 5000,
          "Rejecting odometry frames %s <- %s; expected %s <- %s",
          message->header.frame_id.c_str(), message->child_frame_id.c_str(),
          fixed_frame_.c_str(), pose_child_frame_.c_str());
      return;
    }
    const auto& p = message->pose.pose;
    Eigen::Quaterniond q(p.orientation.w, p.orientation.x, p.orientation.y,
                         p.orientation.z);
    const Eigen::Vector3d position(p.position.x, p.position.y, p.position.z);
    if (!position.allFinite() || !q.coeffs().allFinite() || q.norm() < 1e-6) {
      return;
    }
    Eigen::Isometry3d pose = Eigen::Isometry3d::Identity();
    pose.linear() = q.normalized().toRotationMatrix();
    pose.translation() = position;
    pose = pose * pose_to_imu_;
    {
      std::lock_guard<std::mutex> lock(state_mutex_);
      const int64_t stamp = rclcpp::Time(message->header.stamp).nanoseconds();
      if (last_pose_stamp_ && stamp < *last_pose_stamp_) ResetLocked();
      last_pose_stamp_ = stamp;
      pose_buffer_->Add(stamp, pose);
    }
    condition_.notify_all();
  }

  cv::Mat DecodeImage(const Image::ConstSharedPtr& message) {
    if (message->encoding == "mono8") {
      return cv_bridge::toCvShare(message, "mono8")->image;
    }
    if (message->encoding == "bgr8" || message->encoding == "rgb8" ||
        message->encoding == "bgra8" || message->encoding == "rgba8") {
      return cv_bridge::toCvCopy(message, "bgr8")->image;
    }
    throw std::invalid_argument(
        "Supported input encodings: mono8, bgr8, rgb8, bgra8, rgba8");
  }

  void PublishImage(const rclcpp::Publisher<Image>::SharedPtr& publisher,
                    const std_msgs::msg::Header& header, const cv::Mat& image,
                    const std::string& encoding) {
    if (publisher->get_subscription_count() > 0) {
      publisher->publish(
          *cv_bridge::CvImage(header, encoding, image).toImageMsg());
    }
  }

  sensor_msgs::msg::CameraInfo MakeCameraInfo(
      const std_msgs::msg::Header& header, const cv::Matx34d& projection) {
    sensor_msgs::msg::CameraInfo info;
    info.header = header;
    info.width = rectifier_->size().width;
    info.height = rectifier_->size().height;
    info.distortion_model = "plumb_bob";
    info.d.assign(5, 0.0);
    info.r = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    for (int row = 0; row < 3; ++row) {
      for (int col = 0; col < 3; ++col) {
        info.k[row * 3 + col] = projection(row, col);
      }
      for (int col = 0; col < 4; ++col) {
        info.p[row * 4 + col] = projection(row, col);
      }
    }
    return info;
  }

  sensor_msgs::msg::PointCloud2 MakePointCloud(
      const std::vector<ColorPoint>& points,
      const std_msgs::msg::Header& header) {
    sensor_msgs::msg::PointCloud2 message;
    message.header = header;
    message.is_dense = true;
    sensor_msgs::PointCloud2Modifier modifier(message);
    // Explicit fields avoid the 32-byte alignment padding introduced by
    // setPointCloud2FieldsByString. Standard XYZ/RGB stays intact at 16 bytes
    // per point, reducing fragmentation for dense best-effort DDS clouds.
    using Field = sensor_msgs::msg::PointField;
    modifier.setPointCloud2Fields(4, "x", 1, Field::FLOAT32, "y", 1,
                                  Field::FLOAT32, "z", 1, Field::FLOAT32, "rgb",
                                  1, Field::FLOAT32);
    modifier.resize(points.size());
    sensor_msgs::PointCloud2Iterator<float> x(message, "x"), y(message, "y"),
        z(message, "z");
    sensor_msgs::PointCloud2Iterator<uint8_t> r(message, "r"), g(message, "g"),
        b(message, "b");
    for (const auto& point : points) {
      *x = point.position.x();
      *y = point.position.y();
      *z = point.position.z();
      *r = point.r;
      *g = point.g;
      *b = point.b;
      ++x;
      ++y;
      ++z;
      ++r;
      ++g;
      ++b;
    }
    return message;
  }

  std::optional<Eigen::Isometry3d> WaitForPose(const Job& job) {
    std::optional<Eigen::Isometry3d> pose;
    std::unique_lock<std::mutex> lock(state_mutex_);
    const int64_t stamp = rclcpp::Time(job.left->header.stamp).nanoseconds();
    condition_.wait_for(
        lock, std::chrono::duration<double>(pose_wait_sec_), [&] {
          pose = pose_buffer_->Find(stamp, pose_tolerance_ns_);
          return stopping_ || job.generation != generation_ || pose.has_value();
        });
    return pose;
  }

  void RunWorker() {
    for (;;) {
      Job job;
      {
        std::unique_lock<std::mutex> lock(state_mutex_);
        condition_.wait(lock, [this] { return stopping_ || !jobs_.empty(); });
        if (stopping_) {
          return;
        }
        job = jobs_.front();
        jobs_.pop_front();
      }
      try {
        ProcessFrame(job);
      } catch (const std::exception& error) {
        if (rclcpp::ok()) {
          RCLCPP_ERROR_THROTTLE(get_logger(), *get_clock(), 2000,
                                "Skipping stereo pair: %s", error.what());
        }
      }
    }
  }

  // 单帧主流程。所有耗时计算都在工作线程，只有队列/位姿和地图读写时加锁。
  void ProcessFrame(const Job& job) {
    const auto start = std::chrono::steady_clock::now();
    double fusion_ms = 0.0;
    // Select candidates before expensive depth inference. The timestamp still
    // refers to image acquisition, never to GPU completion or wall-clock time.
    const auto pose = WaitForPose(job);
    if (stopping_ || job.generation != generation_ || !rclcpp::ok()) return;

    // 阶段 1：解码与校正。校正保持标定分辨率，并改变相机坐标轴方向。
    cv::Mat left, right;
    rectifier_->Rectify(DecodeImage(job.left), DecodeImage(job.right), left,
                        right);
    // 阶段 2：输出统一的浮点像素视差；SGBM 的 /16 和模型补边都在后端处理。
    auto disparity = matcher_->Compute(left, right);
    FeatureGuidanceStats feature_stats;
    if (features_enabled_) {
      const auto features = WaitForFeatures(job);
      if (job.generation != generation_ || stopping_) return;
      if (!features && feature_required_) {
        ++missing_features_;
        return;
      }
      if (features) {
        disparity = GuideDisparity(
            disparity, left, MakeAnchors(*features, pose ? &*pose : nullptr),
            guidance_, &feature_stats);
      } else {
        ++missing_features_;
      }
    }
    if (job.generation != generation_ || stopping_) return;
    std_msgs::msg::String status;
    status.data =
        "features_accepted=" + std::to_string(feature_stats.accepted) +
        " rejected=" + std::to_string(feature_stats.rejected) +
        " corrected=" + std::to_string(feature_stats.corrected) +
        " filled=" + std::to_string(feature_stats.filled) +
        " missing_features=" + std::to_string(missing_features_.load()) +
        " processed=" + std::to_string(processed_.load()) +
        " queue_drops=" + std::to_string(dropped_.load()) +
        " missing_pose=" + std::to_string(missing_pose_.load());
    status_pub_->publish(status);
    // 阶段 3：Q 反投影得到米制深度，再按 pixel_stride 生成当前相机点云。
    const auto geometry =
        ProjectDisparity(disparity, left, rectifier_->reprojection_matrix(),
                         rectifier_->left_mask(), rectifier_->right_mask(),
                         min_depth_, max_depth_, pixel_stride_);
    if (!rclcpp::ok() || job.generation != generation_) {
      return;
    }
    // 独立于融合地图：逐有效像素反投影，用同一采集时间的 VIO 位姿进入世界系。
    // 即使 pixel_stride>1，反投影仍使用
    // stride=1；之后由导出器做可选的全局体素滤波。
    if (raw_cloud_ && pose) {
      const auto full_points =
          pixel_stride_ == 1
              ? geometry.points
              : ProjectDisparity(
                    disparity, left, rectifier_->reprojection_matrix(),
                    rectifier_->left_mask(), rectifier_->right_mask(),
                    min_depth_, max_depth_, 1)
                    .points;
      std::lock_guard<std::mutex> lock(raw_cloud_mutex_);
      if (job.generation != generation_ || stopping_) return;
      raw_cloud_->Append(full_points,
                         *pose * rectifier_->body_from_left_rect());
    }
    auto left_header = job.left->header;
    left_header.frame_id = left_frame_;
    auto right_header = job.right->header;
    right_header.frame_id = right_frame_;
    if (publish_images_) {
      PublishImage(left_pub_, left_header, left,
                   left.channels() == 1 ? "mono8" : "bgr8");
      PublishImage(right_pub_, right_header, right,
                   right.channels() == 1 ? "mono8" : "bgr8");
      PublishImage(disparity_pub_, left_header, disparity, "32FC1");
      PublishImage(depth_pub_, left_header, geometry.depth, "32FC1");
    }
    left_info_pub_->publish(
        MakeCameraInfo(left_header, rectifier_->left_projection()));
    right_info_pub_->publish(
        MakeCameraInfo(right_header, rectifier_->right_projection()));
    if (publish_clouds_ && points_pub_->get_subscription_count() > 0) {
      points_pub_->publish(MakePointCloud(geometry.points, left_header));
    }
    ++processed_;
    // 阶段 4：使用推理前按采集时间查到的同一位姿。
    if (!pose) {
      ++missing_pose_;
    } else if (!geometry.points.empty() ||
               (tsdf_map_ && cv::countNonZero(geometry.depth > 0) > 0)) {
      // 阶段 5：世界←机体←校正相机。逆校正旋转已经包含在后一个变换中。
      const Eigen::Isometry3d t_world_camera =
          *pose * rectifier_->body_from_left_rect();

      auto world_header = left_header;
      world_header.frame_id = fixed_frame_;
      if (publish_clouds_ && world_points_pub_->get_subscription_count() > 0) {
        auto points = geometry.points;
        for (auto& point : points) {
          point.position = t_world_camera * point.position;
        }
        world_points_pub_->publish(MakePointCloud(points, world_header));
      }
      // 阶段 6：只有关键帧进入地图；地图更新与发布/保存由同一个锁保护。
      std::lock_guard<std::mutex> lock(map_mutex_);
      if (job.generation == generation_ && keyframes_->ShouldInsert(*pose)) {
        const auto fusion_start = std::chrono::steady_clock::now();
        bool capacity_reached = false;
        if (tsdf_map_) {
          const auto& projection = rectifier_->left_projection();
          const cv::Matx33d intrinsics(projection(0, 0), 0, projection(0, 2), 0,
                                       projection(1, 1), projection(1, 2), 0, 0,
                                       1);
          capacity_reached = tsdf_map_->Integrate(geometry.depth, left,
                                                  intrinsics, t_world_camera);
        } else {
          capacity_reached =
              map_->Integrate(geometry.points, t_world_camera) > 0;
        }
        fusion_ms = std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - fusion_start)
                        .count();
        if (texture_enabled_) {
          auto frame = std::make_shared<TextureFrame>();
          frame->id = texture_frame_id_++;
          frame->stamp_ns = rclcpp::Time(job.left->header.stamp).nanoseconds();
          frame->color = left.clone();
          frame->depth = geometry.depth.clone();
          const auto& projection = rectifier_->left_projection();
          frame->intrinsics =
              cv::Matx33d(projection(0, 0), 0, projection(0, 2), 0,
                          projection(1, 1), projection(1, 2), 0, 0, 1);
          frame->world_from_camera = t_world_camera;
          texture_frames_.push_back(std::move(frame));
          while (texture_frames_.size() > texture_max_frames_)
            texture_frames_.pop_front();
        }
        keyframes_->Accept(*pose);
        map_stamp_ = rclcpp::Time(job.left->header.stamp);
        map_dirty_ = true;
        mesh_dirty_ = mesh_publish_dirty_ = true;
        ++mesh_revision_;
        ++fused_;
        if (capacity_reached) {
          RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 5000,
                               "Map capacity reached; existing voxels "
                               "still update, new voxels are skipped");
        }
      }
    }
    const double elapsed = std::chrono::duration<double, std::milli>(
                               std::chrono::steady_clock::now() - start)
                               .count();
    RCLCPP_INFO_THROTTLE(
        get_logger(), diagnostic_clock_, 5000,
        "Stereo %.1f ms (includes pose wait), fusion=%s %.1f ms, "
        "processed=%" PRIu64
        " "
        "keyframes=%" PRIu64 " queue_drops=%" PRIu64 " missing_pose=%" PRIu64,
        elapsed, fusion_method_.c_str(), fusion_ms, processed_.load(),
        fused_.load(), dropped_.load(), missing_pose_.load());
  }

  // Caller holds map_mutex_. TSDF publishes observed zero crossings, not voxel
  // centres.
  std::vector<ColorPoint> MapPointsLocked() const {
    return tsdf_map_ ? tsdf_map_->points() : map_->points();
  }

  struct MeshSnapshot {
    std::shared_ptr<const SurfaceMesh> mesh;
    std_msgs::msg::Header header;
    uint64_t generation, revision;
    std::vector<std::shared_ptr<const TextureFrame>> texture_frames;
  };

  MeshSnapshot GetMeshSnapshot() {
    MeshSnapshot result;
    std::optional<TsdfMap> volume;
    {
      std::lock_guard<std::mutex> lock(map_mutex_);
      result.header.frame_id = fixed_frame_;
      result.header.stamp = map_stamp_;
      result.generation = generation_.load();
      result.revision = mesh_revision_;
      result.texture_frames.assign(texture_frames_.begin(),
                                   texture_frames_.end());
      if (cached_mesh_ && !mesh_dirty_) {
        result.mesh = cached_mesh_;
        return result;
      }
      // Copy only the TSDF state under lock; polygonization does not block
      // fusion or input callbacks. Export/publication owns this immutable view.
      volume.emplace(*tsdf_map_);
    }
    result.mesh = std::make_shared<const SurfaceMesh>(volume->ExtractMesh());
    {
      std::lock_guard<std::mutex> lock(map_mutex_);
      if (result.revision == mesh_revision_ &&
          result.generation == generation_) {
        cached_mesh_ = result.mesh;
        mesh_dirty_ = false;
      }
    }
    return result;
  }

  void PublishTexturedMesh() {
    if (!texture_enabled_ || texture_pub_->get_subscription_count() == 0)
      return;
    {
      std::lock_guard<std::mutex> lock(map_mutex_);
      if (last_texture_revision_ == mesh_revision_) return;
    }
    try {
      const auto snapshot = GetMeshSnapshot();
      if (snapshot.mesh->triangles.empty() || snapshot.texture_frames.empty())
        return;
      const auto textured = TextureMesh(*snapshot.mesh, snapshot.texture_frames,
                                        texture_parameters_);
      const auto directory =
          std::filesystem::path(texture_directory_) / texture_session_ /
          ("live_" + std::to_string(texture_live_counter_++));
      const auto manifest = SaveTexturedMesh(directory.string(), textured);
      {
        std::lock_guard<std::mutex> lock(map_mutex_);
        if (snapshot.generation == generation_ && !stopping_) {
          std_msgs::msg::String message;
          message.data = manifest;
          texture_pub_->publish(message);
          last_texture_revision_ = snapshot.revision;
          RCLCPP_INFO(get_logger(),
                      "Textured mesh: %zu/%zu faces, %zu retained views, %s",
                      textured.textured_faces, textured.faces.size(),
                      snapshot.texture_frames.size(), manifest.c_str());
        }
      }
      live_texture_directories_.push_back(directory);
      while (live_texture_directories_.size() > texture_keep_snapshots_) {
        std::error_code error;
        std::filesystem::remove_all(live_texture_directories_.front(), error);
        live_texture_directories_.pop_front();
      }
    } catch (const std::exception& error) {
      RCLCPP_WARN(get_logger(), "Texture update failed: %s", error.what());
    }
  }

  void PublishMesh() {
    if (!publish_mesh_ || mesh_pub_->get_subscription_count() == 0) return;
    {
      std::lock_guard<std::mutex> lock(map_mutex_);
      if (!mesh_publish_dirty_) return;
    }
    const auto snapshot = GetMeshSnapshot();
    const auto& mesh = snapshot.mesh;
    visualization_msgs::msg::Marker marker;
    marker.header = snapshot.header;
    marker.ns = "tsdf_surface";
    marker.id = 0;
    marker.type = visualization_msgs::msg::Marker::TRIANGLE_LIST;
    marker.action = mesh->triangles.empty()
                        ? visualization_msgs::msg::Marker::DELETE
                        : visualization_msgs::msg::Marker::ADD;
    marker.pose.orientation.w = 1;
    marker.scale.x = marker.scale.y = marker.scale.z = 1;
    marker.color.r = marker.color.g = marker.color.b = marker.color.a = 1;
    marker.points.reserve(mesh->triangles.size() * 3);
    marker.colors.reserve(mesh->triangles.size() * 3);
    for (const auto& face : mesh->triangles)
      for (auto id : face) {
        const auto& vertex = mesh->vertices[id];
        geometry_msgs::msg::Point point;
        point.x = vertex.position.x();
        point.y = vertex.position.y();
        point.z = vertex.position.z();
        marker.points.push_back(point);
        std_msgs::msg::ColorRGBA color;
        color.r = vertex.r / 255.0f;
        color.g = vertex.g / 255.0f;
        color.b = vertex.b / 255.0f;
        color.a = 1;
        marker.colors.push_back(color);
      }
    std::lock_guard<std::mutex> lock(map_mutex_);
    if (snapshot.generation != generation_.load() || stopping_) return;
    mesh_pub_->publish(marker);
    if (snapshot.revision == mesh_revision_) mesh_publish_dirty_ = false;
  }

  void PublishMap() {
    std::lock_guard<std::mutex> lock(map_mutex_);
    if (!publish_clouds_ || !map_dirty_) {
      return;
    }
    std_msgs::msg::Header header;
    header.frame_id = fixed_frame_;
    header.stamp = map_stamp_;
    map_pub_->publish(MakePointCloud(MapPointsLocked(), header));
    map_dirty_ = false;
  }

  FeatureGuidanceParameters guidance_;
  FeatureChannels feature_channels_;
  bool features_enabled_ = false, feature_required_ = false;
  std::string feature_topic_, feature_type_, feature_mode_, feature_frame_;
  double feature_wait_ = 0.02;
  int64_t feature_tolerance_ = 1000000;
  size_t feature_capacity_ = 100, feature_max_points_ = 5000;
  std::map<int64_t, std::shared_ptr<const FeatureFrame>> feature_cache_;
  std::atomic<uint64_t> missing_features_{0};
  rclcpp::Subscription<sensor_msgs::msg::PointCloud>::SharedPtr feature_sub_;
  rclcpp::Subscription<sensor_msgs::msg::PointCloud2>::SharedPtr feature2_sub_;
  rclcpp::Publisher<std_msgs::msg::String>::SharedPtr status_pub_;
  std::string fixed_frame_, body_frame_, left_frame_, right_frame_,
      pose_child_frame_;
  Eigen::Isometry3d pose_to_imu_ = Eigen::Isometry3d::Identity();
  std::string fusion_method_;
  std::string ready_topic_;
  bool input_ready_ = true;
  bool publish_clouds_ = false, publish_images_ = true;
  rclcpp::Clock diagnostic_clock_{RCL_STEADY_TIME};
  double min_depth_, max_depth_, pose_wait_sec_;
  double map_publish_period_sec_;
  int pixel_stride_;
  size_t queue_capacity_;
  int64_t pose_tolerance_ns_;
  std::unique_ptr<StereoMatch> matcher_;
  std::unique_ptr<StereoRectifier> rectifier_;
  std::unique_ptr<VoxelMap> map_;
  std::unique_ptr<TsdfMap> tsdf_map_;
  std::unique_ptr<KeyframeSelector> keyframes_;
  std::unique_ptr<PoseBuffer> pose_buffer_;
  std::mutex state_mutex_, map_mutex_, raw_cloud_mutex_;
  std::unique_ptr<RawCloudWriter> raw_cloud_;
  std::condition_variable condition_;
  std::deque<Job> jobs_;
  std::optional<int64_t> last_image_stamp_, last_pose_stamp_;
  std::atomic<bool> stopping_{false};
  bool texture_enabled_ = true;
  TextureParameters texture_parameters_;
  size_t texture_max_frames_ = 64, texture_keep_snapshots_ = 4;
  double texture_period_ = 5.0;
  std::string texture_directory_, texture_session_;
  uint64_t texture_frame_id_ = 0, texture_live_counter_ = 0;
  uint64_t last_texture_revision_ = std::numeric_limits<uint64_t>::max();
  std::atomic<uint64_t> texture_export_counter_{0};
  std::deque<std::shared_ptr<const TextureFrame>> texture_frames_;
  std::deque<std::filesystem::path> live_texture_directories_;
  rclcpp::Publisher<std_msgs::msg::String>::SharedPtr texture_pub_;
  rclcpp::Service<Trigger>::SharedPtr texture_service_;
  rclcpp::CallbackGroup::SharedPtr texture_group_;
  rclcpp::TimerBase::SharedPtr texture_timer_;
  bool map_dirty_ = true;
  bool publish_mesh_ = true, mesh_dirty_ = true, mesh_publish_dirty_ = true;
  double mesh_publish_period_ = 2.0;
  uint64_t mesh_revision_ = 0;
  std::shared_ptr<const SurfaceMesh> cached_mesh_;
  rclcpp::Publisher<visualization_msgs::msg::Marker>::SharedPtr mesh_pub_;
  rclcpp::Service<Trigger>::SharedPtr mesh_service_;
  rclcpp::TimerBase::SharedPtr mesh_timer_;
  rclcpp::CallbackGroup::SharedPtr mesh_group_;
  rclcpp::Time map_stamp_{0, 0, RCL_ROS_TIME};
  std::atomic<uint64_t> generation_{0}, dropped_{0}, processed_{0}, fused_{0},
      missing_pose_{0};
  std::atomic<uint64_t> initialization_skipped_{0};
  std::thread worker_;
  message_filters::Subscriber<Image> left_sub_, right_sub_;
  std::unique_ptr<message_filters::Synchronizer<SyncPolicy>> synchronizer_;
  rclcpp::Subscription<Odometry>::SharedPtr odom_sub_;
  rclcpp::Subscription<std_msgs::msg::Bool>::SharedPtr ready_sub_;
  rclcpp::Publisher<Image>::SharedPtr left_pub_, right_pub_, disparity_pub_,
      depth_pub_;
  rclcpp::Publisher<sensor_msgs::msg::CameraInfo>::SharedPtr left_info_pub_,
      right_info_pub_;
  rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr points_pub_,
      world_points_pub_, map_pub_;
  std::unique_ptr<tf2_ros::StaticTransformBroadcaster> static_tf_;
  rclcpp::CallbackGroup::SharedPtr service_group_;
  rclcpp::Service<Trigger>::SharedPtr clear_service_, save_service_,
      raw_cloud_service_;
  rclcpp::TimerBase::SharedPtr map_timer_;
};
}  // namespace stereo_recon

int main(int argc, char** argv) {
  rclcpp::init(argc, argv);
  int status = 0;
  try {
    auto node = std::make_shared<stereo_recon::StereoReconstructionNode>();
    rclcpp::executors::MultiThreadedExecutor executor(rclcpp::ExecutorOptions(),
                                                      2);
    executor.add_node(node);
    executor.spin();
    node->Stop();
  } catch (const std::exception& error) {
    RCLCPP_FATAL(rclcpp::get_logger("stereo_reconstruction"), "%s",
                 error.what());
    status = 1;
  }
  if (rclcpp::ok()) {
    rclcpp::shutdown();
  }
  return status;
}
