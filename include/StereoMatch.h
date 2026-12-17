#ifndef STEREO_RECON_INCLUDE_STEREOMATCH_H_
#define STEREO_RECON_INCLUDE_STEREOMATCH_H_

#include <memory>
#include <string>
#include <variant>

#include "opencv2/calib3d.hpp"

namespace stereo_recon {

// 连续 RGB NCHW 输入：IGEV 使用 FP32，S2M2 使用 UINT8，值域均为 [0,255]。
// 归一化已包含在模型中；此结构只描述模型输入及恢复原始分辨率所需的 ROI。
struct StereoTensorInput {
  cv::Mat left_blob;
  cv::Mat right_blob;
  cv::Size network_size;
  cv::Rect image_roi;
};

using IgevInput = StereoTensorInput;

// right_bottom: bottom/right constant-zero padding, matching thirdparty's
// IGEV example. sintel: symmetric edge replication, matching InputPadder.
IgevInput PrepareIgevInput(const cv::Mat& left, const cv::Mat& right,
                           cv::Size network_size,
                           const std::string& padding_mode);

// Accepts [H,W], [1,H,W] or [1,1,H,W] FP32/FP16 final disparity in network
// input pixels. Other resolutions are rejected rather than guessing units.
cv::Mat RestoreIgevDisparity(const cv::Mat& output, const IgevInput& input);

// Matches s2m2/core/utils/image_utils.py:image_pad(factor=32): centered
// padding filled by adaptive average pooling + bilinear interpolation, then
// the original image is restored exactly. RGB UINT8 NCHW; no normalization.
StereoTensorInput PrepareS2m2Input(const cv::Mat& left, const cv::Mat& right,
                                   cv::Size network_size);

// output_occ is VISIBILITY: larger values are more visible. Thresholds use
// strict comparisons conf > min_confidence and occ > min_visibility.
cv::Mat RestoreS2m2Disparity(const cv::Mat& disparity,
                             const cv::Mat& visibility,
                             const cv::Mat& confidence,
                             const StereoTensorInput& input,
                             double min_confidence, double min_visibility);

// 视差后端的统一边界：输入为已校正且等大的 mono8/BGR8 图像，输出为
// 原始分辨率的 CV_32FC1 左视差 d=x_left-x_right，单位像素，无效值为 NaN。
// 模型自身的颜色布局、归一化和补边由后端处理，几何层不感知这些差异。
// CRTP: each concrete backend supplies the three Impl hooks below.
// Calls resolve statically without a virtual matcher API.
template <typename Derived>
class StereoMatchBase {
 public:
  cv::Mat Compute(const cv::Mat& left, const cv::Mat& right) {
    return static_cast<Derived&>(*this).ComputeImpl(left, right);
  }
  std::string name() const {
    return static_cast<const Derived&>(*this).NameImpl();
  }
  void ValidateInputSize(cv::Size size) const {
    static_cast<const Derived&>(*this).ValidateInputSizeImpl(size);
  }

 protected:
  StereoMatchBase() = default;
  ~StereoMatchBase() = default;
};

struct SgbmParameters {
  int min_disparity = 0;
  int num_disparities = 128;
  int block_size = 5;
  int uniqueness_ratio = 10;
  int speckle_window_size = 100;
  int speckle_range = 2;
  int disp12_max_diff = 1;
  int pre_filter_cap = 31;
};

class SgbmMatch final : public StereoMatchBase<SgbmMatch> {
 public:
  explicit SgbmMatch(const SgbmParameters& parameters);

 private:
  friend class StereoMatchBase<SgbmMatch>;
  cv::Mat ComputeImpl(const cv::Mat& left, const cv::Mat& right);
  std::string NameImpl() const { return "sgbm"; }
  void ValidateInputSizeImpl(cv::Size) const {}

  SgbmParameters parameters_;
  cv::Ptr<cv::StereoSGBM> matcher_;
};

struct IgevParameters {
  std::string engine_path;
  std::string left_input_name = "left";
  std::string right_input_name = "right";
  std::string output_name = "disparity";
  // Zero uses the static engine dimension, or pads the image to a multiple
  // of padding_multiple for a dynamic dimension. No image resizing is done.
  int input_width = 0;
  int input_height = 0;
  int padding_multiple = 32;
  std::string padding_mode = "right_bottom";
  int device_id = 0;
};

class IgevStereoMatch final : public StereoMatchBase<IgevStereoMatch> {
 public:
  explicit IgevStereoMatch(const IgevParameters& parameters);
  ~IgevStereoMatch();

 private:
  friend class StereoMatchBase<IgevStereoMatch>;
  cv::Mat ComputeImpl(const cv::Mat& left, const cv::Mat& right);
  std::string NameImpl() const { return "igev"; }
  void ValidateInputSizeImpl(cv::Size size) const;

  class Impl;
  std::unique_ptr<Impl> impl_;
};

struct S2m2Parameters {
  std::string engine_path;
  std::string left_input_name = "input_left";
  std::string right_input_name = "input_right";
  std::string output_name = "output_disp";
  std::string visibility_output_name = "output_occ";  // 值越大，越可见。
  std::string confidence_output_name = "output_conf";
  int input_width = 0;
  int input_height = 0;
  int device_id = 0;
  double min_confidence = 0.7;
  double min_visibility = 0.7;
};

class S2m2Match final : public StereoMatchBase<S2m2Match> {
 public:
  explicit S2m2Match(const S2m2Parameters& parameters);
  ~S2m2Match();

 private:
  friend class StereoMatchBase<S2m2Match>;
  cv::Mat ComputeImpl(const cv::Mat& left, const cv::Mat& right);
  std::string NameImpl() const { return "s2m2"; }
  void ValidateInputSizeImpl(cv::Size size) const;

  class Impl;
  std::unique_ptr<Impl> impl_;
};

// Runtime parameter selection uses a closed variant of CRTP backends.
// Owning pointers keep noncopyable TensorRT contexts and vendor headers
// private.
class StereoMatch {
 public:
  explicit StereoMatch(const std::string& backend, const SgbmParameters& sgbm,
                       const IgevParameters& igev = {},
                       const S2m2Parameters& s2m2 = {});
  cv::Mat Compute(const cv::Mat& left, const cv::Mat& right);
  std::string name() const;
  void ValidateInputSize(cv::Size size) const;

 private:
  using Backend =
      std::variant<std::unique_ptr<SgbmMatch>, std::unique_ptr<IgevStereoMatch>,
                   std::unique_ptr<S2m2Match>>;
  Backend backend_;
};

std::unique_ptr<StereoMatch> CreateStereoMatch(
    const std::string& backend, const SgbmParameters& parameters,
    const IgevParameters& igev_parameters = IgevParameters{},
    const S2m2Parameters& s2m2_parameters = S2m2Parameters{});

}  // namespace stereo_recon
#endif  // STEREO_RECON_INCLUDE_STEREOMATCH_H_
