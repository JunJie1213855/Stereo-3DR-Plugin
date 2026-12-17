#ifndef STEREO_RECON_INCLUDE_FEATUREGUIDANCE_H_
#define STEREO_RECON_INCLUDE_FEATUREGUIDANCE_H_

#include <cstddef>
#include <vector>

#include "opencv2/core.hpp"

namespace stereo_recon {
// All coordinates here belong to the rectified left image; disparity is pixels.
struct DisparityAnchor {
  double u, v, disparity;
  double confidence = 1.0;
};
struct FeatureGuidanceParameters {
  int radius = 3;
  double strength = 0.5;
  double min_confidence = 0.8;
  double max_residual = 3.0;
  double max_correction = 2.0;
  double edge_threshold = 1.0;
  double color_sigma = 20.0;
  bool fill_invalid = false;
};
struct FeatureGuidanceStats {
  size_t accepted = 0, rejected = 0, corrected = 0, filled = 0;
};
// Conservative postprocessing shared by all matching backends. A sparse anchor
// changes only a bounded local patch. Color and disparity gates protect edges.
// Inconsistent/low-confidence anchors are rejected, not forced into the image.
cv::Mat GuideDisparity(const cv::Mat& disparity, const cv::Mat& color,
                       const std::vector<DisparityAnchor>& anchors,
                       const FeatureGuidanceParameters& parameters,
                       FeatureGuidanceStats* stats);
}  // namespace stereo_recon
#endif  // STEREO_RECON_INCLUDE_FEATUREGUIDANCE_H_
