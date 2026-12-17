#include "FeatureGuidance.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "opencv2/imgproc.hpp"

namespace stereo_recon {
cv::Mat GuideDisparity(const cv::Mat& disparity, const cv::Mat& color,
                       const std::vector<DisparityAnchor>& anchors,
                       const FeatureGuidanceParameters& p,
                       FeatureGuidanceStats* stats) {
  if (!stats || disparity.type() != CV_32FC1 ||
      disparity.size() != color.size() ||
      (color.type() != CV_8UC1 && color.type() != CV_8UC3) || p.radius < 0 ||
      p.radius > 32 || !std::isfinite(p.strength) || p.strength < 0 ||
      p.strength > 1 || !std::isfinite(p.min_confidence) ||
      p.min_confidence < 0 || p.min_confidence > 1 ||
      !std::isfinite(p.max_residual) || p.max_residual <= 0 ||
      !std::isfinite(p.max_correction) || p.max_correction <= 0 ||
      !std::isfinite(p.edge_threshold) || p.edge_threshold <= 0 ||
      !std::isfinite(p.color_sigma) || p.color_sigma <= 0) {
    throw std::invalid_argument(
        "Invalid feature guidance configuration or images");
  }
  *stats = {};
  cv::Mat gray;
  if (color.channels() == 3)
    cv::cvtColor(color, gray, cv::COLOR_BGR2GRAY);
  else
    gray = color;
  cv::Mat result = disparity.clone();
  cv::Mat residual = cv::Mat::zeros(disparity.size(), CV_64F);
  cv::Mat weight = cv::Mat::zeros(disparity.size(), CV_64F);
  cv::Mat fill = cv::Mat::zeros(disparity.size(), CV_64F);
  cv::Mat fill_weight = cv::Mat::zeros(disparity.size(), CV_64F);
  // Resolve duplicate projected pixels before propagation. Conflicting depths
  // invalidate that pixel instead of making the result depend on point order.
  cv::Mat anchor_d(disparity.size(), CV_64F, cv::Scalar(0));
  cv::Mat anchor_c(disparity.size(), CV_64F, cv::Scalar(0));
  cv::Mat conflict = cv::Mat::zeros(disparity.size(), CV_8U);
  for (const auto& a : anchors) {
    if (!std::isfinite(a.u) || !std::isfinite(a.v) ||
        !std::isfinite(a.disparity) || a.disparity <= 0 ||
        !std::isfinite(a.confidence) || a.confidence < p.min_confidence ||
        a.confidence > 1 || a.u < 0 || a.v < 0 || a.u > disparity.cols - 1 ||
        a.v > disparity.rows - 1 || a.u - a.disparity < 0) {
      ++stats->rejected;
      continue;
    }
    const int x = cvRound(a.u), y = cvRound(a.v);
    double& d = anchor_d.at<double>(y, x);
    double& c = anchor_c.at<double>(y, x);
    if (c > 0 && std::abs(d - a.disparity) > p.edge_threshold)
      conflict.at<uint8_t>(y, x) = 1;
    if (a.confidence > c) {
      d = a.disparity;
      c = a.confidence;
    }
  }
  const double spatial_scale = std::max(1.0, p.radius * p.radius / 2.0);
  for (int y = 0; y < disparity.rows; ++y) {
    for (int x = 0; x < disparity.cols; ++x) {
      const double c = anchor_c.at<double>(y, x);
      if (c <= 0) continue;
      const double target = anchor_d.at<double>(y, x);
      const double base = disparity.at<float>(y, x);
      const bool valid = std::isfinite(base) && base > 0;
      if (conflict.at<uint8_t>(y, x) ||
          (valid && std::abs(target - base) > p.max_residual) ||
          (!valid && !p.fill_invalid)) {
        ++stats->rejected;
        continue;
      }
      ++stats->accepted;
      const double delta =
          valid ? std::clamp(target - base, -p.max_correction, p.max_correction)
                : 0;
      for (int py = std::max(0, y - p.radius);
           py <= std::min(y + p.radius, disparity.rows - 1); ++py) {
        for (int px = std::max(0, x - p.radius);
             px <= std::min(x + p.radius, disparity.cols - 1); ++px) {
          const double dc = static_cast<double>(gray.at<uint8_t>(py, px)) -
                            gray.at<uint8_t>(y, x);
          if (std::abs(dc) > 3 * p.color_sigma) continue;
          const double w =
              c * std::exp(-((px - x) * (px - x) + (py - y) * (py - y)) /
                               spatial_scale -
                           dc * dc / (2 * p.color_sigma * p.color_sigma));
          const double original = disparity.at<float>(py, px);
          if (valid && std::isfinite(original) && original > 0 &&
              std::abs(original - base) <= p.edge_threshold) {
            residual.at<double>(py, px) += w * delta;
            weight.at<double>(py, px) += w;
          } else if (p.fill_invalid &&
                     (!std::isfinite(original) || original <= 0)) {
            // Fill only the exact sparse observation, never invent a flat
            // patch.
            if (px == x && py == y) {
              fill.at<double>(py, px) += w * target;
              fill_weight.at<double>(py, px) += w;
            }
          }
        }
      }
    }
  }
  for (int y = 0; y < result.rows; ++y)
    for (int x = 0; x < result.cols; ++x) {
      const double w = weight.at<double>(y, x),
                   fw = fill_weight.at<double>(y, x);
      if (w > 0 && p.strength > 0) {
        const double value =
            disparity.at<float>(y, x) +
            p.strength * std::min(1.0, w) * residual.at<double>(y, x) / w;
        if (value > 0 && x - value >= 0) {
          result.at<float>(y, x) = static_cast<float>(value);
          ++stats->corrected;
        }
      } else if (fw > 0 && p.strength > 0) {
        result.at<float>(y, x) = static_cast<float>(fill.at<double>(y, x) / fw);
        ++stats->filled;
      }
    }
  return result;
}
}  // namespace stereo_recon
