#ifndef STEREO_RECON_INCLUDE_TEXTUREDMESH_H_
#define STEREO_RECON_INCLUDE_TEXTUREDMESH_H_

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "SurfaceMesh.h"

namespace stereo_recon {
// Immutable rectified source image and depth, paired with its acquisition pose.
// Kept separately from TSDF color so image detail is never voxel-averaged.
struct TextureFrame {
  uint64_t id = 0;
  int64_t stamp_ns = 0;
  cv::Mat color;  // Original-resolution mono8/BGR8.
  cv::Mat depth;  // Rectified optical Z in metres, float32.
  cv::Matx33d intrinsics;
  Eigen::Isometry3d world_from_camera = Eigen::Isometry3d::Identity();
};
struct TextureParameters {
  double min_view_cosine = 0.3;
  double depth_tolerance = 0.05;
  double relative_depth_tolerance = 0.01;
  int image_border = 2;
};
struct TexturedFace {
  // -1 means no reliable source; retain an explicit untextured material.
  int frame = -1;
  std::array<cv::Point2d, 3> uv{};
};
struct TexturedMesh {
  SurfaceMesh geometry;
  std::vector<std::shared_ptr<const TextureFrame>> frames;
  std::vector<TexturedFace> faces;
  size_t textured_faces = 0;
};
// Select a single best visible keyframe per face. Depth checks at vertices,
// edge midpoints and center reject occlusion/misalignment; no image averaging.
TexturedMesh TextureMesh(
    SurfaceMesh mesh, std::vector<std::shared_ptr<const TextureFrame>> frames,
    const TextureParameters& parameters);
// New directory only. Writes model.obj, model.mtl, original-resolution PNGs,
// plus scene.json. Returns absolute scene.json. Remove/move whole directory
// together so relative material/texture references stay valid.
std::string SaveTexturedMesh(const std::string& directory,
                             const TexturedMesh& mesh);
}  // namespace stereo_recon
#endif  // STEREO_RECON_INCLUDE_TEXTUREDMESH_H_
