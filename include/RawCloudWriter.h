#ifndef STEREO_RECON_INCLUDE_RAWCLOUDWRITER_H_
#define STEREO_RECON_INCLUDE_RAWCLOUDWRITER_H_

#include <array>
#include <cstdint>
#include <fstream>
#include <string>
#include <unordered_set>
#include <vector>

#include "Reconstruction.h"

namespace stereo_recon {
// Single-owner disk stream. Optional world-space voxel filter keeps the first
// observed point/RGB in each cell across all frames; voxel_size=0 retains all.
// No TSDF or BA is applied. The occupied-cell index is held in memory.
// Coordinates are written as little-endian float XYZ and uchar RGB (15 bytes).
// Caller serializes Append/Flush/Clear. The configured file is replaced on the
// first append; each completed append refreshes its PLY vertex count.
class RawCloudWriter {
 public:
  explicit RawCloudWriter(std::string path, double voxel_size = 0.05);
  void Append(const std::vector<ColorPoint>& camera_points,
              const Eigen::Isometry3d& world_from_camera);
  void Flush();
  void Clear();
  uint64_t points() const { return points_; }
  uint64_t frames() const { return frames_; }
  double voxel_size() const { return voxel_size_; }
  const std::string& path() const { return path_; }

 private:
  using Key = std::array<int64_t, 3>;
  struct Hash {
    size_t operator()(const Key& key) const;
  };
  void Open();
  double voxel_size_;
  std::unordered_set<Key, Hash> occupied_;
  std::string path_;
  std::fstream output_;
  std::streampos count_position_{};
  uint64_t points_ = 0, frames_ = 0;
};
}  // namespace stereo_recon
#endif  // STEREO_RECON_INCLUDE_RAWCLOUDWRITER_H_
