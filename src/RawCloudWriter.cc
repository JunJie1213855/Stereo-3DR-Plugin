#include "RawCloudWriter.h"

#include <cmath>
#include <cstring>
#include <filesystem>
#include <iomanip>
#include <limits>
#include <stdexcept>
#include <utility>

namespace stereo_recon {
namespace {
void AppendFloat(std::vector<char>& bytes, double value) {
  const float scalar = static_cast<float>(value);
  if (!std::isfinite(scalar))
    throw std::invalid_argument(
        "Raw cloud contains non-finite float coordinates");
  uint32_t bits;
  static_assert(sizeof(scalar) == sizeof(bits), "PLY requires 32-bit floats");
  std::memcpy(&bits, &scalar, sizeof(bits));
  for (int shift = 0; shift < 32; shift += 8)
    bytes.push_back(static_cast<char>((bits >> shift) & 0xff));
}
}  // namespace

size_t RawCloudWriter::Hash::operator()(const Key& key) const {
  size_t seed = 0;
  for (const auto value : key)
    seed ^= std::hash<int64_t>{}(value) + size_t{0x9e3779b9} + (seed << 6) +
            (seed >> 2);
  return seed;
}

RawCloudWriter::RawCloudWriter(std::string path, double voxel_size)
    : voxel_size_(voxel_size), path_(std::move(path)) {
  if (!std::isfinite(voxel_size_) || voxel_size_ < 0)
    throw std::invalid_argument("raw_cloud_voxel_size must be finite and >= 0");
  if (path_.empty() || std::filesystem::path(path_).extension() != ".ply")
    throw std::invalid_argument("raw_cloud_path must end in .ply");
}

void RawCloudWriter::Open() {
  const auto parent = std::filesystem::path(path_).parent_path();
  if (!parent.empty()) std::filesystem::create_directories(parent);
  output_.exceptions(std::ios::failbit | std::ios::badbit);
  output_.open(
      path_, std::ios::in | std::ios::out | std::ios::binary | std::ios::trunc);
  output_ << "ply\nformat binary_little_endian 1.0\n"
             "comment Unfused stereo backprojections in VIO world coordinates\n"
          << "comment voxel_size_m " << voxel_size_
          << " first_observation_per_cell\n"
          << "element vertex ";
  count_position_ = output_.tellp();
  output_ << std::setw(20) << uint64_t{0}
          << "\nproperty float x\nproperty float y\nproperty float z\n"
             "property uchar red\nproperty uchar green\nproperty uchar blue\n"
             "end_header\n";
}

void RawCloudWriter::Append(const std::vector<ColorPoint>& camera_points,
                            const Eigen::Isometry3d& world_from_camera) {
  if (camera_points.empty()) return;
  if (!world_from_camera.matrix().allFinite())
    throw std::invalid_argument("Raw cloud transform is not finite");
  if (camera_points.size() > std::numeric_limits<uint64_t>::max() - points_)
    throw std::overflow_error("Raw cloud point count overflow");
  // Buffer one frame's records; the global index stores occupied voxel keys.
  // Stage new keys so invalid input does not alter the accumulated filter.
  std::unordered_set<Key, Hash> pending;
  std::vector<char> bytes;
  bytes.reserve(camera_points.size() * 15);
  for (const auto& point : camera_points) {
    const Eigen::Vector3d world = world_from_camera * point.position;
    if (!world.allFinite())
      throw std::invalid_argument("Raw cloud contains non-finite coordinates");
    if (voxel_size_ > 0) {
      const Eigen::Array3d cell = (world / voxel_size_).array().floor();
      if (!cell.isFinite().all() || (cell.abs() > 9e18).any())
        throw std::invalid_argument("Raw cloud voxel coordinates out of range");
      const Key key{static_cast<int64_t>(cell.x()),
                    static_cast<int64_t>(cell.y()),
                    static_cast<int64_t>(cell.z())};
      if (occupied_.count(key) || !pending.insert(key).second) continue;
    }
    AppendFloat(bytes, world.x());
    AppendFloat(bytes, world.y());
    AppendFloat(bytes, world.z());
    bytes.push_back(static_cast<char>(point.r));
    bytes.push_back(static_cast<char>(point.g));
    bytes.push_back(static_cast<char>(point.b));
  }
  if (!output_.is_open()) Open();
  output_.seekp(0, std::ios::end);
  output_.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
  occupied_.merge(pending);
  points_ += bytes.size() / 15;
  ++frames_;
  Flush();
}

void RawCloudWriter::Flush() {
  if (!output_.is_open()) return;
  output_.seekp(count_position_);
  output_ << std::setw(20) << points_;
  output_.seekp(0, std::ios::end);
  output_.flush();
}

void RawCloudWriter::Clear() {
  const bool was_open = output_.is_open();
  if (was_open) output_.close();
  points_ = frames_ = 0;
  occupied_.clear();
  if (was_open) {
    Open();
    Flush();
  }
}
}  // namespace stereo_recon
