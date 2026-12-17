#include <unistd.h>

#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

#include "RawCloudWriter.h"
#include "gtest/gtest.h"

namespace stereo_recon {
namespace {
std::filesystem::path TestPath(const char* suffix) {
  return std::filesystem::temp_directory_path() /
         ("stereo_raw_" + std::to_string(getpid()) + suffix + ".ply");
}
std::vector<char> Payload(const std::string& path, uint64_t expected) {
  std::ifstream input(path, std::ios::binary);
  std::string line;
  uint64_t count = 0;
  while (std::getline(input, line)) {
    if (line.rfind("element vertex ", 0) == 0)
      count = std::stoull(line.substr(15));
    if (line == "end_header") break;
  }
  EXPECT_EQ(count, expected);
  return {std::istreambuf_iterator<char>(input), {}};
}
float ReadFloat(const char* bytes) {
  uint32_t bits = 0;
  for (int i = 0; i < 4; ++i)
    bits |= static_cast<uint32_t>(static_cast<unsigned char>(bytes[i]))
            << (8 * i);
  float result;
  std::memcpy(&result, &bits, sizeof(result));
  return result;
}
}  // namespace

TEST(RawCloudWriter, RetainsRepeatedObservationsAndAppliesWorldPose) {
  const auto path = TestPath("_retain");
  RawCloudWriter writer(path.string(), 0);
  Eigen::Isometry3d pose = Eigen::Isometry3d::Identity();
  pose.linear() =
      Eigen::AngleAxisd(std::acos(-1.0) / 2, Eigen::Vector3d::UnitZ())
          .toRotationMatrix();
  pose.translation() = Eigen::Vector3d(10, 20, 30);
  const std::vector<ColorPoint> points{{{1, 0, 2}, 10, 20, 30},
                                       {{1, 0, 2}, 40, 50, 60}};
  writer.Append(points, pose);
  writer.Append(points, pose);
  EXPECT_EQ(writer.points(), 4u);
  EXPECT_EQ(writer.frames(), 2u);
  const auto bytes = Payload(path.string(), 4);
  ASSERT_EQ(bytes.size(), 4u * 15);
  for (int i = 0; i < 4; ++i) {
    EXPECT_FLOAT_EQ(ReadFloat(bytes.data() + i * 15), 10.f);
    EXPECT_FLOAT_EQ(ReadFloat(bytes.data() + i * 15 + 4), 21.f);
    EXPECT_FLOAT_EQ(ReadFloat(bytes.data() + i * 15 + 8), 32.f);
    EXPECT_EQ(static_cast<uint8_t>(bytes[i * 15 + 12]), i % 2 ? 40 : 10);
  }
  writer.Clear();
  EXPECT_EQ(writer.frames(), 0u);
  EXPECT_TRUE(Payload(path.string(), 0).empty());
  writer.Append(points, Eigen::Isometry3d::Identity());
  EXPECT_EQ(Payload(path.string(), 2).size(), 30u);
  std::filesystem::remove(path);
}

TEST(RawCloudWriter, RejectsBadPathsAndNonFinitePointsWithoutCorruptingOutput) {
  EXPECT_THROW(RawCloudWriter(""), std::invalid_argument);
  EXPECT_THROW(RawCloudWriter("/tmp/raw.pcd"), std::invalid_argument);
  const auto path = TestPath("_invalid");
  RawCloudWriter writer(path.string(), 0);
  const std::vector<ColorPoint> good{{{1, 2, 3}, 1, 2, 3}};
  writer.Append(good, Eigen::Isometry3d::Identity());
  auto bad = good;
  bad[0].position.x() = std::numeric_limits<double>::infinity();
  EXPECT_THROW(writer.Append(bad, Eigen::Isometry3d::Identity()),
               std::invalid_argument);
  EXPECT_EQ(writer.points(), 1u);
  EXPECT_EQ(Payload(path.string(), 1).size(), 15u);
  writer.Append({}, Eigen::Isometry3d::Identity());
  EXPECT_EQ(writer.frames(), 1u);
  std::filesystem::remove(path);
}

TEST(RawCloudWriter, FiltersGloballyInWorldSpaceAndClearResetsVoxels) {
  const auto path = TestPath("_voxel");
  RawCloudWriter writer(path.string());  // Default 0.05 metre cells.
  const auto identity = Eigen::Isometry3d::Identity();
  writer.Append({{{0.01, 0.01, 1.01}, 10, 20, 30},
                 {{0.04, 0.04, 1.04}, 90, 90, 90},
                 {{-0.01, 0.01, 1.01}, 40, 50, 60}},
                identity);
  EXPECT_EQ(writer.points(), 2u);  // floor puts negative x in a separate cell.
  auto pose = Eigen::Isometry3d::Identity();
  pose.translation().x() = .1;
  writer.Append({{{-.09, .01, 1.01}, 100, 100, 100}}, pose);
  EXPECT_EQ(writer.points(),
            2u);  // Same world voxel despite a different camera pose.
  writer.Append({{{.06, .01, 1.01}, 70, 80, 90}}, identity);
  EXPECT_EQ(writer.points(), 3u);
  EXPECT_EQ(writer.frames(), 3u);
  const auto bytes = Payload(path.string(), 3);
  ASSERT_EQ(bytes.size(), 45u);
  EXPECT_NEAR(ReadFloat(bytes.data()), .01f, 1e-7);
  EXPECT_EQ(static_cast<uint8_t>(bytes[12]),
            10u);  // First observation retained.
  writer.Clear();
  writer.Append({{{.01, .01, 1.01}, 1, 2, 3}}, identity);
  EXPECT_EQ(Payload(path.string(), 1).size(), 15u);
  EXPECT_THROW(RawCloudWriter(path.string(), -.05), std::invalid_argument);
  EXPECT_THROW(
      RawCloudWriter(path.string(), std::numeric_limits<double>::quiet_NaN()),
      std::invalid_argument);
  std::filesystem::remove(path);
}

}  // namespace stereo_recon
