#include <gtest/gtest.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <set>
#include <stdexcept>
#include <string>

#include "TsdfMap.h"

namespace stereo_recon {
namespace {
const cv::Matx33d kIntrinsics(80, 0, 31.5, 0, 80, 31.5, 0, 0, 1);
cv::Mat Depth(float z = 2.0f) { return cv::Mat(64, 64, CV_32F, cv::Scalar(z)); }
cv::Mat Color() { return cv::Mat(64, 64, CV_8UC3, cv::Scalar(10, 20, 30)); }
const Eigen::Isometry3d kIdentity = Eigen::Isometry3d::Identity();
const Eigen::Vector3d kFront(0.025, 0.025, 1.975);
const Eigen::Vector3d kBehind(0.025, 0.025, 2.025);

TEST(TsdfMap, FusesSignedDistanceAndExtractsMetricColoredPlane) {
  TsdfMap map(TsdfParameters{});
  EXPECT_FALSE(map.Integrate(Depth(), Color(), kIntrinsics, kIdentity));
  const auto front = map.Sample(kFront), behind = map.Sample(kBehind);
  ASSERT_TRUE(front.has_value());
  ASSERT_TRUE(behind.has_value());
  EXPECT_GT(front->distance, 0);
  EXPECT_LT(behind->distance, 0);
  const auto points = map.points();
  ASSERT_GT(points.size(), 100u);
  for (const auto& point : points) {
    EXPECT_TRUE(point.position.allFinite());
    EXPECT_NEAR(point.position.z(), 2.0, 1e-5);
    EXPECT_EQ(point.r, 30);
    EXPECT_EQ(point.g, 20);
    EXPECT_EQ(point.b, 10);
  }
}

TEST(TsdfMap, DensePixelsContributeOnlyOncePerVoxelAndFrame) {
  TsdfParameters p;
  p.integration_stride = 1;
  TsdfMap map(p);
  map.Integrate(Depth(), Color(), kIntrinsics, kIdentity);
  ASSERT_TRUE(map.Sample(kFront).has_value());
  EXPECT_FLOAT_EQ(map.Sample(kFront)->weight, 1.0f);
  map.Integrate(Depth(), Color(), kIntrinsics, kIdentity);
  EXPECT_FLOAT_EQ(map.Sample(kFront)->weight, 2.0f);
}

TEST(TsdfMap, MultipleDepthMeasurementsAverageTheSurface) {
  TsdfMap map(TsdfParameters{});
  map.Integrate(Depth(2.0f), Color(), kIntrinsics, kIdentity);
  map.Integrate(Depth(2.02f), Color(), kIntrinsics, kIdentity);
  const auto points = map.points();
  ASSERT_GT(points.size(), 100u);
  for (const auto& point : points) EXPECT_NEAR(point.position.z(), 2.01, 2e-5);
}

TEST(TsdfMap, RigidPoseAndNegativeWorldVoxelCoordinatesAreCorrect) {
  TsdfMap map(TsdfParameters{});
  Eigen::Isometry3d pose = kIdentity;
  pose.linear() =
      Eigen::AngleAxisd(0.3, Eigen::Vector3d::UnitY()).toRotationMatrix();
  pose.translation() = Eigen::Vector3d(-1.5, -0.2, 0.3);
  map.Integrate(Depth(), Color(), kIntrinsics, pose);
  const auto points = map.points();
  ASSERT_GT(points.size(), 100u);
  for (const auto& point : points) {
    EXPECT_NEAR((pose.inverse() * point.position).z(), 2.0, 1e-5);
    EXPECT_LT(point.position.x(), 0);
  }
}

TEST(TsdfMap, WeightThresholdRejectsUnconfirmedSurfaces) {
  TsdfParameters p;
  p.min_weight = 2;
  TsdfMap map(p);
  map.Integrate(Depth(), Color(), kIntrinsics, kIdentity);
  EXPECT_TRUE(map.points().empty());
  map.Integrate(Depth(), Color(), kIntrinsics, kIdentity);
  EXPECT_FALSE(map.points().empty());
}

TEST(TsdfMap, WeightSaturationKeepsUpdatingWithoutFreezingTheVolume) {
  TsdfParameters p;
  p.max_weight = 2;
  TsdfMap map(p);
  map.Integrate(Depth(), Color(), kIntrinsics, kIdentity);
  map.Integrate(Depth(), Color(), kIntrinsics, kIdentity);
  ASSERT_TRUE(map.Sample(kFront).has_value());
  const auto before = *map.Sample(kFront);
  map.Integrate(Depth(2.03f), Color(), kIntrinsics, kIdentity);
  const auto after = *map.Sample(kFront);
  EXPECT_FLOAT_EQ(after.weight, 2.0f);
  EXPECT_GT(after.distance, before.distance);
  EXPECT_NEAR(after.distance,
              (before.distance * 2.0 + (2.03 - 1.975) / 0.15) / 3.0, 1e-5);
}

TEST(TsdfMap, InvalidDepthDoesNotAllocateOrReweight) {
  TsdfMap map(TsdfParameters{});
  auto invalid = Depth(std::numeric_limits<float>::quiet_NaN());
  invalid.at<float>(0, 0) = 0;
  invalid.at<float>(2, 2) = -2;
  invalid.at<float>(4, 4) = std::numeric_limits<float>::infinity();
  map.Integrate(invalid, Color(), kIntrinsics, kIdentity);
  EXPECT_EQ(map.size(), 0u);
  map.Integrate(Depth(), Color(), kIntrinsics, kIdentity);
  const auto before = *map.Sample(kFront);
  map.Integrate(invalid, Color(), kIntrinsics, kIdentity);
  EXPECT_FLOAT_EQ(map.Sample(kFront)->weight, before.weight);
  EXPECT_FLOAT_EQ(map.Sample(kFront)->distance, before.distance);
}

TEST(TsdfMap, PreviouslyAllocatedFreeSpaceIsUpdatedAfterSurfaceMoves) {
  TsdfMap map(TsdfParameters{});
  map.Integrate(Depth(), Color(), kIntrinsics, kIdentity);
  for (int frame = 0; frame < 3; ++frame) {
    map.Integrate(Depth(3.0f), Color(), kIntrinsics, kIdentity);
  }
  ASSERT_TRUE(map.Sample(kBehind).has_value());
  EXPECT_GT(map.Sample(kBehind)->distance, 0);
  const auto points = map.points();
  ASSERT_FALSE(points.empty());
  for (const auto& point : points) EXPECT_NEAR(point.position.z(), 3.0, 1e-5);
}

TEST(TsdfMap, CapacityBoundsAllocationButExistingObservationsStillUpdate) {
  TsdfParameters p;
  p.max_voxels = 400;
  TsdfMap map(p);
  EXPECT_TRUE(map.Integrate(Depth(), Color(), kIntrinsics, kIdentity));
  EXPECT_LE(map.size(), p.max_voxels);
  const auto points = map.points();
  ASSERT_FALSE(points.empty());
  const auto sample = map.Sample(points.front().position);
  ASSERT_TRUE(sample.has_value());
  map.Integrate(Depth(), Color(), kIntrinsics, kIdentity);
  EXPECT_LE(map.size(), p.max_voxels);
  EXPECT_GT(map.Sample(points.front().position)->weight, sample->weight);
}

TEST(TsdfMap, ClearRemovesFieldWeightsAndSurface) {
  TsdfMap map(TsdfParameters{});
  map.Integrate(Depth(), Color(), kIntrinsics, kIdentity);
  map.Clear();
  EXPECT_EQ(map.size(), 0u);
  EXPECT_TRUE(map.points().empty());
  EXPECT_FALSE(map.Sample(kFront).has_value());
}

TEST(TsdfMap, RejectsInvalidSettingsAndInputsBeforeChangingTheMap) {
  TsdfParameters p;
  p.truncation_distance = 0.001;
  EXPECT_THROW(TsdfMap{p}, std::invalid_argument);
  p = TsdfParameters{};
  p.min_weight = p.max_weight + 1;
  EXPECT_THROW(TsdfMap{p}, std::invalid_argument);
  TsdfMap map(TsdfParameters{});
  EXPECT_THROW(map.Integrate(cv::Mat(), Color(), kIntrinsics, kIdentity),
               std::invalid_argument);
  auto bad_k = kIntrinsics;
  bad_k(0, 0) = 0;
  EXPECT_THROW(map.Integrate(Depth(), Color(), bad_k, kIdentity),
               std::invalid_argument);
  auto bad_pose = kIdentity;
  bad_pose.linear()(0, 0) = 2;
  EXPECT_THROW(map.Integrate(Depth(), Color(), kIntrinsics, bad_pose),
               std::invalid_argument);
  EXPECT_EQ(map.size(), 0u);
}

TEST(TsdfMap, GrayscaleAndExactZeroLayerAreExtractedWithoutDuplicates) {
  TsdfMap map(TsdfParameters{});
  map.Integrate(Depth(2.025f), cv::Mat(64, 64, CV_8U, cv::Scalar(77)),
                kIntrinsics, kIdentity);
  const auto points = map.points();
  ASSERT_GT(points.size(), 100u);
  for (const auto& point : points) {
    EXPECT_NEAR(point.position.z(), 2.025, 1e-5);
    EXPECT_EQ(point.r, 77);
    EXPECT_EQ(point.g, 77);
    EXPECT_EQ(point.b, 77);
  }
}

TEST(TsdfMesh, PlaneIsMetricColoredWeldedAndConsistentlyOriented) {
  TsdfMap map(TsdfParameters{});
  map.Integrate(Depth(), Color(), kIntrinsics, kIdentity);
  const auto mesh = map.ExtractMesh();
  ASSERT_GT(mesh.triangles.size(), 100u);
  EXPECT_LT(mesh.vertices.size(), mesh.triangles.size() * 3);
  std::map<std::array<uint32_t, 2>, int> edges;
  std::set<std::array<uint32_t, 3>> unique;
  double area = 0;
  for (const auto& vertex : mesh.vertices) {
    EXPECT_TRUE(vertex.position.allFinite());
    EXPECT_NEAR(vertex.position.z(), 2., 1e-5);
    EXPECT_EQ(vertex.r, 30);
    EXPECT_EQ(vertex.g, 20);
    EXPECT_EQ(vertex.b, 10);
  }
  for (auto face : mesh.triangles) {
    for (auto id : face) ASSERT_LT(id, mesh.vertices.size());
    const auto& a = mesh.vertices[face[0]].position;
    const auto& b = mesh.vertices[face[1]].position;
    const auto& c = mesh.vertices[face[2]].position;
    const Eigen::Vector3d normal = (b - a).cross(c - a);
    EXPECT_GT(normal.norm(), 1e-12);
    EXPECT_LT(normal.z(), 0);  // Positive TSDF is free space toward camera.
    area += normal.norm() / 2;
    for (int i = 0; i < 3; ++i) {
      std::array<uint32_t, 2> edge{face[i], face[(i + 1) % 3]};
      std::sort(edge.begin(), edge.end());
      ++edges[edge];
    }
    std::sort(face.begin(), face.end());
    EXPECT_TRUE(unique.insert(face).second);
  }
  EXPECT_GT(area, 1.);
  int interior = 0;
  for (const auto& edge : edges) {
    EXPECT_LE(edge.second, 2);
    interior += edge.second == 2;
  }
  EXPECT_GT(interior, 100);
}
TEST(TsdfMesh, ExactZeroPlaneAndRigidNegativeWorldCoordinates) {
  TsdfMap map(TsdfParameters{});
  auto pose = kIdentity;
  pose.linear() =
      Eigen::AngleAxisd(.3, Eigen::Vector3d::UnitY()).toRotationMatrix();
  pose.translation() = Eigen::Vector3d(-2, -1, .2);
  map.Integrate(Depth(2.025f), Color(), kIntrinsics, pose);
  const auto mesh = map.ExtractMesh();
  ASSERT_GT(mesh.triangles.size(), 100u);
  for (const auto& point : mesh.vertices)
    EXPECT_NEAR((pose.inverse() * point.position).z(), 2.025, 1e-5);
}
TEST(TsdfMesh, ExactZeroGridLayerDoesNotDuplicateOrDegenerateFaces) {
  TsdfMap map(TsdfParameters{});
  map.Integrate(Depth(2.025f), Color(), kIntrinsics, kIdentity);
  const auto mesh = map.ExtractMesh();
  ASSERT_GT(mesh.triangles.size(), 100u);
  for (const auto& face : mesh.triangles) {
    const auto& a = mesh.vertices[face[0]].position;
    const auto& b = mesh.vertices[face[1]].position;
    const auto& c = mesh.vertices[face[2]].position;
    EXPECT_GT((b - a).cross(c - a).squaredNorm(), 1e-24);
  }
}
TEST(TsdfMesh, EmptyUnconfirmedAndClearedFieldsHaveNoFaces) {
  TsdfParameters p;
  p.min_weight = 2;
  TsdfMap map(p);
  EXPECT_TRUE(map.ExtractMesh().triangles.empty());
  map.Integrate(Depth(), Color(), kIntrinsics, kIdentity);
  EXPECT_TRUE(map.ExtractMesh().triangles.empty());
  map.Integrate(Depth(), Color(), kIntrinsics, kIdentity);
  EXPECT_FALSE(map.ExtractMesh().triangles.empty());
  map.Clear();
  EXPECT_TRUE(map.ExtractMesh().triangles.empty());
}
TEST(TsdfMesh, SingleObservedRayCannotCreateFacesInUnknownSpace) {
  TsdfMap map(TsdfParameters{});
  auto depth = Depth(std::numeric_limits<float>::quiet_NaN());
  depth.at<float>(32, 32) = 2;
  map.Integrate(depth, Color(), kIntrinsics, kIdentity);
  EXPECT_TRUE(map.ExtractMesh().triangles.empty());
}
TEST(TsdfMesh, ExportsPlyWithIndexedFacesAndRejectsInvalidGeometry) {
  TsdfMap map(TsdfParameters{});
  map.Integrate(Depth(), Color(), kIntrinsics, kIdentity);
  auto mesh = map.ExtractMesh();
  const auto path = std::filesystem::temp_directory_path() /
                    ("stereo_mesh_" + std::to_string(getpid()) + ".ply");
  SaveSurfaceMesh(path.string(), mesh);
  std::ifstream input(path);
  std::string line;
  bool faces = false, indices = false;
  while (std::getline(input, line) && line != "end_header") {
    faces |= line == "element face " + std::to_string(mesh.triangles.size());
    indices |= line == "property list uchar uint vertex_indices";
  }
  EXPECT_TRUE(faces);
  EXPECT_TRUE(indices);
  for (size_t i = 0; i < mesh.vertices.size(); ++i)
    ASSERT_TRUE(static_cast<bool>(std::getline(input, line)));
  ASSERT_TRUE(static_cast<bool>(std::getline(input, line)));
  EXPECT_EQ(line.substr(0, 2), "3 ");
  EXPECT_THROW(SaveSurfaceMesh(path.string() + ".pcd", mesh),
               std::invalid_argument);
  mesh.triangles[0][0] = static_cast<uint32_t>(mesh.vertices.size());
  EXPECT_THROW(SaveSurfaceMesh(path.string(), mesh), std::invalid_argument);
  std::filesystem::remove(path);
}

}  // namespace
}  // namespace stereo_recon
