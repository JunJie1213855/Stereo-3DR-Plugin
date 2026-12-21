#include <unistd.h>

#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>

#include "TexturedMesh.h"
#include "gtest/gtest.h"
#include "opencv2/imgcodecs.hpp"

namespace stereo_recon {
namespace {
SurfaceMesh Plane() {
  SurfaceMesh mesh;
  mesh.vertices = {{{-.5, -.5, 2}, 80, 80, 80},
                   {{-.5, .5, 2}, 80, 80, 80},
                   {{.5, -.5, 2}, 80, 80, 80},
                   {{.5, .5, 2}, 80, 80, 80}};
  mesh.triangles = {{0, 1, 2}, {1, 3, 2}};
  return mesh;
}
std::shared_ptr<TextureFrame> View(double camera_z = 0) {
  auto frame = std::make_shared<TextureFrame>();
  frame->color = cv::Mat(128, 128, CV_8UC3);
  for (int y = 0; y < 128; ++y)
    for (int x = 0; x < 128; ++x)
      frame->color.at<cv::Vec3b>(y, x) = ((x / 4 + y / 4) % 2)
                                             ? cv::Vec3b(20, 40, 240)
                                             : cv::Vec3b(230, 90, 10);
  frame->depth = cv::Mat(128, 128, CV_32F, cv::Scalar(2 - camera_z));
  frame->intrinsics = cv::Matx33d(80, 0, 63.5, 0, 80, 63.5, 0, 0, 1);
  frame->world_from_camera.translation().z() = camera_z;
  return frame;
}
TEST(TexturedMesh, ProjectsUvWithCorrectPixelCentersAndKeepsOriginalTexture) {
  const auto frame = View();
  const auto result = TextureMesh(Plane(), {frame}, {});
  ASSERT_EQ(result.textured_faces, 2u);
  EXPECT_EQ(result.faces[0].frame, 0);
  EXPECT_NEAR(result.faces[0].uv[0].x, 44. / 128, 1e-12);
  EXPECT_NEAR(result.faces[0].uv[0].y, 1 - 44. / 128, 1e-12);
  EXPECT_NEAR(result.faces[0].uv[1].y, 1 - 84. / 128, 1e-12);
  EXPECT_EQ(result.frames[0]->color.data, frame->color.data);
  EXPECT_EQ(result.geometry.vertices[0].r, 80);
}
TEST(TexturedMesh, ChoosesMoreDetailedVisibleViewAndRejectsOccludedView) {
  auto distant = View(), close = View(1);
  auto result = TextureMesh(Plane(), {distant, close}, {});
  EXPECT_EQ(result.faces[0].frame, 1);
  close->depth.setTo(.5f);
  result = TextureMesh(Plane(), {distant, close}, {});
  EXPECT_EQ(result.faces[0].frame, 0);
}
TEST(TexturedMesh, InvalidDepthAndBackFacingSurfacesAreNotTextured) {
  auto frame = View();
  frame->depth.setTo(std::numeric_limits<float>::quiet_NaN());
  EXPECT_EQ(TextureMesh(Plane(), {frame}, {}).textured_faces, 0u);
  auto plane = Plane();
  for (auto& face : plane.triangles) std::swap(face[1], face[2]);
  EXPECT_EQ(TextureMesh(plane, {View()}, {}).textured_faces, 0u);
  EXPECT_EQ(TextureMesh(Plane(), {}, {}).textured_faces, 0u);
}
TEST(TexturedMesh, ChecksTriangleInteriorAndNotOnlyItsVertices) {
  auto frame = View();
  // First triangle center projects to about (57,57), away from all vertices.
  frame->depth.at<float>(57, 57) = .5f;
  auto result = TextureMesh(Plane(), {frame}, {});
  EXPECT_EQ(result.faces[0].frame, -1);
  EXPECT_EQ(result.faces[1].frame, 0);
}
TEST(TexturedMesh, RigidWorldTransformsPreserveUvAndRejectUnknownRegions) {
  auto mesh = Plane();
  auto frame = View();
  auto pose = Eigen::Isometry3d::Identity();
  pose.linear() =
      Eigen::AngleAxisd(.4, Eigen::Vector3d::UnitY()).toRotationMatrix();
  pose.translation() = Eigen::Vector3d(-3, 2, 1);
  for (auto& point : mesh.vertices) point.position = pose * point.position;
  frame->world_from_camera = pose;
  auto result = TextureMesh(mesh, {frame}, {});
  ASSERT_EQ(result.textured_faces, 2u);
  EXPECT_NEAR(result.faces[0].uv[0].x, 44. / 128, 1e-10);
  frame->world_from_camera.translation().x() += 100;
  EXPECT_EQ(TextureMesh(mesh, {frame}, {}).textured_faces, 0u);
}
TEST(TexturedMesh,
     ExportsObjMtlAndUnmodifiedPngWithoutOverwritingExistingScene) {
  const auto base = std::filesystem::temp_directory_path() /
                    ("stereo_texture_test_" + std::to_string(getpid()));
  ASSERT_TRUE(std::filesystem::create_directory(base));
  auto frame = View();
  auto mesh = TextureMesh(Plane(), {frame}, {});
  const auto scene = base / "scene";
  const auto manifest = SaveTexturedMesh(scene.string(), mesh);
  EXPECT_TRUE(std::filesystem::exists(manifest));
  auto loaded = cv::imread((scene / "texture_0.png").string());
  EXPECT_EQ(loaded.size(), frame->color.size());
  EXPECT_EQ(cv::norm(loaded, frame->color, cv::NORM_INF), 0);
  std::ifstream obj(scene / "model.obj");
  std::string text((std::istreambuf_iterator<char>(obj)), {});
  EXPECT_NE(text.find("mtllib model.mtl"), std::string::npos);
  EXPECT_NE(text.find("usemtl frame_0"), std::string::npos);
  EXPECT_NE(text.find("f 1/1 2/2 3/3"), std::string::npos);
  EXPECT_THROW(SaveTexturedMesh(scene.string(), mesh), std::invalid_argument);
  EXPECT_TRUE(std::filesystem::exists(manifest));
  mesh.faces[0].frame = 50;
  EXPECT_THROW(SaveTexturedMesh((base / "bad").string(), mesh),
               std::invalid_argument);
  EXPECT_FALSE(std::filesystem::exists(base / "bad"));
  std::filesystem::remove_all(base);
}
TEST(TexturedMesh, BadParametersOrFramesFailBeforeExport) {
  TextureParameters p;
  p.depth_tolerance = -1;
  EXPECT_THROW(TextureMesh(Plane(), {View()}, p), std::invalid_argument);
  auto frame = View();
  frame->depth = cv::Mat(1, 1, CV_32F);
  EXPECT_THROW(TextureMesh(Plane(), {frame}, {}), std::invalid_argument);
  EXPECT_THROW(TextureMesh(Plane(), {nullptr}, {}), std::invalid_argument);
  auto mesh = Plane();
  mesh.triangles[0][0] = 20;
  EXPECT_THROW(TextureMesh(mesh, {View()}, {}), std::invalid_argument);
}
}  // namespace
}  // namespace stereo_recon
