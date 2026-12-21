#include "TexturedMesh.h"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <locale>
#include <map>
#include <stdexcept>
#include <utility>

#include "opencv2/imgcodecs.hpp"

namespace stereo_recon {
namespace {
bool Visible(const Eigen::Vector3d& world, const TextureFrame& frame,
             const Eigen::Isometry3d& camera_from_world,
             const TextureParameters& parameters, cv::Point2d* pixel) {
  const Eigen::Vector3d camera = camera_from_world * world;
  if (!camera.allFinite() || camera.z() <= 1e-6) return false;
  pixel->x =
      frame.intrinsics(0, 0) * camera.x() / camera.z() + frame.intrinsics(0, 2);
  pixel->y =
      frame.intrinsics(1, 1) * camera.y() / camera.z() + frame.intrinsics(1, 2);
  if (pixel->x < parameters.image_border ||
      pixel->y < parameters.image_border ||
      pixel->x > frame.color.cols - 1 - parameters.image_border ||
      pixel->y > frame.color.rows - 1 - parameters.image_border)
    return false;
  const float observed =
      frame.depth.at<float>(cvRound(pixel->y), cvRound(pixel->x));
  return std::isfinite(observed) && observed > 0 &&
         std::abs(camera.z() - observed) <=
             parameters.depth_tolerance +
                 parameters.relative_depth_tolerance * camera.z();
}
void ValidateFrame(const TextureFrame& frame) {
  const Eigen::Matrix3d rotation = frame.world_from_camera.linear();
  if (frame.color.empty() ||
      (frame.color.type() != CV_8UC1 && frame.color.type() != CV_8UC3) ||
      frame.depth.type() != CV_32FC1 ||
      frame.depth.size() != frame.color.size() ||
      !frame.world_from_camera.matrix().allFinite() ||
      (rotation.transpose() * rotation - Eigen::Matrix3d::Identity()).norm() >
          1e-3 ||
      std::abs(rotation.determinant() - 1) > 1e-3 ||
      (frame.world_from_camera.matrix().row(3) - Eigen::RowVector4d(0, 0, 0, 1))
              .norm() > 1e-9 ||
      !cv::checkRange(cv::Mat(frame.intrinsics)) ||
      frame.intrinsics(0, 0) <= 0 || frame.intrinsics(1, 1) <= 0)
    throw std::invalid_argument(
        "Invalid texture keyframe image/depth/pose/intrinsics");
}
std::ofstream Output(const std::filesystem::path& path) {
  std::ofstream stream(path);
  stream.exceptions(std::ios::failbit | std::ios::badbit);
  stream.imbue(std::locale::classic());
  stream << std::setprecision(12);
  return stream;
}
}  // namespace

TexturedMesh TextureMesh(
    SurfaceMesh mesh, std::vector<std::shared_ptr<const TextureFrame>> frames,
    const TextureParameters& p) {
  if (!std::isfinite(p.min_view_cosine) || p.min_view_cosine < 0 ||
      p.min_view_cosine > 1 || !std::isfinite(p.depth_tolerance) ||
      p.depth_tolerance < 0 || !std::isfinite(p.relative_depth_tolerance) ||
      p.relative_depth_tolerance < 0 || p.image_border < 0)
    throw std::invalid_argument("Invalid texture visibility parameters");
  for (const auto& vertex : mesh.vertices)
    if (!vertex.position.allFinite())
      throw std::invalid_argument("Nonfinite mesh vertex");
  for (const auto& face : mesh.triangles)
    for (auto id : face)
      if (id >= mesh.vertices.size())
        throw std::invalid_argument("Texture face index out of range");
  std::vector<Eigen::Isometry3d> camera_from_world;
  for (const auto& frame : frames) {
    if (!frame) throw std::invalid_argument("Null texture keyframe");
    ValidateFrame(*frame);
    camera_from_world.push_back(frame->world_from_camera.inverse());
  }
  TexturedMesh result;
  result.geometry = std::move(mesh);
  result.frames = std::move(frames);
  result.faces.resize(result.geometry.triangles.size());
  for (size_t i = 0; i < result.faces.size(); ++i) {
    const auto& triangle = result.geometry.triangles[i];
    const Eigen::Vector3d a = result.geometry.vertices[triangle[0]].position;
    const Eigen::Vector3d b = result.geometry.vertices[triangle[1]].position;
    const Eigen::Vector3d c = result.geometry.vertices[triangle[2]].position;
    const Eigen::Vector3d center = (a + b + c) / 3;
    Eigen::Vector3d normal = (b - a).cross(c - a);
    if (normal.norm() < 1e-12) continue;
    normal.normalize();
    double best = 0;
    for (size_t j = 0; j < result.frames.size(); ++j) {
      const auto& frame = *result.frames[j];
      Eigen::Vector3d direction =
          frame.world_from_camera.translation() - center;
      if (direction.norm() < 1e-6) continue;
      const double cosine = normal.dot(direction.normalized());
      if (cosine < p.min_view_cosine) continue;
      std::array<cv::Point2d, 3> pixels;
      if (!Visible(a, frame, camera_from_world[j], p, &pixels[0]) ||
          !Visible(b, frame, camera_from_world[j], p, &pixels[1]) ||
          !Visible(c, frame, camera_from_world[j], p, &pixels[2]))
        continue;
      cv::Point2d unused;
      bool visible = true;
      for (const auto& sample : std::array<Eigen::Vector3d, 4>{
               center, (a + b) / 2, (b + c) / 2, (c + a) / 2})
        if (!Visible(sample, frame, camera_from_world[j], p, &unused)) {
          visible = false;
          break;
        }
      if (!visible) continue;
      const cv::Point2d ab = pixels[1] - pixels[0], ac = pixels[2] - pixels[0];
      const double area = std::abs(ab.x * ac.y - ab.y * ac.x) / 2;
      // Prefer projected detail and frontal views. Keep the whole triangle on
      // one photograph; blending different views would reintroduce ghosting.
      const double score = area * cosine;
      if (score <= best) continue;
      best = score;
      result.faces[i].frame = static_cast<int>(j);
      for (int k = 0; k < 3; ++k) {
        // OBJ convention: bottom-left origin. Half-texel coordinates address
        // the original pixel centers without resizing or vertical inversion.
        result.faces[i].uv[k] = {(pixels[k].x + 0.5) / frame.color.cols,
                                 1 - (pixels[k].y + 0.5) / frame.color.rows};
      }
    }
    result.textured_faces += result.faces[i].frame >= 0;
  }
  return result;
}

std::string SaveTexturedMesh(const std::string& directory,
                             const TexturedMesh& mesh) {
  namespace fs = std::filesystem;
  if (mesh.faces.size() != mesh.geometry.triangles.size())
    throw std::invalid_argument("Texture face/geometry count mismatch");
  for (const auto& vertex : mesh.geometry.vertices)
    if (!vertex.position.allFinite())
      throw std::invalid_argument("Nonfinite texture mesh vertex");
  for (size_t i = 0; i < mesh.faces.size(); ++i) {
    const auto& face = mesh.faces[i];
    if (face.frame < -1 || face.frame >= static_cast<int>(mesh.frames.size()))
      throw std::invalid_argument("Texture material index out of range");
    for (auto id : mesh.geometry.triangles[i])
      if (id >= mesh.geometry.vertices.size())
        throw std::invalid_argument("Texture vertex index out of range");
    if (face.frame >= 0)
      for (const auto& uv : face.uv)
        if (!std::isfinite(uv.x) || !std::isfinite(uv.y) || uv.x < 0 ||
            uv.x > 1 || uv.y < 0 || uv.y > 1)
          throw std::invalid_argument("Invalid texture UV");
  }
  const auto textured_count = static_cast<size_t>(
      std::count_if(mesh.faces.begin(), mesh.faces.end(),
                    [](const TexturedFace& face) { return face.frame >= 0; }));
  if (textured_count != mesh.textured_faces)
    throw std::invalid_argument(
        "Textured face count does not match material assignments");
  const fs::path target = fs::absolute(directory);
  if (fs::exists(target))
    throw std::invalid_argument("Texture export directory already exists");
  const fs::path parent = target.parent_path();
  fs::create_directories(parent);
  // Publish a complete directory atomically. A failed write leaves no manifest.
  const fs::path stage = target.string() + ".writing";
  if (!fs::create_directory(stage))
    throw std::runtime_error("Texture staging directory already exists");
  try {
    std::map<int, std::vector<size_t>> groups;
    for (size_t i = 0; i < mesh.faces.size(); ++i)
      groups[mesh.faces[i].frame].push_back(i);
    auto obj = Output(stage / "model.obj"), mtl = Output(stage / "model.mtl");
    obj << "# World coordinates, metres\nmtllib model.mtl\n";
    for (const auto& vertex : mesh.geometry.vertices)
      obj << "v " << vertex.position.x() << ' ' << vertex.position.y() << ' '
          << vertex.position.z() << '\n';
    for (const auto& face : mesh.faces)
      for (const auto& uv : face.uv)
        obj << "vt " << uv.x << ' ' << uv.y << '\n';
    for (const auto& group : groups) {
      const int id = group.first;
      const std::string name =
          id < 0 ? "untextured" : "frame_" + std::to_string(id);
      mtl << "newmtl " << name << "\nKa 1 1 1\nKd ";
      if (id < 0) {
        mtl << "0.65 0.65 0.65\n";
      } else {
        mtl << "1 1 1\nmap_Kd texture_" << id << ".png\n";
        const auto& frame = mesh.frames[id];
        if (!frame) throw std::invalid_argument("Null texture frame at export");
        ValidateFrame(*frame);
        if (!cv::imwrite(
                (stage / ("texture_" + std::to_string(id) + ".png")).string(),
                frame->color))
          throw std::runtime_error("Cannot write texture PNG");
      }
      mtl << "Ks 0 0 0\nd 1\nillum 1\n\n";
      obj << "usemtl " << name << '\n';
      for (auto i : group.second) {
        const auto& triangle = mesh.geometry.triangles[i];
        obj << "f";
        for (int k = 0; k < 3; ++k)
          obj << ' ' << triangle[k] + 1 << '/' << i * 3 + k + 1;
        obj << '\n';
      }
    }
    obj.close();
    mtl.close();
    auto manifest = Output(stage / "scene.json");
    manifest
        << "{\n  \"version\": 1,\n  \"obj\": \"model.obj\",\n  \"vertices\": "
        << mesh.geometry.vertices.size()
        << ",\n  \"triangles\": " << mesh.geometry.triangles.size()
        << ",\n  \"textured_triangles\": " << mesh.textured_faces << "\n}\n";
    manifest.close();
    fs::rename(stage, target);
  } catch (...) {
    fs::remove_all(stage);
    throw;
  }
  return (target / "scene.json").string();
}
}  // namespace stereo_recon
