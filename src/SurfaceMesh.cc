#include "SurfaceMesh.h"

#include <filesystem>
#include <fstream>
#include <iomanip>
#include <locale>
#include <stdexcept>

namespace stereo_recon {
void SaveSurfaceMesh(const std::string& path, const SurfaceMesh& mesh) {
  if (std::filesystem::path(path).extension() != ".ply")
    throw std::invalid_argument("Mesh export requires .ply");
  for (const auto& vertex : mesh.vertices)
    if (!vertex.position.allFinite())
      throw std::invalid_argument("Mesh has non-finite vertices");
  for (const auto& face : mesh.triangles) {
    for (auto index : face)
      if (index >= mesh.vertices.size())
        throw std::invalid_argument("Mesh face index out of range");
    const auto& a = mesh.vertices[face[0]].position;
    const auto& b = mesh.vertices[face[1]].position;
    const auto& c = mesh.vertices[face[2]].position;
    if ((b - a).cross(c - a).squaredNorm() <= 1e-24)
      throw std::invalid_argument("Mesh has degenerate triangles");
  }
  std::ofstream file(path);
  file.exceptions(std::ios::failbit | std::ios::badbit);
  file.imbue(std::locale::classic());
  file << std::setprecision(9)
       << "ply\nformat ascii 1.0\ncomment TSDF zero-isosurface mesh, world "
          "metres\n"
       << "element vertex " << mesh.vertices.size()
       << "\nproperty float x\nproperty float y\nproperty float z\n"
          "property uchar red\nproperty uchar green\nproperty uchar blue\n"
       << "element face " << mesh.triangles.size()
       << "\nproperty list uchar uint vertex_indices\nend_header\n";
  for (const auto& vertex : mesh.vertices)
    file << vertex.position.x() << ' ' << vertex.position.y() << ' '
         << vertex.position.z() << ' ' << unsigned(vertex.r) << ' '
         << unsigned(vertex.g) << ' ' << unsigned(vertex.b) << '\n';
  for (const auto& face : mesh.triangles)
    file << "3 " << face[0] << ' ' << face[1] << ' ' << face[2] << '\n';
  file.close();
}
}  // namespace stereo_recon
