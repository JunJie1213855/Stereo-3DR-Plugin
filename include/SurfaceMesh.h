#ifndef STEREO_RECON_INCLUDE_SURFACEMESH_H_
#define STEREO_RECON_INCLUDE_SURFACEMESH_H_
#include <array>
#include <cstdint>
#include <string>
#include <vector>

#include "Reconstruction.h"

namespace stereo_recon {
// Indexed, colored world-space triangle mesh (metres).
struct SurfaceMesh {
  std::vector<ColorPoint> vertices;
  std::vector<std::array<uint32_t, 3>> triangles;
};
// PLY contains vertex XYZ/RGB and indexed triangular faces, not a point cloud.
// Validates indices/geometry before creating the output; parent must exist.
void SaveSurfaceMesh(const std::string& path, const SurfaceMesh& mesh);
}  // namespace stereo_recon
#endif  // STEREO_RECON_INCLUDE_SURFACEMESH_H_
